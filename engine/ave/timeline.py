"""Resolve a plan into exact frames. Events are pinned to words or segments, so re-cutting the
picture never knocks the sound design out of sync."""
import re
from pathlib import Path
from .util import AveError, find, probe, read_json

ANCHOR = re.compile(r"^(?P<b>start|end|[A-Z]\d+|s\d+|-?\d+(?:\.\d+)?)(?P<e>\.end)?(?P<o>[+-]\d+(?:\.\d+)?)?$")
BLENDS = {"fade", "push_up", "push_down", "push_left", "push_right"}      # need both shots on screen
CUTS = {"cut", "whip", "zoom", "flash", "dip"}                            # live inside a hard cut


class Timeline:
    def __init__(self, plan, folder):
        self.plan, self.folder, self.warnings = plan, Path(folder), []
        f = plan["format"]
        self.w, self.h, self.fps = int(f["w"]), int(f["h"]), f["fps"]
        self.words, self.an = {}, {}
        for k, s in plan["sources"].items():
            s["abs"] = str(find(s["path"]))
            a = self.folder / f"analysis-{k}.json"
            self.an[k] = read_json(a) if a.exists() else {"words": [], "face": None}
            for w in self.an[k]["words"]:
                self.words[w["id"]] = (k, w)
        if not plan.get("segments"):
            raise AveError("The plan has no segments, so there is nothing to render.")
        self.segs, at, seen = [], 0, set()
        for i, s in enumerate(plan["segments"]):
            s = dict(s)
            s.setdefault("id", f"s{i + 1}")
            if s["id"] in seen or not re.fullmatch(r"s\d+", s["id"]):
                raise AveError(f"Segment id '{s['id']}' must be unique and look like s1, s2, ...")
            seen.add(s["id"])
            if s["src"] not in plan["sources"]:
                raise AveError(f"{s['id']} uses unknown source '{s['src']}'")
            info = probe(plan["sources"][s["src"]]["abs"])
            sp = float(s.get("speed", 1))
            if not .1 <= sp <= 20:
                raise AveError(f"{s['id']}: speed {sp} is out of range (0.1 to 20)")
            if info["duration"] and s["out"] > info["duration"] + .05:
                self.warnings.append(f"{s['id']} runs past the end of its source; trimmed")
                s["out"] = info["duration"]
            n = round((s["out"] - s["in"]) / sp * self.fps)
            if n < 1:
                raise AveError(f"{s['id']} is empty: in {s['in']} / out {s['out']}")
            tr = s.get("transition", "cut")
            if tr not in BLENDS | CUTS:
                raise AveError(f"{s['id']}: unknown transition '{tr}'. Use one of {', '.join(sorted(BLENDS | CUTS))}")
            s.update(speed=sp, f0=at, n=n, t0=at / self.fps, t1=(at + n) / self.fps, info=info, transition=tr)
            at += n
            self.segs.append(s)
        self.frames, self.dur = at, at / self.fps
        self.where = {}
        for s in self.segs:
            for wid, (k, w) in self.words.items():
                if k == s["src"] and s["in"] <= (w["s"] + w["e"]) / 2 < s["out"] and wid not in self.where:
                    self.where[wid] = s

    def src2out(self, s, t):
        return min(max(s["t0"] + (t - s["in"]) / s["speed"], s["t0"]), s["t1"])

    def at(self, ref, what="event"):
        """Output time for an anchor: 12.5, 'end', 's4', 's4.end', 'A12', 'A12.end', any with +/-offset."""
        if isinstance(ref, (int, float)):
            return min(max(float(ref), 0), self.dur)
        m = ANCHOR.match(str(ref).replace(" ", ""))
        if not m:
            raise AveError(f"Bad anchor '{ref}' on {what}. Use a time, 'end', a word (A12), or a segment (s3), with optional .end and +0.2")
        b, off = m["b"], float(m["o"] or 0)
        if b in ("start", "end"):
            t = 0 if b == "start" else self.dur
        elif b[0] == "s":
            s = next((q for q in self.segs if q["id"] == b), None)
            if not s:
                self.warnings.append(f"{what}: segment {b} no longer exists, skipped"); return None
            t = s["t1"] if m["e"] else s["t0"]
        elif b[0].isalpha():
            if b not in self.words:
                raise AveError(f"{what}: word {b} does not exist")
            if b not in self.where:
                self.warnings.append(f"{what}: word {b} was cut, skipped"); return None
            s, w = self.where[b], self.words[b][1]
            t = self.src2out(s, w["e"] if m["e"] else w["s"])
        else:
            t = float(b)
        return min(max(t + off, 0), self.dur)

    def span(self, d, what, default=None, a="at"):
        x = self.at(d.get(a, 0), what)
        if x is None:
            return None
        u = d.get("until", default)
        y = self.dur if u is None else (x + float(u[1:]) if isinstance(u, str) and re.fullmatch(r"\+\d+(\.\d+)?", u) else self.at(u, what))
        if y is None or y <= x:
            self.warnings.append(f"{what} at {d.get(a)}: ends before it starts, skipped")
            return None
        return x, y

    def spoken(self):
        """Kept words in output order with output times."""
        out = []
        for wid, s in self.where.items():
            w = self.words[wid][1]
            if not w.get("drop") or w.get("keep"):
                a = self.src2out(s, w["s"])
                out.append({"id": wid, "w": w["w"], "i": w["i"], "s": a, "e": max(self.src2out(s, w["e"]), a + .05)})
        return sorted(out, key=lambda q: (self.where[q["id"]]["f0"], int(q["id"][1:])))
