"""The auto-director: writes a first-draft edit from the analysis and a style.
It is a draft on purpose. Claude revises plan.json with taste; the engine only renders it."""
import re
import numpy as np
from . import audio
from .analyze import END, TURNS, norm, sentences
from .library import pick_music, scan
from .util import ROOT, AveError, find, read_json, rel

STYLES = ROOT / "styles"
FORMATS = {"vertical": (1080, 1920), "horizontal": (1920, 1080), "square": (1080, 1080), "portrait": (1080, 1350)}


def style(name):
    p = STYLES / f"{name}.json"
    if not p.exists():
        raise AveError(f"No style '{name}'. Available: {', '.join(sorted(q.stem for q in STYLES.glob('*.json')))}")
    s = read_json(p)
    if s.get("extends"):
        base = style(s["extends"])
        for k, v in s.items():
            base[k] = {**base[k], **v} if isinstance(v, dict) and isinstance(base.get(k), dict) else v
        s = base
    return s


def draft(ans, st, title, fmt):
    f = fmt or st["format"]
    w, h = FORMATS[f]
    plan = {"title": title, "style": st["name"], "format": {"w": w, "h": h, "fps": st.get("fps", 30)},
            "sources": {a["id"]: {"path": a["path"]} for a in ans}, "segments": [], "camera": [],
            "captions": dict(st["captions"]), "text": [], "overlays": [], "sfx": [], "music": [], "drops": [],
            "audio": dict(st.get("audio", {})), "grade": dict(st.get("grade", {})), "notes": []}
    talk = sum(len(a["words"]) for a in ans)
    return speech_cut(plan, ans, st) if talk >= 5 else montage(plan, ans, st)


def pads(st):
    return st["cut"]["pad_in"], st["cut"]["pad_out"]


def speech_cut(plan, ans, st):
    c = st["cut"]
    pin, pout = pads(st)
    kept = [w for a in ans for w in a["words"] if not w.get("drop")]
    if not kept:
        raise AveError("Every word was dropped. Check the transcript.")
    sents = sentences(kept)
    last = {s[-1]["id"] for s in sents}
    order = {w["id"]: i for a in ans for i, w in enumerate(a["words"])}
    dur = {a["id"]: a["info"]["duration"] for a in ans}

    # ---- the cut: tighten every gap, but keep the pauses that are doing a job
    groups, cur = [], [kept[0]]
    held = []
    for p, w in zip(kept, kept[1:]):
        gap = w["s"] - p["e"]
        same = p["id"][0] == w["id"][0]
        adjacent = same and order[w["id"]] == order[p["id"]] + 1
        keep = c["sentence_gap"] if p["id"] in last else c["word_gap"]
        if adjacent and p["id"] in last and p["i"] >= .8:   # let a big line land
            keep = max(keep, c["earned_pause"]); held.append(p["id"])
        if not adjacent or gap > keep + .08:
            groups.append((cur, keep)); cur = [w]
        else:
            cur.append(w)
    groups.append((cur, c["tail"]))
    for i, (g, keep) in enumerate(groups):
        src = g[0]["id"][0]
        allw = next(a for a in ans if a["id"] == src)["words"]
        a, b = order[g[0]["id"]], order[g[-1]["id"]]
        lo = allw[a - 1]["e"] if a else 0
        hi = allw[b + 1]["s"] if b + 1 < len(allw) else dur[src]
        t0 = max(g[0]["s"] - pin, min(lo + .01, g[0]["s"]), 0)
        room = max(pout, keep - pin)
        t1 = min(g[-1]["e"] + room, max(hi - .01, g[-1]["e"]), dur[src])
        plan["segments"].append({"id": f"s{i + 1}", "src": src, "in": round(t0, 3), "out": round(t1, 3),
                                 "framing": 1.0, "transition": "cut", "text": " ".join(w["w"] for w in g)})
    segs = plan["segments"]

    # ---- structure: where does the video turn a corner?
    total = sum(s["out"] - s["in"] for s in segs)
    first = {g[0]["id"]: s for (g, _), s in zip(groups, segs)}
    out_t, t = {}, 0
    for (g, _), s in zip(groups, segs):
        for w in g:
            out_t[w["id"]] = t + w["s"] - s["in"]
        t += s["out"] - s["in"]
    turns, lastt = [], 0
    for prev, s in zip(sents, sents[1:]):
        w = s[0]
        at = out_t[w["id"]]
        sig = (norm(w["w"]) in TURNS) + (.6 if w["s"] - prev[-1]["e"] > .7 else 0) + (.5 if norm(w["w"]) in ("but", "now", "here's", "lekin") else 0)
        if sig >= 1 and at - lastt >= st["structure"]["min_section"] and w["id"] in first and total - at > 2:
            turns.append(w["id"]); lastt = at
    for wid in turns:
        first[wid]["transition"] = st["structure"]["transition"]
        first[wid]["role"] = "turn"
    segs[0]["role"] = "hook"

    # ---- emphasis: a budget, so that everything is not shouting
    cam, gap = st["camera"], st["camera"]["min_gap"]
    ranked = sorted(kept, key=lambda q: -q["i"])
    stress = []
    for w in ranked:
        if w["i"] < .7 or len(stress) >= max(2, int(total / 60 * cam["punches_per_min"])):
            break
        if all(abs(out_t[w["id"]] - out_t[q]) >= gap for q in stress):
            stress.append(w["id"])
    stress.sort(key=out_t.get)
    ends = {w["id"]: s[-1]["id"] for s in sents for w in s}

    # ---- camera: hide jump cuts by changing size, punch on stress, drift the rest
    tight = False
    for i, s in enumerate(segs):
        if i and s["src"] == segs[i - 1]["src"] and s.get("role") != "turn":
            tight = not tight
        elif s.get("role") == "turn":
            tight = False
        s["framing"] = cam["tight"] if tight else 1.0
        if cam["drift"] > 1 and s["out"] - s["in"] > 1.6:
            plan["camera"].append({"move": "push", "at": s["id"], "until": s["id"] + ".end", "scale": cam["drift"]})
    if cam["punch"] > 1:
        for wid in stress:
            plan["camera"].append({"move": "punch", "at": wid, "until": ends[wid] + ".end", "scale": cam["punch"]})

    # ---- the drop: pull the music out before the biggest line in the back half, then slam it in
    sx, drop = st["sfx"], None
    late = [w for w in kept if .35 * total < out_t[w["id"]] < total - .8]
    if st["music"].get("drop") and late and total > 12:
        # strongest line, with a lean towards the end: a video gets one real silence, so spend it on the climax
        ok = {w["id"] for w in late}
        cand = [q for q in sents if any(w["id"] in ok for w in q)]
        sent = max(cand, key=lambda q: max(w["i"] for w in q) + .5 * np.mean([w["i"] for w in q]) + .6 * out_t[q[0]["id"]] / total)
        drop = max((w for w in sent if w["id"] in ok), key=lambda q: q["i"])
        a = sent[0]["id"] if out_t[drop["id"]] - out_t[sent[0]["id"]] < 3 else drop["id"]
        plan["drops"].append({"from": f"{a}-0.25", "to": f"{sent[-1]['id']}.end+0.1", "why": "silence makes the line land"})
        if sx.get("impact"):
            plan["sfx"].append({"at": f"{drop['id']}", "sound": sx["impact"], "gain_db": sx["impact_db"], "why": "weight on the key line"})
        if sx.get("riser") and out_t[a] > 3:
            plan["sfx"].append({"at": f"{a}-0.25", "sound": sx["riser"], "gain_db": sx["riser_db"], "why": "tension into the drop"})

    # ---- sound design, spending the budget on moments that earned it
    for wid in turns:
        if sx.get("turn"):
            plan["sfx"].append({"at": first[wid]["id"], "sound": sx["turn"], "gain_db": sx["turn_db"], "why": "section change"})
    budget = int(total / 60 * sx["per_min"]) - len(plan["sfx"])
    kinds = sx.get("stress", [])
    for n, wid in enumerate(sorted(stress, key=lambda q: -next(w["i"] for w in kept if w["id"] == q))):
        if n >= budget or not kinds:
            break
        if drop and wid == drop["id"]:
            continue
        plan["sfx"].append({"at": f"{wid}-0.03", "sound": kinds[n % len(kinds)], "gain_db": sx["stress_db"], "why": "stressed word"})
    plan["captions"]["highlight"] = stress

    m = pick_music(st["music"].get("mood"))
    if m:
        plan["music"].append({"file": m, "at": 0, "until": "end", "gain_db": st["music"]["gain_db"], "duck_db": st["music"]["duck_db"],
                              "fade_in": st["music"].get("fade_in", .05), "fade_out": st["music"].get("fade_out", 1.2)})
    raw = sum(max(w["e"] for w in a["words"]) - min(w["s"] for w in a["words"]) for a in ans if a["words"])
    dropped = [w for a in ans for w in a["words"] if w.get("drop")]
    plan["notes"] = [f"Speech {raw:.1f}s -> {total:.1f}s ({100 * (1 - total / raw):.0f}% air removed), {len(segs)} segments.",
                     f"Cut {sum(w['drop'] == 'filler' for w in dropped)} fillers and {sum(w['drop'] != 'filler' for w in dropped)} words of restarts.",
                     f"Held pauses after: {', '.join(held) or 'none'}. Turns at: {', '.join(turns) or 'none found'}."]
    for a in ans:
        plan["notes"] += [f"CHECK {q['from']}-{q['to']}: {q['why']}" for q in a.get("suspects", [])]
    return plan


def liveliest(path, info, want):
    """Start time of the steadiest-but-moving stretch: skips camera wobble at the start and end."""
    if info["still"]:
        return 0.
    from .util import run
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-an", "-vf", "fps=6,scale=64:36,format=gray", "-f", "rawvideo", "-"])
    F = np.frombuffer(raw, np.uint8).reshape(-1, 36, 64).astype(np.float32)
    n = int(want * 6)
    if len(F) <= n + 2:
        return 0.
    d = np.abs(np.diff(F, axis=0)).mean((1, 2))
    sharp = np.array([np.abs(np.diff(f, axis=1)).mean() for f in F])
    best, at = -1e9, 0
    for i in range(0, len(F) - n):
        m, v = d[i:i + n].mean(), d[i:i + n].std()
        q = min(m, 6) - 1.5 * v + .3 * sharp[i:i + n].mean() - .4 * abs((i + n / 2) / len(F) - .5)
        if q > best:
            best, at = q, i
    return at / 6


def montage(plan, ans, st):
    """No speech: cut picture to the music."""
    music = pick_music(st["music"].get("mood"))
    vis = [a for a in ans if a["info"]["has_video"]]
    if not vis:
        raise AveError("No speech and no video found, so there is nothing to cut.")
    target = st["montage"]["shot"]
    grid = None
    if music:
        bpm, b, conf = audio.beats(audio.load(find(music)))
        if len(b) > 8:
            grid = b
        plan["music"].append({"file": music, "at": 0, "until": "end", "offset": round(float(b[0]), 3) if len(b) else 0,
                              "gain_db": 0, "duck_db": 0, "fade_in": st["music"].get("fade_in", .3), "fade_out": 1.5})
    t = 0.
    for i, a in enumerate(vis):
        want = min(target, max(a["info"]["duration"] - .1, .4))
        if grid is not None:
            g = grid - grid[0]
            per = float(np.median(np.diff(g)))
            k = max(round((t + want) / per), 1)
            end = k * per
            while end - t > a["info"]["duration"] and end - t > per:
                end -= per
            want = min(max(end - t, .3), a["info"]["duration"])
        s0 = min(liveliest(find(a["path"]), a["info"], want), a["info"]["duration"] - want)
        plan["segments"].append({"id": f"s{i + 1}", "src": a["id"], "in": round(max(s0, 0), 3), "out": round(max(s0, 0) + want, 3),
                                 "framing": 1.0, "transition": st["montage"]["transition"] if i else "cut", "text": ""})
        if st["camera"]["drift"] > 1:
            plan["camera"].append({"move": "push" if i % 2 == 0 else "pull", "at": f"s{i + 1}", "until": f"s{i + 1}.end", "scale": st["camera"]["drift"]})
        t += want
    plan["captions"]["style"] = "none"
    plan["audio"]["voice"] = False
    plan["notes"] = [f"No speech found: cut {len(vis)} clips to {'the beat' if grid is not None else 'length'}. Reorder them to tell the story."]
    return plan
