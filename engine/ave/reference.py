"""Measure how a video is edited, so taste becomes numbers instead of adjectives."""
import os, shutil, tempfile
from pathlib import Path
import cv2
import numpy as np
from . import audio
from .util import ROOT, VIDEO_EXT, AveError, files_in, log, probe, read_json, run, slug, write_json

REFS = ROOT / "references"


def thumbs(path, info, width=112, fps=None):
    fps = fps or min(info["fps"] or 30, 30)
    h = max(int(round(width * info["h"] / info["w"] / 2) * 2), 2)
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-an", "-vf", f"fps={fps},scale={width}:{h}:flags=area,format=bgr24", "-f", "rawvideo", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, h, width, 3), fps


def kind_of_cut(a, b):
    """New shot, or the same shot reframed? Tells jump cuts and punch-ins apart from b-roll."""
    a, b = (cv2.cvtColor(q, cv2.COLOR_BGR2GRAY) for q in (a, b))
    best = (0., 1.)
    for s in (1, 1.06, 1.1, 1.15, 1.2, 1.3, 1.45, 1.6):
        for big, small, k in ((a, b, s), (b, a, 1 / s)):
            m = cv2.resize(small, None, fx=.96 / s, fy=.96 / s, interpolation=cv2.INTER_AREA)
            v = float(cv2.matchTemplate(big, m, cv2.TM_CCOEFF_NORMED).max())
            if v > best[0]: best = (v, k)
    if best[0] < .8:
        return "shot"
    return "punch_in" if best[1] > 1.04 else "punch_out" if best[1] < .96 else "jump"


def cuts(F, fps):
    if len(F) < 3:
        return []
    f = F.astype(np.int16)
    d = np.concatenate([[0], [np.abs(f[i] - f[i - 1]).mean() for i in range(1, len(f))]])
    from scipy.ndimage import median_filter
    base = median_filter(d, 2 * int(fps * .4) + 1)
    out, gap = [], max(int(fps * .12), 2)
    # a cut repaints most of the frame; a caption change only touches a strip of it
    area = lambda i: float((np.abs(f[min(i + 1, len(f) - 1)] - f[max(i - 1, 0)]).max(2) > 14).mean())
    for i in range(1, len(d)):
        lo, hi = max(i - gap, 0), min(i + gap + 1, len(d))
        if d[i] == d[lo:hi].max() and d[i] > max(5, 3.5 * base[i] + 2.5) and (not out or i - out[-1][0] >= gap) and area(i) > .15:
            out.append((i, kind_of_cut(F[max(i - 1, 0)], F[min(i + 1, len(F) - 1)] if i + 1 < len(F) else F[i])))
    return sorted(out + dissolves(f, fps, [i for i, _ in out]))


def dissolves(f, fps, hard):
    """Soft transitions: far-apart frames differ a lot, and the middle one is a blend of the two.
    Camera movement fails one or both tests, because it is steady and does not blend."""
    k = max(int(fps * .7), 4)
    if len(f) <= k:
        return []
    f = f.astype(np.float32)
    step = max(int(fps / 10), 1)
    pos = np.arange(0, len(f) - k, step)
    D = np.array([np.abs(f[i + k] - f[i]).mean() for i in pos])
    out = []
    for j in np.argsort(-D):
        i = int(pos[j]); m = i + k // 2
        if D[j] < 12: break
        if any(abs(m - h) < k for h in hard + [q for q, _ in out]): continue
        near = [D[q] for q in (j - k // step, j + k // step) if 0 <= q < len(D)]
        if near and D[j] < 1.4 * max(near): continue        # steady change is movement, not a transition
        if np.abs(f[m] - (f[i] + f[i + k]) / 2).mean() < .3 * D[j]:
            out.append((m, "dissolve"))
    return out


def sheet(path, info, times, out, cols=6, cell=240):
    """Contact sheet with timestamps: this is how Claude watches a video."""
    h = int(cell * info["h"] / info["w"])
    rows = -(-len(times) // cols)
    S = np.full((rows * (h + 6), cols * (cell + 6), 3), 18, np.uint8)
    for k, t in enumerate(times):
        raw = run(["ffmpeg", "-v", "error", "-ss", f"{max(t, 0):.3f}", "-i", path, "-frames:v", 1, "-vf", f"scale={cell}:{h},format=bgr24", "-f", "rawvideo", "-"])
        if len(raw) < cell * h * 3: continue
        f = np.frombuffer(raw[:cell * h * 3], np.uint8).reshape(h, cell, 3).copy()
        cv2.rectangle(f, (0, 0), (62, 20), (0, 0, 0), -1)
        cv2.putText(f, f"{t:.1f}s", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1, cv2.LINE_AA)
        y, x = (k // cols) * (h + 6), (k % cols) * (cell + 6)
        S[y:y + h, x:x + cell] = f
    cv2.imwrite(str(out), S, [cv2.IMWRITE_JPEG_QUALITY, 85])


def near(a, b, tol):
    """Share of times in a that have a time in b within tol, minus what luck alone would give."""
    if not len(a) or not len(b):
        return None
    a, b = np.asarray(a), np.asarray(b)
    hit = lambda q: float((np.abs(q[:, None] - b[None]).min(1) <= tol).mean())
    span = max(a.max(), b.max())
    luck = hit(np.linspace(0, span, 2000))
    return {"share": round(hit(a), 2), "chance": round(luck, 2), "lift": round(hit(a) - luck, 2)}


def fingerprint(path, transcript=None, speech=True):
    info = probe(path)
    F, fps = thumbs(path, info)
    C = cuts(F, fps)
    dur = len(F) / fps
    T = [i / fps for i, _ in C]
    shots = np.diff([0, *T, dur])
    n = {k: sum(q == k for _, q in C) for k in ("shot", "jump", "punch_in", "punch_out", "dissolve")}
    fp = {"duration": round(dur, 1), "size": [info["w"], info["h"]], "vertical": info["h"] > info["w"],
          "picture": {"cuts_per_min": round(len(C) / dur * 60, 1), "median_shot": round(float(np.median(shots)), 2),
                      "longest_shot": round(float(shots.max()), 2), "cuts_first_3s": sum(t <= 3 for t in T), "kinds": n,
                      "reframes_per_min": round((n["punch_in"] + n["punch_out"]) / dur * 60, 1),
                      "pace_by_tenth": [int(sum(a <= t < a + dur / 10 for t in T)) for a in np.arange(10) * dur / 10],
                      "brightness": round(float(F.mean()), 0),
                      "warmth": round(float(F[..., 2].mean() - F[..., 0].mean()), 1)}}
    if info["has_audio"]:
        x = audio.load(path, channels=2)
        on, (bpm, bt, conf) = audio.onsets(x), audio.beats(x)
        env = audio.rms_env(x, .05, .1)
        quiet = env < np.percentile(env, 90) - 30
        runs, r = [], 0
        for q in [*quiet, False]:
            if q: r += 1
            elif r: runs.append(r * .05); r = 0
        fp["sound"] = {"lufs": round(audio.lufs(x), 1), "lra": round(audio.lra(x), 1), "hits_per_min": round(len(on) / dur * 60, 1),
                       "cuts_on_a_sound": near(T, on, .05), "cuts_on_the_beat": near(T, bt, .07) if conf > .25 else None,
                       "bpm": bpm if conf > .25 else None, "bed_below_voice_db": round(float(np.percentile(env, 10) - np.percentile(env, 85)), 1),
                       "silences": [round(q, 2) for q in runs if q >= .2],
                       "energy_by_tenth": [round(float(np.mean(e)), 0) for e in np.array_split(env, 10)]}
        if speech or transcript:
            try:
                from .analyze import analyze, sentences
                a = analyze(path, transcript=transcript)
                w = a["words"]
                if len(w) > 8:
                    g = np.array([q["s"] - p["e"] for p, q in zip(w, w[1:])])
                    ss = sentences(w)
                    fp["speech"] = {"lang": a["lang"], "words_per_min": round(len(w) / (w[-1]["e"] - w[0]["s"]) * 60), "first_word_at": w[0]["s"],
                                    "gap_median": round(float(np.median(g)), 2), "gap_p90": round(float(np.percentile(g, 90)), 2),
                                    "words_per_sentence": round(float(np.mean([len(s) for s in ss])), 1),
                                    "opening": " ".join(q["w"] for q in w if q["s"] < 4), "text": " ".join(q["w"] for q in w)}
                    fp["face"] = a["face"]
            except AveError as e:
                log(f"  no transcript: {e}")
    return fp


def add(target, lane="", transcript=None, speech=True):
    """Link or local file -> references/<lane>/<name>/ with fingerprint and contact sheets."""
    base = REFS / slug(lane) if lane else REFS
    if "://" in str(target):
        ck = os.environ.get("WATCH_COOKIES_BROWSER")
        yt = ["yt-dlp", *(["--cookies-from-browser", ck] if ck else [])]
        name = run([*yt, "--print", "%(uploader,channel|clip).30s-%(id)s", "--skip-download", "--", target]).decode().strip().splitlines()[0]
        d = base / slug(name); d.mkdir(parents=True, exist_ok=True)
        v = d / "video.mp4"
        if not v.exists():
            log(f"downloading {name} ...")
            run([*yt, "-q", "--no-warnings", "--no-playlist", "--retries", 5, "-f", "bv*[height<=1080]+ba/b[height<=1080]/b",
                 "--merge-output-format", "mp4", "-o", str(d / "video.%(ext)s"), "--", target])
            v = next(iter(files_in(d, VIDEO_EXT)), v)
        src = str(target)
    else:
        p = Path(target).expanduser().resolve()
        if not p.exists(): raise AveError(f"File not found: {target}")
        if p.name.startswith("video.") and (p.parent / "fingerprint.json").exists():
            d, v = p.parent, p
        else:
            d = base / slug(p.stem); d.mkdir(parents=True, exist_ok=True)
            v = d / f"video{p.suffix.lower()}"
            if not v.exists():
                (shutil.move if REFS in p.parents else shutil.copy2)(str(p), str(v))
        src = p.name
    log(f"measuring {d.name} ...")
    fp = {"name": d.name, "lane": lane, "source": src, **fingerprint(v, transcript, speech)}
    write_json(d / "fingerprint.json", fp)
    info, D = probe(v), fp["duration"]
    sheet(v, info, np.linspace(.05, min(4, D - .1), 12), d / "hook.jpg")
    sheet(v, info, np.linspace(.2, D - .2, 30), d / "sheet.jpg")
    return d, fp


def pending():
    return [p for p in files_in(REFS, VIDEO_EXT) if not (p.parent / "fingerprint.json").exists()]


def learn(name, lane=None, base="punchy"):
    """Fold many fingerprints into one style. Records the evidence, and says when it is thin."""
    from .plan import STYLES, style
    R = [read_json(p) for p in sorted(REFS.rglob("fingerprint.json"))]
    R = [r for r in R if lane is None or r.get("lane") == lane]
    if not R:
        raise AveError("No measured references" + (f" in lane '{lane}'" if lane else "") + ". Add some: ave ref <link or file>")
    style(base)
    ev, out = {}, {"name": name, "about": f"Learned from {len(R)} reference(s): {', '.join(r['name'] for r in R)}", "extends": base}

    def use(path, vals, lo, hi, fn=lambda v: v, nd=2):
        v = np.array([q for q in vals if q is not None], float)
        if not len(v): return
        x = round(float(np.clip(fn(np.median(v)), lo, hi)), nd)
        a, b = path.split(".")
        out.setdefault(a, {})[b] = x
        ev[path] = {"value": x, "measured": [round(float(q), 2) for q in v], "median": round(float(np.median(v)), 2)}
    P, S, V = ([r.get(k) or {} for r in R] for k in ("picture", "sound", "speech"))
    use("montage.shot", [p.get("median_shot") for p in P], .3, 8)
    use("camera.punches_per_min", [p.get("reframes_per_min") for p in P], 0, 30, nd=0)
    use("cut.word_gap", [v.get("gap_median") for v in V], .08, .6, lambda g: max(g, .08) + .06)
    use("cut.sentence_gap", [v.get("gap_p90") for v in V], .12, 1.2)
    # Effects density and music level are reported but never learned: speech masks both, and checks
    # against mixes with known settings showed the estimates cannot be trusted. Set those by ear.
    if sum(r["vertical"] for r in R) * 2 != len(R):
        out["format"] = "vertical" if sum(r["vertical"] for r in R) * 2 > len(R) else "horizontal"
    out["evidence"] = ev
    cpm = [p["cuts_per_min"] for p in P]
    warn = []
    if len(R) < 5: warn.append(f"Only {len(R)} reference(s). Treat this as a guess until there are 5 or more.")
    if len(R) > 1 and max(cpm) > 2.5 * max(min(cpm), 1):
        warn.append(f"These disagree on pace ({min(cpm):.0f} to {max(cpm):.0f} cuts/min). Averaging opposites gives mush: split them into lanes.")
    if not any(V): warn.append("No transcripts, so speech pacing was not learned.")
    out["warnings"] = warn
    write_json(STYLES / f"{slug(name)}.json", {**out, "name": slug(name)})
    return out
