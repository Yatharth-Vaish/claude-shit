"""The gate before anything is called finished. Measures the export, not the intention."""
from pathlib import Path
import numpy as np
from . import audio
from .reference import cuts, sheet, thumbs
from .util import probe


def check(path, tl=None, max_still=None):
    info, res = probe(path), []
    say = lambda ok, name, msg: res.append(("PASS" if ok else "FIX", name, msg))
    x = audio.load(path, channels=2)
    L, tp = audio.lufs(x), audio.true_peak(x)
    target = (tl.plan.get("audio", {}).get("target_lufs", -14) if tl else -14)
    say(abs(L - target) <= 1, "loudness", f"{L:.1f} LUFS (target {target:g})")
    say(tp <= -.5, "true peak", f"{tp:.1f} dBTP (must stay under -0.5)")
    env = audio.rms_env(x, .02, .04)
    quiet, run_, worst, at = env < -48, 0, 0, 0
    for i, q in enumerate(quiet[:-25] if len(quiet) > 50 else quiet):
        run_ = run_ + 1 if q else 0
        if run_ > worst: worst, at = run_, i
    say(worst * .02 <= 1.0, "dead air", f"longest silence {worst * .02:.2f}s" + (f" ending at {at * .02:.1f}s" if worst * .02 > 1 else ""))
    F, fps = thumbs(path, info)
    lum = F.reshape(len(F), -1).mean(1)
    say((lum[:3] > 8).any() and (lum < 4).mean() < .05, "black frames", f"{(lum < 4).mean() * 100:.0f}% of frames, opening frame brightness {lum[0]:.0f}/255")
    C = [i / fps for i, _ in cuts(F, fps)]
    if tl:                                                  # planned visual events beat guessing from pixels
        ev = [s["t0"] for s in tl.segs]
        for k in ("text", "overlays"):
            for e in tl.plan.get(k, []):
                if (sp := tl.span(e, k, "+2")): ev += list(sp)
        ev += [sp[0] for m in tl.plan.get("camera", []) if m["move"] == "punch" and (sp := tl.span(m, "camera"))]
        C = sorted(set(C) | set(ev))
    D = len(F) / fps
    pts = np.array([0, *C, D]); g = np.diff(pts); k = int(g.argmax())
    lim = max_still or (4.5 if info["h"] > info["w"] else 12)
    say(g[k] <= lim, "visual change", f"longest stretch without a cut, punch or graphic: {g[k]:.1f}s from {pts[k]:.1f}s (limit {lim:g}s)")
    if tl:
        w = tl.spoken()
        if w: say(w[0]["s"] <= .5, "hook speed", f"first word at {w[0]['s']:.2f}s")
        say(abs(D - tl.dur) < .1, "duration", f"{D:.2f}s, planned {tl.dur:.2f}s")
        for q in dict.fromkeys(tl.warnings): res.append(("FIX", "plan", q))
    out = Path(path).with_suffix(".jpg")
    sheet(path, info, np.linspace(.05, D - .15, 24), out)
    return res, out

