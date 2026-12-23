"""The mix: voice first, music that breathes around it, effects that land on the frame."""
import numpy as np
from scipy import signal
from . import audio
from .audio import SR, lin
from .library import Picker, anchor
from .util import find, log, probe

VOICE = -16.                                                # working loudness of the voice bus


def voice_bus(tl):
    N = int(round(tl.dur * SR))
    out, cache = np.zeros(N + SR), {}
    fade = int(.006 * SR)
    opts = tl.plan.get("audio", {})
    for s in tl.segs:
        src = tl.plan["sources"][s["src"]]["abs"]
        if not s["info"]["has_audio"] or s.get("mute"):
            continue
        if src not in cache:
            x = audio.load(src, af="afftdn=nr=12:nf=-40" if opts.get("denoise") else None)
            if opts.get("voice", True):
                x = audio.voice_chain(x)
                L = audio.lufs(x)
                x = x * lin(np.clip(VOICE - L, -30, 36)) if L > -65 else x
            cache[src] = x
        x = cache[src]
        n = int(round(s["n"] / tl.fps * SR))
        a = int(s["in"] * SR)
        m = int(n * s["speed"])
        y = np.zeros(m + 2 * fade)                          # handles on both sides -> click-free joins
        lo, hi = max(a - fade, 0), min(a + m + fade, len(x))
        if hi <= lo:
            continue
        y[lo - (a - fade):hi - (a - fade)] = x[lo:hi]
        if abs(s["speed"] - 1) > 1e-3:
            y = audio.stretch(y, s["speed"])
        y = y[:n + 2 * fade].copy()
        r = np.sin(np.linspace(0, np.pi / 2, 2 * fade))
        k = min(len(y), 2 * fade)
        y[:k] *= r[:k]; y[-k:] *= r[::-1][-k:]
        y *= lin(s.get("gain_db", 0))
        p = int(round(s["t0"] * SR)) - fade
        q = max(-p, 0)
        e = min(p + len(y), len(out))
        out[p + q:e] += y[q:e - p]
    return out[:N]


def _loop(x, need):
    f = min(int(.02 * SR), len(x) // 4)
    while len(x) < need:
        r = np.linspace(0, 1, f)[:, None]
        x = np.concatenate([x[:-f], x[-f:] * (1 - r) + x[:f] * r, x[f:]])
    return x


def music_bus(tl, voice):
    N = len(voice)
    out = np.zeros((N, 2))
    env = audio.rms_env(voice, .01, .05) if np.abs(voice).max() > 0 else np.full(N // 480 + 1, -99.)
    talking = (env > VOICE - 16).astype(float)
    duck = audio.smooth(-talking, .06, .45, 100)            # fast down, slow up, bridges word gaps
    ref = audio.lufs(voice)
    ref = ref if ref > -60 else VOICE
    drops = [r for d in tl.plan.get("drops", []) if (r := tl.span(dict(at=d["from"], until=d["to"]), "drop"))]
    for m in tl.plan.get("music", []):
        sp = tl.span(m, "music")
        if not sp:
            continue
        x = audio.load(find(m["file"]), channels=2, start=m.get("offset") or None)
        x = x * lin(ref - audio.lufs(x[:SR * 120]) + m.get("gain_db", -15))
        a, b = int(sp[0] * SR), min(int(sp[1] * SR), N)
        x = _loop(x, b - a + 8 * SR)
        seg, pos, cur = np.zeros((b - a, 2)), 0, a
        inside = sorted(d for d in drops if sp[0] < d[1] < sp[1])
        if inside:
            _, bt, conf = audio.beats(x[:min(len(x), b - a + 8 * SR)])
        for d in inside + [(None, sp[1])]:                 # after a drop, come back in *on a beat*
            e = min(int(d[1] * SR), b)
            seg[cur - a:e - a] = x[pos:pos + e - cur]
            pos += e - cur; cur = e
            if d[0] is not None and conf > .1 and (nx := bt[bt * SR >= pos]).size:
                pos = int(nx[0] * SR)
        t = np.arange(b - a) / SR + sp[0]
        g = np.interp(t, np.arange(len(duck)) * .01, -duck * m.get("duck_db", -7))
        k = lin(g)
        for d0, d1 in inside:                               # out over 120 ms, back in instantly
            k *= np.where((t > d0) & (t < d1), np.maximum(1 - (t - d0) / .12, 0), 1)
        fi, fo = max(m.get("fade_in", .05), .005), max(m.get("fade_out", 1), .01)
        k *= np.minimum((t - sp[0]) / fi, 1) * np.clip((sp[1] - t) / fo, 0, 1) ** 1.5
        out[a:b] += seg * k[:, None]
    return out


def sfx_bus(tl, voice):
    N, pick = len(voice), Picker()
    out, landed = np.zeros((N + 6 * SR, 2)), []
    pk = np.percentile(audio.rms_env(voice, .01, .06), 95) if np.abs(voice).max() > 0 else VOICE
    rng = np.random.default_rng(11)
    for e in sorted(tl.plan.get("sfx", []), key=lambda q: str(q["at"])):
        t = tl.at(e["at"], f"sfx {e['sound']}")
        if t is None:
            continue
        key = pick(e["sound"])
        d = pick.idx[key]
        x = audio.load(find(key), channels=2)
        x = x * lin(pk - d["level"] + e.get("gain_db", -10))
        r = 1 + rng.uniform(-.03, .03)                      # tiny pitch change: repeats never sound pasted
        x = signal.resample_poly(x, 200, int(round(200 * r)), axis=0)
        i = int(round((t - d["anchor"] / r) * SR))
        q = max(-i, 0)
        x = x[q:]; i += q
        x = x[:max(len(out) - i, 0)]
        out[i:i + len(x)] += x
        miss = round((i / SR + anchor(x.mean(1)) - t) * 1000) if len(x) > 2400 and not q else 0
        landed.append({"t": round(t, 3), "sound": d["name"], "why": e.get("why", ""), "miss_ms": miss})
    return out[:N], sorted(landed, key=lambda q: q["t"])


def mix(tl):
    v = voice_bus(tl)
    m = music_bus(tl, v)
    s, landed = sfx_bus(tl, v)
    for o in tl.plan.get("overlays", []):                   # b-roll keeps its sound only if asked
        if "audio_db" in o and (sp := tl.span(o, "overlay audio")):
            p = find(o["file"])
            if probe(p)["has_audio"]:
                x = audio.load(p, channels=2, start=o.get("offset", 0), dur=sp[1] - sp[0])
                x = x * lin(VOICE - audio.lufs(x) + o["audio_db"])
                f = np.minimum(1, np.minimum(np.arange(len(x)), np.arange(len(x))[::-1]) / (.05 * SR))
                a = int(sp[0] * SR); n = min(len(x), len(v) - a)
                s[a:a + n] += (x * f[:, None])[:n]
    total = np.repeat(v[:, None], 2, 1) + m + s
    if np.abs(total).max() < 1e-6:
        log("note: the mix is silent")
        return total, landed, {"voice": v, "music": m, "sfx": s}
    return audio.master(total, tl.plan.get("audio", {}).get("target_lufs", -14)), landed, {"voice": v, "music": m, "sfx": s}
