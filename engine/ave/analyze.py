"""Turn raw footage into what an editor hears: words, breaths, intensity, restarts, where the face is."""
import difflib, re
import numpy as np
from . import audio
from .util import AveError, color_chain, log, probe, read_json, rel, run

FILLERS = {"um", "umm", "uh", "uhh", "uhm", "erm", "er", "hmm", "mm", "mmm", "ah", "aah"}
SOFT = {"like", "basically", "actually", "literally", "right", "okay", "so", "matlab", "yaar", "na", "toh"}
TURNS = {"but", "however", "instead", "because", "now", "here's", "heres", "first", "second", "third", "finally", "next",
         "until", "then", "except", "lekin", "magar", "ab", "phir", "pehla", "dusra"}
POWER = {"never", "always", "every", "nobody", "everyone", "nothing", "everything", "free", "secret", "mistake", "wrong",
         "stop", "worst", "best", "only", "zero", "exactly", "insane", "crazy", "impossible", "truth", "real", "money",
         "million", "billion", "lakh", "crore", "percent", "double", "triple", "dead", "kill", "win", "lose", "why", "sabse", "kabhi"}
END = re.compile(r"[.!?।…]+[\"')\]]*$")


def norm(w):
    return re.sub(r"[^\w']", "", w.lower())


def pitch(x, hop=.01):
    """F0 in Hz per 10 ms (0 where unvoiced), by normalised autocorrelation at 12 kHz."""
    from scipy import signal
    y = signal.resample_poly(x, 1, 4)
    sr, w = audio.SR // 4, 512
    n = max(int(len(y) / (sr * hop)), 0)
    y = np.pad(y, (w // 2, w * 2))
    out = np.zeros(n)
    lo, hi = sr // 380, sr // 70
    for a in range(0, n, 4000):
        idx = (np.arange(a, min(a + 4000, n)) * sr * hop).astype(int)
        F = y[idx[:, None] + np.arange(w)]
        F = (F - F.mean(1, keepdims=True)) * np.hanning(w)
        S = np.abs(np.fft.rfft(F, 2 * w)) ** 2
        ac = np.fft.irfft(S)[:, :hi + 1]
        z = ac[:, lo:hi + 1] / (ac[:, :1] + 1e-9)
        k = z.argmax(1)
        out[a:a + len(idx)] = np.where((z.max(1) > .42) & (ac[:, 0] > 1e-5), sr / (k + lo), 0)
    return out


def speech_mask(env):
    """Adaptive speech gate on a 10 ms dB envelope. Threshold sits between room tone and voice."""
    floor, top = np.percentile(env, 8), np.percentile(env, 95)
    thr = max(floor + max(.3 * (top - floor), 6), top - 38)
    m = env > thr
    for val, n in ((False, 6), (True, 4)):                 # close <60 ms holes, drop <40 ms blips
        i = 0
        while i < len(m):
            j = i
            while j < len(m) and m[j] == m[i]:
                j += 1
            if m[i] == val and j - i < n and i > 0 and j < len(m):
                m[i:j] = not val
            i = j
    return m


def snap(words, mask, reach=.18):
    """Whisper's word edges drift by 100-200 ms. Real audio edges don't. Snap to them."""
    n = len(mask)
    for i, w in enumerate(words):
        lo = words[i - 1]["e"] if i else 0
        hi = words[i + 1]["s"] if i + 1 < len(words) else n * .01
        a, b = int(w["s"] * 100), int(w["e"] * 100)
        r = int(reach * 100)
        a0, b0 = max(int(lo * 100), 0), min(int(hi * 100), n)
        ups = [k for k in range(max(a - r, a0, 1), min(a + r, b0, b - 3, n)) if mask[k] and not mask[k - 1]]
        if ups:
            a = min(ups, key=lambda k: abs(k - a))
        dn = [k for k in range(max(b - r, a + 4, 1), min(b + r, b0, n)) if not mask[k] and mask[k - 1]]
        if dn:
            b = min(dn, key=lambda k: abs(k - b))
        w["s"], w["e"] = round(a * .01, 3), round(max(b, a + 4) * .01, 3)
    for p, w in zip(words, words[1:]):                      # order is sacred
        w["s"] = max(w["s"], round(p["s"] + .02, 3))
        w["e"] = max(w["e"], round(w["s"] + .04, 3))
        p["e"] = min(p["e"], max(w["s"], round(p["s"] + .02, 3)))
    return words


def z(v, ok):
    med = np.median(v[ok]) if ok.any() else 0
    mad = np.median(np.abs(v[ok] - med)) * 1.48 if ok.any() else 1
    return np.where(ok, np.clip((v - med) / (mad + 1e-6), -3, 3), 0)


def intensity(words, x):
    """0..1 per word: louder, higher, slower, and set up by a pause = the speaker leaning on it."""
    env, f0 = audio.rms_env(x), pitch(x)
    n = len(words)
    L, P, D, G = (np.zeros(n) for _ in range(4))
    voiced = np.zeros(n, bool)
    for i, w in enumerate(words):
        a, b = int(w["s"] * 100), max(int(w["e"] * 100), int(w["s"] * 100) + 2)
        L[i] = np.percentile(env[a:b], 80) if a < len(env) else -90
        p = f0[a:b]; p = p[p > 0]
        if len(p) > 2:
            P[i], voiced[i] = 12 * np.log2(np.percentile(p, 75)), True
        D[i] = (w["e"] - w["s"]) / (len(norm(w["w"])) + 2)
        G[i] = min(w["s"] - words[i - 1]["e"], .8) if i else .3
    ok = np.ones(n, bool)
    s = .42 * z(L, ok) + .26 * z(P, voiced) + .16 * z(D, ok) + .5 * np.clip(G, 0, .8)
    for i, w in enumerate(words):
        k = norm(w["w"])
        if k in POWER: s[i] += .55
        if re.search(r"\d", k): s[i] += .6
        if len(k) <= 3 and not re.search(r"\d", k) and k not in POWER: s[i] -= .7
        w["db"], w["st"] = round(float(L[i]), 1), round(float(P[i]), 1)
    r = (s - np.percentile(s, 5)) / (np.percentile(s, 97) - np.percentile(s, 5) + 1e-6) if n > 3 else np.full(n, .5)
    for w, v in zip(words, np.clip(r, 0, 1)):
        k = norm(w["w"])                                    # glue words can be loud but never carry the point
        glue = k in TURNS or (len(k) <= 3 and k.isascii() and not re.search(r"\d", k) and k not in POWER)
        w["i"] = round(float(min(v, .65) if glue else v), 2)


def restarts(words):
    """Fluffed takes: the speaker starts a line, stops, and says it again. Keep the last attempt.
    Returns ([(first, last, reason)], [suspects]) as index ranges."""
    k, n, cuts, sus, i = [norm(w["w"]) for w in words], len(words), [], [], 0
    while i < n - 3:
        hit = None
        for j in range(min(i + 40, n - 2), i + 1, -1):
            m = 0
            while j + m < n and i + m < j and k[i + m] == k[j + m]:
                m += 1
            if m < 2:
                continue
            finished = bool(END.search(words[j - 1]["w"]))
            gap = words[j]["s"] - words[j - 1]["e"]
            a, b = k[i:j], k[j:j + (j - i) + 3]
            same = difflib.SequenceMatcher(None, a, b[:len(a)]).ratio()
            if m >= 3 and (not finished or same > .8) and (gap > .15 or m == j - i):
                hit = (i, j - 1, "restart" if not finished else "repeated take")
                break
            starts = i == 0 or END.search(words[i - 1]["w"]) or words[i]["s"] - words[i - 1]["e"] > .15
            if m >= 3 and starts and gap > .15:
                sus.append((i, j - 1, "possible restart, or deliberate repetition"))
        if hit:
            cuts.append(hit); i = hit[1] + 1
        else:
            i += 1
    return cuts, sus


def face_track(path, info, n=24):
    """Median face position as fractions of frame, or None. Sampled, not per frame: a locked-off
    talking head should not have a wandering crop."""
    import cv2
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt.xml")
    sw = 720
    sh = int(round(sw * info["h"] / info["w"] / 2) * 2)
    fps = n / max(info["duration"], 1)
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-an", "-vf", f"fps={fps:.5f},scale={sw}:{sh},format=gray", "-f", "rawvideo", "-"])
    F = np.frombuffer(raw, np.uint8).reshape(-1, sh, sw)
    got = []
    for f in F:
        r = det.detectMultiScale(cv2.equalizeHist(f), 1.08, 4, minSize=(sw // 22, sw // 22))
        if len(r):
            a, b, w, h = max(r, key=lambda q: q[2] * q[3])
            got.append(((a + w / 2) / sw, (b + h / 2) / sh, h / sh))
    if len(got) < max(2, .3 * len(F)):
        return None
    m = np.median(got, 0)
    return {"x": round(float(m[0]), 3), "y": round(float(m[1]), 3), "size": round(float(m[2]), 3), "seen": round(len(got) / len(F), 2)}


def load_transcript(path):
    """Bring your own: [{w,s,e}] or whisper-cli -ojf JSON."""
    d = read_json(path)
    if isinstance(d, dict) and "transcription" in d:
        from pathlib import Path
        from .transcribe import parse
        return parse(Path(path).read_bytes())
    ws = d["words"] if isinstance(d, dict) else d
    return (d.get("lang", "") if isinstance(d, dict) else ""), [{"w": w["w"], "s": float(w["s"]), "e": float(w["e"]), "p": w.get("p", 1)} for w in ws]


def analyze(path, letter="A", transcript=None, lang=None, speech=True):
    info = probe(path)
    if not info["has_video"] and not info["has_audio"]:
        raise AveError(f"{path} has no audio or video")
    out = {"id": letter, "path": rel(path), "info": info, "lang": "", "words": [], "face": None}
    if info["has_audio"] and speech:
        out["lang"], words = load_transcript(transcript) if transcript else __import__("ave.transcribe", fromlist=["x"]).transcribe(path, lang)
        if words:
            x = audio.load(path)
            snap(words, speech_mask(audio.rms_env(x)))
            intensity(words, x)
            for i, w in enumerate(words):
                w["id"] = f"{letter}{i + 1}"
                if norm(w["w"]) in FILLERS:
                    w["drop"] = "filler"
            cuts, sus = restarts(words)
            for a, b, why in cuts:
                for w in words[a:b + 1]:
                    w["drop"] = why
            out["suspects"] = [{"from": words[a]["id"], "to": words[b]["id"], "why": y} for a, b, y in sus]
            out["words"] = words
    if info["has_video"]:
        out["face"] = face_track(path, info)
    return out


def sentences(words):
    """Group words (already filtered) into sentences by punctuation or a real pause."""
    out, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if nxt is None or END.search(w["w"]) or nxt["s"] - w["e"] > .9 or nxt["id"][0] != w["id"][0]:
            out.append(cur); cur = []
    return out


def transcript_md(an):
    """What Claude reads. One line per sentence, IDs at the edges, CAPS where the voice leans in."""
    L = [f"## Source {an['id']}: {an['path']} ({an['info']['duration']:.1f}s, face: {an['face'] or 'none found'})", ""]
    for s in sentences(an["words"]):
        body = []
        for w in s:
            t = w["w"].upper() if w["i"] >= .75 else w["w"]
            body.append(f"~~{t}~~" if w.get("drop") else t)
        m = np.mean([w["i"] for w in s])
        L.append(f"- `{s[0]['id']}-{s[-1]['id']}` {s[0]['s']:.1f}-{s[-1]['e']:.1f}s {'▁▂▃▄▅▆▇█'[int(m * 7.99)]} " + " ".join(body))
    for q in an.get("suspects", []):
        L.append(f"- CHECK {q['from']}-{q['to']}: {q['why']}")
    return "\n".join(L) + "\n"
