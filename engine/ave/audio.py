"""Everything the ear judges: loudness, dynamics, ducking, beats. Pure numpy/scipy, 48 kHz."""
import numpy as np
from scipy import signal
from .util import run, AveError

SR = 48000


def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-9))


def lin(d):
    return 10 ** (np.asarray(d, dtype=np.float64) / 20)


def load(path, sr=SR, channels=1, start=None, dur=None, af=None):
    cmd = ["ffmpeg", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{max(start, 0):.4f}"]
    if dur is not None:
        cmd += ["-t", f"{dur:.4f}"]
    cmd += ["-i", path, "-vn", "-ac", 2, "-ar", sr]
    if af:
        cmd += ["-af", af]
    x = np.frombuffer(run(cmd + ["-f", "f32le", "-"]), np.float32)
    x = x.reshape(-1, 2)
    return x.mean(1) if channels == 1 else x               # ffmpeg's own float downmix adds 3 dB


def save(path, x, sr=SR):
    import wave
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    pcm = (np.clip(x, -1, 1) * 32767).round().astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1]); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())


# ---------- measurement ----------

def _k(x):
    # BS.1770 K-weighting, 48 kHz coefficients
    x = signal.lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285],
                       [1, -1.69065929318241, .73248077421585], x, axis=0)
    return signal.lfilter([1., -2., 1.], [1, -1.99004745483398, .99007225036621], x, axis=0)


def _blocks(x, win, hop):
    x = _k(x if x.ndim == 2 else np.repeat(x[:, None], 2, 1) / 1.0)
    p = np.concatenate([[0], np.cumsum((x ** 2).sum(1))])
    w, h = int(win * SR), int(hop * SR)
    if len(p) <= w:
        return np.array([p[-1] / max(len(p) - 1, 1)])
    i = np.arange(0, len(p) - w, h)
    return (p[i + w] - p[i]) / w


def lufs(x):
    """Integrated loudness (EBU R128 gating). Mono is measured as dual mono, as platforms play it."""
    if len(x) == 0:
        return -70.0
    z = _blocks(np.asarray(x, np.float64), .4, .1)
    L = -.691 + 10 * np.log10(np.maximum(z, 1e-12))
    z = z[L > -70]
    if not len(z):
        return -70.0
    L = -.691 + 10 * np.log10(z)
    keep = L > -.691 + 10 * np.log10(z.mean()) - 10
    return float(-.691 + 10 * np.log10(z[keep].mean()))


def lra(x):
    z = _blocks(np.asarray(x, np.float64), 3., 1.)
    L = -.691 + 10 * np.log10(np.maximum(z, 1e-12))
    L = L[L > -70]
    if len(L) < 2:
        return 0.
    L = L[L > 10 * np.log10(np.mean(10 ** (L / 10))) - 20]
    return float(np.percentile(L, 95) - np.percentile(L, 10))


def true_peak(x):
    return float(db(np.abs(signal.resample_poly(x, 4, 1, axis=0)).max())) if len(x) else -99.


def rms_env(x, hop=.01, win=.025, sr=SR):
    """RMS in dB on a regular grid; frame i is centred on i*hop."""
    m = x if x.ndim == 1 else x.mean(1)
    h, w = int(hop * sr), int(win * sr)
    p = np.concatenate([[0], np.cumsum(np.pad(m.astype(np.float64), (w // 2, w)) ** 2)])
    i = np.arange(0, len(m), h)
    return 10 * np.log10(np.maximum((p[i + w] - p[i]) / w, 1e-10))


# ---------- processing ----------

def smooth(target, attack, release, rate):
    """One-pole attack/release follower."""
    a, r = np.exp(-1 / (attack * rate)), np.exp(-1 / (release * rate))
    out, y = np.empty_like(target, dtype=np.float64), float(target[0]) if len(target) else 0
    for i, t in enumerate(target):
        c = a if t < y else r
        y = c * y + (1 - c) * t
        out[i] = y
    return out


def voice_chain(x):
    """Rumble out, mud down, presence up, then 3:1 compression so whispers and shouts sit together."""
    x = signal.sosfilt(signal.butter(3, 80, "hp", fs=SR, output="sos"), x)
    x = peq(peq(x, 280, -2.0, 1.0), 4200, 2.0, .8)
    env = rms_env(x, .005, .02)
    active = env[env > np.percentile(env, 95) - 25] if len(env) else env
    thr = np.percentile(active, 50) - 4 if len(active) else -20
    gr = -np.maximum(env - thr, 0) * (1 - 1 / 3)
    gr = smooth(gr, .008, .12, 200)
    return x * lin(np.interp(np.arange(len(x)) / SR, np.arange(len(gr)) * .005, gr))


def peq(x, f, gain, q):
    A, w = 10 ** (gain / 40), 2 * np.pi * f / SR
    al = np.sin(w) / (2 * q)
    b = np.array([1 + al * A, -2 * np.cos(w), 1 - al * A])
    a = np.array([1 + al / A, -2 * np.cos(w), 1 - al / A])
    return signal.lfilter(b / a[0], a / a[0], x, axis=0)


def limiter(x, ceiling_db=-1.2, look=.004, release=.08):
    """Look-ahead limiter working on 4x-oversampled peaks, so the ceiling holds after encoding."""
    c = lin(ceiling_db)
    up = np.abs(signal.resample_poly(x, 4, 1, axis=0)).max(1)
    pk = up[:len(up) // 4 * 4].reshape(-1, 4).max(1)[:len(x)]
    B = 48                                                  # 1 ms control rate
    n = -(-len(pk) // B)
    pk = np.pad(pk, (0, n * B - len(pk))).reshape(n, B).max(1)
    need = np.minimum(1, c / np.maximum(pk, 1e-9))
    L = max(int(look * SR / B), 1)
    from scipy.ndimage import minimum_filter1d
    g = minimum_filter1d(need, 2 * L + 1)
    rel, y = np.exp(-B / (release * SR)), 1.
    for i in range(n):
        y = min(g[i], rel * y + (1 - rel))
        g[i] = y
    g = minimum_filter1d(g, 3)
    k = np.interp(np.arange(len(x)), np.arange(n) * B + B / 2, g)
    return np.clip(x * k[:, None], -c, c)


def master(x, target=-14., ceiling=-1.2):
    for _ in range(3):
        L = lufs(x)
        if L <= -69 or abs(target - L) < .15:
            break
        x = limiter(x * lin(np.clip(target - L, -30, 30)), ceiling)
    return limiter(x, ceiling)


def stretch(x, speed):
    if abs(speed - 1) < 1e-3:
        return x
    import subprocess
    f, s = [], speed
    while s > 2:
        f.append("atempo=2"); s /= 2
    while s < .5:
        f.append("atempo=0.5"); s *= 2
    f.append(f"atempo={s:.5f}")
    p = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                        "-af", ",".join(f), "-f", "f32le", "-"], input=x.astype(np.float32).tobytes(), capture_output=True)
    if p.returncode:
        raise AveError("Could not change speed: " + p.stderr.decode("utf-8", "replace"))
    return np.frombuffer(p.stdout, np.float32)


# ---------- rhythm ----------

HOP = 480                                                    # 10 ms


def onset_env(x):
    m = (x if x.ndim == 1 else x.mean(1)).astype(np.float32)
    if len(m) < 2048:
        return np.zeros(max(len(m) // HOP, 1))
    _, _, Z = signal.stft(m, SR, nperseg=2048, noverlap=2048 - HOP, padded=False)
    S = np.log1p(200 * np.abs(Z))
    edges = np.unique(np.geomspace(2, S.shape[0] - 1, 40).astype(int))
    B = np.add.reduceat(S, edges[:-1], axis=0) / np.diff(edges)[:, None]
    f = np.maximum(np.diff(B, axis=1, prepend=B[:, :1]), 0).mean(0)
    return f


def onsets(x, k=2.5):
    """Times of sharp attacks: hits, whoosh peaks, beats."""
    f = onset_env(x)
    if len(f) < 10:
        return np.array([])
    from scipy.ndimage import median_filter
    base = median_filter(f, 101)
    dev = median_filter(np.abs(f - base), 101) + 1e-6
    p, _ = signal.find_peaks(f, height=base + k * 1.48 * dev + .15 * f.max(), distance=8)
    return p * HOP / SR


def beats(x):
    """(bpm, beat times, confidence 0..1). Autocorrelation tempo + dynamic-programming tracking."""
    f = onset_env(x)
    if len(f) < 400:
        return 0., np.array([]), 0.
    f = signal.lfilter([1], [1], f - f.mean()) / (f.std() + 1e-9)
    ac = signal.correlate(f, f, "full", "fft")[len(f) - 1:]
    ac /= ac[0] + 1e-9
    lags = np.arange(int(60 / 185 * 100), min(int(60 / 62 * 100), len(ac) // 2 - 1))
    comb = ac[lags] + .5 * ac[2 * lags]
    score = comb * np.exp(-.5 * (np.log2(60 / (lags / 100) / 115) / .9) ** 2)
    k = int(np.argmax(score))
    per = float(lags[k])
    if 0 < k < len(lags) - 1:
        a, b, c = score[k - 1:k + 2]
        per += .5 * (a - c) / (a - 2 * b + c - 1e-9)
    n, D, prev = len(f), f.copy(), np.full(len(f), -1)
    off = np.arange(int(round(per * .5)), int(round(per * 2)) + 1)
    pen = -100 * np.log(off / per) ** 2
    for i in range(off[0], n):
        o = off[off <= i]
        c = D[i - o] + pen[:len(o)]
        j = int(np.argmax(c))
        if c[j] > 0:
            D[i] += c[j]; prev[i] = i - o[j]
    i = int(np.argmax(D[-int(per * 1.5):]) + n - int(per * 1.5))
    b = []
    while i >= 0:
        b.append(i); i = prev[i]
    return round(6000 / per, 1), np.array(b[::-1]) * .01, float(np.clip(comb[k] / 1.5, 0, 1))
