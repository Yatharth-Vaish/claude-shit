"""Starter sounds, synthesised from scratch: no licence, no attribution, no Content ID claims.
Better packs dropped into library/ are picked up automatically and sit next to these."""
import numpy as np
from scipy import signal
from .audio import SR, save, lin

rng = np.random.default_rng(7)


def t_(d):
    return np.arange(int(d * SR)) / SR


def noise(n):
    return rng.standard_normal(n)


def sweep(f):                                               # oscillator phase from a frequency curve
    return np.sin(2 * np.pi * np.cumsum(f) / SR)


def filt(x, kind, f, order=2):
    return signal.sosfilt(signal.butter(order, f, kind, fs=SR, output="sos"), x, axis=0)


def moving_band(n, f, q=1.2):
    """Noise through a band-pass whose centre glides: state-variable filter."""
    x, lo, bp, out = noise(n), 0., 0., np.empty(n)
    g = 2 * np.sin(np.pi * np.minimum(f, SR / 6.5) / SR)
    for i in range(n):
        hi = x[i] - lo - bp / q
        bp += g[i] * hi
        lo += g[i] * bp
        out[i] = bp
    return out


def verb(x, d=.6, mix=.25, bright=5000):
    n = int(d * SR)
    ir = filt(noise(n * 2).reshape(n, 2) * np.exp(-6.9 * np.arange(n) / n)[:, None], "lp", bright)
    ir /= np.sqrt((ir ** 2).sum(0))
    st = x if x.ndim == 2 else np.repeat(x[:, None], 2, 1)
    wet = signal.fftconvolve(st, ir, axes=0)
    return np.pad(st, ((0, n - 1), (0, 0))) * (1 - mix) + wet * mix


def pan(x, a, b):
    p = np.linspace(a, b, len(x)) * np.pi / 4 + np.pi / 4
    return np.stack([x * np.cos(p), x * np.sin(p)], 1)


def norm(x, peak=-3.):
    x = x / (np.abs(x).max() + 1e-9) * lin(peak)
    n = min(240, len(x) // 4)
    x[-n:] = (x[-n:].T * np.linspace(1, 0, n)).T
    return x


def whoosh(d=.55, lo=300, hi=3200, peak=.62, a=-.8, b=.8):
    t = t_(d); u = t / d
    env = np.where(u < peak, (u / peak) ** 2.6, np.exp(-(u - peak) * 9) * (1 - (u - peak) / (1 - peak)))
    f = lo + (hi - lo) * np.exp(-((u - peak) / .24) ** 2)
    return verb(pan(moving_band(len(t), f) * env, a, b), .35, .18)


def slide(up=True, d=.32):
    t = t_(d); u = t / d
    f = 500 * (6 ** (u if up else 1 - u))
    env = np.sin(np.pi * u ** (.7 if up else .55)) ** 1.5
    return verb((moving_band(len(t), f, 2.5) * .8 + sweep(f * .5) * .12) * env, .2, .15)


def hit(d=.7, f0=150, f1=46, grit=.5):
    t = t_(d)
    body = np.tanh(2.2 * sweep(f1 + (f0 - f1) * np.exp(-t * 38)) * np.exp(-t * 7.5))
    crack = filt(noise(len(t)), "bp", [900, 6000]) * np.exp(-t * 70) * grit
    return verb(body + crack, .9, .22, 3000)


def boom(d=2.2):
    t = t_(d)
    return verb(np.tanh(1.8 * sweep(32 + 62 * np.exp(-t * 3.2)) * np.exp(-t * 2.1) * np.minimum(t / .004, 1))
                + filt(noise(len(t)), "lp", 500) * np.exp(-t * 12) * .4, 1.6, .28, 1200)


def riser(d=2.0):
    t = t_(d); u = t / d
    f = 220 * 2 ** (2.6 * u ** 1.4)
    tone = sum(signal.sawtooth(2 * np.pi * np.cumsum(f * r) / SR) for r in (1, 1.007, .5)) / 6
    trem = 1 - .45 * u * (signal.square(2 * np.pi * np.cumsum(4 + 14 * u ** 2) / SR) < 0)
    x = (moving_band(len(t), 300 + 7000 * u ** 2) + filt(tone, "lp", 5000)) * u ** 2.2 * trem
    return np.repeat(x[:, None], 2, 1)


def pop(f0=320, f1=980, d=.09):
    t = t_(d); u = t / d
    return np.repeat((sweep(f0 + (f1 - f0) * u ** .6) * np.sin(np.pi * u ** .35) ** 1.2)[:, None], 2, 1)


def click(f=2600, d=.03):
    t = t_(d)
    return verb(filt(noise(len(t)), "bp", [f * .6, f * 1.6]) * np.exp(-t * 260) + sweep(np.full(len(t), f)) * np.exp(-t * 320) * .4, .06, .12)


def ding(f=1180, d=1.3):
    t = t_(d)
    return verb(sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * k) for r, a, k in
                    ((1, 1, 4), (2.01, .5, 6), (2.76, .35, 9), (5.4, .15, 16))) * np.minimum(t / .002, 1), 1., .25)


def typing(n=9):
    x = np.zeros((int(.075 * n * SR) + SR // 5, 2))
    at = 0.
    for _ in range(n):
        c = click(rng.uniform(1500, 3000)) * rng.uniform(.5, 1)
        i = int(at * SR); x[i:i + len(c)] += c[:len(x) - i]
        at += rng.uniform(.05, .095)
    return x


def glitch(d=.38):
    t = t_(d)
    x = signal.square(2 * np.pi * np.cumsum(np.repeat(rng.choice([80, 160, 440, 900, 1800, 3200], 24), len(t) // 24 + 1)[:len(t)]) / SR)
    x = x * .4 + filt(noise(len(t)), "hp", 3000) * .3
    gate = np.repeat(rng.random(30) > .35, len(t) // 30 + 1)[:len(t)]
    return pan(np.round(x * gate * 6) / 6 * (1 - t / d * .5), -.4, .5)


def shutter():
    a, b = click(3400, .04), click(2100, .06)
    x = np.zeros((int(.16 * SR) + len(b), 2)); x[:len(a)] += a; i = int(.075 * SR); x[i:i + len(b)] += b * .8
    return x


SFX = {
    "whoosh/whoosh-quick": lambda: whoosh(.38, 400, 3800, .6),
    "whoosh/whoosh-clean": lambda: whoosh(.55, 300, 3000, .62, .8, -.8),
    "whoosh/whoosh-heavy": lambda: whoosh(.9, 110, 1300, .66, -.5, .5),
    "whoosh/whoosh-airy": lambda: whoosh(.7, 900, 6500, .6, .6, -.6),
    "slide-up/slide-up-1": lambda: slide(True), "slide-up/slide-up-2": lambda: slide(True, .24),
    "slide-down/slide-down-1": lambda: slide(False), "slide-down/slide-down-2": lambda: slide(False, .24),
    "hit/hit-tight": lambda: hit(.45, 190, 58, .7), "hit/hit-deep": lambda: hit(.9, 140, 40, .35),
    "hit/hit-crack": lambda: hit(.5, 230, 62, 1.3),
    "boom/boom-sub": boom, "boom/boom-long": lambda: boom(3.),
    "riser/riser-2s": lambda: riser(2.), "riser/riser-1s": lambda: riser(1.1),
    "pop/pop-1": pop, "pop/pop-2": lambda: pop(420, 1250, .075), "pop/pop-3": lambda: pop(260, 720, .1),
    "click/click-1": click, "click/click-2": lambda: click(1900, .04),
    "ding/ding-1": ding, "ding/ding-2": lambda: ding(1570, 1.),
    "type/type-1": typing, "glitch/glitch-1": glitch, "shutter/shutter-1": shutter,
}


# ---------- music beds ----------

def note(m):
    return 440 * 2 ** ((m - 69) / 12)


def saw_pad(freqs, d, cut):
    t = t_(d)
    x = np.zeros((len(t), 2))
    for f in freqs:
        for k, det in enumerate((-.004, 0, .004)):
            s = signal.sawtooth(2 * np.pi * f * (1 + det) * t + rng.uniform(0, 6))
            x[:, 0] += s * (1 - .35 * k); x[:, 1] += s * (.3 + .35 * k)
    a = np.minimum(np.minimum(t / .08, 1), np.maximum((d - t) / .12, 0))
    return filt(x, "lp", cut) * a[:, None] / len(freqs)


def pluck(f, d=.5, dec=9, cut=2400):
    t = t_(d)
    return filt(signal.sawtooth(2 * np.pi * f * t) * .6 + np.sin(2 * np.pi * f * t), "lp", cut) * np.exp(-t * dec) * np.minimum(t / .003, 1)


def kick(): t = t_(.32); return np.tanh(2 * sweep(48 + 130 * np.exp(-t * 45)) * np.exp(-t * 11))
def snare(): t = t_(.2); return filt(noise(len(t)), "bp", [900, 7000]) * np.exp(-t * 24) * .8 + np.sin(2 * np.pi * 190 * t) * np.exp(-t * 32) * .5
def hat(d=.05): t = t_(d); return filt(noise(len(t)), "hp", 7500) * np.exp(-t * 85) * .45
def rim(): t = t_(.06); return filt(noise(len(t)), "bp", [1400, 4200]) * np.exp(-t * 75) + np.sin(2 * np.pi * 820 * t) * np.exp(-t * 90) * .5


def bed(bpm, chords, bars, kind):
    B = 60 / bpm
    n = int(bars * 4 * B * SR)
    out, tail = np.zeros((n, 2)), 2 * SR
    buf = np.zeros((n + tail, 2))

    def put(x, at, g=1., p=0.):
        i = int(at * SR)
        s = x if x.ndim == 2 else np.stack([x * min(1, 1 - p), x * min(1, 1 + p)], 1)
        m = min(len(s), len(buf) - i); buf[i:i + m] += s[:m] * g
    K, S, H, R = kick(), snare(), hat(), rim()
    pads = np.zeros_like(buf)
    for bar in range(bars):
        t0, ch = bar * 4 * B, chords[bar % len(chords)]
        full = bar >= 2                                     # arrangement: air first, drums after
        p = saw_pad([note(m) for m in ch], 4 * B, {"pulse": 900, "warm": 750, "tension": 520}[kind])
        i = int(t0 * SR); pads[i:i + len(p)] += p * {"pulse": .30, "warm": .5, "tension": .5}[kind]
        root = note(ch[0] - 12)
        if kind == "pulse":
            for q in range(8):
                put(pluck(root, .3, 10, 500), t0 + q * B / 2, .55)
            for q in range(16):
                if q % 4 != 0 or bar % 2:
                    put(pluck(note(ch[q * 3 % len(ch)] + 12), .35, 14, 2800), t0 + q * B / 4, .13, .6 * (-1) ** q)
            if full:
                for b in range(4):
                    put(K, t0 + b * B, .75); put(H, t0 + (b + .5) * B, .35, .3)
                    if b % 2: put(S, t0 + b * B, .38)
        elif kind == "warm":
            sw = .06 * B
            for q, m in ((0, 0), (1.5, 2), (2.5, 1), (3.5, 3)):
                put(verb(pluck(note(ch[m % len(ch)] + 12), .9, 4.5, 1500), .8, .35), t0 + q * B, .26, .4 * (-1) ** m)
            put(np.sin(2 * np.pi * root * t_(1.6 * B)) * np.exp(-t_(1.6 * B) * 1.6), t0, .5)
            if full:
                put(K, t0, .5); put(K, t0 + 2.5 * B + sw, .38)
                for b in (1, 3): put(R, t0 + b * B + .012, .28)
                for q in range(8): put(H, t0 + q * B / 2 + (sw if q % 2 else 0), .16 + .06 * (q % 2), -.3)
        else:
            for q in range(16):
                put(pluck(root * (2 if q % 8 == 6 else 1), .16, 20, 700), t0 + q * B / 4, .34 if q % 4 == 0 else .2)
            if full:
                put(K, t0, .7); put(K, t0 + .5 * B, .4)
                if bar % 2: put(R, t0 + 3 * B, .3)
                for q in range(16): put(H, t0 + q * B / 4, .1 + .08 * (q % 4 == 2), .4)
    buf += verb(filt(pads, "hp", 140), 1.4, .4, 2600)[:len(buf)]
    out[:] = buf[:n]; out[:tail] += buf[n:n + tail]        # wrap the tail so it loops cleanly
    return np.tanh(out / np.abs(out).max() * 1.6)


MUSIC = {
    "pulse-112bpm": lambda: bed(112, [[57, 60, 64, 67], [53, 57, 60, 64], [48, 55, 60, 64], [55, 59, 62, 65]], 16, "pulse"),
    "warm-78bpm": lambda: bed(78, [[53, 57, 60, 64], [52, 55, 59, 62], [50, 53, 57, 60], [48, 52, 55, 59]], 12, "warm"),
    "tension-100bpm": lambda: bed(100, [[45, 52, 57, 60], [45, 52, 57, 59], [41, 48, 53, 57], [40, 47, 52, 56]], 16, "tension"),
}


def build(library, force=False):
    made = 0
    for group, items, pk in (("sfx", SFX, -3), ("music", MUSIC, -3)):
        for name, fn in items.items():
            p = library / group / (name + ".wav")
            if p.exists() and not force:
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            x = fn()
            if group == "sfx":
                x = norm(x if x.ndim == 2 else np.repeat(x[:, None], 2, 1), pk)
            else:
                x = x / np.abs(x).max() * lin(pk)           # loops: no end fade
            save(p, x)
            made += 1
    return made
