"""Index of sounds and music. Drop any file in library/ and it becomes usable by folder name."""
import numpy as np
from . import audio
from .util import ROOT, AUDIO_EXT, AveError, files_in, find, log, read_json, rel, write_json

LIB = ROOT / "library"
INDEX = LIB / ".index.json"


def anchor(x):
    """Where a sound 'lands'. Percussive sounds land on the attack; whooshes and risers land on
    their energy peak. This moment, not the file start, is what gets placed on the cut."""
    e = np.pad(audio.rms_env(x, .002, .008), (10, 20), constant_values=-99)
    top = e.max()
    on = int(np.argmax(e > top - 10))
    if e[on - 8] < top - 26:                                # near silence to near full in 16 ms
        k = on
    else:
        s = np.pad(audio.rms_env(x, .002, .05), (10, 20), constant_values=-99)
        near = np.flatnonzero(s > s.max() - 1.5)            # centre of the crest: steadier than its loudest instant
        k = int((near[0] + near[-1]) / 2)
        tail = np.flatnonzero(e > top - 12)[-1]
        if e[min(tail + 12, len(e) - 1)] < top - 30 and tail - k < 100:
            k = int(tail)                                   # a riser that stops dead lands where it stops
    return round(max(k - 10, 0) * .002, 3)


def level(x):
    """Loudest 60 ms, in dB. Used to match sounds from different packs."""
    return round(float(audio.rms_env(x, .01, .06).max()), 2)


def scan():
    old = read_json(INDEX) if INDEX.exists() else {}
    new = {}
    for kind in ("sfx", "music"):
        for p in files_in(LIB / kind, AUDIO_EXT):
            key, stamp = rel(p), f"v3-{p.stat().st_size}-{int(p.stat().st_mtime)}"
            if old.get(key, {}).get("stamp") == stamp:
                new[key] = old[key]
                continue
            try:
                x = audio.load(p)
            except AveError as e:
                log(f"skipping {p.name}: {e}")
                continue
            d = {"kind": kind, "stamp": stamp, "duration": round(len(x) / audio.SR, 3), "name": p.stem}
            parts = p.relative_to(LIB / kind).parts
            d["category"] = parts[0].lower() if len(parts) > 1 else ("" if kind == "music" else p.stem.split("-")[0].lower())
            if kind == "sfx":
                d.update(anchor=anchor(x), level=level(x))
            else:
                bpm, _, conf = audio.beats(x[:audio.SR * 90])
                d.update(lufs=round(audio.lufs(x), 1), bpm=bpm, beat_confidence=round(conf, 2))
            new[key] = d
    if new != old:
        write_json(INDEX, new)
    return new


def categories():
    out = {}
    for k, d in scan().items():
        if d["kind"] == "sfx":
            out.setdefault(d["category"], []).append(k)
    return out


class Picker:
    """Resolve 'whoosh' to an actual file, rotating so the same sound never plays twice in a row."""

    def __init__(self):
        self.idx, self.cat, self.n = scan(), categories(), {}

    def __call__(self, sound):
        if sound in self.cat:
            opts = self.cat[sound]
            i = self.n.get(sound, 0)
            self.n[sound] = i + 1
            return opts[i % len(opts)]
        for k, d in self.idx.items():
            if d["kind"] == "sfx" and (d["name"] == sound or k == sound):
                return k
        try:
            p = find(sound)
        except AveError:
            raise AveError(f"No sound called '{sound}'. Categories: {', '.join(sorted(self.cat)) or 'none, run: ave library'}")
        x = audio.load(p)
        self.idx[str(p)] = {"kind": "sfx", "anchor": anchor(x), "level": level(x), "name": p.stem}
        return str(p)


def pick_music(hint):
    m = {k: d for k, d in scan().items() if d["kind"] == "music"}
    for k, d in m.items():
        if hint and hint.lower() in (d["category"] + " " + d["name"]).lower():
            return k
    return next(iter(m), None)
