"""Put music under a reel that is already finished, whatever tool made it. The picture is copied, never re-encoded."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from . import audio
from .audio import SR, lin
from .library import scan
from .mix import VOICE, music_bus
from .util import AveError, find, probe, run


def times(spans, dur):
    out = []
    for s in spans or []:
        try:
            a, b = map(float, s.split("-"))
        except ValueError:
            raise AveError(f"A drop looks like 42.05-42.62 (seconds), not '{s}'")
        if not 0 <= a < b <= dur:
            raise AveError(f"Drop {s} is outside the video (0 to {dur:.2f}s)")
        out.append((a, b))
    return sorted(out)


def bed(reel, music, dur, key=None, drops=(), gain=-15, duck=-7):
    """Music track for a finished mix. `key` is the clean voice, so sound effects do not trigger the ducking."""
    key = reel.mean(1) if key is None else key
    key = np.pad(key, (0, max(len(reel) - len(key), 0)))[:len(reel)]
    L = audio.lufs(reel)
    if L <= -60 or audio.lufs(key) <= -60:
        raise AveError("There is no speech to put music under")
    plan = {"music": [{"file": str(music), "at": 0, "until": dur, "gain_db": gain, "duck_db": duck, "fade_out": .8}],
            "drops": [{"from": a, "to": b} for a, b in drops]}
    tl = SimpleNamespace(plan=plan, span=lambda e, _: (e["at"], e["until"]))
    return music_bus(tl, key * lin(VOICE - audio.lufs(key))) * lin(L - VOICE)


def score(video, music="pulse", voice=None, drops=(), gain=-15, duck=-7, target=-14.):
    src = find(video)
    info = probe(src)
    if not info["has_audio"]:
        raise AveError(f"{src.name} has no sound")
    track = find(music) if Path(music).suffix else next((find(k) for k, d in scan().items() if d["kind"] == "music" and music.lower() in k.lower()), None)
    if not track:
        raise AveError(f"No music matches '{music}'. See: ./ave library")
    reel = audio.load(src, channels=2)
    dur = len(reel) / SR
    m = bed(reel, track, dur, audio.load(find(voice)) if voice else None, times(drops, dur), gain, duck)
    out = src.with_name(f"{src.stem}-{track.stem}.mp4")
    n = 2
    while out.exists():                                     # never overwrite a version
        out = src.with_name(f"{src.stem}-{track.stem}-{n}.mp4"); n += 1
    wav = out.with_suffix(".tmp.wav")
    try:
        audio.save(wav, audio.master(reel + m, target))
        run(["ffmpeg", "-v", "error", "-n", "-i", src, "-i", wav, "-map", "0:v:0", "-map", "1:a:0",
             "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", out])
    finally:
        wav.unlink(missing_ok=True)
    return out, reel, m
