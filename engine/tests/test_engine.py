"""Fast checks on the parts that would quietly ruin an edit. Run: ./ave-test"""
import json, subprocess, sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ave import analyze, audio, draw, library, mix, plan, qc, reference, render, timeline, transcribe, util

SR = audio.SR


def ff(*a):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, a)], check=True)


def W(text, start=0., dur=.3, gap=.05, L="A", **over):
    out, t = [], start
    for i, w in enumerate(text.split()):
        out.append({"id": f"{L}{i + 1}", "w": w, "s": round(t, 3), "e": round(t + dur, 3), "i": .5, "p": 1}); t += dur + gap
    return out


@pytest.fixture(scope="session")
def lib(tmp_path_factory):
    """Isolated workspace: tests never touch real projects or the real library."""
    from ave import synth
    root = tmp_path_factory.mktemp("ws")
    for m in (util, library, plan, reference): m.ROOT = root
    library.LIB, library.INDEX = root / "library", root / "library/.index.json"
    keep = {k: synth.SFX[k] for k in ("whoosh/whoosh-clean", "hit/hit-tight", "riser/riser-1s", "pop/pop-1", "boom/boom-sub")}
    synth.SFX = keep
    synth.MUSIC = {"pulse-112bpm": synth.MUSIC["pulse-112bpm"]}
    synth.build(library.LIB)
    ff("-f", "lavfi", "-i", "testsrc2=s=640x360:r=25:d=12", "-f", "lavfi", "-i", "sine=f=300:d=12", "-af", "volume=0.4", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", root / "a.mp4")
    return root


def project(root, segs, words=(), **extra):
    d = root / "projects/t"; d.mkdir(parents=True, exist_ok=True)
    util.write_json(d / "analysis-A.json", {"id": "A", "words": list(words), "face": None})
    p = {"title": "t", "format": {"w": 270, "h": 480, "fps": 30}, "sources": {"A": {"path": str(root / "a.mp4")}}, "segments": segs, "captions": {"style": "none"}, **extra}
    return p, d


# ---- transcript ----
def test_whisper_tokens_join_even_when_a_character_is_split():
    h = "नमस्ते".encode()
    tok = lambda b, a, z: b'{"text":"' + b + b'","offsets":{"from":%d,"to":%d},"p":0.9}' % (a, z)
    raw = b'{"result":{"language":"hi"},"transcription":[{"tokens":[' + b",".join(
        [tok(b"[_BEG_]", 0, 0), tok(b" " + h[:4], 100, 200), tok(h[4:], 200, 400), tok(b" ok", 500, 600), tok(b"!", 600, 610)]) + b"]}]}"
    lang, w = transcribe.parse(raw)
    assert lang == "hi" and [q["w"] for q in w] == ["नमस्ते", "ok!"] and w[0]["e"] == .4


def test_snapping_never_reorders_words():
    rng = np.random.default_rng(0)
    for _ in range(200):
        w = W("a b c d e f g h", dur=float(rng.uniform(.05, .3)), gap=float(rng.uniform(0, .1)))
        analyze.snap(w, rng.random(400) > .5)
        assert all(p["s"] < q["s"] and p["e"] <= q["s"] + .021 for p, q in zip(w, w[1:]))


def test_restart_is_cut_and_keeps_the_last_take():
    w = W("Here is the thing about")
    w += [{**q, "id": f"A{i + 6}", "s": q["s"] + 3, "e": q["e"] + 3} for i, q in enumerate(W("Here is the thing about sound."))]
    assert [(a, b) for a, b, _ in analyze.restarts(w)[0]] == [(0, 4)]


def test_deliberate_repetition_survives():
    w = W("You do not need gear. You do not need money. You do not need permission.")
    assert analyze.restarts(w)[0] == []


# ---- timeline ----
def test_anchors_follow_a_recut(lib):
    w = W("one two three four five six", start=1, dur=.4, gap=.6)
    p, d = project(lib, [{"id": "s1", "src": "A", "in": 0, "out": 8}], w)
    assert timeline.Timeline(p, d).at("A4") == pytest.approx(4.0)
    p["segments"] = [{"id": "s1", "src": "A", "in": 0, "out": 1.5}, {"id": "s2", "src": "A", "in": 3.9, "out": 8, "speed": 2}]
    t = timeline.Timeline(p, d)
    assert t.at("A4") == pytest.approx(1.55) and t.at("A4.end+0.1") == pytest.approx(1.85)
    assert t.at("A2") is None and "was cut" in t.warnings[0]


def test_bad_plans_fail_with_a_readable_message(lib):
    p, d = project(lib, [{"id": "s1", "src": "A", "in": 0, "out": 2}])
    with pytest.raises(util.AveError, match="Bad anchor"): timeline.Timeline(p, d).at("whenever")
    p["segments"][0]["transition"] = "starwipe"
    with pytest.raises(util.AveError, match="unknown transition"): timeline.Timeline(p, d)


# ---- sound ----
def test_loudness_agrees_with_ffmpeg(lib):
    import re
    f = library.LIB / "music/pulse-112bpm.wav"
    e = subprocess.run(["ffmpeg", "-i", str(f), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    assert audio.lufs(audio.load(f, channels=2)) == pytest.approx(float(re.findall(r"I:\s+(-?[\d.]+)", e)[-1]), abs=.2)


def test_sounds_land_on_the_frame(lib):
    p, d = project(lib, [{"id": "s1", "src": "A", "in": 0, "out": 10}], sfx=[{"at": t, "sound": s} for t, s in ((2, "whoosh"), (4, "hit"), (7, "riser"), (8.5, "pop"))])
    _, landed, _ = mix.mix(timeline.Timeline(p, d))
    assert len(landed) == 4 and max(abs(q["miss_ms"]) for q in landed) <= 12      # under half a frame


def test_drop_is_silent_and_master_hits_target(lib):
    m = {"file": "library/music/pulse-112bpm.wav", "at": 0, "until": "end", "gain_db": -10, "duck_db": -6}
    p, d = project(lib, [{"id": "s1", "src": "A", "in": 0, "out": 10}], music=[m], drops=[{"from": 4, "to": 6}])
    out, _, b = mix.mix(timeline.Timeline(p, d))
    assert np.abs(b["music"][int(4.2 * SR):int(5.95 * SR)]).max() < 1e-6
    assert np.abs(b["music"][int(6.1 * SR):int(6.8 * SR)]).max() > .005
    assert audio.lufs(out) == pytest.approx(-14, abs=.5) and audio.true_peak(out) <= -1


def test_joins_do_not_click(lib):
    segs = [{"id": f"s{i + 1}", "src": "A", "in": 1 + i * 1.013, "out": 1.9 + i * 1.013} for i in range(6)]
    p, d = project(lib, segs, audio={"voice": False})
    v = mix.voice_bus(timeline.Timeline(p, d))
    step = np.abs(np.diff(v, 2))
    assert step.max() < 4 * np.percentile(step, 99)


@pytest.mark.parametrize("bpm", [78, 100, 128])
def test_tempo(bpm):
    x = np.zeros(SR * 20)
    for t in np.arange(0, 19.5, 60 / bpm):
        i = int(t * SR); x[i:i + 2400] += np.sin(np.arange(2400) * .05) * np.exp(-np.arange(2400) / 400)
    b, times, _ = audio.beats(x)
    assert b == pytest.approx(bpm, rel=.02)
    assert np.median(np.abs(times / (60 / bpm) - np.round(times / (60 / bpm)))) * 60 / bpm < .03


# ---- picture ----
def test_captions_read_as_phrases():
    c = draw.chunks(W("Silence is the loudest sound you have."), {"max_words": 3}, [])
    assert [" ".join(w["w"] for w in q["words"]) for q in c] == ["Silence", "is the loudest", "sound you have."]


def test_counter_keeps_its_shape():
    assert draw.counting({"text": "₹1,20,000+"}, 1) == "₹1,20,000+"
    assert draw.counting({"text": "80%"}, .5).endswith("%") and draw.counting({"text": "no number"}, .5) == "no number"


def test_every_transition_and_entrance_renders(lib):
    tr = ["cut", *sorted(timeline.BLENDS | timeline.CUTS)]
    segs = [{"id": f"s{i + 1}", "src": "A", "in": i * .9, "out": i * .9 + .8, "transition": k, "fit": "blur" if i % 4 == 3 else "cover"} for i, k in enumerate(tr)]
    text = [{"at": i * .7, "until": "+0.6", "text": "50%", "style": s, "enter": e} for i, (e, s) in enumerate(zip(draw.ENTER, ["title", "stat", "label", "lower", "serif"] * 2))]
    p, d = project(lib, segs, W("some words to show here", start=.2), text=text, camera=[{"move": m, "at": f"s{i + 2}"} for i, m in enumerate(("punch", "push", "pull", "shake"))])
    p["captions"] = {"style": "pop", "color": "#FFFFFF", "accent": "#FFD60A"}; p["grade"] = {"preset": "warm", "grain": .3, "vignette": .3}
    t = timeline.Timeline(p, d); c = render.Compositor(t, 270, 480)
    for n in range(0, t.frames, 1): f = c.frame(n)
    c.close(); assert f.shape == (480, 270, 3) and f.std() > 5


def test_render_and_qc_end_to_end(lib):
    p, d = project(lib, [{"id": "s1", "src": "A", "in": 0, "out": 1.5}, {"id": "s2", "src": "A", "in": 5, "out": 6.5, "framing": 1.2}])
    out = lib / "exports/x.mp4"; t, _ = render.render(p, d, out)
    i = util.probe(out); assert (i["w"], i["h"], i["matrix"]) == (270, 480, "bt709") and i["duration"] == pytest.approx(3, abs=.06)
    assert {n: ok for ok, n, _ in qc.check(out, t)[0]}["duration"] == "PASS"


def test_cut_detector_against_known_cuts(lib):
    f = lib / "cuts.mp4"
    ff("-f", "lavfi", "-i", "color=red:s=320x180:r=30:d=1.5", "-f", "lavfi", "-i", "testsrc=s=320x180:r=30:d=1", "-f", "lavfi", "-i", "mandelbrot=s=320x180:r=30", "-filter_complex", "[2]trim=duration=2[m];[0][1][m]concat=n=3:v=1", f)
    F, fps = reference.thumbs(f, util.probe(f))
    assert [round(i / fps, 1) for i, _ in reference.cuts(F, fps)] == [1.5, 2.5]


def test_dissolves_are_found_and_camera_moves_are_not(lib):
    f = lib / "soft.mp4"
    ff("-f", "lavfi", "-i", "testsrc=s=320x180:r=30:d=3", "-f", "lavfi", "-i", "smptebars=s=320x180:r=30:d=3", "-filter_complex", "[0][1]xfade=transition=fade:duration=0.6:offset=2,format=yuv420p", f)
    F, fps = reference.thumbs(f, util.probe(f))
    c = reference.cuts(F, fps)
    assert [k for _, k in c] == ["dissolve"] and c[0][0] / fps == pytest.approx(2.3, abs=.15)
    big = np.random.default_rng(0).integers(0, 255, (12, 60, 3), np.uint8).repeat(10, 0).repeat(10, 1)
    pan = np.stack([big[:63, i * 4:i * 4 + 112] for i in range(90)])
    assert reference.cuts(pan, 30) == []


def test_hdr_is_brought_to_normal_brightness(lib):
    """HLG reference white (75% signal) should come out near SDR white, mid grey stays mid grey."""
    lut = [list(map(float, l.split())) for l in util.hdr_lut("arib-std-b67").read_text().splitlines()[1:]]
    g = lambda s: lut[int(round(s * 32)) * (33 * 33 + 33 + 1)][0]
    assert .85 < g(.75) <= 1 and .3 < g(.38) < .6 and g(0) == 0 and g(1) == pytest.approx(1, abs=.01)
    assert all(g(a / 32) <= g((a + 1) / 32) + 1e-6 for a in range(32))


def test_score_keeps_picture_ducks_and_drops(lib, tmp_path):
    """Music under a finished reel: same picture, quieter under speech, silent in the drop, nothing overwritten."""
    from ave import score
    t = np.arange(SR * 12) / SR
    talk = np.where((t % 4) < 2.5, 1, 0) * np.sin(2 * np.pi * 180 * t) * (.6 + .4 * np.sin(2 * np.pi * 4 * t)) * .3
    song = np.random.default_rng(1).normal(0, .1, SR * 8)
    audio.save(tmp_path / "v.wav", talk); audio.save(tmp_path / "song.wav", song)
    r = tmp_path / "reel.mp4"
    ff("-f", "lavfi", "-i", "testsrc2=s=108x192:r=30:d=12", "-i", tmp_path / "v.wav", "-c:v", "libx264", "-c:a", "aac", "-shortest", r)
    out, _, m = score.score(r, str(tmp_path / "song.wav"), tmp_path / "v.wav", ["6.0-6.6"])
    two, *_ = score.score(r, str(tmp_path / "song.wav"))
    assert out != two and out.exists() and two.exists()
    md5 = lambda p: subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-map", "0:v", "-c", "copy", "-f", "md5", "-"], capture_output=True).stdout
    assert md5(r) == md5(out)
    L = lambda a, b: 20 * np.log10(np.sqrt((m[int(a * SR):int(b * SR)] ** 2).mean()) + 1e-9)
    assert L(3.5, 3.95) - L(1, 2.4) > 3                    # breathes in the pauses
    assert L(6.2, 6.55) < -80 < L(6.65, 7.5)               # silent, then back
    assert abs(audio.lufs(audio.load(out, channels=2)) + 14) < .5
    with pytest.raises(util.AveError): score.times(["5-99"], 12)
    with pytest.raises(util.AveError): score.score(r, "no-such-track")
