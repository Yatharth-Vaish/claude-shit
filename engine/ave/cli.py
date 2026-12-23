"""ave: the editing engine. Claude drives it; you can too."""
import argparse, re, shutil, sys, time
from pathlib import Path
from .util import IMAGE_EXT, ROOT, VIDEO_EXT, AUDIO_EXT, AveError, files_in, find, log, probe, read_json, slug, write_json

PROJ = ROOT / "projects"


def folder(name):
    d = PROJ / name if (PROJ / name).exists() else PROJ / slug(name)
    if not (d / "plan.json").exists():
        have = ", ".join(sorted(p.parent.name for p in PROJ.glob("*/plan.json"))) or "none yet"
        raise AveError(f"No project '{name}'. Projects: {have}")
    return d


def next_version(d):
    n = [int(m[1]) for p in (ROOT / "exports").glob(f"{d.name}-v*.mp4") if (m := re.fullmatch(re.escape(d.name) + r"-v(\d+)(-nomusic)?", p.stem))]
    return ROOT / "exports" / f"{d.name}-v{max(n, default=0) + 1}.mp4"


def c_new(a):
    from .analyze import analyze, transcript_md
    from .plan import draft, style
    st = style(a.style)
    src = []
    for f in a.footage:
        p = find(f)
        src += files_in(p, VIDEO_EXT | IMAGE_EXT | AUDIO_EXT) if p.is_dir() else [p]
    if not src: raise AveError("No footage found there")
    if len(src) > 26: raise AveError(f"{len(src)} clips; the limit is 26 per project")
    d = PROJ / slug(a.name)
    if (d / "plan.json").exists() and not a.force:
        raise AveError(f"Project '{d.name}' already exists. Use --force to redo it from scratch")
    ans = []
    for i, p in enumerate(src):
        log(f"analysing {p.name} ...")
        ans.append(analyze(p, chr(65 + i), a.transcript if i == 0 else None, a.lang, speech=not a.no_speech))
        write_json(d / f"analysis-{chr(65 + i)}.json", ans[-1])
    (d / "transcript.md").write_text(f"# {a.name}\n\nCAPS = the voice leans on it. ~~struck~~ = auto-dropped. Bar = average intensity.\n\n" + "\n".join(map(transcript_md, ans)), "utf-8")
    plan = draft(ans, st, a.name, a.format)
    write_json(d / "plan.json", plan)
    write_json(d / "plan.auto.json", plan)                  # kept so revisions can be compared: that diff is your taste
    print(f"{d.relative_to(ROOT)}/plan.json")
    for n in plan["notes"]: print("  " + n)


def c_render(a):
    from . import qc
    from .render import render
    d = folder(a.project)
    out = d / "preview.mp4" if a.draft or a.range else next_version(d)
    t = time.time()
    span = tuple(float(x) for x in a.range.split("-")) if a.range else None
    plan = read_json(d / "plan.json")
    if a.no_music:
        plan["music"] = []
        if out.parent.name == "exports": out = out.with_name(out.stem + "-nomusic.mp4")
    tl, landed = render(plan, d, out, draft=a.draft, span=span)
    print(f"{out.relative_to(ROOT)}  {probe(out)['duration']:.1f}s of video in {time.time() - t:.0f}s")
    if not span: report(qc.check(out, tl))


def report(r):
    res, img = r
    for ok, name, msg in res: print(f"  {ok:4}  {name}: {msg}")
    print(f"  look  {img.relative_to(ROOT) if ROOT in img.parents else img}")


def c_qc(a):
    from . import qc
    from .timeline import Timeline
    tl = None
    if a.project:
        d = folder(a.project); tl = Timeline(read_json(d / "plan.json"), d)
    report(qc.check(find(a.file), tl))


def c_score(a):
    from .audio import lufs
    from .score import score
    for m in a.music:
        out, reel, bed = score(a.video, m, a.voice, a.drop, a.gain)
        log(f"{out}\n  music sits {lufs(reel) - lufs(bed):.0f} dB under the reel, picture copied untouched")


def c_look(a):
    """Stills straight from the plan, in seconds instead of a full render."""
    import cv2, numpy as np
    from .render import Compositor
    from .timeline import Timeline
    d = folder(a.project)
    tl = Timeline(read_json(d / "plan.json"), d)
    W, H = tl.w // 4 * 2, tl.h // 4 * 2
    ts = [tl.at(x, "look") for x in a.at] or list(np.linspace(.1, tl.dur - .1, 8))
    out = []
    for t in sorted(q for q in ts if q is not None):
        c = Compositor(tl, W, H)
        f = c.frame(min(int(t * tl.fps), tl.frames - 1)).copy(); c.close()
        cv2.putText(f, f"{t:.2f}s", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, .9, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(f, f"{t:.2f}s", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2, cv2.LINE_AA)
        out.append(f)
    n = min(len(out), 4)
    out += [np.zeros_like(out[0])] * (-len(out) % n)
    S = np.vstack([np.hstack(out[i:i + n]) for i in range(0, len(out), n)])
    k = min(1, 2000 / max(S.shape[:2]))
    cv2.imwrite(str(d / "look.jpg"), cv2.resize(S, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
    print((d / "look.jpg").relative_to(ROOT))


def c_cues(a):
    """The cue sheet: everything that happens, in output time."""
    from . import mix
    from .timeline import Timeline
    d = folder(a.project); tl = Timeline(read_json(d / "plan.json"), d)
    rows = [(s["t0"], "CUT", f"{s['id']} {s['transition']}{' [' + s['role'] + ']' if s.get('role') else ''} {s.get('text', '')[:60]}") for s in tl.segs]
    for k in ("camera", "text", "overlays"):
        for e in tl.plan.get(k, []):
            if sp := tl.span(e, k, "+2"): rows.append((sp[0], k.upper(), f"{e.get('move') or e.get('text') or e.get('file')} until {sp[1]:.2f}"))
    for q in tl.plan.get("drops", []):
        if sp := tl.span(dict(at=q["from"], until=q["to"]), "drop"): rows.append((sp[0], "DROP", f"music out until {sp[1]:.2f}"))
    _, landed, _ = mix.mix(tl)
    rows += [(q["t"], "SFX", f"{q['sound']} ({q['why']})") for q in landed]
    for t, k, m in sorted(rows): print(f"{t:7.2f}  {k:8} {m}")
    for w in dict.fromkeys(tl.warnings): print("warning: " + w)
    if landed: print(f"sync: {len(landed)} sounds placed, worst miss {max((q['miss_ms'] for q in landed), key=abs):+d} ms")


def c_ref(a):
    from . import reference as R
    items = a.items or [str(p) for p in R.pending()]
    if not items: raise AveError("Nothing to measure. Paste links, or drop videos in references/")
    bad = 0
    for x in items:
        try:
            d, f = R.add(x, a.lane, speech=not a.no_speech)
        except AveError as e:
            log(f"FAILED {x}\n  {e}"); bad += 1; continue
        p, s = f["picture"], f.get("sound", {})
        print(f"{d.relative_to(ROOT)}: {p['cuts_per_min']} cuts/min, median shot {p['median_shot']}s, {p['cuts_first_3s']} cuts in first 3s, "
              f"{p['reframes_per_min']} reframes/min, sound on cuts {(s.get('cuts_on_a_sound') or {}).get('lift', 'n/a')} above chance, "
              f"{f.get('speech', {}).get('words_per_min', 'n/a')} wpm")
    if bad: raise AveError(f"{bad} of {len(items)} failed")


def c_learn(a):
    from .reference import learn
    o = learn(a.style, a.lane, a.base)
    print(f"styles/{slug(a.style)}.json")
    for k, e in o["evidence"].items(): print(f"  {k} = {e['value']}   (measured {e['measured']})")
    for w in o["warnings"]: print("  WARNING: " + w)


def c_library(a):
    from . import library, synth
    n = synth.build(library.LIB, a.rebuild)
    if n: print(f"made {n} starter sounds")
    ix = library.scan()
    for c, v in sorted(library.categories().items()): print(f"  {c:12} {', '.join(ix[k]['name'] for k in v)}")
    for k, d in ix.items():
        if d["kind"] == "music": print(f"  music        {d['name']}  {d['bpm']} bpm, {d['duration']:.0f}s")


def c_doctor(a):
    from .transcribe import whisper
    ok = True
    def row(good, name, fix, need=True):
        nonlocal ok
        ok &= good or not need
        print(f"  {'ok  ' if good else 'MISS' if need else 'opt '}  {name}" + ("" if good else f"  -> {fix}"))
    for t in ("ffmpeg", "ffprobe"): row(bool(shutil.which(t)), t, "brew install ffmpeg")
    row(bool(shutil.which("yt-dlp")), "yt-dlp (reference links)", "brew install yt-dlp", False)
    b, m = whisper()
    row(bool(b), "whisper-cli (transcription)", "brew install whisper-cpp, or build ~/whisper.cpp as Link Watcher describes")
    row(bool(m), f"whisper model {Path(m).name if m else ''}", "./setup.sh downloads one")
    from .library import categories
    row(bool(categories()), "sound library", "./ave library")
    if not ok: raise AveError("Some required pieces are missing (see above)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="ave", description="Edit video from a plan.")
    s = p.add_subparsers(dest="cmd", required=True)
    def cmd(name, fn, help, *args):
        q = s.add_parser(name, help=help); q.set_defaults(fn=fn)
        for f, k in args: q.add_argument(*f, **k)
    A = lambda *f, **k: (f, k)
    nospeech = A("--no-speech", action="store_true", help="skip transcription")
    cmd("new", c_new, "analyse footage and write a first-draft plan", A("name"), A("footage", nargs="+", help="files or folders"),
        A("--style", default="punchy"), A("--format", choices=["vertical", "horizontal", "square", "portrait"]),
        A("--transcript", help="use this word-timed JSON instead of Whisper"), A("--lang"), A("--force", action="store_true"), nospeech)
    cmd("look", c_look, "stills from the plan, fast", A("project"), A("at", nargs="*", help="times or anchors: 1.5 A12 s3"))
    cmd("cues", c_cues, "print every event in output time and verify sound sync", A("project"))
    cmd("render", c_render, "render and check", A("project"), A("--draft", action="store_true", help="half size, fast"), A("--range", help="e.g. 3-9"),
        A("--no-music", action="store_true", help="leave music out, to add trending audio inside the app"))
    cmd("score", c_score, "put music under a finished reel from any editor; the picture is copied, not re-encoded", A("video"),
        A("--music", nargs="+", default=["pulse"], help="names or files; several make one version each"), A("--voice", help="clean voice file, so effects do not trigger the ducking"),
        A("--drop", action="append", default=[], help="silence, e.g. 42.05-42.62; ends on the key word. Repeatable"), A("--gain", type=float, default=-15, help="dB relative to the reel"))
    cmd("qc", c_qc, "check any video file", A("file"), A("--project"))
    cmd("ref", c_ref, "measure reference videos (links or files)", A("items", nargs="*"), A("--lane", default="", help="group, e.g. talking or cinematic"), nospeech)
    cmd("learn", c_learn, "turn references into a style", A("style"), A("--lane"), A("--base", default="punchy"))
    cmd("library", c_library, "build and list sounds", A("--rebuild", action="store_true"))
    cmd("doctor", c_doctor, "check the install")
    a = p.parse_args(argv)
    try:
        a.fn(a)
    except AveError as e:
        log(f"error: {e}"); return 1
    return 0
