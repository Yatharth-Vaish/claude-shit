"""Word-level transcript from local whisper.cpp: the same build and variables Link Watcher uses."""
import json, os, re, shutil, tempfile
from pathlib import Path
from .util import AveError, log, run


def whisper():
    d = Path(os.environ.get("WHISPER_DIR", Path.home() / "whisper.cpp")).expanduser()
    b = d / "build/bin/whisper-cli"
    b = str(b) if b.exists() else shutil.which("whisper-cli")
    m = os.environ.get("AVE_MODEL") or os.environ.get("WATCH_MODEL")
    if not m:
        order = ["ggml-large-v3.bin", "ggml-large-v3-turbo.bin", "ggml-medium.bin", "ggml-small.bin", "ggml-base.bin",
                 "ggml-medium.en.bin", "ggml-small.en.bin", "ggml-base.en.bin", "ggml-tiny.bin", "ggml-tiny.en.bin"]
        m = next((str(d / "models" / o) for o in order if (d / "models" / o).exists()), None)
    return b, m


def parse(raw):
    """whisper-cli -ojf output -> [{w, s, e, p}]. Tokens can split a character in half (common in
    Hindi), so they are joined as bytes before decoding."""
    d = json.loads(raw.decode("utf-8", "surrogateescape"))
    words, cur = [], None
    for seg in d.get("transcription", []):
        for tok in seg.get("tokens", []):
            b = tok["text"].encode("utf-8", "surrogateescape")
            if re.match(rb"^\s*\[_.*\]$", b):
                continue
            s, e = tok["offsets"]["from"] / 1000, tok["offsets"]["to"] / 1000
            if cur is None or b.startswith(b" "):
                if cur:
                    words.append(cur)
                cur = {"b": b"", "s": s, "e": e, "p": []}
            cur["b"] += b
            cur["e"] = max(cur["e"], e)
            cur["p"].append(tok.get("p", 1))
    if cur:
        words.append(cur)
    out = []
    for w in words:
        t = w["b"].decode("utf-8", "replace").strip()
        if not t:
            continue
        if not re.search(r"\w", t) and out:                 # stray punctuation joins the previous word
            out[-1]["w"] += t
            continue
        out.append({"w": t, "s": w["s"], "e": max(w["e"], w["s"] + .04), "p": round(min(w["p"]), 2)})
    return d.get("result", {}).get("language", ""), out


def transcribe(media, lang=None):
    b, m = whisper()
    if not b or not m:
        raise AveError("No whisper.cpp build or model found. Run ./setup.sh, or set WHISPER_DIR / AVE_MODEL.")
    lang = lang or os.environ.get("AVE_LANG") or os.environ.get("WATCH_LANG") or "auto"
    log(f"transcribing {Path(media).name} with {Path(m).stem} ...")
    with tempfile.TemporaryDirectory() as td:
        wav = f"{td}/a.wav"
        run(["ffmpeg", "-v", "error", "-y", "-i", media, "-vn", "-ac", 1, "-ar", 16000, wav])
        # Whisper hides fillers unless primed with some; an editor needs to see them to cut them.
        run([b, "-m", m, "-f", wav, "-l", lang, "-mc", 0, "-ojf", "-of", f"{td}/a", "-np",
             "--prompt", "Um, uh, so, like, hmm, okay."])
        return parse(Path(f"{td}/a.json").read_bytes())
