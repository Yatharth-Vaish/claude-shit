"""Paths, JSON and ffmpeg plumbing. Only needs a basic ffmpeg build: no libass, no drawtext."""
import json, math, os, re, subprocess, sys
from pathlib import Path

ROOT = Path(os.environ.get("AVE_ROOT") or Path(__file__).resolve().parents[2])
FONTS = Path(__file__).resolve().parents[1] / "fonts"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".aif", ".aiff"}


class AveError(Exception):
    """A problem the user can fix. Printed without a traceback."""


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def run(cmd, **kw):
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output=True, **kw)
    except FileNotFoundError:
        raise AveError(f"`{cmd[0]}` is not installed. Run ./setup.sh")
    if p.returncode:
        tail = p.stderr.decode("utf-8", "replace").strip().splitlines()[-6:]
        raise AveError(f"{cmd[0]} failed:\n  " + "\n  ".join(tail))
    return p.stdout


def read_json(path):
    try:
        return json.loads(Path(path).read_text("utf-8"))
    except FileNotFoundError:
        raise AveError(f"Not found: {path}")
    except json.JSONDecodeError as e:
        raise AveError(f"{path} is not valid JSON: {e}")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", "utf-8")
    tmp.replace(path)


def find(path):
    """Resolve a path given relative to the cwd or to the workspace."""
    p = Path(path).expanduser()
    for c in ([p] if p.is_absolute() else [ROOT / p, Path.cwd() / p]):
        if c.exists():
            return c.resolve()
    raise AveError(f"File not found: {path}")


def rel(path):
    """Workspace-relative when possible, so projects survive moving the folder."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(ROOT.resolve()))
    except ValueError:
        return str(p)


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", str(s).lower()).strip("-")[:60] or "untitled"


def files_in(folder, exts):
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in exts and not p.name.startswith("."))


_probe = {}


def probe(path):
    path = str(path)
    if path in _probe:
        return _probe[path]
    d = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path]))
    v = next((s for s in d["streams"] if s["codec_type"] == "video"
              and not s.get("disposition", {}).get("attached_pic")), None)
    a = next((s for s in d["streams"] if s["codec_type"] == "audio"), None)
    out = {"duration": float(d["format"].get("duration") or 0), "has_audio": a is not None, "has_video": v is not None,
           "still": Path(path).suffix.lower() in IMAGE_EXT}
    if out["still"]:
        out["duration"] = 3600.0
    if v:
        w, h = int(v["width"]), int(v["height"])
        rot = 0
        for sd in v.get("side_data_list", []):
            rot = int(float(sd.get("rotation", rot) or 0))
        rot = rot or int(float(v.get("tags", {}).get("rotate", 0) or 0))
        if abs(rot) % 180 == 90:
            w, h = h, w
        num, den = (v.get("avg_frame_rate") or "0/1").split("/")
        fps = float(num) / float(den) if float(den) else 0
        trc = v.get("color_transfer", "")
        out.update(w=w, h=h, fps=round(fps, 3), matrix=v.get("color_space", ""), transfer=trc,
                   hdr=trc in ("arib-std-b67", "smpte2084"))
    _probe[path] = out
    return out


def hdr_lut(transfer):
    """iPhones shoot HLG by default; naive decoding looks grey. Bake HDR->SDR into a .cube
    so it works on any ffmpeg (zscale/tonemap are often not compiled in)."""
    import numpy as np
    out = ROOT / "projects" / ".cache" / f"{slug(transfer)}.cube"
    if out.exists():
        return out
    n = 33
    g = np.linspace(0, 1, n)
    b, gg, r = np.meshgrid(g, g, g, indexing="ij")
    e = np.stack([r, gg, b], -1).reshape(-1, 3)
    if transfer == "arib-std-b67":
        a, bb, c = 0.17883277, 0.28466892, 0.55991073
        lin = np.where(e <= .5, e ** 2 / 3, (np.exp((e - c) / a) + bb) / 12)
        y = lin @ [0.2627, 0.6780, 0.0593]
        nits = 1000 * lin * np.maximum(y, 1e-6)[:, None] ** 0.2
    else:
        m1, m2, c1, c2, c3 = 2610 / 16384, 2523 / 32, 3424 / 4096, 2413 / 128, 2392 / 128
        p = e ** (1 / m2)
        nits = 10000 * (np.maximum(p - c1, 0) / (c2 - c3 * p)) ** (1 / m1)
    x = nits / 203.0                                    # 203 nits = SDR white
    M = np.array([[1.6605, -.5876, -.0728], [-.1246, 1.1329, -.0083], [-.0182, -.1006, 1.1187]])
    x = np.maximum(x @ M.T, 0)
    peak = x.max(1, keepdims=True)
    knee, top = .75, 1000 / 203                        # roll highlights off instead of clipping
    over = np.maximum(peak - knee, 0)
    s = 1 - knee
    comp = np.where(peak > knee, knee + s * (1 - np.exp(-over / s)) / (1 - math.exp(-(top - knee) / s)), peak)
    x = np.clip(x * np.where(peak > 0, comp / np.maximum(peak, 1e-6), 1), 0, 1)
    v = np.where(x < .018, 4.5 * x, 1.099 * x ** .45 - .099) ** (2.4 / 2.4)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"LUT_3D_SIZE {n}\n" + "\n".join("%.5f %.5f %.5f" % tuple(q) for q in v) + "\n")
    return out


def esc(path):
    """Escape a path for use inside an ffmpeg filter argument."""
    s = str(path).replace("\\", "\\\\").replace("'", "\\'").replace(":", "\\:")
    return re.sub(r"([\\'\[\],; ])", r"\\\1", s)


def color_chain(info, pix="bgr24", lut=None):
    """Filters that take any source to display-ready BT.709 RGB."""
    if info.get("hdr"):
        f = [f"scale=in_color_matrix=bt2020:in_range=auto,format=gbrp16le",
             f"lut3d=file={esc(hdr_lut(info['transfer']))}"]
    else:
        m = info.get("matrix", "")
        m = "bt601" if m in ("smpte170m", "bt470bg") or (not m and info.get("h", 1080) < 720) else "bt709"
        f = [f"scale=in_color_matrix={m}"]
    if lut:
        f.append(f"lut3d=file={esc(lut)}")
    return ",".join(f + [f"format={pix}"])
