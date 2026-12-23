"""The compositor. Every frame is built in one pass: reframe + camera in a single resample (no
double-scaling softness, no zoompan jitter), then b-roll, grade, graphics, captions."""
import math, os, platform, shutil, subprocess, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from . import audio, draw
from .mix import mix
from .timeline import BLENDS, Timeline
from .util import AveError, color_chain, find, log, probe, run

BLEND_SEC = {"fade": .6}


class Reader:
    """Sequential frames of a source range at output fps; holds the edge frame past either end."""

    def __init__(self, path, info, start, speed, fps, W, H, first=0, alpha=False, contain=False):
        self.info, self.alpha = info, alpha
        k = (min if contain else max)(W / info["w"], H / info["h"])
        k = min(k * (1.3 if not contain else 1), 1) if info["w"] * k >= 2 else 1
        self.w, self.h = max(int(info["w"] * k / 2) * 2, 2), max(int(info["h"] * k / 2) * 2, 2)
        self.ch = 4 if alpha else 3
        self.next, self.frame, self.p = first, None, None
        lead = 0
        if info["still"]:
            cmd = ["-i", path, "-frames:v", "1", "-vf"]
            tail = f"scale={self.w}:{self.h}:flags=lanczos"
        else:
            t = start + first / fps * speed
            if t < 0:
                lead, t = int(round(-t / speed * fps)), 0
            cmd = ["-ss", f"{t:.4f}", "-i", path, "-an", "-vf"]
            tail = f"scale={self.w}:{self.h}:flags=lanczos,setpts=(PTS-STARTPTS)/{speed:.6f},fps={fps}"
        self.lead = lead
        fmt = "bgra" if alpha else "bgr24"
        chain = color_chain(info, fmt)
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", *map(str, cmd), f"{chain},{tail},format={fmt}",
                                   "-f", "rawvideo", "-pix_fmt", fmt, "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  bufsize=self.w * self.h * self.ch)

    def get(self, i):
        while self.next <= i or self.frame is None:
            if self.lead > 0 and self.frame is not None:
                self.lead -= 1
            elif self.p:
                b = self.p.stdout.read(self.w * self.h * self.ch)
                if len(b) == self.w * self.h * self.ch:
                    self.frame = np.frombuffer(b, np.uint8).reshape(self.h, self.w, self.ch)
                else:
                    self.close()
            if self.frame is None:
                self.frame = np.zeros((self.h, self.w, self.ch), np.uint8)
            self.next += 1
        return self.frame

    def close(self):
        if self.p:
            self.p.stdout.close(); self.p.kill(); self.p.wait(); self.p = None


class Blank:
    """Audio-only sources get a quiet dark gradient to put type on."""

    def __init__(self, W, H):
        g = np.linspace(34, 12, H)[:, None, None] * np.array([1.15, 1, .95])
        self.f = np.repeat(np.clip(g, 0, 255), W, 1).astype(np.uint8); self.w, self.h = W, H

    def get(self, i): return self.f
    def close(self): pass


GRADES = {  # contrast, saturation, (b,g,r) gain, black lift
    "none": (0, 1, (1, 1, 1), 0), "clean": (.10, 1.07, (1, 1, 1), 0), "warm": (.08, .96, (.90, .99, 1.055), 7),
    "cool": (.12, .92, (1.06, 1.0, .95), 4), "punch": (.2, 1.18, (1, 1, 1), 0), "mono": (.18, 0, (1, 1, 1), 4)}


class Grade:
    def __init__(self, g, W, H):
        c, sat, gain, lift = GRADES.get(g.get("preset", "clean")) or GRADES["clean"]
        k = g.get("strength", 1)
        x = np.linspace(0, 1, 256)
        s = x + c * k * (x - .5) * 4 * x * (1 - x) * 1.2
        self.lut = np.stack([np.clip((s * (1 + (q - 1) * k)) * (255 - lift * k) + lift * k, 0, 255) for q in gain], -1).round().astype(np.uint8)[None]
        self.flat = c == 0 and lift == 0 and gain == (1, 1, 1)
        q = 1 + (sat - 1) * k
        luma = np.array([.0722, .7152, .2126])
        self.mat = None if abs(q - 1) < .01 else (np.eye(3) * q + (1 - q) * luma[None]).astype(np.float32)
        v = g.get("vignette", 0)
        self.vig = None
        if v:
            yy, xx = np.mgrid[-1:1:H * 1j, -1:1:W * 1j]
            r = np.clip((xx ** 2 + yy ** 2) / 2, 0, 1)
            self.vig = cv2.merge([((1 - v * r ** 1.4) * 255).round().astype(np.uint8)] * 3)
        a = g.get("grain", 0)
        rng = np.random.default_rng(3)
        self.grain = [cv2.merge([cv2.GaussianBlur(rng.normal(0, 9 * a, (H, W)).astype(np.float32), (0, 0), .7).astype(np.int16)] * 3)
                      for _ in range(6)] if a else None

    def __call__(self, f, n):
        if self.mat is not None: f = cv2.transform(f, self.mat)
        if not self.flat: f = cv2.LUT(f, self.lut)
        if self.vig is not None: f = cv2.multiply(f, self.vig, scale=1 / 255)
        if self.grain: f = cv2.add(f, self.grain[(n * 5) % 6 if n % 2 else (n * 7 + 3) % 6], dtype=cv2.CV_8U)
        return f


def put(frame, card, cx, cy, scale=1., op=1.):
    """Composite a premultiplied card centred at (cx, cy)."""
    img, inv = card
    if abs(scale - 1) > .004:
        size = (max(int(img.shape[1] * scale), 1), max(int(img.shape[0] * scale), 1))
        img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
        inv = cv2.resize(inv, size, interpolation=cv2.INTER_LINEAR)[..., None]
    h, w = img.shape[:2]
    H, W = frame.shape[:2]
    x, y = int(round(cx - w / 2)), int(round(cy - h / 2))
    a, b, c, d = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if a >= c or b >= d or op <= 0:
        return
    I, V = img[b - y:d - y, a - x:c - x], inv[b - y:d - y, a - x:c - x]
    if op < 1:
        I, V = I * op, 1 - (1 - V) * op
    roi = frame[b:d, a:c]
    roi[:] = np.clip(roi * V + I + .5, 0, 255).astype(np.uint8)


class Compositor:
    def __init__(self, tl, W, H):
        self.tl, self.W, self.H, self.fps = tl, W, H, tl.fps
        p = tl.plan
        self.grade = Grade(p.get("grade", {}), W, H)
        self.rd, self.ov, self.cache = {}, {}, {}
        self.moves = []
        for m in p.get("camera", []):
            if m["move"] not in ("punch", "push", "pull", "shake"):
                raise AveError(f"Unknown camera move '{m['move']}'. Use punch, push, pull or shake")
            if sp := tl.span(m, f"camera {m['move']}", default="+0.5" if m["move"] == "shake" else None):
                self.moves.append((m["move"], *sp, float(m.get("scale", 1.1)), float(m.get("amount", 1))))
        self.overlays = [(o, *sp) for o in p.get("overlays", []) if (sp := tl.span(o, f"overlay {o['file']}", "+3"))]
        self.texts = [(e, *sp) for e in p.get("text", []) if (sp := tl.span(e, f"text '{e['text']}'", "+2"))]
        for e, *_ in self.overlays + self.texts:
            if e.get("enter", "fade") not in draw.ENTER:
                raise AveError(f"Unknown entrance '{e['enter']}'. Use one of {', '.join(draw.ENTER)}")
        c = p.get("captions", {})
        self.cap, self.cards = c, []
        if c.get("style", "none") != "none":
            hide = [(a, b) for h in c.get("hide", []) if (a := tl.at(h[0], "captions.hide")) is not None and (b := tl.at(h[1], "captions.hide")) is not None]
            self.cards = draw.chunks(tl.spoken(), c, hide)

    # ---------- picture ----------
    def view(self, s, i, t):
        """Segment s at local frame i, reframed with camera moves applied."""
        W, H = self.W, self.H
        if s["id"] not in self.rd:
            for k in [k for k, r in self.rd.items() if r[1] < s["f0"] - self.fps * 2]:
                self.rd.pop(k)[0].close()
            src = self.tl.plan["sources"][s["src"]]["abs"]
            r = Reader(src, s["info"], s["in"], s["speed"], self.fps, W, H, first=i) if s["info"]["has_video"] else Blank(W, H)
            self.rd[s["id"]] = (r, s["f0"] + s["n"])
        r = self.rd[s["id"]][0]
        f = r.get(i)
        z, dx, dy = float(s.get("framing", 1)), 0., 0.
        for kind, a, b, sc, amt in self.moves:
            if min(b, s["t1"]) - max(a, s["t0"]) <= 0:
                continue
            if kind in ("push", "pull"):
                u = (t - a) / (b - a)
                if -.5 < u < 1.5 and (a <= t < b or a >= s["t0"] - .01 or b <= s["t1"] + .01):
                    z *= 1 + (sc - 1) * max(u if kind == "push" else 1 - u, 0)
            elif kind == "punch" and t >= a:
                up = min((t - a) * self.fps / 3 + .34, 1)
                z *= 1 + (sc - 1) * draw.out_expo(up) * (1 if t < b else max(1 - (t - b) / .22, 0) ** 2)
            elif kind == "shake" and a <= t < b:
                d = (1 - (t - a) / (b - a)) ** 1.5 * amt * W * .012
                dx += d * math.sin(t * 71) + d * .5 * math.sin(t * 113 + 1); dy += d * math.cos(t * 83 + 2)
                z *= 1.03
        if s.get("fit") == "blur" and s["info"]["has_video"]:
            return self.fit_blur(f, z)
        face = self.tl.an.get(s["src"], {}).get("face") or {}
        fx, fy = s.get("focus") or (face.get("x", .5), face.get("y", .5))
        k = max(W / r.w, H / r.h)
        px, py = fx * r.w, fy * r.h
        ty = .4 if face and H >= W else .42 if face else .5
        ox = min(max(W / 2, W - (r.w - px) * k), px * k)    # where the face sits at 1x, kept in bounds
        oy = min(max(H * ty, H - (r.h - py) * k), py * k)
        z = max(z, 1)
        kz = k * z
        tx = min(max(ox - px * kz + dx, W - r.w * kz), 0)
        tyy = min(max(oy - py * kz + dy, H - r.h * kz), 0)
        M = np.array([[kz, 0, tx + (kz - 1) / 2], [0, kz, tyy + (kz - 1) / 2]], np.float64)
        return cv2.warpAffine(f, M, (W, H), flags=cv2.INTER_LINEAR if kz <= 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def fit_blur(self, f, z):
        W, H = self.W, self.H
        h, w = f.shape[:2]
        k = max(W / w, H / h) / 8
        s = cv2.resize(f, (max(int(w * k), W // 8 + 1), max(int(h * k), H // 8 + 1)), interpolation=cv2.INTER_AREA)
        y, x = (s.shape[0] - H // 8) // 2, (s.shape[1] - W // 8) // 2
        bg = cv2.resize(cv2.GaussianBlur(s[y:y + H // 8, x:x + W // 8], (0, 0), 6), (W, H), interpolation=cv2.INTER_CUBIC)
        bg = cv2.convertScaleAbs(bg, alpha=.55)
        k = min(W / w, H / h) * z
        M = np.array([[k, 0, (W - w * k) / 2], [0, k, (H - h * k) / 2]])
        return cv2.warpAffine(f, M, (W, H), dst=bg, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)

    def base(self, n):
        segs, t = self.tl.segs, n / self.fps
        j = next(i for i, s in enumerate(segs) if n < s["f0"] + s["n"])
        s = segs[j]
        for q in (j, j + 1):                                # inside a blend on either edge?
            if 0 < q < len(segs) and segs[q]["transition"] in BLENDS:
                tr, A, B = segs[q]["transition"], segs[q - 1], segs[q]
                d = max(int(min(B.get("transition_sec", BLEND_SEC.get(tr, .36)) * self.fps / 2, A["n"] // 2, B["n"] // 2)), 1)
                if B["f0"] - d <= n < B["f0"] + d:
                    u = (n - B["f0"] + d + .5) / (2 * d)
                    a, b = self.view(A, n - A["f0"], t), self.view(B, n - B["f0"], t)
                    if tr == "fade":
                        u = u * u * (3 - 2 * u)
                        return cv2.addWeighted(a, 1 - u, b, u, 0)
                    u = u ** 3 / (u ** 3 + (1 - u) ** 3)
                    out, W, H = np.empty_like(a), self.W, self.H
                    if tr in ("push_up", "push_down"):
                        c = min(max(int(round(H * u)), 0), H)
                        if tr == "push_up": out[:H - c], out[H - c:] = a[c:], b[:c]
                        else: out[c:], out[:c] = a[:H - c], b[H - c:]
                    else:
                        c = min(max(int(round(W * u)), 0), W)
                        if tr == "push_left": out[:, :W - c], out[:, W - c:] = a[:, c:], b[:, :c]
                        else: out[:, c:], out[:, :c] = a[:, :W - c], b[:, W - c:]
                    sp = int(6 * u * (1 - u) * self.H * .02) * 2 + 1
                    return cv2.blur(out, (1, sp) if "up" in tr or "down" in tr else (sp, 1)) if sp > 2 else out
        f = self.view(s, n - s["f0"], t)
        out_k = segs[j + 1]["transition"] if j + 1 < len(segs) else "cut"
        left, since = s["f0"] + s["n"] - 1 - n, n - s["f0"]  # frames to / since the cut
        if out_k in ("whip", "zoom", "dip"): f = self.edge(f, out_k, left, True)
        if s["transition"] in ("whip", "zoom", "dip", "flash"): f = self.edge(f, s["transition"], since, False)
        return f

    def edge(self, f, kind, k, leaving):
        """Transitions that live in the 4 frames either side of a cut. Speed peaks on the cut."""
        F = max(round(self.fps * .13), 3)
        W, H = self.W, self.H
        if kind == "dip":
            F *= 3
        if k >= F:
            return f
        u = (1 - k / F) ** 2                                # 1 at the cut, 0 at F frames away
        if kind == "whip":
            dx = -u * W * .5 if leaving else u * W * .5
            f = cv2.warpAffine(f, np.array([[1, 0, dx], [0, 1, 0]], float), (W, H), borderMode=cv2.BORDER_REFLECT)
            return cv2.blur(f, (int(u * W * .16) * 2 + 1, 1))
        if kind == "zoom":
            z = 1 + u * (.45 if leaving else .25)
            f = cv2.warpAffine(f, np.array([[z, 0, W / 2 * (1 - z)], [0, z, H / 2 * (1 - z)]]), (W, H))
            b = int(u * W * .012) * 2 + 1
            return cv2.GaussianBlur(f, (b, b), 0) if b > 2 else f
        if kind == "flash":
            return cv2.addWeighted(f, 1 - .85 * u, np.full_like(f, 255), .85 * u, 0)
        return cv2.convertScaleAbs(f, alpha=1 - u)

    # ---------- layers ----------
    def overlay(self, f, o, a, b, t, n):
        W, H, mode = self.W, self.H, o.get("mode", "full")
        key = id(o)
        if key not in self.ov:
            p = find(o["file"]); info = probe(p)
            if not info["has_video"]:
                raise AveError(f"Overlay {o['file']} is not an image or video")
            box = {"full": (W, H), "alpha": (W, H), "card": (int(W * o.get("width", .86)), int(H * .6)), "pip": (int(W * o.get("width", .34)), int(H * .4))}[mode]
            start = int(round(a * self.fps))
            r = Reader(p, info, o.get("offset", 0), o.get("speed", 1), self.fps, *box, first=n - start, alpha=mode == "alpha", contain=mode != "full")
            self.ov[key] = (r, box, start)
        r, box, start = self.ov[key]
        g = r.get(n - start)
        ent = o.get("enter", "cut" if mode == "full" else "slide_up")
        dur = draw.ENTER[ent]
        dx, dy, sc, op = draw.motion(ent, (t - a) / dur if dur else 1, W, H)
        ex = o.get("exit", "cut" if mode == "full" else "fade")
        if ex != "cut" and b - t < .2:
            op *= max((b - t) / .2, 0)
        u = (t - a) / (b - a)
        if mode == "full":
            k = max(W / r.w, H / r.h) * 1.001
            mv = o.get("motion", "in")
            z = {"in": 1 + .08 * u, "out": 1.08 - .08 * u, "none": 1}.get(mv, 1.1) * sc
            pan = {"left": .5 - u, "right": u - .5}.get(mv, 0) * W * .09
            kz = k * z
            M = np.array([[kz, 0, W / 2 - r.w * kz / 2 + pan], [0, kz, H / 2 - r.h * kz / 2]])
            g = cv2.warpAffine(g, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            if dx or dy:
                M2 = np.array([[1, 0, dx], [0, 1, dy]], float)
                return cv2.warpAffine(g, M2, (W, H), dst=f.copy(), borderMode=cv2.BORDER_TRANSPARENT)
            return g if op >= 1 else cv2.addWeighted(f, 1 - op, g, op, 0)
        if mode == "alpha":
            fl = g.astype(np.float32); al = fl[..., 3:] / 255
            card = (fl[..., :3] * al, 1 - al)
            k = min(W / r.w, H / r.h)
            put(f, card, W * o.get("x", .5) + dx, H * o.get("y", .5) + dy, k * sc, op)
            return f
        k = min(box[0] / r.w, box[1] / r.h)
        g = cv2.resize(g, (int(r.w * k), int(r.h * k)), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        put(f, self.framed(g), W * o.get("x", .5 if mode == "card" else .78) + dx, H * o.get("y", .36 if mode == "card" else .2) + dy, sc * (1 + .025 * u), op)
        return f

    def framed(self, g):
        from PIL import Image, ImageDraw, ImageFilter
        h, w = g.shape[:2]
        if ("mask", w, h) not in self.cache:
            p, r = int(self.W * .04), int(self.W * .03)
            m = Image.new("L", (w + 2 * p, h + 2 * p)); ImageDraw.Draw(m).rounded_rectangle((p, p, p + w - 1, p + h - 1), r, fill=255)
            sh = np.asarray(m.filter(ImageFilter.GaussianBlur(p / 2.5)), np.float32) / 255 * .5
            self.cache["mask", w, h] = (np.asarray(m, np.float32)[..., None] / 255, sh[..., None], p)
        m, sh, p = self.cache["mask", w, h]
        full = np.zeros((h + 2 * p, w + 2 * p, 3), np.float32); full[p:p + h, p:p + w] = g
        return full * m, (1 - m) * (1 - sh)

    def text(self, f, e, a, b, t):
        ent = e.get("enter", "slide_up")
        dur = draw.ENTER[ent]
        dx, dy, sc, op = draw.motion(ent, (t - a) / dur if dur else 1, self.W, self.H)
        if e.get("exit", "fade") != "cut" and b - t < .18: op *= max((b - t) / .18, 0)
        s = draw.counting(e, (t - a) / min(.8, (b - a) * .6)) if e.get("style") == "stat" else str(e["text"])
        k = ("text", id(e), s)
        if k not in self.cache:
            im, cx, cy = draw.text_card(e, self.W, self.H, s)
            self.cache[k] = (draw.premul(im), cx, cy)
        c, cx, cy = self.cache[k]
        put(f, c, cx + dx, cy + dy, sc, op)

    def captions(self, f, t):
        for i, c in enumerate(self.cards):
            if c["s"] <= t < c["e"]:
                act = max((k for k, w in enumerate(c["words"]) if w["s"] <= t + .02), default=0)
                k = ("cap", i, act if self.cap["style"] != "serif" else 0)
                if k not in self.cache:
                    im, cx, cy = draw.caption(c, act, self.cap, self.W, self.H)
                    self.cache[k] = (draw.premul(im), cx, cy)
                img, cx, cy = self.cache[k]
                u, sc, op = t - c["s"], 1., 1.
                if self.cap["style"] == "pop": sc = .82 + .18 * min(max(draw.out_back(min(u / .13, 1)), 0), 1.15)
                elif self.cap["style"] == "serif": op = min(u / .25, 1) * min((c["e"] - t) / .15, 1)
                put(f, img, cx, cy, sc, op)
                return

    def frame(self, n):
        t = n / self.fps
        f = self.base(n)
        live = [x for x in self.overlays if x[1] <= t < x[2]]
        for o, a, b in live:
            if o.get("mode", "full") == "full": f = self.overlay(f, o, a, b, t, n)
        f = self.grade(f, n)
        if not f.flags.writeable or not f.flags.c_contiguous: f = f.copy()
        for o, a, b in live:
            if o.get("mode", "full") != "full": f = self.overlay(f, o, a, b, t, n)
        for e, a, b in self.texts:
            if a <= t < b: self.text(f, e, a, b, t)
        self.captions(f, t)
        return f

    def close(self):
        for r in [x[0] for x in self.rd.values()] + [x[0] for x in self.ov.values()]: r.close()


@lru_cache(1)
def mac_encoder():
    if platform.system() != "Darwin":
        return False
    return b"h264_videotoolbox" in subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True).stdout


def _chunk(plan, folder, W, H, a, b, out, draft):
    cv2.setNumThreads(1)
    tl = Timeline(plan, folder)
    c = Compositor(tl, W, H)
    if mac_encoder():
        enc = ["-c:v", "h264_videotoolbox", "-b:v", "5M" if draft else f"{int(W * H * tl.fps * .25 / 1e6)}M", "-profile:v", "high"]
    else:
        enc = ["-c:v", "libx264", "-preset", "veryfast" if draft else "medium", "-crf", "25" if draft else "17", "-threads", "2"]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(tl.fps), "-i", "-",
                          "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", *enc, "-g", str(int(tl.fps * 2)),
                          "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", out], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for n in range(a, b):
            p.stdin.write(c.frame(n).data)
        p.stdin.close()
    except BrokenPipeError:
        pass
    err = p.stderr.read().decode("utf-8", "replace")
    c.close()
    if p.wait():
        raise AveError("encoder failed: " + err[-600:])
    return b - a


def render(plan, folder, out, draft=False, span=None):
    tl = Timeline(plan, folder)
    W, H = (tl.w // 4 * 2, tl.h // 4 * 2) if draft else (tl.w, tl.h)
    Compositor(tl, W, H).close()                            # validate everything before the long part
    sound, landed, _ = mix(tl)
    for w in dict.fromkeys(tl.warnings):
        log("  warning: " + w)
    a, b = (0, tl.frames) if not span else (int(span[0] * tl.fps), min(int(span[1] * tl.fps), tl.frames))
    if b <= a:
        raise AveError("That range is outside the video")
    k = max(1, min((os.cpu_count() or 2) - 1, 6, (b - a) // 60 or 1))
    cuts = np.linspace(a, b, k + 1).astype(int)
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as td:
        jobs = [(plan, str(folder), W, H, int(cuts[i]), int(cuts[i + 1]), f"{td}/{i:02d}.mp4", draft) for i in range(k)]
        if k == 1:
            _chunk(*jobs[0])
        else:
            import multiprocessing as mp
            with ProcessPoolExecutor(k, mp_context=mp.get_context("spawn")) as ex:
                for r in [ex.submit(_chunk, *j) for j in jobs]:
                    r.result()
        Path(td, "list.txt").write_text("".join(f"file '{i:02d}.mp4'\n" for i in range(k)))
        audio.save(f"{td}/mix.wav", sound[int(a / tl.fps * audio.SR):int(b / tl.fps * audio.SR)])
        tmp = Path(td, "final.mp4")
        run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", 0, "-i", f"{td}/list.txt", "-i", f"{td}/mix.wav", "-map", "0:v", "-map", "1:a",
             "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", tmp])
        shutil.move(tmp, out)
    return tl, landed
