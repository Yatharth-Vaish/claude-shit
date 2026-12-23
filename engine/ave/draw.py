"""Type and motion: captions, titles, counters. Drawn with Pillow, animated by the compositor."""
import re
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from .util import FONTS, ROOT, files_in

FACES = {"heavy": "poppins/Poppins-ExtraBold.ttf", "bold": "poppins/Poppins-Bold.ttf", "medium": "poppins/Poppins-Medium.ttf",
         "impact": "anton/Anton-Regular.ttf", "serif": "instrumentserif/InstrumentSerif-Regular.ttf",
         "serif-italic": "instrumentserif/InstrumentSerif-Italic.ttf"}


@lru_cache(256)
def font(face, size):
    p = FONTS / FACES[face] if face in FACES else next(
        (f for f in files_in(ROOT / "library", {".ttf", ".otf"}) if f.stem.lower() == face.lower()), FONTS / FACES["heavy"])
    return ImageFont.truetype(str(p), int(size))


def face_for(text, face):
    return "heavy" if re.search(r"[\u0900-\u097F]", text) and face not in ("bold", "medium") else face


def rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def premul(im):
    """PIL RGBA -> (BGR*alpha float32, 1-alpha) ready for fast compositing."""
    a = np.asarray(im, np.float32)
    al = a[..., 3:] / 255
    return a[..., 2::-1] * al, 1 - al


def with_shadow(im, blur, dy, strength=.55):
    al = im.getchannel("A").filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(min(v * strength * 1.5, 255 * strength)))
    sh = Image.new("RGBA", im.size)
    sh.paste(Image.new("RGBA", im.size, (0, 0, 0, 255)), (0, int(dy)), al)
    sh.alpha_composite(im)
    return sh


# ---------- captions ----------

def clean(w, upper):
    w = re.sub(r"^[\"'(\[]+|[\"')\].,;:!।…]+$", "", w) or w
    return w.upper() if upper else w


WEAK = set("a an the of to in on at is are was be it its and or but so if for with from by as that this your you my our their we i "
           "ka ke ki ko se me mein hai ho aur jo".split())


def chunks(words, st, hide):
    """Caption cards that read like phrases. Split each breath so no card strands a lone word or
    ends on 'the'; found by dynamic programming over all splits rather than counting to three."""
    N, room = max(int(st.get("max_words", 3)), 1), st.get("max_words", 3) * 5.5 + 3
    breaths, cur = [], []
    for i, w in enumerate(words):
        if any(a <= w["s"] < b for a, b in hide):
            if cur: breaths.append(cur)
            cur = []
            continue
        cur.append(w)
        nx = words[i + 1] if i + 1 < len(words) else None
        if nx is None or re.search(r"[.!?,;:।…]$", w["w"]) or nx["s"] - w["e"] > .3:
            breaths.append(cur); cur = []
    if cur: breaths.append(cur)
    out = []
    for g in breaths:
        best = [(0, 0)] + [None] * len(g)
        for j in range(1, len(g) + 1):
            for i in range(max(j - N, 0), j):
                c = g[i:j]
                chars = sum(len(q["w"]) + 1 for q in c)
                cost = best[i][0] + 1 + 3 * max(chars - room, 0) / 5
                if len(c) == 1 and len(g) > 1: cost += .4 if len(c[0]["w"]) > 5 else 1.6
                if j < len(g) and re.sub(r"\W", "", c[-1]["w"].lower()) in WEAK: cost += .9
                if c[-1]["e"] - c[0]["s"] < .3 and len(g) > len(c): cost += .8
                if best[j] is None or cost < best[j][0]: best[j] = (cost, i)
        j, parts = len(g), []
        while j: parts.append(g[best[j][1]:j]); j = best[j][1]
        out += parts[::-1]
    cards = []
    for i, c in enumerate(out):
        nxt = out[i + 1][0]["s"] if i + 1 < len(out) else 1e9
        cards.append({"words": c, "s": c[0]["s"], "e": min(nxt, c[-1]["e"] + .35)})
    return cards


def caption(card, active, st, W, H):
    """One caption card with word `active` lit. Returns (image, centre-x, centre-y) in pixels."""
    kind, upper = st.get("style", "pop"), st.get("upper", False)
    face = {"pop": "heavy", "clean": "bold", "serif": "serif"}[kind]
    base = min(W, H) * {"pop": .088, "clean": .046, "serif": .052}[kind] * st.get("size", 1)
    hot = set(st.get("highlight", []))
    toks = [(clean(w["w"], upper), w["id"] in hot) for w in card["words"]]
    maxw = W * (.84 if kind != "clean" else .7)
    while True:
        items = []
        for t, big in toks:
            f = font(face_for(t, face), base * (1.18 if big and kind == "pop" else 1))
            items.append((t, f, f.getlength(t), big))
        sp = base * .27
        lines, cur, x = [], [], 0
        for it in items:
            if cur and x + sp + it[2] > maxw:
                lines.append(cur); cur, x = [], 0
            x += (sp if cur else 0) + it[2]
            cur.append(it)
        lines.append(cur)
        if max(sum(q[2] for q in l) + sp * (len(l) - 1) for l in lines) <= maxw or base < 14:
            break
        base *= .92
    pad = int(base * .8)
    lh = base * (1.12 if kind == "pop" else 1.25)
    im = Image.new("RGBA", (int(maxw) + 2 * pad, int(lh * len(lines)) + 2 * pad))
    d = ImageDraw.Draw(im)
    k = 0
    for li, l in enumerate(lines):
        x = im.width / 2 - (sum(q[2] for q in l) + sp * (len(l) - 1)) / 2
        for t, f, tw, big in l:
            col = st["accent"] if (big or (k == active and kind != "serif")) else st["color"]
            a = 255 if kind != "clean" or k <= active else 165
            sw = int(base * .075) if kind == "pop" else 0
            d.text((x, pad + lh * (li + .5)), t, font=f, fill=rgb(col) + (a,), anchor="lm", stroke_width=sw, stroke_fill=(0, 0, 0, 255))
            x += tw + sp; k += 1
    im = with_shadow(im, base * .12, base * .06, .75 if kind != "pop" else .5)
    return im, W / 2, H * st.get("y", .7)


# ---------- text graphics ----------

def text_card(e, W, H, text=None):
    """style: title | stat | label | lower | serif. Returns (image, cx, cy)."""
    kind, text = e.get("style", "title"), text if text is not None else str(e["text"])
    m = min(W, H)
    col, acc = e.get("color", "#FFFFFF"), e.get("accent", "#FFD60A")
    face, size, y = {"title": ("impact", .2, .13), "stat": ("impact", .3, .16), "label": ("bold", .05, .13),
                     "lower": ("bold", .05, .78), "serif": ("serif", .085, .5)}[kind]
    size *= m * e.get("size", 1)
    if kind == "title": text = text.upper()
    lines = text.split("\n")
    sub = e.get("sub", "")
    F = lambda s: font(face_for(text, e.get("font", face)), s)
    while max(F(size).getlength(l) for l in lines) > W * .88 and size > 12:
        size *= .94
    f, lh = F(size), size * (1.16 if face == "impact" else 1.25)
    sf = font(face_for(sub, "medium"), max(size * (.2 if kind == "stat" else .5), m * .032)) if sub else None
    tw = max([f.getlength(l) for l in lines] + ([sf.getlength(sub)] if sub else []))
    px, py = size * .6, size * .35
    im = Image.new("RGBA", (int(tw + 2 * px) + 8, int(lh * len(lines) + (sf.size * 1.6 if sub else 0) + 2 * py) + 8))
    d = ImageDraw.Draw(im)
    if kind in ("label", "lower"):
        d.rounded_rectangle((4, 4, im.width - 4, im.height - 4), size * (.9 if kind == "label" else .35), fill=rgb(e.get("bg", "#111111")) + (232,))
        if kind == "lower":
            d.rounded_rectangle((4, 4, 4 + size * .16, im.height - 4), size * .08, fill=rgb(acc) + (255,))
    for i, l in enumerate(lines):
        c = acc if kind == "stat" or (kind == "title" and e.get("hot") == i) else col
        d.text((im.width / 2, py + lh * (i + .5) + (size * .07 if face == "bold" else 0)), l, font=f, fill=rgb(c) + (255,), anchor="mm")
    if sub:
        d.text((im.width / 2, py + lh * len(lines) + sf.size * .8), sub, font=sf, fill=rgb(col) + (255,), anchor="mm")
    if kind not in ("label", "lower"):
        im = with_shadow(im, size * .1, size * .04, .6)
    return im, W * e.get("x", .5), H * e.get("y", y)


def counting(e, u):
    """'73%' counts up from 0 as u goes 0..1, keeping its prefix, suffix, commas and decimals."""
    m = re.match(r"^(\D*)([\d,]+(?:\.\d+)?)(.*)$", str(e["text"]), re.S)
    if not m or e.get("count") is False or u >= 1:
        return str(e["text"])
    num = m[2].replace(",", "")
    dec = len(num.split(".")[1]) if "." in num else 0
    return m[1] + (f"{float(num) * (1 - (1 - u) ** 3):{',' if ',' in m[2] else ''}.{dec}f}") + m[3]


# ---------- motion ----------

def out_expo(u): return 1 - 2 ** (-10 * u) if u < 1 else 1.
def out_back(u): return 1 + 2.2 * (u - 1) ** 3 + 1.2 * (u - 1) ** 2


def motion(kind, u, W, H):
    """Entry motion at progress u (0..1): dx, dy, scale, opacity."""
    u = min(max(u, 0), 1)
    k = 1 - out_expo(u)
    o = min(u * 3, 1)
    return {"cut": (0, 0, 1, 1), "fade": (0, 0, 1, u), "pop": (0, 0, max(out_back(u), .01), min(u * 4, 1)),
            "slide_up": (0, k * H * .16, 1, o), "slide_down": (0, -k * H * .16, 1, o),
            "slide_left": (k * W * .35, 0, 1, o), "slide_right": (-k * W * .35, 0, 1, o),
            "rise": (0, k * H, 1, 1), "drop": (0, -k * H, 1, 1)}[kind]


ENTER = {"cut": 0, "fade": .3, "pop": .26, "slide_up": .4, "slide_down": .4, "slide_left": .4, "slide_right": .4, "rise": .5, "drop": .5}
