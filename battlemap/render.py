"""
Jacob Soleil
Final project for CST 407
Due 12/11/2026

Renderer: fine-tile map -> top-down PNG with an exact 1-square = `px` pixel grid.

Everything is drawn procedurally with NumPy + Pillow (no external art), so there are no asset-licence
questions.  Image size is exactly (cols*px, rows*px), so the requested aspect ratio is preserved exactly.
"""
from __future__ import annotations
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo

from .tiles import T
from .designer import value_noise
from .repair import GROUND, _DEFAULT_GROUND

BASE = {
    T.GRASS: (88, 140, 66), T.DIRT: (140, 110, 78), T.SAND: (222, 201, 144), T.SNOW: (236, 242, 248),
    T.STONE: (130, 130, 136), T.WOOD: (151, 106, 64), T.COBBLE: (142, 138, 130), T.WATER: (78, 140, 198),
    T.DEEP: (40, 88, 152), T.LAVA: (226, 92, 24), T.BRIDGE: (152, 110, 66), T.WALL: (96, 92, 98),
}
OBJECTS = {T.TREE, T.BUSH, T.BOULDER, T.CRATE, T.PILLAR}
ROCK = np.array((38, 36, 42), float)


def _ground_layer(fine, setting):
    """Ground tile drawn underneath objects, bridges and doors."""
    h, w = fine.shape
    g = fine.astype(int).copy()
    default = int(_DEFAULT_GROUND.get(setting, T.GRASS))
    gset = [int(x) for x in GROUND]
    for y in range(h):
        for x in range(w):
            t = g[y, x]
            if t in {int(o) for o in OBJECTS} or t == int(T.DOOR):
                win = fine[max(0, y - 2):y + 3, max(0, x - 2):x + 3].ravel()
                best, n = default, 0
                for gg in gset:
                    c = int((win == gg).sum())
                    if c > n:
                        best, n = gg, c
                g[y, x] = best if t != int(T.DOOR) else int(T.WOOD) if setting in ("tavern", "village") else int(T.STONE)
            elif t == int(T.BRIDGE):
                g[y, x] = int(T.WATER)
    return g


def render(fine: np.ndarray, setting: str = "plains", px: int = 48, seed: int = 0, coords: bool = False,
           metadata: dict | None = None) -> Image.Image:
    if not 12 <= px <= 160:
        raise ValueError('px (pixels per square) must be between 12 and 160')
    rng = np.random.default_rng(seed)
    h, w = fine.shape
    H, W = h * px, w * px
    ground = _ground_layer(fine, setting)
    color = np.zeros((h, w, 3), float)
    for t, c in BASE.items():
        color[ground == int(t)] = c
    is_wall = fine == int(T.WALL)
    # solid rock = wall cells with no non-wall 8-neighbour
    pad = np.pad(~is_wall, 1, constant_values=False)
    near_open = np.zeros_like(is_wall)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            near_open |= pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    solid = is_wall & ~near_open
    color[solid] = ROCK
    img = np.repeat(np.repeat(color, px, 0), px, 1)
    # seamless image-wide noise for natural colour variation
    n = 0.6 * value_noise(H, W, max(6, px // 3), rng) + 0.4 * value_noise(H, W, max(3, px // 8), rng)
    amp = np.repeat(np.repeat(np.where(np.isin(ground, [int(T.WATER), int(T.DEEP), int(T.LAVA)]), 26, 20)[:, :, None], px, 0), px, 1)
    img = np.clip(img + (n[:, :, None] - 0.5) * amp * 2, 0, 255)

    # wall shadows cast onto neighbouring floor (light from the north-west)
    shade = np.zeros((H, W))
    ss = max(2, px // 4)
    for y in range(h):
        for x in range(w):
            if is_wall[y, x] or fine[y, x] in (int(T.WATER), int(T.DEEP), int(T.LAVA)):
                continue
            if y > 0 and is_wall[y - 1, x]:
                shade[y * px:y * px + ss, x * px:(x + 1) * px] = np.maximum(shade[y * px:y * px + ss, x * px:(x + 1) * px], 0.32)
            if x > 0 and is_wall[y, x - 1]:
                shade[y * px:(y + 1) * px, x * px:x * px + ss] = np.maximum(shade[y * px:(y + 1) * px, x * px:x * px + ss], 0.25)
    img = img * (1 - shade[:, :, None])

    base = Image.fromarray(img.astype(np.uint8), "RGB").convert("RGBA")
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    r = lambda a, b: float(rng.uniform(min(a, b), max(a, b)))

    def tile_box(y, x):
        return x * px, y * px, (x + 1) * px, (y + 1) * px

    # ---- ground texture details
    for y in range(h):
        for x in range(w):
            g, t = int(ground[y, x]), int(fine[y, x])
            x0, y0, x1, y1 = tile_box(y, x)
            if g == int(T.GRASS):
                for _ in range(7):
                    bx, by = r(x0 + 2, x1 - 2), r(y0 + 4, y1 - 1)
                    d.line([bx, by, bx + r(-2, 2), by - r(3, 6)], fill=(60, 110, 48, 150) if rng.random() < .5 else (120, 170, 88, 130), width=1)
            elif g == int(T.SAND):
                for _ in range(2):
                    sy = r(y0 + 8, y1 - 8); sx = r(x0 + 4, x1 - 20)
                    d.arc([sx, sy, sx + px * .5, sy + 6], 200, 340, fill=(190, 166, 110, 150))
            elif g == int(T.SNOW):
                for _ in range(5):
                    sx, sy = r(x0 + 2, x1 - 2), r(y0 + 2, y1 - 2)
                    d.point([sx, sy], fill=(175, 200, 225, 200))
            elif g == int(T.STONE):
                d.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(78, 78, 86, 120))
                if (x + y) % 2 == 0:
                    d.line([x0 + px // 2, y0, x0 + px // 2, y1], fill=(78, 78, 86, 90))
                else:
                    d.line([x0, y0 + px // 2, x1, y0 + px // 2], fill=(78, 78, 86, 90))
            elif g == int(T.WOOD):
                for k in range(1, 4):
                    yy = y0 + k * px // 4
                    d.line([x0, yy, x1, yy], fill=(100, 66, 36, 150), width=1)
                for k in range(4):
                    sx = x0 + r(4, px - 4)
                    d.line([sx, y0 + k * px // 4, sx, y0 + (k + 1) * px // 4], fill=(100, 66, 36, 110))
            elif g == int(T.COBBLE):
                for _ in range(9):
                    cx, cy = r(x0 + 4, x1 - 4), r(y0 + 4, y1 - 4); rr = r(3.5, 6)
                    d.ellipse([cx - rr, cy - rr * .8, cx + rr, cy + rr * .8], fill=(160 + int(r(-12, 12)),) * 3 + (150,), outline=(96, 92, 86, 170))
            elif g == int(T.DIRT):
                for _ in range(4):
                    cx, cy = r(x0 + 3, x1 - 3), r(y0 + 3, y1 - 3)
                    d.ellipse([cx - 1.5, cy - 1, cx + 1.5, cy + 1], fill=(104, 80, 54, 150))
            elif g in (int(T.WATER), int(T.DEEP)):
                for _ in range(2):
                    sy = r(y0 + 8, y1 - 8); sx = r(x0 + 4, x1 - 22)
                    d.arc([sx, sy, sx + px * .45, sy + 7], 190, 350, fill=(220, 240, 255, 130 if g == int(T.WATER) else 80), width=1)
            elif g == int(T.LAVA):
                for _ in range(2):
                    d.line([r(x0, x1), r(y0, y1), r(x0, x1), r(y0, y1)], fill=(255, 220, 90, 190), width=2)
            if t == int(T.LAVA):
                for _ in range(2):
                    d.line([r(x0, x1), r(y0, y1), r(x0, x1), r(y0, y1)], fill=(255, 225, 100, 200), width=2)
                for _ in range(3):
                    cx, cy = r(x0 + 4, x1 - 4), r(y0 + 4, y1 - 4)
                    d.ellipse([cx - 4, cy - 3, cx + 4, cy + 3], fill=(120, 40, 10, 140))

    # ---- shoreline foam where water meets land
    wat = np.isin(fine, [int(T.WATER), int(T.DEEP), int(T.LAVA), int(T.BRIDGE)])
    for y in range(h):
        for x in range(w):
            if fine[y, x] in (int(T.WATER), int(T.DEEP)):
                x0, y0, x1, y1 = tile_box(y, x)
                col = (235, 245, 255, 150)
                if y > 0 and not wat[y - 1, x]: d.line([x0, y0 + 1, x1, y0 + 1], fill=col, width=2)
                if y < h - 1 and not wat[y + 1, x]: d.line([x0, y1 - 2, x1, y1 - 2], fill=col, width=2)
                if x > 0 and not wat[y, x - 1]: d.line([x0 + 1, y0, x0 + 1, y1], fill=col, width=2)
                if x < w - 1 and not wat[y, x + 1]: d.line([x1 - 2, y0, x1 - 2, y1], fill=col, width=2)

    # ---- walls
    for y in range(h):
        for x in range(w):
            if fine[y, x] == int(T.WALL) and not solid[y, x]:
                x0, y0, x1, y1 = tile_box(y, x)
                d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(112, 108, 116, 255), outline=(60, 57, 64, 255))
                for k in range(1, 3):
                    yy = y0 + k * px // 3
                    d.line([x0, yy, x1, yy], fill=(70, 66, 74, 255))
                    off = (px // 2) if k % 2 else px // 4
                    d.line([x0 + off, yy - px // 3, x0 + off, yy], fill=(70, 66, 74, 255))
                d.line([x0 + 1, y0 + 1, x1 - 2, y0 + 1], fill=(150, 146, 154, 255))

    # ---- doors, bridges
    for y in range(h):
        for x in range(w):
            t = int(fine[y, x])
            x0, y0, x1, y1 = tile_box(y, x)
            if t == int(T.DOOR):
                horiz_wall = (x > 0 and fine[y, x - 1] == int(T.WALL)) or (x < w - 1 and fine[y, x + 1] == int(T.WALL))
                m = px // 6
                if horiz_wall:
                    box = [x0, y0 + m * 1.6, x1, y1 - m * 1.6]
                else:
                    box = [x0 + m * 1.6, y0, x1 - m * 1.6, y1]
                d.rectangle(box, fill=(120, 76, 40, 255), outline=(60, 36, 18, 255), width=2)
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                d.line([cx - 3, cy, cx + 3, cy] if not horiz_wall else [cx, cy - 3, cx, cy + 3], fill=(40, 24, 12, 255), width=1)
                d.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(210, 180, 70, 255))
            elif t == int(T.BRIDGE):
                ns = (y > 0 and fine[y - 1, x] in (int(T.WATER), int(T.DEEP), int(T.LAVA))) or \
                     (y < h - 1 and fine[y + 1, x] in (int(T.WATER), int(T.DEEP), int(T.LAVA)))
                d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=(158, 112, 66, 255))
                if ns:
                    for k in range(1, 5):
                        d.line([x0, y0 + k * px // 5, x1, y0 + k * px // 5], fill=(98, 66, 36, 255), width=2)
                    d.line([x0 + 1, y0, x0 + 1, y1], fill=(70, 46, 26, 255), width=3)
                    d.line([x1 - 2, y0, x1 - 2, y1], fill=(70, 46, 26, 255), width=3)
                else:
                    for k in range(1, 5):
                        d.line([x0 + k * px // 5, y0, x0 + k * px // 5, y1], fill=(98, 66, 36, 255), width=2)
                    d.line([x0, y0 + 1, x1, y0 + 1], fill=(70, 46, 26, 255), width=3)
                    d.line([x0, y1 - 2, x1, y1 - 2], fill=(70, 46, 26, 255), width=3)

    # ---- objects (shadow first, then body)
    for y in range(h):
        for x in range(w):
            t = int(fine[y, x])
            if t not in {int(o) for o in OBJECTS}:
                continue
            x0, y0, x1, y1 = tile_box(y, x)
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            if t == int(T.TREE):
                rr = px * r(0.50, 0.62)
                d.ellipse([cx - rr + 4, cy - rr + 6, cx + rr + 4, cy + rr + 6], fill=(0, 0, 0, 70))
                for k, col in enumerate([(38, 92, 44), (52, 118, 56), (74, 146, 70)]):
                    q = rr * (1 - 0.22 * k)
                    ox, oy = r(-2, 2) - k * 2, r(-2, 2) - k * 2
                    d.ellipse([cx - q + ox, cy - q + oy, cx + q + ox, cy + q + oy], fill=col + (255,), outline=(28, 70, 34, 255) if k == 0 else None)
            elif t == int(T.BUSH):
                rr = px * r(0.30, 0.38)
                d.ellipse([cx - rr + 2, cy - rr + 3, cx + rr + 2, cy + rr + 3], fill=(0, 0, 0, 60))
                d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(66, 128, 56, 255), outline=(36, 84, 36, 255))
                d.ellipse([cx - rr * .5 - 2, cy - rr * .5 - 2, cx + rr * .3, cy + rr * .3], fill=(96, 158, 78, 255))
            elif t == int(T.BOULDER):
                rx, ry = px * r(0.30, 0.42), px * r(0.26, 0.36)
                d.ellipse([cx - rx + 3, cy - ry + 4, cx + rx + 3, cy + ry + 4], fill=(0, 0, 0, 70))
                d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(128, 126, 124, 255), outline=(70, 68, 66, 255), width=2)
                d.ellipse([cx - rx * .6, cy - ry * .7, cx + rx * .1, cy - ry * .1], fill=(166, 164, 160, 255))
            elif t == int(T.CRATE):
                m = px * 0.16
                d.rectangle([x0 + m + 3, y0 + m + 3, x1 - m + 3, y1 - m + 3], fill=(0, 0, 0, 60))
                d.rectangle([x0 + m, y0 + m, x1 - m, y1 - m], fill=(160, 112, 62, 255), outline=(84, 54, 26, 255), width=2)
                d.line([x0 + m, y0 + m, x1 - m, y1 - m], fill=(100, 66, 34, 255), width=2)
                d.line([x0 + m, y1 - m, x1 - m, y0 + m], fill=(100, 66, 34, 255), width=2)
            elif t == int(T.PILLAR):
                rr = px * 0.32
                d.ellipse([cx - rr + 3, cy - rr + 4, cx + rr + 3, cy + rr + 4], fill=(0, 0, 0, 80))
                d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(150, 150, 158, 255), outline=(70, 70, 78, 255), width=2)
                d.ellipse([cx - rr * .55, cy - rr * .55, cx + rr * .55, cy + rr * .55], fill=(184, 184, 190, 255), outline=(110, 110, 118, 255))

    # ---- grid
    gl = (0, 0, 0, 70)
    for x in range(w + 1):
        d.line([min(x * px, W - 1), 0, min(x * px, W - 1), H], fill=gl, width=1)
    for y in range(h + 1):
        d.line([0, min(y * px, H - 1), W, min(y * px, H - 1)], fill=gl, width=1)
    if coords:
        try:
            font = ImageFont.load_default(size=max(9, px // 4))
        except TypeError:
            font = ImageFont.load_default()
        for x in range(w):
            d.text((x * px + 3, 2), _col_label(x), fill=(255, 255, 255, 230), font=font, stroke_width=1, stroke_fill=(0, 0, 0, 255))
        for y in range(1, h):
            d.text((3, y * px + 2), str(y + 1), fill=(255, 255, 255, 230), font=font, stroke_width=1, stroke_fill=(0, 0, 0, 255))
    out = Image.alpha_composite(base, ov).convert("RGB")
    return out


def _col_label(i):
    s = ""
    i += 1
    while i:
        i, rem = divmod(i - 1, 26)
        s = chr(65 + rem) + s
    return s


def save_png(img: Image.Image, path: str, metadata: dict | None = None):
    info = PngInfo()
    info.add_text("Software", "battlemap-ai 1.0")
    info.add_text("AI-generated", "true; procedurally rendered, no third-party art")
    for k, v in (metadata or {}).items():
        info.add_text(str(k), str(v))
    img.save(path, pnginfo=info, dpi=(96, 96))
