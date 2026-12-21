"""
Jacob Soleil
Final project for CST 407
Due 12/11/2026

Procedural "designer": layout planner + hand-written decoration rules.

Two roles in the project:
  1. make_layout()  - the symbolic LAYOUT PLANNER used at generation time.  It places the
     large structures (rivers, lakes, roads, buildings, dungeon rooms, caves) that a small
     local neural model cannot plan globally.
  2. decorate()     - a rule-based artist that paints fine tiles on a layout.  It is used ONLY
     to synthesise the training corpus (the project has no licensed hand-made map dataset);
     at generation time the learned model in model.py replaces it.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi

from .spec import SceneSpec, SETTINGS, FLAGS, INDOOR
from .tiles import T, C


# ----------------------------------------------------------------------------- noise helpers
def value_noise(h, w, cell, rng):
    """Smooth 2-D value noise in [0,1]; `cell` is the feature size in tiles."""
    gh, gw = h // cell + 3, w // cell + 3
    g = rng.random((gh, gw))
    ys, xs = np.arange(h) / cell, np.arange(w) / cell
    y0, x0 = ys.astype(int), xs.astype(int)
    fy, fx = ys - y0, xs - x0
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a, b = g[y0][:, x0], g[y0][:, x0 + 1]
    c, d = g[y0 + 1][:, x0], g[y0 + 1][:, x0 + 1]
    top, bot = a * (1 - fx) + b * fx, c * (1 - fx) + d * fx
    return top * (1 - fy[:, None]) + bot * fy[:, None]


def meander(n, lo, hi, rng, step=7):
    """1-D smooth random curve of length n staying inside [lo, hi]."""
    k = max(3, n // step + 2)
    ctrl = rng.uniform(lo, hi, k)
    xs = np.linspace(0, k - 1, n)
    return np.interp(xs, np.arange(k), ctrl)


def _grid_xy(h, w):
    return np.mgrid[0:h, 0:w]


# ----------------------------------------------------------------------------- layout primitives
def _carve_band(coarse, cls, rng, vertical, width_lo, width_hi, margin=0.2, only_on=None):
    """Draw a meandering band of class `cls` across the whole map."""
    h, w = coarse.shape
    n_long = h if vertical else w
    n_short = w if vertical else h
    centre = meander(n_long, n_short * margin, n_short * (1 - margin), rng)
    width = meander(n_long, width_lo, width_hi, rng, step=9)
    mask = np.zeros_like(coarse, dtype=bool)
    for i in range(n_long):
        lo = int(np.floor(centre[i] - width[i] / 2 + 0.5))
        hi = int(np.ceil(centre[i] + width[i] / 2 - 0.5))
        lo, hi = max(lo, 0), min(hi, n_short - 1)
        if vertical:
            mask[i, lo:hi + 1] = True
        else:
            mask[lo:hi + 1, i] = True
    if only_on is not None:
        mask &= only_on
    coarse[mask] = cls
    return mask


def _blob(h, w, rng, rx_frac=(0.10, 0.22), ry_frac=(0.10, 0.22), margin=3):
    margin = max(0, min(margin, h // 4 - 1, w // 4 - 1))
    cy = rng.uniform(margin + 2, h - margin - 2)
    cx = rng.uniform(margin + 2, w - margin - 2)
    ry = max(2.0, rng.uniform(*ry_frac) * h)
    rx = max(2.0, rng.uniform(*rx_frac) * w)
    yy, xx = _grid_xy(h, w)
    wob = (value_noise(h, w, 4, rng) - 0.5) * 0.8
    return (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) < (1.0 + wob)


def _place_rect(coarse, rng, wlo, whi, hlo, hhi, tries=60, margin=2, free_cls=(C.OPEN,)):
    h, w = coarse.shape
    for _ in range(tries):
        bw, bh = int(rng.integers(wlo, whi + 1)), int(rng.integers(hlo, hhi + 1))
        if bw + 2 * margin >= w or bh + 2 * margin >= h:
            continue
        x0, y0 = int(rng.integers(margin, w - bw - margin + 1)), int(rng.integers(margin, h - bh - margin + 1))
        region = coarse[max(0, y0 - 1):y0 + bh + 1, max(0, x0 - 1):x0 + bw + 1]
        if np.isin(region, [int(c) for c in free_cls]).all():
            return x0, y0, bw, bh
    return None


def _building(coarse, rect, rng, ruined=False):
    x0, y0, bw, bh = rect
    coarse[y0:y0 + bh, x0:x0 + bw] = C.WALL
    coarse[y0 + 1:y0 + bh - 1, x0 + 1:x0 + bw - 1] = C.FLOOR
    side = rng.integers(0, 4)           # 0 N, 1 S, 2 W, 3 E
    if side in (0, 1):
        dx = int(rng.integers(x0 + 1, x0 + bw - 1)); dy = y0 if side == 0 else y0 + bh - 1
    else:
        dy = int(rng.integers(y0 + 1, y0 + bh - 1)); dx = x0 if side == 2 else x0 + bw - 1
    coarse[dy, dx] = C.DOOR
    if ruined:                          # knock holes in the wall and floor
        ring = np.zeros(coarse.shape, bool)
        ring[y0:y0 + bh, x0:x0 + bw] = True
        ring[y0 + 1:y0 + bh - 1, x0 + 1:x0 + bw - 1] = False
        n = value_noise(*coarse.shape, 3, rng)
        gap = ring & (n > 0.55) & (coarse == C.WALL)
        coarse[gap] = C.OPEN
        inner = np.zeros(coarse.shape, bool)
        inner[y0 + 1:y0 + bh - 1, x0 + 1:x0 + bw - 1] = True
        coarse[inner & (value_noise(*coarse.shape, 3, rng) > 0.72)] = C.OPEN


def _rooms_and_corridors(coarse, spec, rng):
    h, w = coarse.shape
    area = h * w
    n_target = max(4, int(area / 105))
    if spec.flags["dense"]:
        n_target = int(n_target * 1.5)
    if spec.flags["sparse"]:
        n_target = max(2, int(n_target * 0.6))
    rooms = []
    for _ in range(n_target * 40):
        if len(rooms) >= n_target:
            break
        rw, rh = int(rng.integers(4, 11)), int(rng.integers(4, 9))
        if rw + 4 >= w or rh + 4 >= h:
            continue
        x0, y0 = int(rng.integers(2, w - rw - 1)), int(rng.integers(2, h - rh - 1))
        if all(x0 > ox + ow + 2 or x0 + rw + 2 < ox or y0 > oy + oh + 2 or y0 + rh + 2 < oy for ox, oy, ow, oh in rooms):
            rooms.append((x0, y0, rw, rh))
    if len(rooms) < 2:
        rooms = [(2, 2, 5, 5), (w - 8, h - 8, 5, 5)]
    floor = np.zeros((h, w), bool)
    for x0, y0, rw, rh in rooms:
        floor[y0:y0 + rh, x0:x0 + rw] = True
    order = sorted(range(len(rooms)), key=lambda i: rooms[i][0])
    centres = [(rooms[i][0] + rooms[i][2] // 2, rooms[i][1] + rooms[i][3] // 2) for i in order]
    for (xa, ya), (xb, yb) in zip(centres[:-1], centres[1:]):
        cw = int(rng.choice([1, 2, 2]))
        if rng.random() < 0.5:
            floor[ya:ya + cw, min(xa, xb):max(xa, xb) + cw] = True
            floor[min(ya, yb):max(ya, yb) + cw, xb:xb + cw] = True
        else:
            floor[min(ya, yb):max(ya, yb) + cw, xa:xa + cw] = True
            floor[yb:yb + cw, min(xa, xb):max(xa, xb) + cw] = True
    floor[0, :] = floor[-1, :] = floor[:, 0] = floor[:, -1] = False
    coarse[:] = C.WALL
    coarse[floor] = C.FLOOR
    for x0, y0, rw, rh in rooms:                      # doors where corridors pierce room borders
        ring = np.zeros((h, w), bool)
        ring[max(0, y0 - 1):y0 + rh + 1, max(0, x0 - 1):x0 + rw + 1] = True
        ring[y0:y0 + rh, x0:x0 + rw] = False
        door = ring & floor
        # only the straight edges (not corners), skip if neighbours are also doors in a 3-wide gap
        yy, xx = np.nonzero(door)
        for y, x in zip(yy, xx):
            if (y in (y0 - 1, y0 + rh) and x0 <= x < x0 + rw) or (x in (x0 - 1, x0 + rw) and y0 <= y < y0 + rh):
                if rng.random() < 0.8:
                    coarse[y, x] = C.DOOR
    return rooms


def _cave(coarse, rng, fill=0.46, iters=5):
    h, w = coarse.shape
    wall = rng.random((h, w)) < fill
    wall[0, :] = wall[-1, :] = wall[:, 0] = wall[:, -1] = True
    for _ in range(iters):
        n = ndi.convolve(wall.astype(int), np.ones((3, 3), int), mode="constant", cval=1) - wall
        wall = np.where(wall, n >= 4, n >= 5)
        wall[0, :] = wall[-1, :] = wall[:, 0] = wall[:, -1] = True
    lab, n = ndi.label(~wall)
    if n == 0:
        return _cave(coarse, rng, fill - 0.05, iters)
    sizes = ndi.sum(~wall, lab, range(1, n + 1))
    keep = lab == (1 + int(np.argmax(sizes)))
    if keep.sum() < 0.25 * h * w and fill > 0.3:
        return _cave(coarse, rng, fill - 0.04, iters)
    coarse[:] = C.WALL
    coarse[keep] = C.FLOOR


def _add_bridge_strip(coarse, rng, vertical_river, liquid=C.WATER):
    """Put a 2-wide BRIDGE across the river at a place where land exists on both sides."""
    h, w = coarse.shape
    water = coarse == liquid
    land = np.isin(coarse, [C.OPEN, C.FLOOR, C.ROAD])
    cand = []
    rng_axis = range(2, (w if vertical_river is False else h) - 3)
    for i in rng_axis:
        line_w = water[:, i] if vertical_river is False else water[i, :]
        line_l = land[:, i] if vertical_river is False else land[i, :]
        idx = np.nonzero(line_w)[0]
        if len(idx) == 0 or len(idx) > 9:
            continue
        lo, hi = idx.min(), idx.max()
        if (hi - lo + 1) == len(idx) and lo > 0 and hi < len(line_w) - 1 and line_l[lo - 1] and line_l[hi + 1]:
            cand.append(i)
    if not cand:
        return
    i = int(rng.choice(cand))
    for j in (i, i + 1):
        if vertical_river is False:
            col = coarse[:, j]; col[col == liquid] = C.BRIDGE
        else:
            row = coarse[j, :]; row[row == liquid] = C.BRIDGE


# ----------------------------------------------------------------------------- layout planner
def make_layout(spec: SceneSpec, rng: np.random.Generator) -> np.ndarray:
    """Return an int8 [rows, cols] array of coarse classes for the resolved `spec`."""
    spec = spec.resolve()
    h, w, s, fl = spec.rows, spec.cols, spec.setting, spec.flags
    coarse = np.full((h, w), C.OPEN, dtype=np.int8)
    liquid = C.HAZARD if s == "volcano" else C.WATER
    river_vertical = bool(rng.integers(0, 2))

    if s == "cave":
        _cave(coarse, rng)
    elif s == "dungeon":
        _rooms_and_corridors(coarse, spec, rng)
    elif s == "tavern":
        x0, y0 = int(rng.integers(1, 3)), int(rng.integers(1, 3))
        bw, bh = w - x0 - int(rng.integers(1, 3)), h - y0 - int(rng.integers(1, 3))
        _building(coarse, (x0, y0, bw, bh), rng)
        coarse[y0 + 1:y0 + bh - 1, x0 + 1:x0 + bw - 1] = C.FLOOR
        for _ in range(int(rng.integers(0, 3))):      # interior partitions
            if bw > 10 and rng.random() < 0.7:
                px = int(rng.integers(x0 + 4, x0 + bw - 4))
                coarse[y0 + 1:y0 + bh - 1, px] = C.WALL
                coarse[int(rng.integers(y0 + 2, y0 + bh - 2)), px] = C.DOOR
        door_ys, door_xs = np.nonzero(coarse == C.DOOR)
        if len(door_ys) == 0:
            coarse[y0 + bh - 1, x0 + bw // 2] = C.DOOR

    if s == "swamp":                                    # swamps always have standing water
        for _ in range(int(rng.integers(3, 7))):
            coarse[_blob(h, w, rng, (0.05, 0.14), (0.05, 0.14)) & (coarse == C.OPEN)] = liquid
    if s == "volcano":                                  # volcanoes always have lava
        for _ in range(int(rng.integers(1, 4))):
            coarse[_blob(h, w, rng, (0.05, 0.12), (0.05, 0.12)) & (coarse == C.OPEN)] = C.HAZARD

    on = None if s in INDOOR else (coarse == C.OPEN) | (coarse == liquid)
    if fl["river"]:
        wlo, whi = (2.0, 3.5) if s != "swamp" else (2.0, 3.0)
        _carve_band(coarse, liquid, rng, river_vertical, wlo, whi, margin=0.25 if s not in INDOOR else 0.3,
                    only_on=None if s in INDOOR else (coarse != C.WALL) & (coarse != C.DOOR) & (coarse != C.FLOOR))
    if fl["lake"]:
        blob = _blob(h, w, rng)
        if s in INDOOR:
            coarse[blob & (coarse == C.FLOOR)] = liquid
        else:
            coarse[blob & (coarse == C.OPEN)] = liquid

    # buildings (outdoor settings only; indoor ones already have walls)
    if s not in INDOOR:
        n_b = 0
        if s == "village":
            n_b = int(rng.integers(3, 7))
        if s == "ruins":
            n_b = int(rng.integers(2, 5))
        if fl["building"]:
            n_b += int(rng.integers(1, 3)) + (1 if fl["dense"] else 0)
        # roads first (so houses can hug them), then buildings, then re-add road over open ground
        road_mask = np.zeros((h, w), bool)
        if fl["road"] or s == "village":
            road_mask |= _carve_band(np.zeros((h, w), np.int8), 1, rng, not river_vertical, 2, 2, margin=0.25)
            if s == "village" and rng.random() < 0.6:
                road_mask |= _carve_band(np.zeros((h, w), np.int8), 1, rng, river_vertical, 2, 2, margin=0.25)
        tmp = coarse.copy()
        tmp[road_mask & (coarse == C.OPEN)] = C.ROAD
        for _ in range(n_b):
            rect = _place_rect(tmp, rng, 5, 9, 4, 7)
            if rect is None:
                continue
            _building(tmp, rect, rng, ruined=(s == "ruins" and rng.random() < 0.8))
        coarse = tmp
        # road over water becomes a bridge only if requested
        over_liquid = road_mask & (coarse == liquid)
        if fl["bridge"] and over_liquid.any():
            coarse[over_liquid] = C.BRIDGE
        if fl["bridge"] and not (coarse == C.BRIDGE).any():
            _add_bridge_strip(coarse, rng, river_vertical, liquid)
    else:
        if fl["bridge"]:
            _add_bridge_strip(coarse, rng, river_vertical, liquid)
    return coarse


# ----------------------------------------------------------------------------- decoration (training-data artist)
def _near(mask, radius):
    if not mask.any():
        return np.full(mask.shape, 99.0)
    return ndi.distance_transform_edt(~mask)


def decorate(coarse: np.ndarray, spec: SceneSpec, rng: np.random.Generator) -> np.ndarray:
    """Rule-based fine-tile painter.  Returns int8 [rows, cols] of fine tile ids."""
    spec = spec.resolve()
    s, fl = spec.setting, spec.flags
    h, w = coarse.shape
    fine = np.zeros((h, w), dtype=np.int8)
    veg = value_noise(h, w, 6, rng)
    det = value_noise(h, w, 3, rng)
    r = rng.random((h, w))
    d_water = _near((coarse == C.WATER) | (coarse == C.HAZARD), 1)
    d_wall = _near(coarse == C.WALL, 1)
    d_road = _near(coarse == C.ROAD, 1)
    d_nonwater = ndi.distance_transform_edt(coarse == C.WATER) if (coarse == C.WATER).any() else np.zeros((h, w))

    # per-map style choices (the model must infer these from context while sampling)
    cobble_road = rng.random() < {"village": 0.85, "ruins": 0.6, "plains": 0.4, "forest": 0.2}.get(s, 0.3)
    floor_wood = rng.random() < (0.9 if s == "tavern" else 0.75)
    veg_shift = -0.12 if fl["dense"] else (0.15 if fl["sparse"] else 0.0)
    clutter = 1.0 if fl["clutter"] else 0.0

    # ---- OPEN ground
    op = coarse == C.OPEN
    base = {"plains": T.GRASS, "forest": T.GRASS, "swamp": T.DIRT, "desert": T.SAND, "tundra": T.SNOW,
            "volcano": T.DIRT, "village": T.GRASS, "ruins": T.GRASS}.get(s, T.GRASS)
    fine[op] = base
    dirt_thr = {"desert": 0.78, "tundra": 0.86, "volcano": 2.0, "swamp": 0.45}.get(s, 0.8)
    fine[op & (det > dirt_thr)] = T.DIRT
    if s == "swamp":
        fine[op & (det > 0.62)] = T.GRASS
    if s == "volcano":
        fine[op & (det > 0.72)] = T.STONE
    if s in ("village",):
        fine[op & (d_road <= 1.5) & (r < 0.5)] = T.DIRT
    if s == "ruins":
        fine[op & (d_wall <= 2.2) & (r < 0.55)] = T.STONE
    shore = op & (d_water <= 1.5) & (s not in ("volcano", "tundra"))
    fine[shore & (r < 0.7)] = T.SAND if s != "swamp" else T.DIRT
    tree_thr = {"forest": 0.40, "swamp": 0.62, "plains": 0.80, "village": 0.78, "ruins": 0.76,
                "tundra": 0.78, "desert": 2.0, "volcano": 2.0}.get(s, 0.8) + veg_shift
    tree_p = {"forest": 0.85, "swamp": 0.5, "plains": 0.45, "village": 0.4, "ruins": 0.4, "tundra": 0.4}.get(s, 0.0)
    tmask = op & (veg > tree_thr) & (r < tree_p) & (fine != T.SAND)
    if s == "desert":                                    # oasis trees
        tmask = op & (d_water <= 3) & (r < 0.35)
    fine[tmask] = T.TREE
    r2 = rng.random((h, w))
    bush_p = {"forest": 0.08, "swamp": 0.15, "plains": 0.035, "village": 0.04, "ruins": 0.05,
              "desert": 0.015, "tundra": 0.01, "volcano": 0.0}.get(s, 0.0) * (1.6 if fl["dense"] else (0.4 if fl["sparse"] else 1.0))
    fine[op & (fine != T.TREE) & (r2 < bush_p)] = T.BUSH
    r3 = rng.random((h, w))
    rock_p = {"volcano": 0.06, "desert": 0.03, "tundra": 0.03, "ruins": 0.04}.get(s, 0.012) + 0.04 * clutter
    rock_cluster = np.where(veg > 0.7, 3.0, 1.0)
    fine[op & (fine != T.TREE) & (r3 < rock_p * rock_cluster)] = T.BOULDER
    r4 = rng.random((h, w))
    fine[op & (fine != T.TREE) & (fine != T.BOULDER) & (d_wall <= 1.5) & (r4 < 0.05 + 0.12 * clutter)] = T.CRATE
    if s == "village":
        fine[op & (fine == T.GRASS) & (d_road <= 2.5) & (r4 > 0.97)] = T.CRATE

    # ---- WATER
    wt = coarse == C.WATER
    deep_thr = 2.6 if s == "swamp" else 1.7
    fine[wt] = np.where(d_nonwater[wt] + 1.2 * (det[wt] - 0.5) > deep_thr, T.DEEP, T.WATER)

    # ---- ROADS
    rd = coarse == C.ROAD
    fine[rd] = T.COBBLE if cobble_road else T.DIRT
    edge = rd & (_near(~rd, 1) <= 1.0)
    if cobble_road:
        fine[edge & (r < 0.3)] = T.DIRT
    else:
        fine[rd & (det > 0.88)] = T.COBBLE

    # ---- FLOORS
    fl_m = coarse == C.FLOOR
    if s in ("dungeon",):
        fine[fl_m] = T.STONE
        fine[fl_m & (det > 0.86)] = T.DIRT
        if rng.random() < 0.25:
            fine[fl_m & (det < 0.12)] = T.WOOD
    elif s == "cave":
        fine[fl_m] = T.STONE
        fine[fl_m & (det > 0.55)] = T.DIRT
        fine[fl_m & (r < 0.025 + 0.04 * clutter)] = T.BOULDER
    elif s == "tavern":
        fine[fl_m] = T.WOOD if floor_wood else T.STONE
    elif s == "ruins":
        fine[fl_m] = T.STONE
        fine[fl_m & (det > 0.62)] = T.GRASS
        fine[fl_m & (det > 0.85)] = T.DIRT
        fine[fl_m & (d_wall <= 1.5) & (r < 0.14)] = T.BOULDER
    else:
        fine[fl_m] = T.WOOD if floor_wood else T.STONE
    rr = rng.random((h, w))
    crate_p = {"tavern": 0.07, "dungeon": 0.03}.get(s, 0.03) + 0.1 * clutter
    crate_p *= 1.5 if fl["dense"] else (0.5 if fl["sparse"] else 1.0)
    fine[fl_m & (d_wall <= 1.5) & (rr < crate_p) & (fine != T.BOULDER)] = T.CRATE
    if s in ("dungeon", "ruins") or (s == "tavern" and rng.random() < 0.5):
        # pillar patterns inside big floor areas
        lab, n = ndi.label(fl_m)
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
            if (y1 - y0 + 1) >= 6 and (x1 - x0 + 1) >= 6 and (s != "ruins" or rng.random() < 0.6):
                mode = rng.choice(["none", "colonnade", "grid"], p=[0.45, 0.3, 0.25])
                step = int(rng.choice([3, 4]))
                if mode == "none":
                    continue
                py = list(range(y0 + 2, y1 - 1, step))
                px = list(range(x0 + 2, x1 - 1, step))
                for y in py:
                    for x in px:
                        if lab[y, x] != i or (mode == "colonnade" and y not in (py[0], py[-1])):
                            continue
                        if fine[y, x] in (T.STONE, T.DIRT, T.WOOD, T.GRASS):
                            fine[y, x] = T.PILLAR

    # ---- fixed classes
    fine[coarse == C.WALL] = T.WALL
    fine[coarse == C.DOOR] = T.DOOR
    fine[coarse == C.BRIDGE] = T.BRIDGE
    fine[coarse == C.HAZARD] = T.LAVA
    return fine


# ----------------------------------------------------------------------------- dataset sampling
RATIOS = [(1, 1), (4, 3), (3, 2), (16, 9), (16, 10), (3, 4), (2, 3), (9, 16), (21, 9)]
_FLAG_P = {"river": 0.30, "lake": 0.20, "road": 0.30, "bridge": 0.10, "building": 0.30,
           "clutter": 0.30, "dense": 0.18, "sparse": 0.18}


def sample_spec(rng: np.random.Generator, size_range=(22, 44)) -> SceneSpec:
    s = SETTINGS[int(rng.integers(0, len(SETTINGS)))]
    a, b = RATIOS[int(rng.integers(0, len(RATIOS)))]
    long_side = int(rng.integers(*size_range))
    k = max(1, round(long_side / max(a, b)))
    cols, rows = a * k, b * k
    flags = {f: bool(rng.random() < p) for f, p in _FLAG_P.items()}
    return SceneSpec(s, flags, cols, rows, int(rng.integers(0, 2**31 - 1))).resolve()


def make_example(spec: SceneSpec, rng: np.random.Generator):
    coarse = make_layout(spec, rng)
    fine = decorate(coarse, spec, rng)
    return coarse, fine
