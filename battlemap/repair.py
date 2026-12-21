"""
Jacob Soleil
Final project for CST 407
Due 12/11/2026

Constraint-repair stage: guarantee that no walkable area is sealed off by generation artefacts.

A cell is "traversable" if it is not an obstacle (wall, tree, boulder, pillar, crate).  Water and lava
count as traversable on purpose (swimming / crossing them is part of the encounter), so rivers are NOT
bridged unless the user asked for a bridge.  Separate traversable regions are joined with the cheapest
path (Dijkstra) that removes the fewest obstacles; tiny pockets are filled in.
"""
from __future__ import annotations
import heapq
import numpy as np
from scipy import ndimage as ndi

from .tiles import T, OBSTACLE_MASK

GROUND = [T.GRASS, T.DIRT, T.SAND, T.SNOW, T.STONE, T.WOOD, T.COBBLE]
_DEFAULT_GROUND = {"plains": T.GRASS, "forest": T.GRASS, "swamp": T.DIRT, "desert": T.SAND, "tundra": T.SNOW,
                   "volcano": T.DIRT, "village": T.GRASS, "ruins": T.STONE, "cave": T.STONE,
                   "dungeon": T.STONE, "tavern": T.WOOD}
_COST = {T.WALL: 3.0}


def ground_like(fine, y, x, setting):
    """Most common ground tile in the 5x5 neighbourhood (falls back to the setting's default ground)."""
    h, w = fine.shape
    win = fine[max(0, y - 2):y + 3, max(0, x - 2):x + 3].ravel()
    best, n = _DEFAULT_GROUND.get(setting, T.GRASS), 0
    for g in GROUND:
        c = int((win == g).sum())
        if c > n:
            best, n = g, c
    return best


def count_regions(fine):
    return int(ndi.label(~OBSTACLE_MASK[fine.astype(int)])[1])


def repair_connectivity(fine: np.ndarray, setting: str = "plains", min_component: int = 3):
    fine = fine.copy()
    h, w = fine.shape
    ok = ~OBSTACLE_MASK[fine.astype(int)]
    lab, n = ndi.label(ok)
    stats = {"regions_before": int(n), "tiles_changed": 0, "pockets_filled": 0, "paths_carved": 0}
    if n <= 1:
        stats["regions_after"] = int(n)
        return fine, stats
    sizes = ndi.sum(ok, lab, range(1, n + 1))
    # 1. fill tiny pockets
    indoor = setting in ("cave", "dungeon", "tavern")
    for i, sz in enumerate(sizes, start=1):
        if sz < min_component:
            for y, x in zip(*np.nonzero(lab == i)):
                fine[y, x] = T.WALL if indoor else T.BOULDER
                stats["tiles_changed"] += 1
            stats["pockets_filled"] += 1
    # 2. connect remaining regions, smallest first
    for _ in range(60):
        ok = ~OBSTACLE_MASK[fine.astype(int)]
        lab, n = ndi.label(ok)
        if n <= 1:
            break
        sizes = ndi.sum(ok, lab, range(1, n + 1))
        src_id = 1 + int(np.argmin(sizes))
        dist = np.full((h, w), np.inf)
        prev = {}
        pq = []
        for y, x in zip(*np.nonzero(lab == src_id)):
            dist[y, x] = 0.0
            heapq.heappush(pq, (0.0, int(y), int(x)))
        goal = None
        while pq:
            d, y, x = heapq.heappop(pq)
            if d > dist[y, x]:
                continue
            if ok[y, x] and lab[y, x] != src_id:
                goal = (y, x)
                break
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    step = 0.05 if ok[ny, nx] else _COST.get(T(int(fine[ny, nx])), 1.0)
                    if d + step < dist[ny, nx]:
                        dist[ny, nx] = d + step
                        prev[(ny, nx)] = (y, x)
                        heapq.heappush(pq, (d + step, ny, nx))
        if goal is None:
            break
        path = []
        cur = goal
        while cur in prev:
            cur = prev[cur]
            path.append(cur)
        for (y, x) in path:
            if ok[y, x]:
                continue
            old = T(int(fine[y, x]))
            if old == T.WALL and setting != "cave":
                horiz = (x > 0 and x < w - 1 and ok[y, x - 1] and ok[y, x + 1])
                vert = (y > 0 and y < h - 1 and ok[y - 1, x] and ok[y + 1, x])
                fine[y, x] = T.DOOR if (horiz or vert) else ground_like(fine, y, x, setting)
            else:
                fine[y, x] = ground_like(fine, y, x, setting)
            stats["tiles_changed"] += 1
        stats["paths_carved"] += 1
    stats["regions_after"] = count_regions(fine)
    return fine, stats
