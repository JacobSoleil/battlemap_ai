"""
Jacob Soleil
Final project for CST 407
Due 12/11/2026

Tile vocabulary shared by every stage of the pipeline.

Two levels of abstraction are used:
  * COARSE classes describe *layout* (where is water, road, wall ...).  The layout
    planner produces them and the learned model never changes them.
  * FINE tiles describe *what is drawn* (grass vs. dirt vs. tree ...).  The learned
    model chooses a fine tile for every coarse cell, restricted to the fine tiles
    that are legal for that coarse class (see ALLOWED).
"""
from enum import IntEnum
import numpy as np


class T(IntEnum):
    GRASS = 0; DIRT = 1; SAND = 2; SNOW = 3; STONE = 4; WOOD = 5; COBBLE = 6
    WATER = 7; DEEP = 8; LAVA = 9; TREE = 10; BUSH = 11; BOULDER = 12
    WALL = 13; DOOR = 14; PILLAR = 15; BRIDGE = 16; CRATE = 17


class C(IntEnum):
    OPEN = 0; WATER = 1; ROAD = 2; FLOOR = 3; WALL = 4; DOOR = 5; BRIDGE = 6; HAZARD = 7


N_TILES = len(T)          # 18
N_COARSE = len(C)         # 8
OUTSIDE_T = N_TILES       # padding index for fine maps
OUTSIDE_C = N_COARSE      # padding index for coarse maps

ALLOWED = {
    C.OPEN:   [T.GRASS, T.DIRT, T.SAND, T.SNOW, T.STONE, T.TREE, T.BUSH, T.BOULDER, T.CRATE],
    C.WATER:  [T.WATER, T.DEEP],
    C.ROAD:   [T.COBBLE, T.DIRT],
    C.FLOOR:  [T.STONE, T.WOOD, T.DIRT, T.GRASS, T.CRATE, T.PILLAR, T.BOULDER],
    C.WALL:   [T.WALL],
    C.DOOR:   [T.DOOR],
    C.BRIDGE: [T.BRIDGE],
    C.HAZARD: [T.LAVA],
}

# boolean mask [coarse class, fine tile] used for masked softmax and constrained sampling
ALLOWED_MASK = np.zeros((N_COARSE, N_TILES), dtype=bool)
for _c, _ts in ALLOWED.items():
    for _t in _ts:
        ALLOWED_MASK[int(_c), int(_t)] = True

# fine tiles that block movement / line of travel (used by the constraint-repair stage)
OBSTACLES = {T.WALL, T.TREE, T.BOULDER, T.PILLAR, T.CRATE}
OBSTACLE_MASK = np.zeros(N_TILES + 1, dtype=bool)
for _t in OBSTACLES:
    OBSTACLE_MASK[int(_t)] = True

TILE_NAMES = {t: t.name.lower() for t in T}
