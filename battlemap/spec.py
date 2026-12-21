"""
Jacob Soleil
Final project for CST 407
Due 12/11/2026

Scene specification (what the user asked for) and aspect-ratio -> grid maths.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from fractions import Fraction
import re
import numpy as np

SETTINGS = ["plains", "forest", "swamp", "desert", "tundra", "volcano",
            "cave", "dungeon", "tavern", "village", "ruins"]
FLAGS = ["river", "lake", "road", "bridge", "building", "clutter", "dense", "sparse"]
INDOOR = {"cave", "dungeon", "tavern"}

_ALL = {"river", "lake", "road", "bridge", "building", "clutter", "dense", "sparse"}
_RELEVANT = {s: set(_ALL) for s in SETTINGS}
_RELEVANT["cave"] = {"river", "lake", "bridge", "clutter", "dense", "sparse"}
_RELEVANT["dungeon"] = {"river", "lake", "bridge", "clutter", "dense", "sparse"}
_RELEVANT["tavern"] = {"clutter", "dense", "sparse"}


@dataclass
class SceneSpec:
    setting: str = "plains"
    flags: dict = field(default_factory=lambda: {f: False for f in FLAGS})
    cols: int = 40
    rows: int = 30
    seed: int = 0

    def resolve(self) -> "SceneSpec":
        """Apply consistency rules; returns a new spec (the original is untouched)."""
        fl = {f: bool(self.flags.get(f, False)) for f in FLAGS}
        if fl["bridge"]:
            fl["river"] = True                       # a bridge needs something to cross
        if fl["dense"] and fl["sparse"]:
            fl["dense"] = fl["sparse"] = False       # contradictory -> neutral
        for f in FLAGS:
            if f not in _RELEVANT[self.setting]:
                fl[f] = False
        return SceneSpec(self.setting, fl, self.cols, self.rows, self.seed)

    def condition_vector(self) -> np.ndarray:
        v = np.zeros(len(SETTINGS) + len(FLAGS), dtype=np.float32)
        v[SETTINGS.index(self.setting)] = 1.0
        for i, f in enumerate(FLAGS):
            v[len(SETTINGS) + i] = 1.0 if self.flags.get(f, False) else 0.0
        return v

    def active_flags(self):
        return [f for f in FLAGS if self.flags.get(f, False)]


_RATIO_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[:/xX]\s*(\d+(?:\.\d+)?)\s*$")


def parse_ratio(text) -> Fraction:
    """'16:9', '16x9', '16/9', '1.5' -> exact Fraction (width / height)."""
    text = str(text).strip()
    m = _RATIO_RE.match(text)
    if m:
        w, h = Fraction(m.group(1)), Fraction(m.group(2))
    else:
        try:
            w, h = Fraction(text), Fraction(1)
        except (ValueError, ZeroDivisionError):
            raise ValueError(f"Cannot understand aspect ratio {text!r}; use e.g. 16:9, 4x3 or 1.5")
    if w <= 0 or h <= 0:
        raise ValueError("Aspect ratio parts must be positive")
    r = w / h
    if r > 6 or r < Fraction(1, 6):
        raise ValueError("Aspect ratio is too extreme (allowed between 1:6 and 6:1)")
    return r


def grid_dims(ratio, target_long: int = 40, max_cells_per_side: int = 120):
    """Choose (cols, rows) whose ratio is EXACTLY `ratio`, long side close to `target_long`.

    The ratio is reduced to lowest terms a:b and scaled by an integer k, so
    cols = a*k, rows = b*k and cols/rows == ratio with no rounding error.
    """
    if not isinstance(ratio, Fraction):
        ratio = parse_ratio(ratio)
    ratio = ratio.limit_denominator(40)          # float-ish inputs like 1.7778 -> 16/9
    a, b = ratio.numerator, ratio.denominator
    k = max(1, round(target_long / max(a, b)))
    cols, rows = a * k, b * k
    if max(cols, rows) > max_cells_per_side:
        raise ValueError(f"Ratio {a}:{b} needs a {cols}x{rows} grid, above the {max_cells_per_side}-square limit")
    if min(cols, rows) < 6:
        raise ValueError(f"Ratio {a}:{b} gives a grid with a side shorter than 6 squares; pick a larger target size")
    return cols, rows
