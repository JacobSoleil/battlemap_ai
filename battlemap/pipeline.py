"""
Jacob Soleil
Final project for CST 407
Due 12/11/2026

End-to-end pipeline: text + aspect ratio -> map image, grid, description.
"""
from __future__ import annotations
import json
import os
import re
import time
from dataclasses import dataclass
import numpy as np

from .spec import SceneSpec, FLAGS, grid_dims, parse_ratio
from .tiles import T, C, TILE_NAMES
from .designer import make_layout, make_example
from .model import TileModel
from .nlp import PromptParser
from .repair import repair_connectivity
from .render import render, save_png

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models")


@dataclass
class Models:
    parser: PromptParser
    tiles: TileModel

    @staticmethod
    def load(model_dir: str = MODEL_DIR) -> "Models":
        p, t = os.path.join(model_dir, "prompt_parser.joblib"), os.path.join(model_dir, "tile_model.npz")
        if not (os.path.exists(p) and os.path.exists(t)):
            raise FileNotFoundError(f"Trained models not found in {model_dir}. Run:  python train.py")
        return Models(PromptParser.load(p), TileModel.load(t))


def sanitize_for_filename(text: str, limit: int = 40) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (s[:limit].strip("_")) or "map"


def describe(fine: np.ndarray, coarse: np.ndarray, spec: SceneSpec, feet_per_square: int = 5) -> str:
    """Plain-language description of the map (alt text for screen-reader users, and a GM cheat-sheet)."""
    h, w = fine.shape
    n = fine.size
    frac = lambda *ts: sum(int((fine == int(t)).sum()) for t in ts) / n
    parts = [f"A {w} by {h} square battlemap ({w * feet_per_square} by {h * feet_per_square} feet, one square = {feet_per_square} ft). "
             f"Setting: {spec.setting}."]
    feats = []
    if frac(T.WATER, T.DEEP) > 0.02:
        feats.append(f"water covers about {frac(T.WATER, T.DEEP):.0%} of the map (deep water {frac(T.DEEP):.0%}, shallow water is difficult terrain)")
    if frac(T.LAVA) > 0.01:
        feats.append(f"lava covers about {frac(T.LAVA):.0%} and is a hazard")
    nb = int((fine == int(T.BRIDGE)).sum())
    if nb:
        feats.append(f"{nb} bridge squares cross the water")
    nd = int((fine == int(T.DOOR)).sum())
    if nd:
        feats.append(f"{nd} door{'s' if nd != 1 else ''}")
    if frac(T.TREE) > 0.02:
        feats.append(f"trees fill about {frac(T.TREE):.0%} of squares and block movement")
    if frac(T.BOULDER) > 0.01:
        feats.append(f"boulders ({int((fine == int(T.BOULDER)).sum())} squares) block movement")
    if int((fine == int(T.BUSH)).sum()) > 2:
        feats.append("bushes (difficult terrain)")
    if int((fine == int(T.CRATE)).sum()) > 0:
        feats.append(f"{int((fine == int(T.CRATE)).sum())} crates or barrels")
    if int((fine == int(T.PILLAR)).sum()) > 0:
        feats.append(f"{int((fine == int(T.PILLAR)).sum())} pillars")
    if int((coarse == int(C.ROAD)).sum()) > 0:
        feats.append("a road crosses the map")
    if feats:
        parts.append("Features: " + "; ".join(feats) + ".")
    walk = 1 - frac(T.WALL, T.TREE, T.BOULDER, T.PILLAR, T.CRATE, T.DEEP, T.LAVA)
    parts.append(f"About {walk:.0%} of squares can be walked on without swimming or climbing.")
    return " ".join(parts)


def generate_map(prompt: str, ratio="4:3", seed: int = 0, models: Models | None = None, target_long: int = 40,
                 px: int = 48, temperature: float = 1.0, setting: str | None = None, coords: bool = False,
                 use_model: bool = True, repair: bool = True):
    """Run the complete pipeline.  Returns a dict with image, grids, spec, description and diagnostics."""
    t0 = time.time()
    models = models or Models.load()
    cols, rows = grid_dims(parse_ratio(ratio), target_long)
    spec, info = models.parser.parse(prompt, cols, rows, seed)
    if setting:
        from .spec import SETTINGS
        if setting not in SETTINGS:
            raise ValueError(f"Unknown setting {setting!r}; choose from {SETTINGS}")
        spec = SceneSpec(setting, spec.flags, cols, rows, seed).resolve()
    rng = np.random.default_rng(seed)
    coarse = make_layout(spec, rng)
    if use_model:
        fine = models.tiles.sample(coarse, spec, rng, temperature)
    else:
        from .designer import decorate
        fine = decorate(coarse, spec, rng)
    stats = {"regions_before": None, "regions_after": None, "tiles_changed": 0}
    if repair:
        fine, stats = repair_connectivity(fine, spec.setting)
    img = render(fine, spec.setting, px=px, seed=seed, coords=coords)
    desc = describe(fine, coarse, spec)
    return {"image": img, "fine": fine, "coarse": coarse, "spec": spec, "parse_info": info, "repair": stats,
            "description": desc, "grid": (cols, rows), "seconds": time.time() - t0}


def export_json(result: dict, path: str, prompt: str):
    fine = result["fine"]
    legend = {int(t): TILE_NAMES[t] for t in T}
    walkable = {"blocks_movement": ["wall", "tree", "boulder", "pillar", "crate"],
                "difficult_terrain": ["bush", "water"], "hazard": ["lava", "deep"]}
    with open(path, "w") as f:
        json.dump({"prompt": prompt, "setting": result["spec"].setting, "features": result["spec"].active_flags(),
                   "cols": fine.shape[1], "rows": fine.shape[0], "tiles": fine.tolist(), "legend": legend,
                   "movement_rules": walkable, "description": result["description"], "ai_generated": True}, f)


def save_outputs(result: dict, prompt: str, out_dir: str, seed: int, stem: str | None = None):
    os.makedirs(out_dir, exist_ok=True)
    stem = stem or f"{sanitize_for_filename(prompt)}_s{seed}"
    png = os.path.join(out_dir, stem + ".png")
    save_png(result["image"], png, {"prompt": prompt[:500], "seed": seed, "setting": result["spec"].setting,
                                     "features": ",".join(result["spec"].active_flags()), "grid": "{}x{}".format(*result["grid"])})
    js = os.path.join(out_dir, stem + ".json")
    export_json(result, js, prompt)
    return png, js
