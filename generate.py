"""
Jacob Soleil
Final project for CST 407
Due 12/11/2026

Command-line interface for map generation

example inputs:
    python generate.py "dense forest with a river and a stone bridge" --ratio 16:9 --seed 7
    python generate.py "crowded tavern" --ratio 1:1 --px 64 --coords
"""
import argparse
from battlemap.pipeline import generate_map, save_outputs, Models


def main():
    ap = argparse.ArgumentParser(description="Generate a grid-aligned TTRPG battlemap from a text description.")
    ap.add_argument("prompt", help="what the map should show, e.g. 'ruined temple beside a river'")
    ap.add_argument("--ratio", default="4:3", help="image aspect ratio, e.g. 16:9, 4:3, 1:1, 3:2, 21:9 (default 4:3)")
    ap.add_argument("--seed", type=int, default=0, help="same prompt+ratio+seed => identical map")
    ap.add_argument("--size", type=int, default=40, help="approximate number of squares along the long side (default 40)")
    ap.add_argument("--px", type=int, default=48, help="pixels per grid square (default 48)")
    ap.add_argument("--temperature", type=float, default=1.0, help="tile-model randomness; lower = more uniform")
    ap.add_argument("--setting", default=None, help="override the detected setting (e.g. dungeon)")
    ap.add_argument("--coords", action="store_true", help="print column letters / row numbers on the edge squares")
    ap.add_argument("--out", default="output", help="output directory")
    a = ap.parse_args()
    if not a.prompt.strip():
        ap.error("prompt must not be empty")
    r = generate_map(a.prompt, a.ratio, a.seed, Models.load(), a.size, a.px, a.temperature, a.setting, a.coords)
    png, js = save_outputs(r, a.prompt, a.out, a.seed)
    for w in r["parse_info"]["warnings"]:
        print("note:", w)
    cols, rows = r["grid"]
    print(f"setting={r['spec'].setting}  features={r['spec'].active_flags() or 'none'}  grid={cols}x{rows}  "
          f"image={r['image'].size[0]}x{r['image'].size[1]}  ({r['seconds']:.2f}s)")
    print(r["description"])
    print("wrote", png, "and", js)


if __name__ == "__main__":
    main()
