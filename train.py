"""
Jacob Soleil
Final project for CST 407
Due 12/11/2026

Train both learned components and write them to ./models.

example inputs:
    python train.py                 # full run (a few minutes on one CPU core)
    python train.py --quick         # tiny run for smoke-testing
"""
import argparse, json, os, time
import numpy as np

from battlemap.designer import sample_spec, make_example
from battlemap.model import TileModel, TileDataset
from battlemap.nlp import PromptParser, synth_dataset

ROOT = os.path.dirname(os.path.abspath(__file__))


def build_maps(n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        spec = sample_spec(rng)
        co, fi = make_example(spec, rng)
        out.append((co, fi, spec))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-maps", type=int, default=2000)
    ap.add_argument("--val-maps", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--prompts", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "models"))
    a = ap.parse_args()
    if a.quick:
        a.train_maps, a.val_maps, a.epochs, a.prompts = 60, 20, 2, 800
    os.makedirs(a.out, exist_ok=True)

    print("== 1/2  prompt parser (TF-IDF + logistic regression)")
    t0 = time.time()
    X, ys, F = synth_dataset(a.prompts, 1000 + a.seed)
    parser = PromptParser().fit(X, ys, F)
    parser.save(os.path.join(a.out, "prompt_parser.joblib"))
    print(f"   trained on {len(X)} synthetic prompts in {time.time() - t0:.1f}s")

    print("== 2/2  tile model (autoregressive MLP, NumPy)")
    t0 = time.time()
    train = TileDataset(build_maps(a.train_maps, 2000 + a.seed))
    val = TileDataset(build_maps(a.val_maps, 3000 + a.seed))
    print(f"   {len(train):,} training tiles from {a.train_maps} maps, {len(val):,} validation tiles ({time.time() - t0:.1f}s to synthesise)")
    model = TileModel(seed=a.seed)
    hist = model.fit(train, val, epochs=a.epochs, seed=a.seed)
    model.save(os.path.join(a.out, "tile_model.npz"))
    with open(os.path.join(a.out, "training_history.json"), "w") as f:
        json.dump(hist, f, indent=1)
    print("done ->", a.out)


if __name__ == "__main__":
    main()
