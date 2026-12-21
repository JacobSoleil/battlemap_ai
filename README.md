# Jacob Soleil
# Final project for CST 407
# Due 12/11/2026

```
pip install -r requirements.txt
python train.py
python generate.py "dense forest with a river and a stone bridge" --ratio 16:9 --seed 7
python evaluate.py
python -m unittest discover -s tests
```
Pre-trained models are already in `models/`

Options: `--ratio` (16:9, 4:3, 1:1, 21:9, 1.5 ...), `--seed`, `--size` (squares on long side), `--px` (pixels/square, 12-160),
`--temperature`, `--setting` (override), `--coords` (A1-style labels), `--out`.
Outputs: `<name>.png` (exact ratio, 1 square = px pixels, prompt/seed in PNG metadata) and `<name>.json` (tile grid + legend + text description for VTT import / screen readers).

## Pipeline
1. `nlp.py` TF-IDF + logistic regression: text -> setting (11 classes) + 8 feature flags (negation aware)
2. `spec.py` ratio -> exact integer grid
3. `designer.py` layout planner (rivers, roads, buildings, dungeon rooms, caves) -> coarse layout
4. `model.py` autoregressive NumPy MLP paints fine tiles inside the legal set for each layout cell
5. `repair.py` guarantees no region is sealed off
6. `render.py` draws the PNG; `pipeline.py` ties it together and writes the description
