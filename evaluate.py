"""
Jacob Soleil
Final project for CST 407
Due 12/11/2026

Evaluate every stage and write results/metrics.json plus figures.
"""
import json, os, time
from fractions import Fraction
import numpy as np
from scipy import ndimage as ndi
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from battlemap.spec import SETTINGS, FLAGS, SceneSpec, grid_dims, parse_ratio, _RELEVANT
from battlemap.tiles import T, C, ALLOWED_MASK, N_TILES
from battlemap.designer import make_layout, decorate, make_example
from battlemap.model import TileModel, TileDataset, OFF_F, CENTER
from battlemap.nlp import PromptParser, synth_dataset, preprocess
from battlemap.repair import count_regions, repair_connectivity
from battlemap.pipeline import Models, generate_map
from battlemap.data.handwritten_prompts import P as HAND
from train import build_maps

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)
M = {}


def js(p, q):
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log(a / np.where(b > 0, b, 1)), 0)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


# ------------------------------------------------------------------ 1. NLP
def eval_nlp(models):
    parser = models.parser
    out = {}
    Xt, yt, Ft = synth_dataset(1500, 777)
    ps, pf = parser.predict_proba(Xt)
    pred = [parser.setting_clf.classes_[i] for i in ps.argmax(1)]
    out["template_test"] = {"n": len(Xt), "setting_accuracy": accuracy_score(yt, pred),
                            "flag_micro_f1": f1_score(Ft, (pf >= .5).astype(int), average="micro")}
    Xh = [p[0] for p in HAND]; yh = [p[1] for p in HAND]
    Fh = np.array([[f in p[2] for f in FLAGS] for p in HAND], int)
    ps, pf = parser.predict_proba(Xh)
    pred = [parser.setting_clf.classes_[i] for i in ps.argmax(1)]
    Pb = (pf >= .5).astype(int)
    out["handwritten"] = {
        "n": len(Xh), "setting_accuracy": accuracy_score(yh, pred),
        "setting_macro_f1": f1_score(yh, pred, average="macro"),
        "flag_micro_f1": f1_score(Fh, Pb, average="micro"),
        "flag_exact_match": float((Pb == Fh).all(1).mean()),
        "per_flag_f1": {f: float(f1_score(Fh[:, i], Pb[:, i], zero_division=0)) for i, f in enumerate(FLAGS)},
        "misclassified_settings": [(t, g, p_) for t, g, p_ in zip(Xh, yh, pred) if g != p_],
    }
    # ablation: how much does negation handling matter?  (compare with a parser whose preprocessing ignores negation)
    import battlemap.nlp as nlp
    neg_idx = [i for i, t in enumerate(Xh) if any(w in t.lower().split() or w + "," in t.lower() for w in ("no", "without", "not"))]
    out["handwritten"]["negation_prompts"] = {"n": len(neg_idx), "flag_exact_match": float((Pb[neg_idx] == Fh[neg_idx]).all(1).mean())}
    orig = nlp.NEGATORS
    nlp.NEGATORS = set()
    Xtr, ytr, Ftr = synth_dataset(6000, 1000)
    nn = PromptParser().fit(Xtr, ytr, Ftr)
    nlp.NEGATORS = orig
    nlp.NEGATORS = set()                       # evaluate also without negation tagging
    _, pf2 = nn.predict_proba(Xh)
    nlp.NEGATORS = orig
    P2 = (pf2 >= .5).astype(int)
    out["handwritten"]["ablation_no_negation_handling"] = {
        "flag_micro_f1": f1_score(Fh, P2, average="micro"), "flag_exact_match": float((P2 == Fh).all(1).mean()),
        "negation_prompts_exact": float((P2[neg_idx] == Fh[neg_idx]).all(1).mean())}
    # confusion matrix figure
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = confusion_matrix(yh, pred, labels=SETTINGS)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(SETTINGS))); ax.set_xticklabels(SETTINGS, rotation=60, ha="right")
    ax.set_yticks(range(len(SETTINGS))); ax.set_yticklabels(SETTINGS)
    for i in range(len(SETTINGS)):
        for j in range(len(SETTINGS)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Setting classifier on 77 hand-written prompts")
    fig.tight_layout(); fig.savefig(os.path.join(RES, "nlp_confusion_matrix.png"), dpi=130); plt.close(fig)
    return out


# ------------------------------------------------------------------ 2. tile model vs baselines
def baseline_tables(train_ds):
    s = train_ds.cond[train_ds.m][:, :len(SETTINGS)].argmax(1)
    c = train_ds.c[:, CENTER].astype(int)
    li, ui = OFF_F.index((0, -1)), OFF_F.index((-1, 0))
    l, u, y = train_ds.f[:, li].astype(int), train_ds.f[:, ui].astype(int), train_ds.y.astype(int)
    c1 = np.zeros((len(SETTINGS), 8, N_TILES)); np.add.at(c1, (s, c, y), 1)
    c2 = np.zeros((len(SETTINGS), 8, N_TILES + 1, N_TILES + 1, N_TILES)); np.add.at(c2, (s, c, l, u, y), 1)
    return c1, c2


def eval_tile_model(model, train_maps, test_maps):
    train_ds, test_ds = TileDataset(train_maps), TileDataset(test_maps)
    c1, c2 = baseline_tables(train_ds)
    s = test_ds.cond[test_ds.m][:, :len(SETTINGS)].argmax(1)
    c = test_ds.c[:, CENTER].astype(int)
    li, ui = OFF_F.index((0, -1)), OFF_F.index((-1, 0))
    l, u, y = test_ds.f[:, li].astype(int), test_ds.f[:, ui].astype(int), test_ds.y.astype(int)
    mask = ALLOWED_MASK[c]
    res = {}
    # B0 uniform over legal tiles
    p0 = 1.0 / mask.sum(1)
    res["uniform_over_legal_tiles"] = {"nll": float(-np.log(p0).mean()), "acc": float("nan")}
    # B1 per (setting, coarse) frequencies
    row = c1[s, c] + 0.5 * mask
    p1 = row / row.sum(1, keepdims=True)
    res["frequency_given_setting_and_coarse"] = {"nll": float(-np.log(p1[np.arange(len(y)), y]).mean()),
                                                 "acc": float((p1.argmax(1) == y).mean())}
    # B2 first-order Markov: also sees left and up fine tile
    row = c2[s, c, l, u] + 0.5 * mask
    p2 = row / row.sum(1, keepdims=True)
    res["markov_left_up_given_setting_and_coarse"] = {"nll": float(-np.log(p2[np.arange(len(y)), y]).mean()),
                                                      "acc": float((p2.argmax(1) == y).mean())}
    nll, acc = model.evaluate(test_ds)
    res["mlp_ours"] = {"nll": float(nll), "acc": float(acc)}
    res["n_test_tiles"] = int(len(y))
    for k in list(res):
        if isinstance(res[k], dict):
            res[k]["perplexity"] = float(np.exp(res[k]["nll"]))
    return res, (c1, c2)


# ------------------------------------------------------------------ 3. sample realism
CLUSTER_TILES = [T.GRASS, T.DIRT, T.SAND, T.SNOW, T.STONE, T.WOOD, T.TREE, T.BUSH, T.BOULDER, T.CRATE, T.WATER, T.DEEP, T.COBBLE]


def same_neighbour(f, k):
    a = np.concatenate([f[:, :-1].ravel(), f[:-1, :].ravel()])
    b = np.concatenate([f[:, 1:].ravel(), f[1:, :].ravel()])
    sel = a == int(k)
    return int((b[sel] == int(k)).sum()), int(sel.sum())


def tree_cluster_size(fine_list):
    sizes = []
    for f in fine_list:
        lab, n = ndi.label(f == int(T.TREE))
        if n:
            sizes += list(ndi.sum(f == int(T.TREE), lab, range(1, n + 1)))
    return float(np.mean(sizes)) if sizes else 0.0


def sample_b1(coarse, spec, c1, rng):
    out = np.zeros(coarse.shape, np.int8)
    si = SETTINGS.index(spec.setting)
    for y in range(coarse.shape[0]):
        for x in range(coarse.shape[1]):
            cc = int(coarse[y, x]); m = ALLOWED_MASK[cc]
            p = (c1[si, cc] + 0.5 * m); out[y, x] = rng.choice(N_TILES, p=p / p.sum())
    return out


def sample_b2(coarse, spec, c2, rng):
    h, w = coarse.shape
    out = np.zeros((h, w), np.int8)
    si = SETTINGS.index(spec.setting)
    for y in range(h):
        for x in range(w):
            cc = int(coarse[y, x]); m = ALLOWED_MASK[cc]
            if m.sum() == 1:
                out[y, x] = int(np.nonzero(m)[0][0]); continue
            l = int(out[y, x - 1]) if x > 0 else N_TILES
            u = int(out[y - 1, x]) if y > 0 else N_TILES
            p = c2[si, cc, l, u] + 0.5 * m
            out[y, x] = rng.choice(N_TILES, p=p / p.sum())
    return out


def eval_samples(model, tables, test_maps):
    c1, c2 = tables
    rng = np.random.default_rng(5)
    ref = [f for _, f, _ in test_maps]
    gens = {"mlp_ours": [], "frequency_baseline": [], "markov_baseline": []}
    for co, fi, sp in test_maps:
        gens["mlp_ours"].append(model.sample(co, sp, rng))
        gens["frequency_baseline"].append(sample_b1(co, sp, c1, rng))
        gens["markov_baseline"].append(sample_b2(co, sp, c2, rng))
    hist = lambda L: np.bincount(np.concatenate([f.ravel() for f in L]).astype(int), minlength=N_TILES).astype(float)
    ref_hist = hist(ref)
    ref_rates = {k: same_neighbour_all(ref, k) for k in CLUSTER_TILES}
    out = {"reference_designer_tree_cluster_size": tree_cluster_size(ref)}
    for name, L in gens.items():
        rates = {k: same_neighbour_all(L, k) for k in CLUSTER_TILES}
        w = np.array([ref_rates[k][1] for k in CLUSTER_TILES], float)
        err = np.array([abs(rates[k][0] - ref_rates[k][0]) for k in CLUSTER_TILES])
        out[name] = {"tile_histogram_js_divergence": js(hist(L), ref_hist),
                     "neighbour_agreement_abs_error": float((w * err).sum() / w.sum()),
                     "tree_cluster_mean_size": tree_cluster_size(L)}
    return out, gens


def same_neighbour_all(L, k):
    a = b = 0
    for f in L:
        x, y = same_neighbour(f, k); a += x; b += y
    return (a / b if b else 0.0), b


def eval_conditioning(model):
    """Does changing a flag change the output in the intended direction (same layouts, same seeds)?"""
    res = {}
    base = {f: False for f in FLAGS}
    for flag_variant, label in [({}, "neutral"), ({"dense": True}, "dense"), ({"sparse": True}, "sparse")]:
        fr = []
        for sd in range(60):
            sp = SceneSpec("forest", {**base, **flag_variant}, 40, 30, sd).resolve()
            co = make_layout(SceneSpec("forest", base, 40, 30, sd), np.random.default_rng(sd))
            fi = model.sample(co, sp, np.random.default_rng(1000 + sd))
            fr.append(float((fi == int(T.TREE)).sum() / (co == int(C.OPEN)).sum()))
        res[f"forest_tree_fraction_{label}"] = float(np.mean(fr))
    for variant, label in [({}, "no_clutter"), ({"clutter": True}, "clutter")]:
        fr = []
        for sd in range(60):
            sp = SceneSpec("dungeon", {**base, **variant}, 40, 30, sd).resolve()
            co = make_layout(sp, np.random.default_rng(sd))
            fi = model.sample(co, sp, np.random.default_rng(2000 + sd))
            fr.append(float(((fi == int(T.CRATE)) | (fi == int(T.BOULDER))).sum() / max(1, (co == int(C.FLOOR)).sum())))
        res[f"dungeon_prop_fraction_{label}"] = float(np.mean(fr))
    return res


# ------------------------------------------------------------------ 4. pipeline-level
def adherence_ok(flag, fine, coarse):
    n = fine.size
    if flag == "river":
        return ((coarse == int(C.WATER)) | (coarse == int(C.HAZARD))).sum() / n >= 0.03
    if flag == "lake":
        return ((coarse == int(C.WATER)) | (coarse == int(C.HAZARD))).sum() / n >= 0.015
    if flag == "road":
        return (coarse == int(C.ROAD)).sum() >= 8
    if flag == "bridge":
        return (fine == int(T.BRIDGE)).sum() >= 1
    if flag == "building":
        return (fine == int(T.DOOR)).sum() >= 1
    if flag == "clutter":
        return ((fine == int(T.CRATE)).sum() + (fine == int(T.BOULDER)).sum()) >= 4
    return None


def eval_pipeline(models):
    out = {}
    # ratio exactness
    ratios = ["1:1", "4:3", "3:2", "16:9", "16:10", "21:9", "9:16", "2:1", "1.5", "5:4"]
    exact = []
    for r in ratios:
        res = generate_map("forest with a river", r, 1, models, px=24)
        w, h = res["image"].size
        exact.append(Fraction(w, h) == parse_ratio(r))
    out["ratio_exact_fraction"] = float(np.mean(exact)); out["ratios_tested"] = ratios
    # determinism
    a = generate_map("ruined temple beside a river", "16:9", 11, models, px=16)["fine"]
    b = generate_map("ruined temple beside a river", "16:9", 11, models, px=16)["fine"]
    out["same_seed_identical"] = bool((a == b).all())
    # adherence, predicted flags (end-to-end) vs gold flags (planner only)
    hits = {"pred": {f: [0, 0] for f in FLAGS}, "gold": {f: [0, 0] for f in FLAGS}}
    bridge_fp = {"pred": [0, 0], "gold": [0, 0]}
    t_all, n_maps = 0.0, 0
    for text, setting, gold in HAND:
        for sd in range(3):
            for mode in ("pred", "gold"):
                if mode == "pred":
                    res = generate_map(text, "4:3", sd, models, px=12)
                    sp = res["spec"]
                else:
                    sp = SceneSpec(setting, {f: f in gold for f in FLAGS}, 40, 30, sd).resolve()
                    rng = np.random.default_rng(sd)
                    co = make_layout(sp, rng); fi = models.tiles.sample(co, sp, rng)
                    fi, _ = repair_connectivity(fi, sp.setting)
                    res = {"fine": fi, "coarse": co, "spec": sp, "seconds": 0}
                for f in gold:
                    if f in ("dense", "sparse") or f not in _RELEVANT[setting]:
                        continue
                    ok = adherence_ok(f, res["fine"], res["coarse"])
                    hits[mode][f][0] += int(ok); hits[mode][f][1] += 1
                if "bridge" not in gold and "building" not in gold:
                    pass
                if "bridge" not in gold and not (sp.flags["bridge"]):
                    bridge_fp[mode][1] += 1; bridge_fp[mode][0] += int((res["fine"] == int(T.BRIDGE)).any())
                if mode == "pred":
                    t_all += res["seconds"]; n_maps += 1
    out["prompt_adherence"] = {m: {f: (v[0] / v[1] if v[1] else None) for f, v in d.items()} for m, d in hits.items()}
    out["prompt_adherence_overall"] = {m: sum(v[0] for v in d.values()) / max(1, sum(v[1] for v in d.values())) for m, d in hits.items()}
    out["unrequested_bridge_rate"] = {m: v[0] / max(1, v[1]) for m, v in bridge_fp.items()}
    out["mean_generation_seconds_px12"] = t_all / max(1, n_maps)
    out["mean_generation_seconds_px48"] = float(np.mean([generate_map("dense forest with a river", "16:9", s, models)["seconds"] for s in range(5)]))
    return out


def eval_repair(model, test_maps):
    rng = np.random.default_rng(9)
    before = after = 0
    ch = []
    for co, fi, sp in test_maps:
        f = model.sample(co, sp, rng)
        b = count_regions(f) > 1
        f2, st = repair_connectivity(f, sp.setting)
        before += b; after += count_regions(f2) > 1; ch.append(st["tiles_changed"] / f.size)
    n = len(test_maps)
    return {"maps": n, "disconnected_before_repair": before / n, "disconnected_after_repair": after / n,
            "mean_tiles_changed_fraction": float(np.mean(ch))}


# ------------------------------------------------------------------ figures
def figures(models, hist):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot([h["epoch"] for h in hist], [h["train_nll"] for h in hist], marker="o", label="train")
    ax.plot([h["epoch"] for h in hist], [h["val_nll"] for h in hist], marker="o", label="validation")
    ax.set_xlabel("epoch"); ax.set_ylabel("negative log-likelihood per tile"); ax.legend(); ax.grid(alpha=.3)
    ax.set_title("Tile model training curve"); fig.tight_layout(); fig.savefig(os.path.join(RES, "training_curve.png"), dpi=130); plt.close(fig)


def main():
    t0 = time.time()
    models = Models.load()
    hist = json.load(open(os.path.join(ROOT, "models", "training_history.json")))
    print("building data ...")
    train_maps = build_maps(2000, 2000)
    test_maps = build_maps(150, 4000)
    M["nlp"] = eval_nlp(models); print("nlp done")
    M["tile_model"], tables = eval_tile_model(models.tiles, train_maps, test_maps); print("tile model done")
    M["samples"], _ = eval_samples(models.tiles, tables, test_maps); print("samples done")
    M["conditioning"] = eval_conditioning(models.tiles); print("conditioning done")
    M["repair"] = eval_repair(models.tiles, test_maps); print("repair done")
    M["pipeline"] = eval_pipeline(models); print("pipeline done")
    M["training_history"] = hist
    figures(models, hist)
    M["eval_seconds"] = time.time() - t0
    with open(os.path.join(RES, "metrics.json"), "w") as f:
        json.dump(M, f, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    print(json.dumps({k: v for k, v in M.items() if k != "training_history"}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
