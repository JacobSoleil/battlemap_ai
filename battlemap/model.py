"""
Jacob Soleil
Final project for CST 407
Due 12/11/2026

Autoregressive conditional tile model, implemented from scratch in NumPy.

For every map cell (visited in raster order) the network predicts a distribution over the
FINE tiles that are legal for the cell's COARSE class, given

  * the already-generated fine tiles in a causal window (3 rows above, 3 cells to the left),
  * the full coarse layout in a 7x7 window around the cell (it knows what is ahead:
    water, walls, roads ...), and
  * the scene condition: setting one-hot + 8 feature flags.

Architecture: one-hot input (916) -> ReLU(192) -> ReLU(96) -> masked softmax over 18 tiles.
This is a small "PixelCNN-style" model: a causal local receptive field, sampled tile by tile.
Because the input is a *local* window (no absolute positions) the model works for any grid size.
"""
from __future__ import annotations
import time
import numpy as np

from .spec import SceneSpec, SETTINGS, FLAGS
from .tiles import N_TILES, N_COARSE, OUTSIDE_T, OUTSIDE_C, ALLOWED_MASK

R_F, R_C = 3, 3
OFF_F = [(dy, dx) for dy in range(-R_F, 1) for dx in range(-R_F, R_F + 1) if dy < 0 or dx < 0]
OFF_C = [(dy, dx) for dy in range(-R_C, R_C + 1) for dx in range(-R_C, R_C + 1)]
N_F, N_C = len(OFF_F), len(OFF_C)                    # 24, 49
V_F, V_C = N_TILES + 1, N_COARSE + 1                 # +1 for the OUTSIDE token
D_COND = len(SETTINGS) + len(FLAGS)                  # 19
BASE_C = N_F * V_F
BASE_COND = BASE_C + N_C * V_C
D_IN = BASE_COND + D_COND                            # 916
CENTER = OFF_C.index((0, 0))
_OFFS_F = (np.arange(N_F) * V_F)[None, :]
_OFFS_C = (BASE_C + np.arange(N_C) * V_C)[None, :]
N_ALLOWED = ALLOWED_MASK.sum(1)                      # legal fine tiles per coarse class
NEG = np.float32(-1e9)


# ----------------------------------------------------------------------------- features
def extract_features(coarse: np.ndarray, fine: np.ndarray | None = None):
    """Vectorised window extraction for a whole map (teacher forcing when `fine` is given)."""
    h, w = coarse.shape
    cp = np.full((h + 2 * R_C, w + 2 * R_C), OUTSIDE_C, np.int8)
    cp[R_C:R_C + h, R_C:R_C + w] = coarse
    idx_c = np.stack([cp[R_C + dy:R_C + dy + h, R_C + dx:R_C + dx + w] for dy, dx in OFF_C], -1).reshape(h * w, N_C)
    if fine is None:
        return None, idx_c, None
    fp = np.full((h + 2 * R_F, w + 2 * R_F), OUTSIDE_T, np.int8)
    fp[R_F:R_F + h, R_F:R_F + w] = fine
    idx_f = np.stack([fp[R_F + dy:R_F + dy + h, R_F + dx:R_F + dx + w] for dy, dx in OFF_F], -1).reshape(h * w, N_F)
    return idx_f, idx_c, fine.reshape(-1)


class TileDataset:
    """Flat tile-level dataset built from many maps (only cells with >1 legal tile are kept)."""

    def __init__(self, maps):
        fs, cs, ys, ms, conds = [], [], [], [], []
        for m_id, (coarse, fine, spec) in enumerate(maps):
            f, c, y = extract_features(coarse, fine)
            keep = N_ALLOWED[c[:, CENTER]] > 1
            fs.append(f[keep]); cs.append(c[keep]); ys.append(y[keep])
            ms.append(np.full(keep.sum(), m_id, np.int32))
            conds.append(spec.condition_vector())
        self.f = np.concatenate(fs).astype(np.int8)
        self.c = np.concatenate(cs).astype(np.int8)
        self.y = np.concatenate(ys).astype(np.int8)
        self.m = np.concatenate(ms)
        self.cond = np.stack(conds).astype(np.float32)

    def __len__(self):
        return len(self.y)

    def batch(self, idx):
        return self.f[idx], self.c[idx], self.cond[self.m[idx]], self.y[idx]


def build_x(idx_f, idx_c, cond):
    b = len(idx_c)
    x = np.zeros((b, D_IN), np.float32)
    rows = np.arange(b)[:, None]
    if idx_f is not None:
        x[rows, _OFFS_F + idx_f] = 1.0
    x[rows, _OFFS_C + idx_c] = 1.0
    x[:, BASE_COND:] = cond
    return x


# ----------------------------------------------------------------------------- model
class TileModel:
    def __init__(self, h1: int = 192, h2: int = 96, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.h1, self.h2 = h1, h2
        self.p = {
            "W1": (rng.standard_normal((D_IN, h1)) * np.sqrt(2.0 / 60)).astype(np.float32),  # ~60 active inputs
            "b1": np.zeros(h1, np.float32),
            "W2": (rng.standard_normal((h1, h2)) * np.sqrt(2.0 / h1)).astype(np.float32),
            "b2": np.zeros(h2, np.float32),
            "W3": (rng.standard_normal((h2, N_TILES)) * np.sqrt(1.0 / h2)).astype(np.float32),
            "b3": np.zeros(N_TILES, np.float32),
        }
        self.history = []

    # ---- forward / backward
    def _forward(self, x, center_coarse):
        p = self.p
        z1 = x @ p["W1"] + p["b1"]; a1 = np.maximum(z1, 0)
        z2 = a1 @ p["W2"] + p["b2"]; a2 = np.maximum(z2, 0)
        logits = a2 @ p["W3"] + p["b3"]
        logits = np.where(ALLOWED_MASK[center_coarse], logits, NEG)
        logits -= logits.max(1, keepdims=True)
        e = np.exp(logits)
        probs = e / e.sum(1, keepdims=True)
        return probs, (x, z1, a1, z2, a2)

    def loss_and_grads(self, x, center_coarse, y):
        p = self.p
        probs, (x, z1, a1, z2, a2) = self._forward(x, center_coarse)
        b = len(y)
        loss = -np.log(probs[np.arange(b), y] + 1e-12).mean()
        d3 = probs.copy(); d3[np.arange(b), y] -= 1.0; d3 /= b
        g = {"W3": a2.T @ d3, "b3": d3.sum(0)}
        d2 = (d3 @ p["W3"].T) * (z2 > 0)
        g["W2"], g["b2"] = a1.T @ d2, d2.sum(0)
        d1 = (d2 @ p["W2"].T) * (z1 > 0)
        g["W1"], g["b1"] = x.T @ d1, d1.sum(0)
        return loss, g, probs

    # ---- training
    def fit(self, train: TileDataset, val: TileDataset | None, epochs=6, batch=512, lr=2e-3,
            weight_decay=1e-5, seed=0, log=print, max_seconds=None):
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v = {k: np.zeros_like(x) for k, x in self.p.items()}
        steps_per_epoch = len(train) // batch
        total, step = epochs * steps_per_epoch, 0
        t0 = time.time()
        best = (float('inf'), None)
        for ep in range(epochs):
            order = rng.permutation(len(train))
            run, n = 0.0, 0
            for bi in range(steps_per_epoch):
                f, c, cond, y = train.batch(order[bi * batch:(bi + 1) * batch])
                x = build_x(f, c, cond)
                loss, g, _ = self.loss_and_grads(x, c[:, CENTER], y.astype(np.int64))
                step += 1
                cur = lr * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / total)))      # cosine decay to 0.1*lr
                for k in self.p:
                    m[k] = 0.9 * m[k] + 0.1 * g[k]
                    v[k] = 0.999 * v[k] + 0.001 * g[k] ** 2
                    mh, vh = m[k] / (1 - 0.9 ** step), v[k] / (1 - 0.999 ** step)
                    self.p[k] -= (cur * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
                    if k.startswith("W"):
                        self.p[k] *= (1 - cur * weight_decay)
                run += loss; n += 1
            rec = {"epoch": ep + 1, "train_nll": float(run / n), "seconds": float(time.time() - t0)}
            if val is not None:
                rec["val_nll"], rec["val_acc"] = (float(v_) for v_ in self.evaluate(val))
            self.history.append(rec)
            if val is not None and rec['val_nll'] < best[0]:
                best = (rec['val_nll'], {k: x.copy() for k, x in self.p.items()}, ep + 1)
            log("  epoch {epoch:2d}  train NLL {train_nll:.4f}  val NLL {val}  acc {acc}  ({seconds:.0f}s)".format(
                val=f"{rec.get('val_nll', float('nan')):.4f}", acc=f"{rec.get('val_acc', float('nan')):.3f}", **rec))
            if max_seconds and time.time() - t0 > max_seconds:
                log("  stopping early: time budget reached")
                break
        if best[1] is not None:                      # restore the best validation checkpoint (early stopping)
            self.p = best[1]
            log(f"  restored best checkpoint: epoch {best[2]} (val NLL {best[0]:.4f})")
        return self.history

    def evaluate(self, ds: TileDataset, batch=4096):
        nll, hit, n = 0.0, 0, 0
        for s in range(0, len(ds), batch):
            idx = np.arange(s, min(s + batch, len(ds)))
            f, c, cond, y = ds.batch(idx)
            probs, _ = self._forward(build_x(f, c, cond), c[:, CENTER])
            nll += -np.log(probs[np.arange(len(y)), y] + 1e-12).sum()
            hit += (probs.argmax(1) == y).sum(); n += len(y)
        return nll / n, hit / n

    # ---- generation
    def sample(self, coarse: np.ndarray, spec: SceneSpec, rng: np.random.Generator, temperature: float = 1.0,
               record: list | None = None):
        """Autoregressively paint fine tiles onto `coarse`. Returns int8 [rows, cols]."""
        p = self.p
        h, w = coarse.shape
        _, idx_c, _ = extract_features(coarse)
        rows = np.arange(h * w)[:, None]
        xc = np.zeros((h * w, N_C * V_C), np.float32)
        xc[rows, np.arange(N_C)[None, :] * V_C + idx_c] = 1.0
        h_static = xc @ p["W1"][BASE_C:BASE_COND] + spec.condition_vector() @ p["W1"][BASE_COND:] + p["b1"]
        w1f = p["W1"][:BASE_C].reshape(N_F, V_F, self.h1)
        slots = np.arange(N_F)
        fp = np.full((h + R_F, w + 2 * R_F), OUTSIDE_T, np.int16)
        sel = np.array([(dy + R_F) * (2 * R_F + 1) + (dx + R_F) for dy, dx in OFF_F])
        out = np.zeros((h, w), np.int8)
        inv_t = 1.0 / max(temperature, 1e-3)
        for y in range(h):
            for x in range(w):
                cc = int(coarse[y, x])
                if N_ALLOWED[cc] == 1:
                    t = int(np.nonzero(ALLOWED_MASK[cc])[0][0])
                else:
                    idx = fp[y:y + R_F + 1, x:x + 2 * R_F + 1].ravel()[sel]
                    a1 = np.maximum(h_static[y * w + x] + w1f[slots, idx].sum(0), 0)
                    a2 = np.maximum(a1 @ p["W2"] + p["b2"], 0)
                    lg = (a2 @ p["W3"] + p["b3"]) * inv_t
                    lg = np.where(ALLOWED_MASK[cc], lg, NEG)
                    e = np.exp(lg - lg.max())
                    pr = e / e.sum()
                    if record is not None:           # used by the regression test (temperature 1.0)
                        record.append((y, x, pr.copy()))
                    t = int(rng.choice(N_TILES, p=pr))
                out[y, x] = t
                fp[y + R_F, x + R_F] = t        # (row offset R_F: the buffer is padded above)
        return out

    # ---- persistence
    def save(self, path):
        np.savez_compressed(path, h1=self.h1, h2=self.h2, history=np.array(str(self.history)), **self.p)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        m = cls(int(z["h1"]), int(z["h2"]))
        for k in m.p:
            m.p[k] = z[k].astype(np.float32)
        return m
