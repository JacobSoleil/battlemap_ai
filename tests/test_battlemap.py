import os, sys, unittest
from fractions import Fraction
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from battlemap.spec import parse_ratio, grid_dims, SceneSpec, FLAGS, SETTINGS
from battlemap.tiles import ALLOWED_MASK
from battlemap.designer import sample_spec, make_example
from battlemap.model import TileModel, extract_features, build_x, CENTER
from battlemap.nlp import preprocess
from battlemap.repair import repair_connectivity, count_regions
from battlemap.pipeline import Models, generate_map


class Spec(unittest.TestCase):
    def test_ratio_forms(self):
        for t in ["16:9", "16x9", "16/9", "1.7777777777777777"]:
            self.assertEqual(parse_ratio(t).limit_denominator(40), Fraction(16, 9))

    def test_grid_ratio_exact(self):
        for r in ["16:9", "4:3", "1:1", "21:9", "9:16", "3:2"]:
            c, rw = grid_dims(r)
            self.assertEqual(Fraction(c, rw), parse_ratio(r))

    def test_bad_ratio(self):
        for t in ["abc", "0:5", "-1:2", "50:1", ""]:
            with self.assertRaises(ValueError):
                grid_dims(t)

    def test_resolve_rules(self):
        s = SceneSpec("plains", {**{f: False for f in FLAGS}, "bridge": True, "dense": True, "sparse": True}).resolve()
        self.assertTrue(s.flags["river"]); self.assertFalse(s.flags["dense"] or s.flags["sparse"])
        self.assertFalse(SceneSpec("tavern", {**{f: False for f in FLAGS}, "river": True}).resolve().flags["river"])


class Nlp(unittest.TestCase):
    def test_negation_scope(self):
        self.assertIn("NOT_river", preprocess("forest with no river").split())
        self.assertNotIn("NOT_cottage", preprocess("no roads and a cottage").split())


class Designer(unittest.TestCase):
    def test_legal_tiles_and_determinism(self):
        rng = np.random.default_rng(0)
        for _ in range(60):
            sp = sample_spec(rng)
            co, fi = make_example(sp, np.random.default_rng(sp.seed))
            self.assertTrue(ALLOWED_MASK[co.astype(int), fi.astype(int)].all())
            co2, fi2 = make_example(sp, np.random.default_rng(sp.seed))
            self.assertTrue((fi == fi2).all())

    def test_repair_connects(self):
        rng = np.random.default_rng(1)
        for _ in range(60):
            sp = sample_spec(rng)
            _, fi = make_example(sp, rng)
            f2, _ = repair_connectivity(fi, sp.setting)
            self.assertEqual(count_regions(f2), 1)


class Model(unittest.TestCase):
    def test_sampler_matches_teacher_forcing(self):
        """Regression test for the context-buffer offset bug."""
        m = TileModel(seed=1)
        rng = np.random.default_rng(3)
        sp = sample_spec(rng)
        co, _ = make_example(sp, rng)
        rec = []
        fine = m.sample(co, sp, np.random.default_rng(0), 1.0, record=rec)
        f, c, _ = extract_features(co, fine)
        probs, _ = m._forward(build_x(f, c, np.tile(sp.condition_vector(), (len(c), 1))), c[:, CENTER])
        w = co.shape[1]
        self.assertLess(max(np.abs(probs[y * w + x] - p).max() for y, x, p in rec), 1e-4)

    def test_output_respects_layout(self):
        m = TileModel(seed=2)
        rng = np.random.default_rng(4)
        sp = sample_spec(rng)
        co, _ = make_example(sp, rng)
        fine = m.sample(co, sp, rng)
        self.assertTrue(ALLOWED_MASK[co.astype(int), fine.astype(int)].all())


@unittest.skipUnless(os.path.exists(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "tile_model.npz")), "run train.py first")
class Pipeline(unittest.TestCase):
    def test_image_ratio_and_seed(self):
        ms = Models.load()
        for r in ["16:9", "1:1", "3:4"]:
            res = generate_map("dense forest with a river", r, 5, ms, px=16)
            self.assertEqual(Fraction(*res["image"].size), parse_ratio(r))
        a = generate_map("tavern", "4:3", 2, ms, px=12)["fine"]
        b = generate_map("tavern", "4:3", 2, ms, px=12)["fine"]
        self.assertTrue((a == b).all())

    def test_edge_inputs(self):
        ms = Models.load()
        res = generate_map("", "4:3", 0, ms, px=12)           # empty prompt -> default + warning, no crash
        self.assertTrue(res["parse_info"]["warnings"])
        res = generate_map("xqzv blorp", "4:3", 0, ms, px=12)
        self.assertTrue(res["parse_info"]["warnings"])
        with self.assertRaises(ValueError):
            generate_map("forest", "banana", 0, ms)
        with self.assertRaises(ValueError):
            generate_map("forest", "4:3", 0, ms, px=3)


if __name__ == "__main__":
    unittest.main()
