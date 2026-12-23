import unittest

import numpy as np

import diagnostics
import replay
import variants
from audit import Sample


class ReviewTests(unittest.TestCase):
    def test_first_peak(self):
        lag = np.arange(28, 601, 4)
        curve = np.cos(2 * np.pi * lag / 96.0)
        f = replay.features(np.tile(curve, (2, 3, 1)))
        np.testing.assert_array_equal(f["top"], [96, 96])
        np.testing.assert_array_equal(f["peak"], [96, 96])
        self.assertTrue(np.all(f["q"] <= f["top"]))

    def test_all_three_views_and_range(self):
        base = np.array([0, 32.0, 300, 300.25, 110])
        stats = np.full((len(base), 8), 6.0)
        stats[-1, 2] = 5.99999
        np.testing.assert_array_equal(
            replay.flip(base, stats), [0, 64, 600, 300.25, 110]
        )

    def test_breakpoints(self):
        b = np.array([0, 149.75, 150, 175, 300, 300.25])
        old = np.full(len(b), 7.0)
        linear = np.column_stack([np.full(len(b), 6.0), [0, 0, 0.99, 1, 1, 1]])
        np.testing.assert_array_equal(
            variants.safe_flip(b, old, linear), [0, 299.5, 150, 350, 600, 300.25]
        )
        f = {
            "top": np.array([80, 80, 0, 0]),
            "min_r2": np.array([0.55, 0.54, 0.8, 0.3]),
        }
        np.testing.assert_array_equal(
            variants.allow(f, np.array([0.29, 0.29, 0.29, 0.3])), [1, 0, 0, 1]
        )

    def test_denominator_and_pairing(self):
        self.assertEqual(
            diagnostics.compare(np.array([2.0, 2.0, 2.0]), np.arange(1, 4)), 0.5
        )
        a = Sample.__new__(Sample)
        a.t = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
        np.testing.assert_array_equal(
            a.hit(np.array([90.0, 110.0, 0.0, 89.99, 110.01])), [1, 1, 0, 0, 0]
        )

    def test_training_isolation(self):
        rng = np.random.default_rng(1234)
        x = rng.normal(size=(64, 4))
        fold = np.arange(len(x)) // 8
        y = rng.choice([-1.0, 1.0], len(x))
        first = diagnostics.ridge(x, y, fold)
        y[fold == 1] *= -1
        second = diagnostics.ridge(x, y, fold)
        np.testing.assert_array_equal(first[fold == 1], second[fold == 1])

    def test_column_scaling(self):
        rng = np.random.default_rng(2345)
        curves = rng.normal(size=(30, 3, 144))
        base = np.linspace(32.0, 300.0, 30)
        raw = replay.coefficients(curves, base)[:, :3].min(1)
        scaled = variants.evidence(curves, base)[:, 0]
        np.testing.assert_allclose(raw, scaled, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
