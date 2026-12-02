import unittest

import numpy as np

import run_alt_replay as replay


class ReplayTests(unittest.TestCase):
    def test_stitch_and_overlap_shapes(self):
        x = np.ones((21, 240))
        self.assertEqual(replay.stitch(x).shape, (1440,))
        self.assertTrue(np.allclose(replay.stitch(x), 1.0))
        self.assertTrue(np.allclose(replay.overlap_reduce(x, "median"), 1.0))
        self.assertTrue(np.allclose(replay.overlap_reduce(x, "min"), 1.0))

    def test_local_residual_is_view_affine_invariant(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(21, 240))
        transformed = x * np.linspace(0.5, 3.0, 21)[:, None] + np.arange(21)[:, None]
        self.assertTrue(np.allclose(replay.local_residual(x), replay.local_residual(transformed)))

    def test_zero_iqr_fallback_is_finite(self):
        x = np.zeros((21, 240))
        self.assertTrue(np.isfinite(replay.local_residual(x)).all())

    def test_inventory_rejects_unknown_seed_names_before_loading(self):
        with self.assertRaises(RuntimeError):
            replay.validate_inventory({"AR2_999999999999"})
        replay.validate_inventory(replay.EXPECTED_BASES)


if __name__ == "__main__":
    unittest.main()
