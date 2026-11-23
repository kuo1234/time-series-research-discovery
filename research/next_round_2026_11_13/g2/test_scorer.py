import inspect
import unittest

import numpy as np

from research.next_round_2026_11_13.g2.scorer import (
    IneligibleReferenceBank,
    _admit_greedy,
    score,
)


class ScorerTests(unittest.TestCase):
    def test_tied_distances_break_by_chronological_index(self):
        chosen = _admit_greedy(
            np.arange(40), np.zeros(40), count=8, min_separation=4, context="tie test"
        )
        np.testing.assert_array_equal(chosen, np.arange(0, 32, 4))

    def test_insufficient_greedy_bank_is_explicitly_ineligible(self):
        with self.assertRaisesRegex(IneligibleReferenceBank, "admitted 5 of 8"):
            _admit_greedy(
                np.arange(20), np.zeros(20), count=8, min_separation=4, context="short bank"
            )

    def test_public_api_is_label_free_and_returns_finite_covered_arms(self):
        self.assertEqual(
            list(inspect.signature(score).parameters),
            ["ref_windows", "windows", "ref_features", "features"],
        )
        rng = np.random.default_rng(2)
        n_ref, n_query = 40, 3
        ref_windows = np.ones((n_ref, 240))
        windows = np.ones((n_query, 240))
        shapes = {
            "b3": 896, "b0": 896, "final": 896,
            "ctx": 1792, "linear_ctx": 1792, "unmasked_ctx": 1792,
        }
        ref_features = {k: rng.normal(size=(n_ref, 15, d)) for k, d in shapes.items()}
        features = {k: rng.normal(size=(n_query, 15, d)) for k, d in shapes.items()}
        # Equal context distances exercise chronological tie handling throughout.
        for key in ("ctx", "linear_ctx", "unmasked_ctx"):
            ref_features[key][:] = 0.0
            features[key][:] = 0.0

        arms = score(ref_windows, windows, ref_features, features)
        expected_coverage = (n_query - 1) * 60 + 240
        self.assertIn("approx_b3_final_fusion_not_oewk", arms)
        self.assertEqual(len(arms), 13)
        for values in arms.values():
            self.assertEqual(values.shape, (expected_coverage,))
            self.assertTrue(np.isfinite(values).all())


if __name__ == "__main__":
    unittest.main()
