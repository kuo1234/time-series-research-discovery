from __future__ import annotations

import unittest

import numpy as np

from s6_analysis import W1_COMMON_ANCHOR_SLOTS
from s6_scoring import (
    apply_pcw_state,
    compare_pcw_states,
    encode_unique_images,
    fit_pcw_state,
    fixed_state_assertion,
    k3_patch_grid,
    score_common_anchors,
    score_probe,
    state_sha256,
    w1b_reference_offsets,
    x30_patch_grid,
)


def fixture_tokens(seed: int = 27, count: int = 22) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Realistic nested shape: 22 windows × 15×15 patches × token features.
    values = rng.normal(size=(count, 225, 896)).astype(np.float32)
    values += np.linspace(-0.2, 0.2, 225, dtype=np.float32)[None, :, None]
    return values


def mean_readout(grid, starts, length, window):
    return np.full(length, float(np.asarray(grid).mean()), dtype=np.float64)


class S6ScoringSyntheticTests(unittest.TestCase):
    def test_pcw_state_is_clean_fitted_hashed_and_reused(self):
        tokens = fixture_tokens()
        state = fit_pcw_state(tokens)
        state_hash = state_sha256(state)
        transformed = apply_pcw_state(tokens, state)
        self.assertEqual(transformed.shape, tokens.shape)
        self.assertTrue(np.isfinite(transformed).all())
        self.assertEqual(state_hash, state_sha256(state))
        check = fixed_state_assertion(
            {"A": state, "B": state, "C": state, "D": state}
        )
        self.assertTrue(check["pass"])
        self.assertEqual(check["state_sha256"], state_hash)
        different = tuple(array + 2e-6 for array in state)
        with self.assertRaises(AssertionError):
            fixed_state_assertion({"A": state, "B": different})

    def test_pcw_pass_comparison_uses_max_absolute_tolerance(self):
        rng = np.random.default_rng(2718)
        state = tuple(rng.normal(size=size) for size in ((1, 225, 3), (3,), (3, 3)))
        within = tuple(array + 5e-7 for array in state)
        comparison = compare_pcw_states(state, within)
        self.assertTrue(comparison["pass"])
        self.assertLessEqual(comparison["max_abs_difference"], 1e-6)
        beyond = tuple(array + 1.1e-6 for array in state)
        comparison = compare_pcw_states(state, beyond)
        self.assertFalse(comparison["pass"])
        self.assertGreater(comparison["max_abs_difference"], 1e-6)

    def test_unique_image_encoding_shares_exact_duplicates(self):
        base = np.arange(240 * 240, dtype=np.uint32).reshape(240, 240)
        image = (base % 256).astype(np.uint8)
        other = np.flip(image, axis=1).copy()
        calls = []

        def encode(batch):
            calls.append(len(batch))
            return np.ones((len(batch), 15, 15, 8), dtype=np.float32)

        tokens, audit = encode_unique_images(
            {"query_q0": image, "query_q1": image.copy(), "reference": other},
            encode,
        )
        self.assertEqual(calls, [2])
        self.assertEqual(audit["requested_image_count"], 3)
        self.assertEqual(audit["unique_image_count"], 2)
        self.assertTrue(np.array_equal(tokens["query_q0"], tokens["query_q1"]))

    def test_k3_matches_fixed_reference_order_statistic(self):
        query = np.zeros((225, 2), dtype=np.float32)
        query[:, 0] = 1
        references = np.zeros((4, 225, 2), dtype=np.float32)
        references[0, :, 0] = 1.0
        references[1, :, 0] = 0.8
        references[1, :, 1] = 0.6
        references[2, :, 0] = 0.0
        references[2, :, 1] = 1.0
        references[3, :, 0] = -1.0
        grid = k3_patch_grid(query, references)
        expected = np.partition(
            np.asarray([0.0, 0.1, 0.5, 1.0], dtype=np.float32), 2
        )[2]
        self.assertTrue(np.allclose(grid[0], expected, atol=1e-6))
        masked = np.ones((4, 225), dtype=bool)
        masked[0, :224] = False
        denoised = k3_patch_grid(query, references, keep_mask=masked)
        self.assertEqual(denoised.shape, (1, 225))
        x30 = x30_patch_grid(query, references)
        self.assertTrue(np.allclose(x30[0], 0.05, atol=1e-6))

    def test_common_anchors_and_query_scores_have_frozen_shapes(self):
        refs = fixture_tokens()
        starts = np.arange(22, dtype=np.int64) * 60
        anchors = score_common_anchors(refs, starts, mean_readout)
        self.assertEqual(anchors["anchor_slots"], list(W1_COMMON_ANCHOR_SLOTS))
        self.assertEqual(len(anchors["scores"]), 11)
        self.assertTrue(all(row["legal_reference_count"] >= 3 for row in anchors["details"]))
        arm = score_probe(refs[-1], refs, mean_readout)
        self.assertTrue(np.isfinite(arm["score"]))
        self.assertEqual(arm["point_scores"].shape, (240,))
        self.assertEqual(arm["patch_grid"].shape, (225,))

    def test_w1b_reference_offset_record_is_deterministic(self):
        offsets = w1b_reference_offsets((630, 670), np.arange(22) * 60)
        self.assertEqual(offsets["c0"]["nearest_reference_slot"], 10)
        self.assertEqual(offsets["c0"]["offset_points"], -30)
        self.assertEqual(offsets["c1"]["nearest_reference_slot"], 11)
        self.assertEqual(offsets["c1"]["offset_points"], -10)


if __name__ == "__main__":
    unittest.main()
