from __future__ import annotations

import unittest

import numpy as np

from s6_scoring import apply_pcw_state, fit_pcw_state, score_common_anchors
from s6_probe_backbones import (
    score_common_anchor_bank,
    score_probe_tokens,
    w1a_effects_from_scores,
    w1b_context_effects,
)
from s6_w3_scoring import raw_window_tokens
from w1_probes import REFERENCE_STARTS


def p_only_mean_readout(grid, starts, length, window):
    return np.full(240, float(np.asarray(grid).mean()), dtype=np.float64)


class S6CrossBackboneProbeSyntheticTests(unittest.TestCase):
    def test_clip_cross_backbone_anchor_matches_primary_pipeline(self):
        rng = np.random.default_rng(20261225)
        references = rng.normal(size=(22, 225, 896)).astype(np.float32)
        state = fit_pcw_state(references)
        primary = score_common_anchors(
            apply_pcw_state(references, state),
            REFERENCE_STARTS,
            p_only_mean_readout,
        )
        descriptive, descriptive_state = score_common_anchor_bank(
            references,
            REFERENCE_STARTS,
            readout=p_only_mean_readout,
        )
        self.assertTrue(
            np.allclose(
                primary["scores"],
                descriptive["scores"],
                atol=1e-6,
                rtol=1e-6,
            )
        )
        self.assertTrue(
            all(
                np.allclose(left, right, atol=1e-10, rtol=1e-10)
                for left, right in zip(state, descriptive_state)
            )
        )

    def test_raw_240_token_geometry_and_point_expansion(self):
        t = np.arange(240, dtype=np.float64)
        tokens = raw_window_tokens(np.sin(t / 7.0) + 0.1 * np.cos(t / 3.0))
        self.assertEqual(tokens.shape, (15, 24))
        self.assertTrue(np.isfinite(tokens).all())
        self.assertEqual(tokens[:, :16].shape, (15, 16))
        self.assertEqual(tokens[:, 16:].shape, (15, 8))

    def test_pcw_k3_anchor_and_probe_scoring_for_visual_and_raw_grids(self):
        rng = np.random.default_rng(20261217)
        for patch_count, feature_count in ((225, 896), (15, 24)):
            with self.subTest(patch_count=patch_count):
                refs = rng.normal(
                    size=(22, patch_count, feature_count)
                ).astype(np.float32)
                anchors, state = score_common_anchor_bank(
                    refs, REFERENCE_STARTS, readout=p_only_mean_readout
                )
                self.assertEqual(len(anchors["scores"]), 11)
                self.assertTrue(np.isfinite(anchors["scores"]).all())
                query = rng.normal(size=(patch_count, feature_count)).astype(
                    np.float32
                )
                scored = score_probe_tokens(
                    query,
                    refs,
                    REFERENCE_STARTS,
                    query_start=1500,
                    state=state,
                    readout=p_only_mean_readout,
                    zone=(105, 135),
                )
                self.assertTrue(np.isfinite(scored["score"]))
                self.assertEqual(scored["legal_reference_count"], 22)
                self.assertEqual(scored["point_scores"].shape, (240,))

    def test_cross_backbone_effects_are_descriptive_and_representation_scaled(self):
        w1a = w1a_effects_from_scores(
            "g1",
            "normal",
            {"A": 1.0, "B": 0.8, "C": 1.5, "D": 1.1},
            epsilon_m=0.2,
            anchor_iqr=0.1,
        )
        self.assertAlmostEqual(w1a["denominator"], 0.2)
        self.assertAlmostEqual(w1a["delta_q"], 2.5)
        self.assertAlmostEqual(w1a["delta_r"], -1.0)
        self.assertAlmostEqual(w1a["interaction"], -1.0)

        cells = {
            "u0_c0": 1.0,
            "u0_c1": 2.0,
            "u1_c0": 3.0,
            "u1_c1": 1.0,
        }
        masked = {name: value * 0.5 for name, value in cells.items()}
        w1b = w1b_context_effects(
            "g1",
            cells,
            masked,
            anchor_mean=0.0,
            anchor_iqr=1.0,
            epsilon_m=0.5,
        )
        self.assertAlmostEqual(w1b["c_ctx"], 1.5)
        self.assertAlmostEqual(w1b["c_ctx_mask"], 0.75)
        self.assertAlmostEqual(w1b["c_ctx_minus_mask"], 0.75)


if __name__ == "__main__":
    unittest.main()
