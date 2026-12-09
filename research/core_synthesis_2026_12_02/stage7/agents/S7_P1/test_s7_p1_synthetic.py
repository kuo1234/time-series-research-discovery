#!/usr/bin/env python3
"""Synthetic-only regressions for the frozen Stage 7 Phase 1 specification."""
from __future__ import annotations

import unittest

import numpy as np

import s7_p1 as s7


class S7SyntheticTests(unittest.TestCase):
    def test_gap_boundary_and_r1a_fallback(self):
        starts = np.array([0, 239, 240, 479, 480, 720])
        refs = np.arange(len(starts))
        legal = s7.overlap_safe_reference_indices(starts, 0, refs, 480)
        np.testing.assert_array_equal(legal, [4, 5])

        # Only two R1a-legal references: use the exact supplied B0 scores.
        distances = np.tile(
            np.arange(2 * len(refs), dtype=np.float32).reshape(1, 2, len(refs)),
            (len(starts), 1, 1),
        )
        baseline = np.array([0.125, 0.25], dtype=np.float32)
        got = s7.score_reference_scheme(
            distances, starts, refs, scheme="R1a", query_index=0,
            baseline_patch_scores=baseline,
        )
        np.testing.assert_array_equal(got, baseline)

    def test_block_min_boundaries_and_order_statistics(self):
        # Starts at 959 and 960 belong to different half-open 960-point blocks.
        starts = np.array([0, 239, 959, 960, 1199, 1920])
        refs = np.array([0, 1, 2, 3, 4, 5])
        d = np.array([[9, 1, 7, 6, 2, 3]], dtype=np.float32)
        blocks, ids = s7.block_min_patch_distances(
            d, starts, 0, refs, block_width=960, overlap_gap=240
        )
        np.testing.assert_array_equal(ids, [0, 1, 2])
        # Block 0 has start=0/239/959 but only start=959 is legal;
        # block 1 min is min(6,2)=2; block 2 is 3.
        np.testing.assert_array_equal(blocks, [[7, 2, 3]])
        baseline = np.array([0.4], dtype=np.float32)
        fallback = s7.apply_fallback(
            s7.x30_patch_reduce(blocks), baseline, eligible_count=2
        )
        np.testing.assert_array_equal(fallback, baseline)
        self.assertEqual(float(s7.kth_patch_reduce(blocks, 3)[0]), 7.0)

    def test_r2_removal_and_query_local_fallback(self):
        starts = np.array([0, 240, 480, 720, 960])
        refs = np.array([0, 1, 2, 3, 4])
        raw_scores = np.array([0.1, 0.2, 0.3, 0.4, 10.0])
        kept = s7.sp_ref_keep_ids(raw_scores, refs, q=0.10)
        np.testing.assert_array_equal(kept, [0, 1, 2, 3])
        # Query at 0 has only refs 1/2 after overlap; <3 must fall back.
        baseline = np.array([0.7, 0.8], dtype=np.float32)
        np.testing.assert_array_equal(
            s7.sp_ref_query_fallback(
                np.array([0.01, 0.02], dtype=np.float32), baseline,
                starts, query_index=0, kept_refs=kept[:3],
            ),
            baseline,
        )

    def test_pool_boundaries_normalize_then_refit_pcw(self):
        rng = np.random.default_rng(7)
        tokens = rng.normal(size=(6, 225, 4)).astype(np.float32)
        # Make each 3x3 block distinguishable to catch any stride/boundary shift.
        grid = tokens.reshape(6, 15, 15, 4)
        grid[:, :3, :3] += 10
        grid[:, :3, 3:6] -= 10
        pooled = s7.pool_tokens_nonoverlap(tokens, 3)
        self.assertEqual(pooled.shape, (6, 25, 4))
        np.testing.assert_allclose(
            pooled[:, 0], grid[:, :3, :3].mean(axis=(1, 2))
        )
        np.testing.assert_allclose(
            pooled[:, 1], grid[:, :3, 3:6].mean(axis=(1, 2))
        )
        normalized = s7.l2_normalize_tokens(pooled)
        expected = s7.fit_pcw(normalized)
        scales = s7.prepare_t7_scales(tokens)
        self.assertEqual(scales[1].shape, (6, 225, 4))
        self.assertEqual(scales[3].shape, (6, 25, 4))
        np.testing.assert_allclose(scales[3], expected, atol=1e-6)
        # Re-estimating PCW after pooling is not equivalent to pooling PCW tokens.
        wrong_order = s7.pool_tokens_nonoverlap(s7.fit_pcw(tokens), 3)
        self.assertGreater(float(np.max(np.abs(scales[3] - wrong_order))), 1e-3)

    def test_acf_gate_and_period_expert(self):
        period = 32
        t = np.arange(2048)
        signal = np.sin(2 * np.pi * t / period) + 0.02 * np.random.default_rng(3).normal(size=len(t))

        def period_fn(_):
            return period

        enabled, found_period, value = s7.acf_gate(signal, period_fn)
        self.assertTrue(enabled)
        self.assertEqual(found_period, period)
        self.assertGreaterEqual(value, 0.5)
        score, meta = s7.h1_matrix_profile_score(signal, period_fn)
        self.assertTrue(meta["gate_open"])
        self.assertEqual(score.shape, signal.shape)
        self.assertTrue(np.isfinite(score).all())

        constant = np.ones(200)
        score, meta = s7.h1_matrix_profile_score(constant, lambda _: -1)
        self.assertIsNone(score)
        self.assertFalse(meta["gate_open"])

    def test_rank_fusion_and_external_admission(self):
        visual = np.array([0, 1, 2, 3, 4], dtype=float)
        expert = np.array([4, 3, 2, 1, 0], dtype=float)
        fused = s7.fuse_rank_scores(visual, expert)
        np.testing.assert_allclose(fused, np.full(5, 0.6))
        corr_scores = {
            f"s{i}": np.array([0, 1, 2, 3], dtype=float)
            for i in range(4)
        }
        inv_scores = {
            f"s{i}": np.array([3, 2, 1, 0], dtype=float)
            for i in range(4)
        }
        visual_vus = {f"s{i}": 0.50 for i in range(4)}
        expert_vus = {f"s{i}": 0.56 for i in range(4)}
        groups = {f"s{i}": f"g{i}" for i in range(4)}
        admitted = s7.admission_diagnostics(
            visual_vus, expert_vus, corr_scores, inv_scores, groups
        )
        self.assertTrue(admitted["admitted"])
        self.assertAlmostEqual(admitted["group_macro_oracle_gap"], 0.06)
        self.assertLess(admitted["median_series_pearson"], 0.5)
        rejected = s7.admission_diagnostics(
            visual_vus, visual_vus, corr_scores, corr_scores, groups
        )
        self.assertFalse(rejected["admitted"])

    def test_halo_profile_and_fixed_candidate_budget(self):
        n = 2400
        labels = np.zeros(n, dtype=np.uint8)
        labels[1200:1210] = 1
        point_scores = np.zeros(n, dtype=np.float32)
        point_scores[1140:1200] = 1.0
        point_scores[1210:1270] = 1.0
        profile = s7.halo_distance_profile(point_scores, labels)
        self.assertEqual(profile["status"], "defined")
        self.assertEqual(profile["bins"]["1-16"]["n_normal_points"], 32)
        self.assertGreater(profile["primary_halo"], 0)

        short_labels = np.zeros(600, dtype=np.uint8)
        short_labels[10:20] = 1
        short_labels[300:310] = 1
        tied_scores = np.zeros(600, dtype=np.float32)
        budget = s7.fixed_candidate_budget_recall(
            tied_scores, short_labels, window=120, stride=60,
            proportions=(0.1,),
        )[0]
        self.assertEqual(budget["selected_starts"], [0])
        self.assertEqual(budget["n_selected_after_nms"], 1)
        self.assertAlmostEqual(budget["event_recall"], 0.5)
        self.assertEqual(budget["tie_break"], "earlier start")

    def test_greedy_gates_ties_strata_and_bootstrap(self):
        groups = {f"s{i}": f"g{i}" for i in range(12)}
        strata_names = ("UCR", "TSB-MULTI", "TSB-SINGLE")
        strata = {
            f"s{i}": strata_names[i % 3] for i in range(12)
        }
        equal_gain = {f"s{i}": 0.03 for i in range(12)}
        result = s7.accept_greedy_candidate(
            {"R1a": equal_gain, "R2": equal_gain},
            groups, strata, fold=2, candidates_in_order=("R1a", "R2"),
        )
        self.assertEqual(result["selected"], "R1a")
        self.assertGreater(result["evaluated"][0]["ci95_low"], 0)

        small_gain = {f"s{i}": 0.005 for i in range(12)}
        result = s7.accept_greedy_candidate(
            {"T7": small_gain}, groups, strata, fold=2,
            candidates_in_order=("T7",),
        )
        self.assertIsNone(result["selected"])

        harmful_stratum = {
            f"s{i}": (-0.03 if strata[f"s{i}"] == "UCR" else 0.05)
            for i in range(12)
        }
        result = s7.accept_greedy_candidate(
            {"R2": harmful_stratum}, groups, strata, fold=2,
            candidates_in_order=("R2",),
        )
        self.assertIsNone(result["selected"])

    def test_folds_classification_and_eva_table(self):
        records = [
            {"id": f"s{i}", "group_id": f"g{i}", "stratum": "UCR"}
            for i in range(100)
        ]
        folds = s7.make_outer_folds(records)
        self.assertEqual(sum(map(len, folds.values())), len(records))
        self.assertEqual(
            s7.fold_for_group("known-group"),
            int(
                __import__("hashlib").sha256(
                    b"known-group|S7|20261209"
                ).hexdigest()[:8],
                16,
            ) % 5 + 1,
        )
        self.assertEqual(
            s7.classify_primary_result(
                0.025, 0.001, 0.05,
                {"UCR": -0.01, "TSB-MULTI": 0.0, "TSB-SINGLE": 0.01},
            ),
            "COMBINATION_EFFECTIVE",
        )
        self.assertEqual(
            s7.classify_primary_result(
                -0.01, -0.02, 0.01,
                {"UCR": 0, "TSB-MULTI": 0, "TSB-SINGLE": 0},
            ),
            "NO_ZERO_SHOT_GAIN",
        )
        self.assertEqual(
            s7.classify_primary_result(
                -0.03, -0.05, -0.01,
                {"UCR": 0, "TSB-MULTI": 0, "TSB-SINGLE": 0},
            ),
            "HARMFUL",
        )
        ids = ("eva1", "eva2")
        table = s7.build_official_eva_table(
            {
                "B0_PCW_x30": {
                    "eva1": {"VUS-PR": 0.6}, "eva2": {"VUS-PR": 0.8},
                },
                "Final_R1a": {
                    "eva1": {"VUS-PR": 0.7}, "eva2": {"VUS-PR": 0.9},
                },
            },
            {"eva1": {}, "eva2": {}},
            eva_ids=ids,
            group_by_id={"eva1": "g1", "eva2": "g2"},
            final_combo_name="R1a",
            hydra_available=False,
        )
        by_method = {row["method"]: row for row in table}
        self.assertAlmostEqual(by_method["B0_PCW_x30"]["series_mean_VUS-PR"], 0.7)
        self.assertAlmostEqual(by_method["Final_R1a"]["source_group_macro_VUS-PR"], 0.8)
        self.assertNotIn("HYDRA", by_method)

    def test_nested_outer_selection_uses_training_groups_only(self):
        records = []
        for i in range(30):
            records.append({
                "id": f"synthetic-{i}",
                "group_id": f"group-{i}",
                "stratum": ("UCR", "TSB-MULTI", "TSB-SINGLE")[i % 3],
            })

        score_calls = {}
        metric_calls = {}

        def score_fn(sid, reference_component, use_t7):
            key = (sid, reference_component, use_t7)
            score_calls[key] = score_calls.get(key, 0) + 1
            if use_t7:
                value = 0.60 if reference_component == "R1a" else 0.53
            else:
                value = {
                    None: 0.50,
                    "R1a": 0.55,
                    "R1b-x30": 0.52,
                    "R1b-k3": 0.53,
                    "R2": 0.51,
                }[reference_component]
            return np.full(4, value, dtype=np.float32)

        def metric_fn(sid, score):
            metric_calls[sid] = metric_calls.get(sid, 0) + 1
            return {"VUS-PR": float(score[0]), "AUC-PR": float(score[0] * 0.9)}

        result = s7.nested_outer_evaluate(
            records, score_fn, metric_fn, lambda _sid, _expert: None,
            hydra_available=False,
        )
        self.assertEqual(len(result["oof"]), 30)
        self.assertEqual(result["component_selection_counts"]["R1a"], 5)
        self.assertEqual(result["component_selection_counts"]["T7"], 5)
        self.assertTrue(all(row["selected_R"] == "R1a" for row in result["oof"]))
        self.assertTrue(all(row["selected_T"] == "T7" for row in result["oof"]))
        self.assertTrue(all(abs(row["delta_VUS-PR"] - 0.10) < 1e-6 for row in result["oof"]))
        self.assertEqual(len(result["single_component_oof"]), 30 * 6)
        self.assertTrue(all(count == 1 for count in score_calls.values()))
        self.assertLessEqual(len(score_calls), 30 * 7)
        self.assertLessEqual(sum(metric_calls.values()), 30 * 8)
        summary = s7.summarize_oof(result["oof"])
        self.assertEqual(summary["decision"], "COMBINATION_EFFECTIVE")

    def test_oewk_distance_and_baseline_fallback(self):
        # Orthogonal descriptors make the patch-wise nearest distances exact.
        x = np.eye(4, dtype=np.float32).reshape(2, 2, 4)
        d = s7.patch_distance_matrix(x, np.array([0]), query_batch=1)
        self.assertEqual(d.shape, (2, 2, 1))
        self.assertAlmostEqual(float(d[0, 0, 0]), 0.0)
        baseline = np.array([0.2, 0.3], dtype=np.float32)
        distances = np.ones((1, 2, 2), dtype=np.float32)
        got = s7.score_reference_scheme(
            distances, np.array([0]), np.array([0, 0]), scheme="R1a",
            query_index=0, baseline_patch_scores=baseline,
        )
        np.testing.assert_array_equal(got, baseline)

        rng = np.random.default_rng(3107)
        features = rng.normal(size=(8, 225, 8)).astype(np.float32)
        starts = np.arange(8, dtype=np.int64) * 240
        refs = np.arange(8, dtype=np.int64)
        full = s7.patch_distance_matrix(
            features, refs, query_batch=2, ref_batch=3,
        )
        subset = s7.patch_distance_matrix(
            features, refs, query_ids=np.array([1, 4, 7]),
            query_batch=2, ref_batch=3,
        )
        np.testing.assert_allclose(subset, full[[1, 4, 7]], atol=1e-7)
        for scheme in ("B0", "R1a", "R1b-x30", "R1b-k3", "R2"):
            kwargs = (
                {"raw_x30_window_scores": np.arange(8, dtype=np.float32)}
                if scheme == "R2" else {}
            )
            score = s7.score_patch_grid(
                features, starts, refs, scheme=scheme,
                query_batch=2, ref_batch=3, **kwargs,
            )
            self.assertEqual(score.shape, (8, 225))
            self.assertTrue(np.isfinite(score).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)

