from __future__ import annotations

import unittest

import numpy as np

from s6_analysis import (
    analyze_w1a,
    analyze_w1b,
    average_precision,
    fit_method_scale_floor,
    fixed_candidate_budget,
    holm_adjust,
    paired_w3_comparisons,
    route_from_analyses,
    route_stage6,
    z_score,
)


def realistic_anchor_records() -> dict[str, dict[str, list[float]]]:
    records = {}
    for method, multiplier in (("pcw_k3", 1.0), ("clear_pcw_k3", 1.7)):
        groups = {}
        for index in range(40):
            scale = multiplier * (0.8 + index / 100)
            offset = 4.0 + index * 0.03
            groups[f"source-{index:02d}"] = (
                offset + scale * np.linspace(-5.0, 5.0, 11)
            ).tolist()
        records[method] = groups
    return records


def synthetic_w1a_records(floor: dict) -> list[dict]:
    records = []
    for index in range(40):
        group_id = f"source-{index:02d}"
        calibration = floor["groups"][group_id]
        scale = calibration["denominator"]
        a = 2.0 + index / 10
        normal = {
            "A": a,
            "A_X30": a + 0.2 * scale,
            "B": a - 0.15 * scale,
            "C": a + 0.50 * scale,
            "D": a + 0.25 * scale,
            "DELETE": a + 0.01 * scale,
        }
        weak = {
            "A": a,
            "A_X30": a + 0.2 * scale,
            "B": a - 0.40 * scale,
            "C": a + 0.50 * scale,
            "D": a + 0.10 * scale,
            "DF_Q0": a - 0.10 * scale,
            "DF_Q1": a + 0.20 * scale,
            "DELETE": a + 0.01 * scale,
        }
        for target, scores in (("normal", normal), ("weak", weak)):
            records.append(
                {
                    "group_id": group_id,
                    "target": target,
                    "a_score": a,
                    "iqr_a": calibration["iqr"],
                    "mad_a": calibration["mad_scaled"],
                    "epsilon_m": floor["epsilon_m"],
                    "q1_spike_clipped_fraction": 0.0 if index % 5 == 0 else 0.25,
                    "scores": scores,
                }
            )
    return records


def synthetic_w1b_records() -> list[dict]:
    records = []
    for index in range(12):
        offset = index / 1000
        cells = {
            "u0_c0": offset,
            "u0_c1": offset + 0.5,
            "u1_c0": offset + 0.5,
            "u1_c1": offset,
        }
        masked = {
            "u0_c0": offset,
            "u0_c1": offset + 0.1,
            "u1_c0": offset + 0.1,
            "u1_c1": offset,
        }
        records.append(
            {
                "group_id": f"periodic-{index:02d}",
                "period": 80,
                "quality_pass": index != 11,
                "render_clipping_fractions": {
                    "u0_c0": 0.0,
                    "u0_c1": 0.0,
                    "u1_c0": 0.0,
                    "u1_c1": 0.75 if index == 10 else 0.0,
                },
                "z_cells": cells,
                "z_masked_cells": masked,
                "local_cells": {
                    "u0_c0": 0.1,
                    "u0_c1": 0.12,
                    "u1_c0": 0.12,
                    "u1_c1": 0.1,
                },
                "nearest_reference_offsets": {
                    "c0": {"left": 30, "right": 30},
                    "c1": {"left": 55, "right": 5},
                },
            }
        )
    return records


class S6AnalysisSyntheticTests(unittest.TestCase):
    def test_method_specific_floor_uses_all_40_clean_anchor_groups(self):
        data = realistic_anchor_records()
        pcw = fit_method_scale_floor(data["pcw_k3"], method="pcw_k3")
        clear = fit_method_scale_floor(
            data["clear_pcw_k3"], method="clear_pcw_k3"
        )
        self.assertEqual(pcw["group_count"], 40)
        self.assertEqual(pcw["anchor_count_per_group"], 11)
        self.assertGreater(pcw["epsilon_m"], 0)
        self.assertAlmostEqual(clear["epsilon_m"] / pcw["epsilon_m"], 1.7)
        self.assertEqual(
            sum(row["below_epsilon"] for row in pcw["groups"].values()),
            pcw["low_iqr_group_count"],
        )
        with self.assertRaises(ValueError):
            fit_method_scale_floor(
                {"too-few": [1.0] * 11}, method="pcw_k3"
            )
        with self.assertRaises(ValueError):
            fit_method_scale_floor(
                {**data["pcw_k3"], "source-00": [0.0] * 10},
                method="pcw_k3",
            )

    def test_z_scale_uses_fixed_group_floor_and_rejects_zero(self):
        self.assertAlmostEqual(z_score(4.0, 2.0, 0.5, 1.0), 2.0)
        with self.assertRaises(ValueError):
            z_score(4.0, 2.0, 0.0, 0.0)

    def test_known_effects_recover_w1a_w1b_and_fixed_routing(self):
        floor = fit_method_scale_floor(
            realistic_anchor_records()["pcw_k3"], method="pcw_k3"
        )
        w1a = analyze_w1a(synthetic_w1a_records(floor), replicates=2000)
        w1b = analyze_w1b(synthetic_w1b_records(), replicates=2000)
        self.assertAlmostEqual(
            w1a["targets"]["normal"]["delta_q"]["estimate"], 0.5
        )
        self.assertAlmostEqual(
            w1a["targets"]["weak"]["delta_r"]["estimate"], -0.4
        )
        self.assertAlmostEqual(
            w1a["targets"]["weak"]["df_minus_r1"]["estimate"], 0.3
        )
        self.assertAlmostEqual(
            w1b["primary"]["estimates"]["c_ctx"]["estimate"], 0.5
        )
        self.assertAlmostEqual(
            w1b["primary"]["estimates"]["c_ctx_minus_mask"]["estimate"], 0.4
        )
        self.assertEqual(w1b["primary"]["n_groups"], 10)
        self.assertEqual(w1b["seam_quality_pass_groups"], 11)
        self.assertEqual(w1b["rendering_quality_pass_groups"], 11)
        self.assertEqual(w1b["rendering_excluded_from_primary_groups"], 1)
        self.assertEqual(
            w1a["targets"]["normal"]["q1_spike_truncation"][
                "truncated_group_target_count"
            ],
            32,
        )
        self.assertEqual(
            w1a["targets"]["normal"]["q1_spike_truncation"][
                "untruncated_group_count"
            ],
            8,
        )
        self.assertIsNotNone(
            w1a["targets"]["normal"]["q1_spike_truncation"][
                "untruncated_delta_q_sensitivity"
            ]
        )
        route = route_from_analyses(w1a, w1b)
        self.assertEqual(route["routing"]["Q"]["decision"], "FULL_W2_Q")
        self.assertEqual(route["routing"]["R"]["decision"], "W2_R")
        self.assertEqual(set(route["holm"]["family"]), {"Q", "R"})
        self.assertEqual(
            w1a["contract"]["bootstrap_unit"], "source group"
        )
        self.assertIn(
            "leave_one_group_out_mean_range",
            w1a["targets"]["normal"]["delta_q"],
        )
        self.assertIn("mad_sensitivity", w1a["targets"]["normal"]["delta_q"])

    def test_completed_q2_q3_route_does_not_overclaim_context(self):
        q_path = {
            "q1": {"established": True},
            "q2": {"established": True},
            "q3": {"established": False},
        }
        r_path = {"established": False, "r1": {"established": False}, "r2": {"established": False}}
        route = route_stage6(q_path, r_path)
        self.assertEqual(
            route["Q"]["decision"],
            "NARROW_ANTI_HALO_W2_Q_W1B_NOT_SUPPORTED",
        )
        self.assertEqual(route["R"]["decision"], "NO_W2_R")

    def test_holm_is_monotone_and_bounded(self):
        adjusted = holm_adjust({"q": 0.01, "r": 0.04, "third": 0.8})
        self.assertEqual(adjusted, {"q": 0.03, "r": 0.08, "third": 0.8})
        self.assertTrue(all(0 <= value <= 1 for value in adjusted.values()))

    def test_w3_paired_contracts_average_random_seeds_within_group(self):
        def rows(offset, seed_repeats=1):
            result = []
            for group in range(30):
                for seed in range(seed_repeats):
                    result.append(
                        {
                            "group_id": f"w3-{group:02d}",
                            "vus_pr": 0.8 - offset + (seed * 0.02),
                            "average_precision": 0.7 - offset,
                            "candidate_recall_1pct": 0.6 - offset,
                        }
                    )
            return result

        comparisons = paired_w3_comparisons(
            {
                "zero_shot_common_pipeline": {
                    "clip": rows(0.0),
                    "dino": rows(0.1),
                    "random_vit": rows(0.2, seed_repeats=2),
                    "raw": rows(0.3),
                },
                "native_reference_pipeline": {
                    "clip": rows(0.0),
                    "dino": rows(0.1),
                    "random_vit": rows(0.2, seed_repeats=2),
                    "raw": rows(0.3),
                },
            },
            replicates=1000,
        )
        self.assertEqual(len(comparisons), 2)
        random_effect = comparisons["zero_shot_common_pipeline"]["random_vit"]["vus_pr"]
        self.assertAlmostEqual(random_effect["estimate"], 0.19, places=6)
        self.assertEqual(len(random_effect["group_ids"]), 30)

    def test_average_precision_and_candidate_budget_known_effect(self):
        self.assertAlmostEqual(
            average_precision([0.1, 0.9, 0.2, 0.8], [0, 1, 0, 1]), 1.0
        )
        labels = np.zeros(2400, dtype=np.uint8)
        labels[900:930] = 1
        scores = np.zeros(2400, dtype=np.float64)
        scores[900:930] = 10.0
        result = fixed_candidate_budget(scores, labels)
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["event_count"], 1)
        self.assertEqual(result["fractions"]["1%"]["event_recall"], 1.0)
        self.assertGreaterEqual(
            result["fractions"]["1%"]["budget"], 1
        )


if __name__ == "__main__":
    unittest.main()
