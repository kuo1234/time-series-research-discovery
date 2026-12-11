from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "S6_W0"))
sys.path.insert(0, str(HERE.parent / "S6_E1"))

from e1_analysis import analyze_w1bp
from run_w2q_analysis import (
    REQUIRED_CONTRASTS,
    _candidate_group_values,
    _benign_pair_group_sensitivity,
    _seed_family_summary,
    _average_precision_score,
    halo_profile,
    w1a_weak_probe_labels,
)


class W2QAnalysisTests(unittest.TestCase):
    def test_required_model_contrasts_are_reported_separately(self):
        self.assertEqual(
            REQUIRED_CONTRASTS,
            (("Q1", "Q0"), ("Q2", "Q1"), ("Q2", "Q3")),
        )

    def test_seed_family_summary_keeps_group_pairing_and_weak_ap_scope_explicit(self):
        rows = []
        for arm_index, arm in enumerate(("Q0", "Q1", "Q2", "Q3")):
            for group, offset in (("g1", 0.0), ("g2", 0.2)):
                rows.append(
                    {
                        "seed": 20261208,
                        "arm": arm,
                        "group": group,
                        "stratum": "MULTI",
                        "vus_pr": arm_index / 10 + offset,
                        "point_ap": arm_index / 20 + offset,
                        "primary_halo": arm_index / 100 + offset,
                        "event_recall_1pct": arm_index / 5 + offset,
                        "long_event_coverage_1pct": arm_index / 4 + offset,
                    }
                )
        result = _seed_family_summary(rows, family_key="stratum")
        family = result["20261208"]["MULTI"]
        self.assertAlmostEqual(
            family["paired_contrasts"]["Q1-Q0"]["vus_pr"]["estimate"], 0.1
        )
        self.assertEqual(
            family["paired_contrasts"]["Q2-Q1"]["primary_halo"]["n_groups"], 2
        )
        self.assertEqual(
            family["weak_event_ap"]["status"],
            "NOT_SEPARATELY_IDENTIFIABLE_FROM_FROZEN_BINARY_LABELS",
        )

    def test_average_precision_matches_threshold_tie_and_empty_positive_contracts(self):
        self.assertAlmostEqual(
            _average_precision_score(
                np.asarray([1, 0, 1]), np.asarray([0.9, 0.9, 0.1])
            ),
            7.0 / 12.0,
        )
        self.assertEqual(
            _average_precision_score(
                np.asarray([0, 0]), np.asarray([0.2, 0.8])
            ),
            0.0,
        )

    def test_benign_pair_group_sensitivity_drops_only_the_named_group(self):
        def estimate(values):
            return {"group_values": values}

        natural = {
            "paired_contrasts": {
                "Q2-Q1": {
                    "primary_halo": estimate({"g1": -0.2, "g2": -0.1, "g3": 0.3}),
                    "long_event_coverage_1pct": estimate(
                        {"g1": 0.01, "g2": -0.01, "g3": 0.2}
                    ),
                    "vus_pr": estimate({"g1": 0.02, "g2": 0.0, "g3": -0.1}),
                },
                "Q2-Q3": {
                    "primary_halo": estimate({"g1": -0.15, "g2": -0.05, "g3": 0.4})
                },
            }
        }
        probes = {
            "W1a": {
                "ensemble": {
                    "paired_contrasts": {
                        "Q2-Q1": {
                            "weak_C_ap": estimate(
                                {"g1": 0.02, "g2": 0.03, "g3": -0.5}
                            )
                        }
                    }
                }
            },
            "W1b_prime": {
                "ensemble": {
                    "paired_contrasts": {
                        "Q2-Q1": {
                            "c_ctx": estimate({"g1": 0.1, "g2": 0.2, "g3": 0.9})
                        }
                    }
                }
            },
        }
        result = _benign_pair_group_sensitivity(
            natural=natural,
            probes=probes,
            primary_all_guards_pass=True,
            excluded_group="g3",
        )
        self.assertEqual(result["status"], "DESCRIPTIVE_SENSITIVITY_ONLY")
        self.assertFalse(result["primary_conclusion_changed"])
        self.assertTrue(result["estimates"]["Q2-Q1_primary_halo"]["excluded_group_removed"])
        self.assertEqual(
            result["estimates"]["Q2-Q1_primary_halo"]["group_values"],
            {"g1": -0.2, "g2": -0.1},
        )
        self.assertAlmostEqual(
            result["estimates"]["Q2-Q1_weak_C_probe_AP"]["estimate"], 0.025
        )

    def test_halo_profile_uses_nearest_boundary_and_far_eligibility(self):
        labels = np.zeros(5_000, dtype=np.uint8)
        labels[2_000:2_020] = 1
        scores = np.zeros(5_000, dtype=np.float64)
        scores[1_940:1_984] = 10.0
        result = halo_profile(scores, labels)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["event_count"], 1)
        self.assertGreater(result["halo"], 0.0)
        self.assertEqual(result["bin_counts"]["1-16"], 32)
        self.assertEqual(result["bin_counts"]["17-60"], 88)
        self.assertEqual(result["bin_counts"][">960"], 3_060)

    def test_halo_profile_marks_short_far_normal_region_not_applicable(self):
        labels = np.zeros(1_500, dtype=np.uint8)
        labels[600:620] = 1
        result = halo_profile(np.linspace(0.0, 1.0, len(labels)), labels)
        self.assertEqual(
            result["status"],
            "NOT_APPLICABLE_FAR_NORMAL_LT_240_OR_EMPTY_LOCAL_BIN",
        )
        self.assertIsNone(result["halo"])

    def test_weak_probe_ap_labels_both_target_and_injected_anomaly(self):
        target_only = w1a_weak_probe_labels(include_nuisance_point=False)
        target_and_nuisance = w1a_weak_probe_labels(include_nuisance_point=True)
        self.assertEqual(np.flatnonzero(target_only).tolist(), list(range(105, 135)))
        self.assertEqual(
            np.flatnonzero(target_and_nuisance).tolist(),
            [60, *range(105, 135)],
        )

    def test_candidate_tertiles_are_per_sequence_then_group_weighted(self):
        sequence_rows = [
            {
                "group": "g1",
                "candidate": {
                    "Q0": {
                        "status": "OK",
                        "fractions": {
                            "1%": {
                                "event_recall": 0.4,
                                "unique_point_coverage_fraction": 0.2,
                                "budget": 2,
                                "selected_starts": [0, 240],
                                "event_recall_by_length_tertile": {
                                    "short": 0.0,
                                    "medium": 0.5,
                                    "long": 1.0,
                                },
                            }
                        },
                    }
                },
            },
            {
                "group": "g1",
                "candidate": {
                    "Q0": {
                        "status": "OK",
                        "fractions": {
                            "1%": {
                                "event_recall": 0.8,
                                "unique_point_coverage_fraction": 0.4,
                                "budget": 4,
                                "selected_starts": [0, 120, 240, 360],
                                "event_recall_by_length_tertile": {
                                    "short": 1.0,
                                    "medium": None,
                                    "long": 0.0,
                                },
                            }
                        },
                    }
                },
            },
            {
                "group": "g2",
                "candidate": {
                    "Q0": {
                        "status": "OK",
                        "fractions": {
                            "1%": {
                                "event_recall": 0.5,
                                "unique_point_coverage_fraction": 0.3,
                                "budget": 3,
                                "selected_starts": [0, 120, 240],
                                "event_recall_by_length_tertile": {
                                    "short": 0.0,
                                    "medium": 0.0,
                                    "long": 1.0,
                                },
                            }
                        },
                    }
                },
            },
        ]
        result = _candidate_group_values(sequence_rows, arm="Q0", fraction="1%")
        self.assertAlmostEqual(result["event_recall"]["g1"], 0.6)
        self.assertAlmostEqual(result["event_recall"]["g2"], 0.5)
        self.assertAlmostEqual(
            result["unique_point_coverage_fraction"]["g1"], 0.3
        )
        self.assertAlmostEqual(
            result["unique_point_coverage_fraction"]["g2"], 0.3
        )
        self.assertEqual(result["mean_candidate_budget"], {"g1": 3.0, "g2": 3.0})
        self.assertEqual(result["mean_selected_candidates"], {"g1": 3.0, "g2": 3.0})
        self.assertEqual(result["long"], {"g1": 0.5, "g2": 1.0})

    def test_w1bp_context_analysis_keeps_primary_and_seam_contracts(self):
        records = []
        cells = ("u0_c0", "u0_c1", "u1_c0", "u1_c1")
        for index in range(13):
            raw = {
                "u0_c0": 1.0,
                "u0_c1": 2.0 + index / 100,
                "u1_c0": 2.0,
                "u1_c1": 1.0,
            }
            masked = {name: 1.0 for name in cells}
            records.append(
                {
                    "group_id": f"g{index}",
                    "period": 120,
                    "z_cells": raw,
                    "z_masked_cells": masked,
                    "raw_cells": raw,
                    "raw_masked_cells": masked,
                    "mad_cells": raw,
                    "mad_masked_cells": masked,
                    "render_clipping_fractions": {
                        name: 0.1 for name in cells
                    },
                    "quality_pass": index < 7,
                }
            )
        result = analyze_w1bp(records, replicates=200)
        self.assertEqual(result["primary"]["n_groups"], 13)
        self.assertEqual(result["seam_sign_check"]["n_seam_subset"], 7)
        self.assertGreater(
            result["primary"]["estimates"]["c_ctx"]["estimate"], 0.0
        )


if __name__ == "__main__":
    unittest.main()
