from __future__ import annotations

import unittest

import numpy as np

from s6_evaluation import (
    evaluate_w3_collection,
    evaluate_w3_group,
    summarize_w1c,
)
from s6_w1c_scoring import fixed_reference_starts, score_w1c_replays


def fake_vus(scores, labels):
    del labels
    return float(np.mean(np.asarray(scores)))


def w3_fixture(group_index: int):
    labels = np.zeros(2400, dtype=np.uint8)
    labels[900:930] = 1
    base = np.linspace(0.0, 1.0, len(labels))
    base[900:930] += 2.0 + group_index / 100.0
    contracts = {}
    for contract_index, contract in enumerate(
        ("zero_shot_common_pipeline", "native_reference_pipeline")
    ):
        contracts[contract] = {
            "clip": base,
            "dino": base - 0.1,
            "random_vit": {
                "seed20261213": base - 0.15,
                "seed20261214": base - 0.25,
            },
            "raw": base - 0.3,
            "dino_v2": base - 0.05 - contract_index / 100,
        }
    return labels, contracts


class S6EvaluationSyntheticTests(unittest.TestCase):
    def test_w3_whole_sequence_exclusion_and_paired_primary_comparisons(self):
        labels, contracts = w3_fixture(0)
        one = evaluate_w3_group(
            "w3-0", labels, contracts, vus_pr=fake_vus
        )
        self.assertEqual(one["status"], "SCORED")
        self.assertAlmostEqual(
            one["contracts"]["native_reference_pipeline"]["random_vit"][
                "average_precision"
            ],
            1.0,
        )
        excluded = evaluate_w3_group(
            "no-positive", np.zeros(300, dtype=np.uint8), contracts, vus_pr=fake_vus
        )
        self.assertEqual(excluded["exclusion_reason"], "no_positive_labels")

        groups = []
        for index in range(30):
            y, scores = w3_fixture(index)
            groups.append(
                {
                    "group_id": f"w3-{index:02d}",
                    "labels": y,
                    "point_scores_by_contract": scores,
                }
            )
        groups.append(
            {
                "group_id": "all-normal",
                "labels": np.zeros(500, dtype=np.uint8),
                "point_scores_by_contract": contracts,
            }
        )
        report = evaluate_w3_collection(
            groups, vus_pr=fake_vus, bootstrap_replicates=1000
        )
        self.assertEqual(report["eligible_group_count"], 30)
        self.assertEqual(report["excluded_group_count"], 1)
        self.assertEqual(len(report["paired_primary_comparisons"]), 2)
        self.assertAlmostEqual(
            report["paired_primary_comparisons"][
                "zero_shot_common_pipeline"
            ]["random_vit"]["average_precision"]["estimate"],
            0.0,
        )
        self.assertEqual(
            report["contract"]["random_vit"],
            "two fixed seed point scores averaged within each group",
        )

    def test_w1c_replays_hold_22_references_and_left_stays_causal(self):
        candidates = np.arange(0, 2401, 60, dtype=np.int64)
        query = 1200
        symmetric = fixed_reference_starts(query, candidates)
        left = fixed_reference_starts(query, candidates, left_only=True)
        self.assertEqual(len(symmetric), 22)
        self.assertEqual(len(left), 17)
        self.assertTrue(all(start + 240 <= query for start in left))

        rng = np.random.default_rng(91)
        token_map = {
            int(start): rng.normal(size=(225, 10)).astype(np.float32)
            for start in candidates
        }
        clean = np.stack([token_map[int(start)] for start in candidates[:22]])
        normal = [0, 60, 120, 180, 240]
        other = [300, 360, 420, 480, 540]
        result = score_w1c_replays(
            tokens_by_method={
                "pcw": token_map,
                "left": token_map,
                "denoise": token_map,
                "clear": token_map,
            },
            clean_reference_tokens_by_method={
                "pcw": clean,
                "left": clean,
                "denoise": clean,
                "clear": clean,
            },
            query_start=query,
            event_point=1320,
            candidate_starts=candidates,
            readout=lambda grid, starts, length, window: np.full(
                length, float(np.asarray(grid).mean())
            ),
            normal_replacements={
                "pcw": normal,
                "denoise": normal,
                "clear": normal,
                "left": [0, 60, 120, 180, 240],
            },
            other_event_replacements={
                "pcw": other,
                "denoise": other,
                "clear": other,
                "left": [300, 360, 420, 480, 540],
            },
        )
        for method in ("pcw", "left", "denoise", "clear"):
            self.assertIsNotNone(result[method]["baseline"])
            self.assertIsNotNone(result[method]["random_normal"])
            self.assertIsNotNone(result[method]["other_event"])
            baseline_count = result[method]["baseline_details"]["reference_count"]
            self.assertEqual(
                result[method]["random_normal_details"]["reference_count"],
                baseline_count,
            )
            self.assertEqual(
                result[method]["other_event_details"]["reference_count"],
                baseline_count,
            )
            self.assertEqual(baseline_count, 17 if method == "left" else 22)
        self.assertTrue(
            all(
                start + 240 <= query
                for start in result["left"]["other_event_details"][
                    "reference_starts"
                ][0:1]
            )
        )

    def test_w1c_descriptive_summary_keeps_view_and_replay_identity(self):
        result = summarize_w1c(
            [
                {
                    "group_id": "multi-1",
                    "events": [
                        {
                            "event_index": 0,
                            "event_point": 120,
                            "covering_view_scores": [
                                {
                                    "start": 0,
                                    "contains_other_event": False,
                                    "method": "pcw",
                                    "score": 0.2,
                                },
                                {
                                "start": 60,
                                "contains_other_event": True,
                                "method": "pcw",
                                "score": None,
                                "status": "NOT_APPLICABLE",
                                "reason": "no_legal_reference",
                                },
                            ],
                            "replay_scores": {
                                "pcw": {
                                    "baseline": 0.3,
                                    "random_normal": 0.2,
                                    "other_event": 0.5,
                                    "normal_replay_available": True,
                                    "other_event_replay_available": True,
                                }
                            },
                        }
                    ],
                }
            ]
        )
        self.assertEqual(result["status"], "DESCRIPTIVE_ONLY")
        self.assertEqual(result["operation_i"]["view_count"], 1)
        self.assertEqual(result["operation_i"]["unavailable_view_count"], 1)
        self.assertEqual(
            result["operation_i"]["unavailable_views"][0]["reason"],
            "no_legal_reference",
        )
        self.assertAlmostEqual(
            result["operation_ii"]["events"][0]["normal_delta"], -0.1
        )
        self.assertAlmostEqual(
            result["operation_ii"]["events"][0]["other_event_delta"], 0.2
        )


if __name__ == "__main__":
    unittest.main()
