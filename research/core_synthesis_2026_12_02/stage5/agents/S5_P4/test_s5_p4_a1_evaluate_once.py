#!/usr/bin/env python3
"""Synthetic-only tests for A1 metric, common-set, and decision gates."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import numpy as np

MODULE_PATH = Path(__file__).with_name("s5_p4_a1_evaluate_once.py")
SPEC = importlib.util.spec_from_file_location("s5_p4_a1_evaluate_once", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
evaluate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluate)


def synthetic_scores(length: int, offset: float = 0.0) -> dict[str, np.ndarray]:
    base = np.linspace(0.0, 1.0, length, dtype=np.float32) + offset
    return {method: base + index * 0.001 for index, method in enumerate(evaluate.METHODS)}


def synthetic_metric(score: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(score[np.asarray(labels) == 1]))


def synthetic_ap(labels: np.ndarray, score: np.ndarray) -> float:
    return float(np.mean(np.asarray(score)[np.asarray(labels) == 1]))


class PrimaryDecisionTests(unittest.TestCase):
    def test_four_registered_primary_decisions(self) -> None:
        self.assertEqual(evaluate.classify_primary(0.03, 0.001, 0.08), "SUPPORTED")
        self.assertEqual(evaluate.classify_primary(0.02, 0.001, 0.08), "POSITIVE_SMALL")
        self.assertEqual(evaluate.classify_primary(0.08, -0.01, 0.12), "INCONCLUSIVE")
        self.assertEqual(evaluate.classify_primary(-0.03, -0.08, -0.001), "HARMFUL")

    def test_zero_is_inconclusive_boundary(self) -> None:
        self.assertEqual(evaluate.classify_primary(0.1, 0.0, 0.2), "INCONCLUSIVE")
        self.assertEqual(evaluate.classify_primary(-0.1, -0.2, 0.0), "INCONCLUSIVE")

    def test_invalid_interval_fails_closed(self) -> None:
        with self.assertRaises(RuntimeError):
            evaluate.classify_primary(0.1, 0.2, 0.1)


class SyntheticEvaluationTests(unittest.TestCase):
    def test_common_valid_set_and_patient_pairing(self) -> None:
        records = [
            {
                "record_id": "synthetic-1",
                "patient_id": "P1",
                "labels": np.array([0, 1, 0, 1], dtype=np.uint8),
                "scores": synthetic_scores(4),
            },
            {
                "record_id": "synthetic-2",
                "patient_id": "P1",
                "labels": np.array([1, 0, 1, 0], dtype=np.uint8),
                "scores": synthetic_scores(4, 0.1),
            },
            {
                "record_id": "synthetic-no-positive",
                "patient_id": "P2",
                "labels": np.zeros(4, dtype=np.uint8),
                "scores": synthetic_scores(4),
            },
            {
                "record_id": "synthetic-no-negative",
                "patient_id": "P3",
                "labels": np.ones(4, dtype=np.uint8),
                "scores": synthetic_scores(4),
            },
        ]
        result = evaluate.evaluate_dataset_arrays(
            records,
            metric=synthetic_metric,
            ap_metric=synthetic_ap,
            patient_bootstrap=True,
        )
        self.assertEqual(result["n_records_common_valid"], 2)
        self.assertEqual(result["n_patients_common_valid"], 1)
        self.assertEqual(result["exclusions"], {"no_positive": 1, "no_negative": 1})
        self.assertEqual(result["primary_R4_minus_PCW_x30_patient_bootstrap"]["n_patients"], 1)
        self.assertEqual(len(result["per_record_metrics"]), 2)

    def test_missing_method_is_rejected(self) -> None:
        scores = synthetic_scores(4)
        del scores["FIXED"]
        with self.assertRaises(RuntimeError):
            evaluate.evaluate_dataset_arrays(
                [{
                    "record_id": "synthetic",
                    "patient_id": "P1",
                    "labels": np.array([0, 1, 0, 1], dtype=np.uint8),
                    "scores": scores,
                }],
                metric=synthetic_metric,
                ap_metric=synthetic_ap,
                patient_bootstrap=True,
            )

    def test_primary_estimand_weights_patients_not_record_count(self) -> None:
        records = []
        for record_id, patient_id, difference in (
            ("p1-a", "P1", 0.05),
            ("p1-b", "P1", 0.05),
            ("p2-a", "P2", -0.10),
        ):
            scores = synthetic_scores(4)
            base = scores["R4"]
            scores["R4"] = base + difference / 2
            scores["PCW_x30"] = base - difference / 2
            records.append({
                "record_id": record_id,
                "patient_id": patient_id,
                "labels": np.array([0, 1, 0, 1], dtype=np.uint8),
                "scores": scores,
            })
        result = evaluate.evaluate_dataset_arrays(
            records,
            metric=synthetic_metric,
            ap_metric=synthetic_ap,
            patient_bootstrap=True,
        )
        primary = result["primary_R4_minus_PCW_x30_patient_bootstrap"]
        self.assertAlmostEqual(primary["point_estimate"], -0.025)
        self.assertEqual(primary["n_patients"], 2)
        patient_differences = {
            row["patient_id"]: row["difference"]
            for row in primary["patient_differences"]
        }
        self.assertAlmostEqual(patient_differences["P1"], 0.05)
        self.assertAlmostEqual(patient_differences["P2"], -0.10)

    def test_nonfinite_score_is_rejected(self) -> None:
        scores = synthetic_scores(4)
        scores["FUSE"][2] = np.nan
        with self.assertRaises(RuntimeError):
            evaluate.evaluate_dataset_arrays(
                [{
                    "record_id": "synthetic",
                    "patient_id": "P1",
                    "labels": np.array([0, 1, 0, 1], dtype=np.uint8),
                    "scores": scores,
                }],
                metric=synthetic_metric,
                ap_metric=synthetic_ap,
                patient_bootstrap=True,
            )

    def test_no_common_valid_record_fails(self) -> None:
        with self.assertRaises(RuntimeError):
            evaluate.evaluate_dataset_arrays(
                [{
                    "record_id": "synthetic",
                    "patient_id": "P1",
                    "labels": np.zeros(4, dtype=np.uint8),
                    "scores": synthetic_scores(4),
                }],
                metric=synthetic_metric,
                ap_metric=synthetic_ap,
                patient_bootstrap=True,
            )

    def test_bootstrap_is_deterministic(self) -> None:
        values = {"P1": 0.02, "P2": 0.04, "P3": 0.08}
        first = evaluate.paired_patient_bootstrap(values, replicates=2000)
        second = evaluate.paired_patient_bootstrap(values, replicates=2000)
        self.assertEqual(first, second)
        self.assertEqual(first["n_patients"], 3)
        self.assertEqual(first["leave_one_patient_out_min"], 0.03)

    def test_unit_equal_means_do_not_weight_units_by_record_count(self) -> None:
        records = []
        for record_id, unit, difference in (
            ("p1-a", "P1", 0.10),
            ("p1-b", "P1", 0.10),
            ("p2-a", "P2", -0.10),
        ):
            scores = synthetic_scores(4)
            scores["R4"] = scores["PCW_x30"] + difference
            records.append({
                "record_id": record_id,
                "patient_id": unit,
                "labels": np.array([0, 1, 0, 1], dtype=np.uint8),
                "scores": scores,
            })
        result = evaluate.evaluate_unit_weighted(
            records,
            frozen_evaluator=evaluate.import_frozen_evaluator(
                MODULE_PATH.with_name("s5_p4_a1_evaluate.py")
            ),
            metric=synthetic_metric,
            ap_metric=synthetic_ap,
            unit_name="patient",
            primary=False,
        )
        self.assertEqual(result["n_records_common_valid"], 3)
        self.assertEqual(result["n_units_common_valid"], 2)
        self.assertAlmostEqual(
            result["unit_equal_method_means_vus_pr"]["R4"]
            - result["unit_equal_method_means_vus_pr"]["PCW_x30"],
            0.0,
        )
        self.assertIsNone(result["primary_R4_minus_PCW_x30_patient_bootstrap"])


if __name__ == "__main__":
    unittest.main()
