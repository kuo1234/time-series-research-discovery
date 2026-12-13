#!/usr/bin/env python3
"""Synthetic-only S7-P3 contract tests; never load production labels/scores."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
P2_DIR = HERE.parent / "S7_P2"
EDB_DIR = HERE.parent / "S7_EDB"
for directory in (P2_DIR, EDB_DIR, HERE):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import p3_eval
import p3_model
import p3_pipeline
import p3_runner
import s7_edb_system_selector as edb_selector
import test_s7_p2_synthetic as p2_synthetic


def _targets(labels: np.ndarray, starts: np.ndarray) -> np.ndarray:
    return np.stack([
        labels[int(start):int(start) + 240].reshape(15, 16).mean(axis=1)
        for start in starts
    ]).astype(np.float32)


def _pair_inputs(labels_by_id, groups_by_id=None):
    inputs, targets, records, samples = {}, {}, [], []
    groups_by_id = groups_by_id or {
        sid: f"group-{sid}" for sid in labels_by_id
    }
    for index, (sid, labels) in enumerate(labels_by_id.items()):
        starts = np.asarray([0, 60, 120], dtype=np.int64)
        fixed = np.zeros((len(starts), 15, 2), dtype=np.float32)
        fixed[..., 0] = np.arange(15, dtype=np.float32)[None, :]
        fixed[..., 1] = np.arange(15, dtype=np.float32)[None, :] / 2
        inputs[sid] = SimpleNamespace(
            starts=starts,
            expert_logits=fixed,
        )
        targets[sid] = _targets(np.asarray(labels, dtype=np.uint8), starts)
        records.append({"id": sid, "group_id": groups_by_id[sid]})
        samples.extend((sid, index) for index in range(len(starts)))
    return inputs, targets, records, samples


class _SyntheticMetricHarness:
    @staticmethod
    def evaluate_one(_row, labels, _raw_x, signals):
        positive = np.asarray(labels, dtype=bool)
        output = []
        for method, scores in signals.items():
            values = np.asarray(scores, dtype=np.float64)
            output.extend((
                {
                    "scope": "whole_series",
                    "metric": "VUS-PR",
                    "method": method,
                    "value": float(values[positive].mean()),
                },
                {
                    "scope": "whole_series",
                    "metric": "AUC-PR",
                    "method": method,
                    "value": float(values[~positive].mean()),
                },
            ))
        return output


def _synthetic_oof_evaluation():
    records = p2_synthetic.synthetic_records()
    labels, raw_x, scores = {}, {}, {
        name: {} for name in ("P1", "B0", "P2", "P3-RANK", "P3-PATH")
    }
    gates = {}
    for index, row in enumerate(records):
        sid = str(row["id"])
        label = np.zeros(360, dtype=np.uint8)
        label[80 + index:110 + index] = 1
        labels[sid] = label
        raw_x[sid] = np.linspace(0, 1, len(label), dtype=np.float32)
        base = np.linspace(0.1, 0.9, len(label), dtype=np.float32)
        for method_index, method in enumerate(scores):
            score = base.copy()
            score[label > 0] += method_index * 0.01
            scores[method][sid] = score
        gates[sid] = np.asarray([0.1, 0.2, 0.3, 0.4, 0.9], dtype=np.float32)

    result = p3_eval.evaluate_oof(
        scores_by_method=scores,
        labels_by_id=labels,
        raw_x_by_id=raw_x,
        records=records,
        s4_metrics=_SyntheticMetricHarness,
        fold_by_id={
            sid: fold
            for fold, fold_ids in p2_synthetic.s7.make_outer_folds(
                records
            ).items()
            for sid in fold_ids
        },
        gates_by_arm={"P3-PATH": gates},
        seed_scores_by_arm={
            arm: {
                seed: {
                    sid: values.copy()
                    for sid, values in scores[arm].items()
                }
                for seed in (20261208, 20261209, 20261210)
            }
            for arm in ("P3-RANK", "P3-PATH")
        },
        pair_statistics_by_arm={
            "P3-RANK": [{"effective_pairs": 3, "G_pair": 2}]
        },
    )
    return records, labels, raw_x, scores, gates, result


class RankPairContracts(unittest.TestCase):
    def test_one_pair_per_event_even_for_long_events_and_overlapping_views(self):
        labels = np.zeros(360, dtype=np.uint8)
        labels[20:30] = 1
        labels[100:180] = 1
        inputs, targets, records, samples = _pair_inputs({"series": labels})
        # The first view is sampled twice; it may receive at most one pair per
        # event, and only its first sample occurrence can receive that pair.
        samples = [("series", 0), ("series", 0), ("series", 1), ("series", 2)]
        pairs, stats = p3_model.build_epoch_rank_pairs(
            samples=samples,
            train_labels={"series": labels},
            inputs_by_id=inputs,
            targets_by_id=targets,
            group_by_id={"series": "g"},
            seed=19,
            epoch=1,
        )
        self.assertEqual(stats["effective_pairs"], 2)
        self.assertEqual(stats["G_pair"], 1)
        self.assertAlmostEqual(stats["pair_weight_sum"], 1.0)
        self.assertEqual(len({pair.event_start for pair in pairs}), 2)
        self.assertTrue(all(pair.weight == 0.5 for pair in pairs))
        self.assertTrue(all(pair.sample_position != 1 for pair in pairs))
        self.assertTrue(all(pair.hard_normal_column >= 0 for pair in pairs))

        # Changing one event's duration or adding overlapping views cannot
        # create extra mass for that event.
        shorter = labels.copy()
        shorter[110:180] = 0
        short_inputs, short_targets, _, short_samples = _pair_inputs(
            {"series": shorter}
        )
        short_pairs, short_stats = p3_model.build_epoch_rank_pairs(
            samples=short_samples,
            train_labels={"series": shorter},
            inputs_by_id=short_inputs,
            targets_by_id=short_targets,
            group_by_id={"series": "g"},
            seed=19,
            epoch=1,
        )
        self.assertEqual(short_stats["effective_pairs"], 2)
        self.assertEqual(
            sum(pair.weight for pair in pairs if pair.event_start == 100),
            sum(pair.weight for pair in short_pairs if pair.event_start == 100),
        )

    def test_pair_mass_is_source_group_equal_not_event_count_weighted(self):
        one_event = np.zeros(360, dtype=np.uint8)
        one_event[20:35] = 1
        three_events = np.zeros(360, dtype=np.uint8)
        for start in (20, 90, 160):
            three_events[start:start + 12] = 1
        labels = {"one": one_event, "three": three_events}
        groups = {"one": "g1", "three": "g2"}
        inputs, targets, _records, samples = _pair_inputs(labels, groups)
        pairs, stats = p3_model.build_epoch_rank_pairs(
            samples=samples,
            train_labels=labels,
            inputs_by_id=inputs,
            targets_by_id=targets,
            group_by_id=groups,
            seed=21,
            epoch=3,
        )
        self.assertEqual(stats["effective_pairs"], 4)
        weights_by_group = {}
        for pair in pairs:
            weights_by_group[pair.group_id] = (
                weights_by_group.get(pair.group_id, 0.0) + pair.weight
            )
        self.assertEqual(weights_by_group, {"g1": 0.5, "g2": 0.5})
        self.assertEqual(stats["events_by_group"], {"g1": 1, "g2": 3})

    def test_fixed_hard_normal_tie_break_uses_lower_column_index(self):
        labels = np.zeros(360, dtype=np.uint8)
        labels[20:30] = 1
        inputs, targets, _, samples = _pair_inputs({"series": labels})
        fixed = inputs["series"].expert_logits
        fixed[0, 10, :] = 100
        fixed[0, 11, :] = 100
        pairs, _ = p3_model.build_epoch_rank_pairs(
            samples=samples,
            train_labels={"series": labels},
            inputs_by_id=inputs,
            targets_by_id=targets,
            group_by_id={"series": "g"},
            seed=2,
            epoch=1,
        )
        pair = next(row for row in pairs if row.window_index == 0)
        self.assertEqual(pair.hard_normal_column, 10)

    def test_nonfinite_or_nonbinary_training_labels_fail_closed(self):
        labels = np.zeros(360, dtype=np.float32)
        labels[20:30] = 1
        labels[25] = np.nan
        inputs, targets, _, samples = _pair_inputs(
            {"series": np.nan_to_num(labels, nan=0).astype(np.uint8)}
        )
        with self.assertRaisesRegex(ValueError, "finite binary"):
            p3_model.build_epoch_rank_pairs(
                samples=samples,
                train_labels={"series": labels},
                inputs_by_id=inputs,
                targets_by_id=targets,
                group_by_id={"series": "g"},
                seed=2,
                epoch=1,
            )


class EvaluationContracts(unittest.TestCase):
    def _summary(self, delta, low, high, n=4):
        return {
            "delta": delta,
            "ci95_low": low,
            "ci95_high": high,
            "n_series": n,
            "n_groups": n,
        }

    def _strata(self, ucr=(-0.01, -0.03, 0.01), multi=0.0, single=0.0):
        return {
            "UCR": self._summary(*ucr),
            "TSB-MULTI": self._summary(multi, multi - 0.01, multi + 0.01),
            "TSB-SINGLE": self._summary(single, single - 0.01, single + 0.01),
        }

    def test_holm_family_is_step_down_and_tie_stable(self):
        adjusted = p3_eval.holm_adjust(
            {"P3-PATH": 0.04, "P3-RANK": 0.01}
        )
        self.assertAlmostEqual(adjusted["P3-RANK"]["holm_adjusted_p"], 0.02)
        self.assertAlmostEqual(adjusted["P3-PATH"]["holm_adjusted_p"], 0.04)
        tied = p3_eval.holm_adjust({"b": 0.02, "a": 0.02})
        self.assertEqual(tied["a"]["holm_rank"], 1)
        self.assertEqual(tied["b"]["holm_rank"], 2)
        with self.assertRaises(p3_eval.P3EvaluationError):
            p3_eval.holm_adjust({"bad": np.nan})

    def test_registered_priority_harmful_then_effective_then_small(self):
        self.assertEqual(
            p3_eval.classify_p3_effect(
                self._summary(0.03, 0.01, 0.04),
                self._strata(ucr=(-0.08, -0.10, -0.06)),
                holm_passed=True,
            ),
            "P3_HARMFUL",
        )
        self.assertEqual(
            p3_eval.classify_p3_effect(
                self._summary(0.03, 0.01, 0.05),
                self._strata(),
                holm_passed=True,
            ),
            "P3_EFFECTIVE",
        )
        self.assertEqual(
            p3_eval.classify_p3_effect(
                self._summary(0.01, 0.001, 0.05),
                self._strata(),
                holm_passed=True,
            ),
            "P3_POSITIVE_SMALL",
        )
        self.assertEqual(
            p3_eval.classify_p3_effect(
                self._summary(0.01, 0.001, 0.05),
                self._strata(),
                holm_passed=False,
            ),
            "P3_NO_GAIN",
        )
        with self.assertRaises(p3_eval.P3EvaluationError):
            p3_eval.classify_p3_effect(
                self._summary(np.nan, 0.0, 0.1),
                self._strata(),
                holm_passed=True,
            )

    def test_full_oof_evaluation_emits_centered_holm_and_secondary_metrics(self):
        records, labels, _raw_x, _scores, gates, result = (
            _synthetic_oof_evaluation()
        )
        self.assertEqual(
            result["holm_family"]["arms_in_fixed_order"],
            ["P3-RANK", "P3-PATH"],
        )
        for arm in ("P3-RANK", "P3-PATH"):
            self.assertIn(
                "raw_p_centered_group_bootstrap",
                result["primary_arm_minus_P2"][arm],
            )
            self.assertEqual(
                result["primary_arm_minus_P2"][arm]["overall"][
                    "bootstrap_seed"
                ],
                202712111501,
            )
            self.assertIn(
                result["primary_arm_minus_P2"][arm]["decision"],
                (
                    "P3_HARMFUL",
                    "P3_EFFECTIVE",
                    "P3_POSITIVE_SMALL",
                    "P3_NO_GAIN",
                ),
            )
            self.assertIn(
                "P2",
                result["per_seed_metrics"][arm]["20261208"],
            )
            self.assertIn(
                "VUS-PR",
                result["per_seed_metrics"][arm]["20261208"]["P2"],
            )
        path_weights = result["path_gate_weights"]["P3-PATH"]["UCR"][
            "mean_weight_by_path"
        ]
        for path, expected in {
            "P1": 0.1,
            "B0": 0.2,
            "local": 0.3,
            "contextual": 0.4,
        }.items():
            self.assertAlmostEqual(path_weights[path], expected, places=6)
        self.assertEqual(
            result["rank_pair_statistics"]["P3-RANK"][0]["G_pair"], 2
        )
        broken_gates = {sid: np.asarray([0.1, 0.2, 0.3, 0.3, 0.9])
                        for sid in labels}
        with self.assertRaises(p3_eval.P3EvaluationError):
            p3_eval._summarize_gate_weights(
                {"P3-PATH": broken_gates}, records
            )

    def test_p3_json_outputs_are_readable_by_edb_phase3_reader(self):
        records, _labels, _raw_x, scores, _gates, p3_result = (
            _synthetic_oof_evaluation()
        )

        def synthetic_db_bootstrap(frame, left, right, scope):
            grouped = frame.groupby("unit", sort=True)[[left, right]].mean()
            difference = float((grouped[left] - grouped[right]).mean())
            return {
                "scope": scope,
                "left": left,
                "right": right,
                "n_units": int(len(grouped)),
                "difference": difference,
                "ci_low_2_5": difference - 0.01,
                "ci_high_97_5": difference + 0.01,
            }

        p3_incart = p3_eval.summarize_incart_p5_db_transfer(
            score_by_method=scores,
            vus_by_method={
                method: {
                    sid: float(metric["VUS-PR"])
                    for sid, metric in p3_result["per_id_metrics"][method].items()
                }
                for method in ("P2", "P3-RANK", "P3-PATH")
            },
            patient_by_id={
                str(row["id"]): f"patient-{index // 2}"
                for index, row in enumerate(records)
            },
            p5_db_bootstrap=synthetic_db_bootstrap,
        )
        # Exercise the JSON artifact boundary, then pass both P3 outputs
        # unchanged to the EDB's dedicated P3 reader.
        p3_result = json.loads(json.dumps(p3_result, allow_nan=False))
        p3_incart = json.loads(json.dumps(p3_incart, allow_nan=False))
        per_id = p3_result["per_id_metrics"]
        phase1 = {
            "outer": {
                "oof": [
                    {
                        "id": str(row["id"]),
                        "B0_VUS-PR": per_id["B0"][str(row["id"])]["VUS-PR"],
                        "combo_VUS-PR": per_id["P1"][str(row["id"])]["VUS-PR"],
                    }
                    for row in records
                ]
            }
        }
        phase2 = {
            "per_id_metrics": {
                "P2": per_id["P2"],
            }
        }
        selected_arm, checks = edb_selector._validate_phase3(
            p3_result, p3_incart, phase1, phase2
        )
        self.assertIsNone(selected_arm)
        self.assertEqual(set(checks), {"P3-RANK", "P3-PATH"})
        for arm in ("P3-RANK", "P3-PATH"):
            self.assertIn("p3_decision", checks[arm])
            self.assertIn("incart_point_estimate", checks[arm])

    def test_edb_route_uses_fixed_rank_then_path_order(self):
        overall = self._summary(0.03, 0.01, 0.05)
        b0 = {
            "overall": overall,
            "strata": self._strata(ucr=(-0.01, -0.03, 0.01)),
        }
        evaluation = {
            "primary_arm_minus_P2": {
                "P3-RANK": {
                    "decision": "P3_EFFECTIVE",
                    "holm": {"holm_reject_alpha_0_05": True},
                },
                "P3-PATH": {
                    "decision": "P3_EFFECTIVE",
                    "holm": {"holm_reject_alpha_0_05": True},
                },
            },
            "secondary": {
                "P3-RANK": {"minus_B0": b0},
                "P3-PATH": {"minus_B0": b0},
            },
        }
        incart = {
            "P3-RANK": {"point_estimate": -0.01},
            "P3-PATH": {"point_estimate": 0.01},
        }
        selected = p3_eval.choose_p3_edb_candidate(
            evaluation=evaluation,
            incart_transfer=incart,
            prerequisites_complete=True,
        )
        self.assertEqual(selected["selected_arm"], "P3-RANK")
        with self.assertRaises(p3_eval.P3EvaluationError):
            p3_eval.choose_p3_edb_candidate(
                evaluation=evaluation,
                incart_transfer=incart,
                prerequisites_complete=False,
            )

    def test_incart_db_adapter_uses_patient_unit_frozen_helper(self):
        calls = []

        def frozen_helper(frame, left, right, scope):
            calls.append((left, right, scope, sorted(frame["unit"].unique())))
            grouped = frame.groupby("unit")[[left, right]].mean()
            return {
                "difference": float((grouped[left] - grouped[right]).mean()),
                "n_units": int(frame["unit"].nunique()),
            }

        scores = {
            method: {
                f"id-{i}": np.asarray([float(i), float(i + 1)], dtype=np.float32)
                for i in range(4)
            }
            for method in ("P2", "P3-RANK", "P3-PATH")
        }
        vus = {
            method: {f"id-{i}": 0.1 * i + offset for i in range(4)}
            for method, offset in (
                ("P2", 0.0),
                ("P3-RANK", 0.01),
                ("P3-PATH", -0.01),
            )
        }
        result = p3_eval.summarize_incart_p5_db_transfer(
            score_by_method=scores,
            vus_by_method=vus,
            patient_by_id={f"id-{i}": f"patient-{i // 2}" for i in range(4)},
            p5_db_bootstrap=frozen_helper,
        )
        self.assertEqual(set(result), {"P3-RANK", "P3-PATH"})
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(call[1:] == ("P2", "INCART", ["patient-0", "patient-1"])
                            for call in calls))


class PipelineAndRunnerContracts(unittest.TestCase):
    def test_input_identity_excludes_each_fold_heldout_labels(self):
        records = p2_synthetic.synthetic_records()
        phase1 = p2_synthetic.make_phase1_result(records)
        tokens = p2_synthetic.synthetic_token_inputs(records)
        store = p2_synthetic.SyntheticPointStore(records)
        labels = {}
        for index, row in enumerate(records):
            value = np.zeros(360, dtype=np.uint8)
            value[20 + index * 10:45 + index * 10] = 1
            labels[row["id"]] = value
        folds = p2_synthetic.s7.make_outer_folds(records)
        target_fold = 3
        changed = {sid: value.copy() for sid, value in labels.items()}
        for sid in folds[target_fold]:
            changed[sid] = np.roll(changed[sid], 77)

        first = p3_pipeline.make_input_identity_receipt(
            records=records,
            phase1_result=phase1,
            point_score_store=store,
            token_inputs_by_id=tokens,
            labels_by_id=labels,
            phase1_result_sha256=None,
            token_aggregate_receipt_sha256=None,
        )
        second = p3_pipeline.make_input_identity_receipt(
            records=records,
            phase1_result=phase1,
            point_score_store=p2_synthetic.SyntheticPointStore(records),
            token_inputs_by_id=tokens,
            labels_by_id=changed,
            phase1_result_sha256=None,
            token_aggregate_receipt_sha256=None,
        )
        self.assertEqual(
            first["folds"][str(target_fold)]["identity_sha256"],
            second["folds"][str(target_fold)]["identity_sha256"],
        )
        for sid in folds[target_fold]:
            self.assertNotIn(
                "training_label_sha256",
                first["folds"][str(target_fold)]["inputs_by_id"][sid],
            )

    def test_p2_input_identity_diff_rejects_fold_or_scaler_drift(self):
        records = p2_synthetic.synthetic_records()
        phase1 = p2_synthetic.make_phase1_result(records)
        store = p2_synthetic.SyntheticPointStore(records)
        labels = {
            str(row["id"]): np.tile(
                np.asarray([0, 0, 1, 0], dtype=np.uint8), 90
            )
            for row in records
        }
        identity = p3_pipeline.make_input_identity_receipt(
            records=records,
            phase1_result=phase1,
            point_score_store=store,
            token_inputs_by_id=p2_synthetic.synthetic_token_inputs(records),
            labels_by_id=labels,
            phase1_result_sha256="a" * 64,
            token_aggregate_receipt_sha256="b" * 64,
        )
        p2_receipt = {
            "schema": "s7-p2-nested-training-receipt-v1",
            "status": "PASS_TRAINED",
            "receipt_sha256": "f" * 64,
            "cohort_ids_sha256": identity["cohort_ids_sha256"],
            "phase1_result_sha256": "a" * 64,
            "token_aggregate_receipt": {"sha256": "b" * 64},
            "context_receipt": identity["context_receipt"],
            "folds": [],
            "seeds": [20261208, 20261209, 20261210],
            "modes": ["P2"],
            "outer_predictions_are_oof": True,
        }
        for fold in range(1, 6):
            row = identity["folds"][str(fold)]
            p2_receipt["folds"].append({
                "fold": fold,
                "train_ids_sha256": row["train_ids_sha256"],
                "test_ids_sha256": row["test_ids_sha256"],
                "context_scaler": copy.deepcopy(row["context_scaler"]),
                "phase1_selection_applied_to_train_and_test": {
                    "selection": row["phase1_selection"],
                },
                "fixed_expert_names": {
                    sid: row["inputs_by_id"][sid]["expert_names"]
                    for sid in row["test_ids"]
                },
            })
        diff = p3_pipeline.validate_input_identity_against_p2(
            identity, p2_receipt
        )
        self.assertEqual(diff["status"], "PASS")
        broken = copy.deepcopy(p2_receipt)
        broken["folds"][0]["train_ids_sha256"] = "0" * 64
        with self.assertRaises(p3_pipeline.P3PipelineError):
            p3_pipeline.validate_input_identity_against_p2(identity, broken)

    def test_nested_test_label_permutation_preserves_target_fold_training_artifacts(self):
        records = p2_synthetic.synthetic_records()
        tokens = p2_synthetic.synthetic_token_inputs(records)
        folds = p2_synthetic.s7.make_outer_folds(records)
        target_fold = 2
        heldout = set(map(str, folds[target_fold]))
        labels = {}
        for index, row in enumerate(records):
            value = np.zeros(360, dtype=np.uint8)
            value[30 + index * 9:65 + index * 9] = 1
            labels[str(row["id"])] = value
        permuted = {sid: value.copy() for sid, value in labels.items()}
        for sid in heldout:
            permuted[sid] = np.roll(permuted[sid], 83)
        phase1_a = p2_synthetic.make_label_selected_phase1_result(records, labels)
        phase1_b = p2_synthetic.make_label_selected_phase1_result(records, permuted)
        observed = {}

        def run_once(label, phase1, labels_by_id, output_root):
            store = p2_synthetic.SyntheticPointStore(records)

            def fake_train(*, arm, seed, train_records, test_records,
                           train_labels, inputs_by_id,
                           transformed_context_by_id, checkpoint_path, **_kwargs):
                train_ids = sorted(str(row["id"]) for row in train_records)
                test_ids = sorted(str(row["id"]) for row in test_records)
                self.assertEqual(set(train_labels), set(train_ids))
                self.assertFalse(set(test_ids) & set(train_labels))
                if set(test_ids) == heldout:
                    self.assertFalse(set(train_ids) & heldout)
                fingerprint = hashlib.sha256()
                for sid in train_ids:
                    fingerprint.update(np.asarray(train_labels[sid]).tobytes())
                    fingerprint.update(np.asarray(inputs_by_id[sid].tokens).tobytes())
                    fingerprint.update(
                        np.asarray(transformed_context_by_id[sid]).tobytes()
                    )
                pair_epochs = []
                if set(test_ids) == heldout:
                    refs = {}
                    targets_by_id = {}
                    group_by_id = {}
                    for row in train_records:
                        sid = str(row["id"])
                        group_id = str(row["group_id"])
                        group_by_id[sid] = group_id
                        refs.setdefault(group_id, []).extend(
                            (sid, index)
                            for index in range(len(inputs_by_id[sid].tokens))
                        )
                        targets_by_id[sid] = _targets(
                            np.asarray(train_labels[sid]),
                            np.asarray(inputs_by_id[sid].starts),
                        )
                    rng = np.random.default_rng(int(seed))
                    for epoch in range(1, 11):
                        samples = []
                        for group_id in sorted(refs):
                            pool = refs[group_id]
                            chosen = rng.choice(
                                len(pool),
                                size=256,
                                replace=len(pool) < 256,
                            )
                            samples.extend(pool[int(index)] for index in chosen)
                        order = rng.permutation(len(samples))
                        samples = [samples[int(index)] for index in order]
                        pairs, pair_stats = p3_model.build_epoch_rank_pairs(
                            samples=samples,
                            train_labels=train_labels,
                            inputs_by_id=inputs_by_id,
                            targets_by_id=targets_by_id,
                            group_by_id=group_by_id,
                            seed=seed,
                            epoch=epoch,
                        )
                        pair_epochs.append({
                            "pairs": [
                                (
                                    pair.sample_position,
                                    pair.series_id,
                                    pair.event_start,
                                    pair.event_column,
                                    pair.hard_normal_column,
                                    pair.weight,
                                )
                                for pair in pairs
                            ],
                            "statistics": pair_stats,
                        })
                    fingerprint.update(
                        json.dumps(
                            pair_epochs, sort_keys=True, separators=(",", ":")
                        ).encode()
                    )
                checkpoint = Path(checkpoint_path)
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                checkpoint.write_bytes(fingerprint.digest())
                level = float(np.mean([
                    np.asarray(train_labels[sid]).mean() for sid in train_ids
                ]))
                scores = {
                    sid: np.full(
                        int(inputs_by_id[sid].length),
                        level + int(seed) / 1e6,
                        dtype=np.float32,
                    )
                    for sid in test_ids
                }
                gate_width = 4 if arm == "P3-PATH" else 3
                gates = {
                    sid: np.full(gate_width, 1 / gate_width, dtype=np.float32)
                    for sid in test_ids
                }
                receipt = {
                    "status": "PASS_SYNTHETIC_ONLY",
                    "arm": arm,
                    "seed": int(seed),
                    "train_ids": train_ids,
                    "test_ids": test_ids,
                    "heldout_labels_passed_to_trainer": False,
                    "epoch_pair_statistics": [
                        row["statistics"] for row in pair_epochs
                    ],
                }
                if set(test_ids) == heldout:
                    observed[(label, "checkpoint")] = checkpoint.read_bytes()
                    observed[(label, "pairs")] = pair_epochs
                    observed[(label, "scores")] = {
                        sid: value.copy() for sid, value in scores.items()
                    }
                    observed[(label, "train_ids")] = train_ids
                return scores, gates, receipt

            return p3_pipeline.run_nested_training(
                arm="P3-RANK",
                records=records,
                phase1_result=phase1,
                point_score_store=store,
                token_inputs_by_id=tokens,
                labels_by_id=labels_by_id,
                seeds=(23,),
                device="cpu",
                output_dir=output_root,
                train_one=fake_train,
                allow_synthetic_context=True,
            )

        with tempfile.TemporaryDirectory() as temporary:
            first = run_once(
                "first", phase1_a, labels, Path(temporary) / "first"
            )
            second = run_once(
                "second", phase1_b, permuted, Path(temporary) / "second"
            )
        self.assertEqual(observed[("first", "train_ids")],
                         observed[("second", "train_ids")])
        self.assertEqual(observed[("first", "checkpoint")],
                         observed[("second", "checkpoint")])
        self.assertEqual(observed[("first", "pairs")],
                         observed[("second", "pairs")])
        for sid in heldout:
            np.testing.assert_array_equal(
                observed[("first", "scores")][sid],
                observed[("second", "scores")][sid],
            )
        self.assertFalse(first["receipt"]["heldout_labels_passed_to_trainer"])
        self.assertFalse(second["receipt"]["heldout_labels_passed_to_trainer"])

    def test_runner_blocks_missing_prerequisites_and_phase1_slots(self):
        with self.assertRaises(p3_runner.P3RunBlocked):
            p3_runner.validate_formal_prerequisites({})
        with self.assertRaises(p3_runner.P3RunBlocked):
            p3_runner.acquire_p3_slot(
                Path("/does/not/need/to/exist"),
                5,
                run_id="synthetic",
                expected_host="not-this-host",
            )
        self.assertEqual(p3_runner.SLOT_CHOICES, (6, 7, 8, 9))

    def test_formal_receipt_chain_binds_unlock_p2_and_preflight(self):
        import p3_preflight

        ids = [f"synthetic-{index:03d}" for index in range(589)]
        ids_sha = p3_runner.p2_data.id_list_sha256(ids)
        preflight = {
            "schema": "s7-p3-synthetic-preflight-v1",
            "status": "PASS",
            "synthetic_only": True,
            "host": "kuo",
            "parameter_count": {
                "schema": "s7-p3-parameter-count-v1",
                "P2": 530212,
                "P3-RANK": 530212,
                "P3-PATH": 530277,
                "within_ten_percent": True,
            },
            "batch_benchmark": {
                "schema": "s7-p3-synthetic-batch-benchmark-v1",
                "synthetic_only": True,
                "device": "cuda",
                "within_limit": True,
                "seconds_per_step": {
                    "P2": 1.0,
                    "P3-RANK": 1.1,
                    "P3-PATH": 1.2,
                },
                "ratio_to_P2": {"P3-RANK": 1.1, "P3-PATH": 1.2},
            },
            "code_sha256": {
                name: p3_preflight._sha256(path)
                for name, path in p3_preflight.PREFLIGHT_CODE_FILES.items()
            },
        }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)

            def bind(name, value):
                path = root / f"{name}.json"
                path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
                return {
                    "path": str(path),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }

            token_binding = bind("tokens", {
                "schema": p3_runner.p2_data.TOKEN_AGGREGATE_SCHEMA,
                "status": "complete",
                "n_requested": 589,
                "n_complete": 589,
                "ids_sha256": ids_sha,
                "entries": [{"id": sid} for sid in ids],
            })
            phase1_binding = bind("phase1", {
                "schema": "s7-a4-phase1-result-v1",
                "cohort": {"n_retained": 589},
                "outer": {"oof": [{"id": sid} for sid in ids]},
                "final": {"selected": {"synthetic": True}},
            })
            unlock_binding = bind("unlock", {
                "schema": "s7-a4-eval-unlock-v1",
                "scope": "phase1_candidate_metrics",
                "authorized_by": "Owner",
                "authorization_note": "synthetic contract test",
                "issued_at": "2026-12-11T00:00:00Z",
                "bound": {
                    field: ids_sha if field == "cohort_ids_sha256" else "a" * 64
                    for field in p3_runner.PHASE1_UNLOCK_BINDINGS
                },
            })
            preflight_binding = bind("preflight", preflight)
            p2_binding = bind("p2", {
                "schema": "s7-p2-nested-training-receipt-v1",
                "status": "PASS_TRAINED",
                "cohort_ids_sha256": ids_sha,
                "phase1_result_sha256": phase1_binding["sha256"],
                "token_aggregate_receipt": {"sha256": token_binding["sha256"]},
                "outer_predictions_are_oof": True,
                "folds": [{"fold": fold} for fold in range(1, 6)],
                "seeds": [20261208, 20261209, 20261210],
                "modes": ["P2", "APP", "gate-only"],
            })
            notification_binding = bind("notification", {
                "schema": "s7-p3-main-model-authorization-v1",
                "authorized": True,
                "authorized_by": "main_model",
                "authorization_note": "synthetic contract test",
                "issued_at": "2026-12-11T00:00:00Z",
                "phase1_result_sha256": phase1_binding["sha256"],
                "phase1_unlock_sha256": unlock_binding["sha256"],
                "p2_training_receipt_sha256": p2_binding["sha256"],
                "p3_synthetic_preflight_sha256": preflight_binding["sha256"],
            })
            authorization = {
                "schema": p3_runner.AUTHORIZATION_SCHEMA,
                "host": "kuo",
                "p2_token_aggregate": token_binding,
                "phase1_result": phase1_binding,
                "phase1_unlock": unlock_binding,
                "p2_training_receipt": p2_binding,
                "p3_synthetic_preflight": preflight_binding,
                "main_model_notification": notification_binding,
            }
            checked = p3_runner.validate_formal_prerequisites(authorization)
            self.assertEqual(checked["status"], "PASS_AUTHORIZED")
            self.assertFalse(checked["labels_opened"])
            self.assertFalse(checked["formal_training_started"])


@unittest.skipIf(p3_model.torch is None, "PyTorch is unavailable in this environment")
class TorchOnlyContracts(unittest.TestCase):
    def test_parameter_counts_and_path_weights(self):
        import torch

        receipt = p3_model.parameter_count_receipt()
        self.assertEqual(receipt["P2"], 530212)
        self.assertEqual(receipt["P3-RANK"], 530212)
        self.assertEqual(receipt["P3-PATH"], 530277)
        module = p3_model.P3PathModel(2)
        logits, weights, experts = module(
            torch.randn(2, 15, 896),
            torch.randn(2, 15, 2),
            torch.randn(2, 6),
            torch.randn(2, 128),
            return_gate=True,
        )
        self.assertEqual(tuple(logits.shape), (2, 15))
        self.assertEqual(tuple(weights.shape), (2, 15, 4))
        self.assertEqual(tuple(experts.shape), (2, 15, 4))
        torch.testing.assert_close(
            weights.sum(dim=-1),
            torch.ones((2, 15)),
            atol=1e-6,
            rtol=1e-6,
        )
        bad_token = torch.randn(1, 15, 896)
        bad_token[0, 0, 0] = torch.nan
        with self.assertRaises(FloatingPointError):
            module(
                bad_token,
                torch.randn(1, 15, 2),
                torch.randn(1, 6),
                torch.randn(1, 128),
            )

    def test_synthetic_batch_benchmark_reports_all_registered_arms(self):
        result = p3_model.benchmark_synthetic_batch(
            batch_size=2,
            warmup_steps=0,
            timed_steps=1,
            device="cpu",
        )
        self.assertEqual(set(result["seconds_per_step"]), {
            "P2", "P3-RANK", "P3-PATH"
        })
        self.assertEqual(set(result["ratio_to_P2"]), {"P3-RANK", "P3-PATH"})
        self.assertTrue(all(
            np.isfinite(value) and value > 0
            for value in result["seconds_per_step"].values()
        ))


class PreflightContracts(unittest.TestCase):
    def test_preflight_marks_missing_torch_instead_of_faking_measurements(self):
        import p3_preflight

        result = p3_preflight.run_synthetic_preflight(
            device="cpu", batch_size=2, timed_steps=1
        )
        if p3_model.torch is None:
            self.assertEqual(result["status"], "BLOCKED_TORCH_UNAVAILABLE")
            self.assertEqual(result["batch_benchmark"], "NOT_RUN")

    def test_formal_preflight_enforces_parameter_and_step_time_contracts(self):
        import p3_preflight

        receipt = {
            "schema": "s7-p3-synthetic-preflight-v1",
            "status": "PASS",
            "synthetic_only": True,
            "host": "kuo",
            "parameter_count": {
                "schema": "s7-p3-parameter-count-v1",
                "P2": 530212,
                "P3-RANK": 530212,
                "P3-PATH": 530277,
                "within_ten_percent": True,
            },
            "batch_benchmark": {
                "schema": "s7-p3-synthetic-batch-benchmark-v1",
                "synthetic_only": True,
                "device": "cuda",
                "within_limit": True,
                "seconds_per_step": {
                    "P2": 1.0,
                    "P3-RANK": 1.1,
                    "P3-PATH": 1.2,
                },
                "ratio_to_P2": {"P3-RANK": 1.1, "P3-PATH": 1.2},
            },
            "code_sha256": {
                name: p3_preflight._sha256(path)
                for name, path in p3_preflight.PREFLIGHT_CODE_FILES.items()
            },
        }
        self.assertEqual(
            p3_preflight.validate_synthetic_preflight(receipt)["status"],
            "PASS",
        )
        slow = copy.deepcopy(receipt)
        slow["batch_benchmark"]["ratio_to_P2"]["P3-RANK"] = 1.51
        with self.assertRaises(ValueError):
            p3_preflight.validate_synthetic_preflight(slow)
        stale = copy.deepcopy(receipt)
        stale["code_sha256"]["p3_model.py"] = "a" * 64
        with self.assertRaises(ValueError):
            p3_preflight.validate_synthetic_preflight(stale)


if __name__ == "__main__":
    unittest.main()
