#!/usr/bin/env python3
"""Official-harness Phase-2 OOF evaluation and preregistered summaries."""
from __future__ import annotations

from collections import defaultdict
import json
import os
from types import SimpleNamespace
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

import p2_data as data

P2_BOOTSTRAPS = 10_000
P2_BOOTSTRAP_SEED = 202712110701
STRATA = ("UCR", "TSB-MULTI", "TSB-SINGLE")


class P2EvaluationError(RuntimeError):
    """Phase-2 metric inputs or results violate the frozen evaluation contract."""


def official_metrics_by_id(
    *,
    records: Sequence[Mapping],
    scores_by_method: Mapping[str, Mapping[str, np.ndarray]],
    labels_by_id: Mapping[str, np.ndarray],
    raw_x_by_id: Mapping[str, np.ndarray],
    s4_metrics,
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute whole-series VUS-PR/AP with the exact S4_BENCH harness module."""
    ids = {str(row["id"]) for row in records}
    if not ids or set(labels_by_id) != ids or set(raw_x_by_id) != ids:
        raise P2EvaluationError("record/label/raw-series ID sets differ")
    for method, score_map in scores_by_method.items():
        if set(map(str, score_map)) != ids:
            raise P2EvaluationError(f"{method}: score IDs differ from the common cohort")
    rows_by_method = {method: {} for method in scores_by_method}
    for row in records:
        sid = str(row["id"])
        label = np.asarray(labels_by_id[sid], dtype=np.uint8).reshape(-1)
        raw_x = np.asarray(raw_x_by_id[sid], dtype=np.float64).reshape(-1)
        if (
            len(label) != len(raw_x)
            or len(label) != int(row.get("T", row.get("series_length", len(label))))
            or not np.isin(label, (0, 1)).all()
            or not label.any()
        ):
            raise P2EvaluationError(f"{sid}: invalid or zero-event official-eval record")
        metric_row = SimpleNamespace(
            id=sid,
            dataset=str(row["dataset"]),
            family=str(row.get("family", row.get("stratum", ""))),
            train_end=int(row.get("train_end", 0)),
        )
        signals = {
            method: np.asarray(scores_by_method[method][sid], dtype=np.float64).reshape(-1)
            for method in scores_by_method
        }
        if any(
            values.shape != label.shape or not np.isfinite(values).all()
            for values in signals.values()
        ):
            raise P2EvaluationError(f"{sid}: score length or finiteness check failed")
        metric_rows = s4_metrics.evaluate_one(metric_row, label, raw_x, signals)
        parsed: dict[str, dict[str, float]] = defaultdict(dict)
        statuses = [
            item for item in metric_rows
            if item.get("scope") == "whole_series"
            and item.get("metric") in ("VUS-PR", "AUC-PR", "official_error")
        ]
        for item in statuses:
            method = str(item["method"])
            metric = str(item["metric"])
            if metric == "official_error":
                raise P2EvaluationError(
                    f"{sid}/{method}: official harness error {item.get('value')}"
                )
            value = float(item["value"])
            if not np.isfinite(value):
                raise P2EvaluationError(f"{sid}/{method}: official {metric} is undefined")
            parsed[method][metric] = value
        for method in scores_by_method:
            if set(parsed[method]) != {"VUS-PR", "AUC-PR"}:
                raise P2EvaluationError(
                    f"{sid}/{method}: incomplete official whole-series metrics"
                )
            rows_by_method[method][sid] = parsed[method]
    return rows_by_method


def _paired_group_summary(
    deltas: Mapping[str, float],
    records_by_id: Mapping[str, Mapping],
    *,
    seed: int = P2_BOOTSTRAP_SEED,
) -> dict:
    if not deltas or any(not np.isfinite(float(value)) for value in deltas.values()):
        raise P2EvaluationError("paired bootstrap requires finite nonempty deltas")
    groups = {sid: str(records_by_id[sid]["group_id"]) for sid in deltas}
    estimate, low, high, _ = __import__("s7_p1").paired_group_bootstrap(
        deltas, groups, replicates=P2_BOOTSTRAPS, seed=int(seed)
    )
    return {
        "delta": float(estimate),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n_series": len(deltas),
        "n_groups": len(set(groups.values())),
        "bootstrap_replicates": P2_BOOTSTRAPS,
        "bootstrap_seed": int(seed),
        "ci_label": "conditional_exploratory_interval",
    }


def _stratum_summary(
    deltas: Mapping[str, float],
    records_by_id: Mapping[str, Mapping],
) -> dict:
    output = {}
    for stratum in STRATA:
        subset = {
            sid: value for sid, value in deltas.items()
            if str(records_by_id[sid]["stratum"]) == stratum
        }
        if not subset:
            raise P2EvaluationError(f"OOF cohort lacks stratum {stratum}")
        output[stratum] = _paired_group_summary(subset, records_by_id)
    return output


def classify_p2_effect(
    delta: Mapping,
    strata: Mapping[str, Mapping],
) -> str:
    """Apply PREREG_S7_P2 §4 decision thresholds in fail-closed order."""
    required = set(STRATA)
    if not isinstance(strata, Mapping) or set(strata) != required:
        raise P2EvaluationError(
            f"P2 decision requires exactly these strata: {sorted(required)}"
        )

    def validate_summary(name: str, summary: Mapping) -> tuple[float, float, float]:
        if not isinstance(summary, Mapping):
            raise P2EvaluationError(f"{name}: decision summary is missing")
        try:
            estimate = float(summary["delta"])
            low = float(summary["ci95_low"])
            high = float(summary["ci95_high"])
            n_series = int(summary["n_series"])
            n_groups = int(summary["n_groups"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise P2EvaluationError(
                f"{name}: decision summary lacks finite estimates, CI, or counts"
            ) from exc
        if (
            not np.isfinite((estimate, low, high)).all()
            or low > high
            or n_series <= 0
            or n_groups <= 0
        ):
            raise P2EvaluationError(
                f"{name}: empty/non-finite decision summary or invalid CI"
            )
        return estimate, low, high

    estimate, low, high = validate_summary("overall", delta)
    validated_strata = {
        name: validate_summary(name, strata[name]) for name in STRATA
    }
    ucr_estimate, ucr_low, ucr_high = validated_strata["UCR"]
    if high < 0.0 or ucr_high < -0.05:
        return "READOUT_HARMFUL"
    other_strata_ok = all(
        validated_strata[name][0] >= -0.03
        for name in ("TSB-MULTI", "TSB-SINGLE")
    )
    effective = (
        estimate >= 0.02
        and low > 0.0
        and ucr_estimate >= -0.02
        and ucr_low > -0.05
        and other_strata_ok
    )
    if effective:
        return "READOUT_EFFECTIVE"
    if low > 0.0:
        return "READOUT_POSITIVE_SMALL"
    if low <= 0.0 <= high:
        return "READOUT_NO_GAIN"
    # The preregistered table has no remaining non-finite/ambiguous category.
    raise P2EvaluationError("finite interval did not match a registered P2 decision")


def summarize_contrast(
    *,
    left_method: str,
    right_method: str,
    metric: str,
    metrics_by_method: Mapping[str, Mapping[str, Mapping[str, float]]],
    records: Sequence[Mapping],
) -> dict:
    if left_method not in metrics_by_method or right_method not in metrics_by_method:
        raise P2EvaluationError(f"missing contrast method {left_method}/{right_method}")
    left = metrics_by_method[left_method]
    right = metrics_by_method[right_method]
    ids = {str(row["id"]) for row in records}
    if set(left) != ids or set(right) != ids:
        raise P2EvaluationError("contrast score cohorts do not match")
    record_by_id = {str(row["id"]): row for row in records}
    deltas = {
        sid: float(left[sid][metric]) - float(right[sid][metric])
        for sid in sorted(ids)
    }
    overall = _paired_group_summary(deltas, record_by_id)
    strata = _stratum_summary(deltas, record_by_id)
    return {
        "left": left_method,
        "right": right_method,
        "metric": metric,
        "overall": overall,
        "strata": strata,
    }


def summarize_method_performance(
    metrics_by_method: Mapping[str, Mapping[str, Mapping[str, float]]],
    records: Sequence[Mapping],
) -> dict:
    record_by_id = {str(row["id"]): row for row in records}
    output = {}
    for method, values_by_id in metrics_by_method.items():
        output[method] = {}
        for metric in ("VUS-PR", "AUC-PR"):
            raw = {
                sid: float(values[metric])
                for sid, values in values_by_id.items()
            }
            overall = _paired_group_summary(raw, record_by_id)
            output[method][metric] = {
                "group_macro": overall["delta"],
                "conditional_ci95_low": overall["ci95_low"],
                "conditional_ci95_high": overall["ci95_high"],
                "bootstrap_seed": overall["bootstrap_seed"],
                "bootstrap_replicates": overall["bootstrap_replicates"],
                "strata_group_macro": {
                    stratum: _paired_group_summary(
                        {
                            sid: value for sid, value in raw.items()
                            if str(record_by_id[sid]["stratum"]) == stratum
                        },
                        record_by_id,
                    )["delta"]
                    for stratum in STRATA
                },
            }
    return output


def summarize_oof(
    *,
    scores_by_method: Mapping[str, Mapping[str, np.ndarray]],
    labels_by_id: Mapping[str, np.ndarray],
    raw_x_by_id: Mapping[str, np.ndarray],
    records: Sequence[Mapping],
    s4_metrics,
    gates_by_mode: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    expert_names_by_id: Mapping[str, Sequence[str]] | None = None,
    seed_scores_by_mode: Mapping[
        str, Mapping[int, Mapping[str, np.ndarray]]
    ] | None = None,
    identical_expert_slots_by_id: Mapping[str, bool] | None = None,
) -> dict:
    """Score P2/P1/B0 plus APP/gate-only and emit the registered decision."""
    if not {"P2", "APP", "gate-only", "P1", "B0"}.issubset(scores_by_method):
        raise P2EvaluationError("P2 evaluation needs P2/APP/gate-only/P1/B0")
    metrics = official_metrics_by_id(
        records=records,
        scores_by_method=scores_by_method,
        labels_by_id=labels_by_id,
        raw_x_by_id=raw_x_by_id,
        s4_metrics=s4_metrics,
    )
    p2_p1 = summarize_contrast(
        left_method="P2", right_method="P1", metric="VUS-PR",
        metrics_by_method=metrics, records=records,
    )
    p2_b0 = summarize_contrast(
        left_method="P2", right_method="B0", metric="VUS-PR",
        metrics_by_method=metrics, records=records,
    )
    p2_p1["decision"] = classify_p2_effect(
        p2_p1["overall"], p2_p1["strata"]
    )
    descriptive = {}
    required_p2_contrasts = {"P2_minus_B0": p2_b0}
    for mode in ("APP", "gate-only"):
        required_p2_contrasts[f"P2_minus_{mode}"] = summarize_contrast(
            left_method="P2", right_method=mode, metric="VUS-PR",
            metrics_by_method=metrics, records=records,
        )
    for mode in ("APP", "gate-only"):
        descriptive[mode] = {
            "against_P1": summarize_contrast(
                left_method=mode, right_method="P1", metric="VUS-PR",
                metrics_by_method=metrics, records=records,
            ),
            "against_B0": summarize_contrast(
                left_method=mode, right_method="B0", metric="VUS-PR",
                metrics_by_method=metrics, records=records,
            ),
        }
    descriptive["AP"] = {
        "P2_minus_P1": summarize_contrast(
            left_method="P2", right_method="P1", metric="AUC-PR",
            metrics_by_method=metrics, records=records,
        ),
        "P2_minus_B0": summarize_contrast(
            left_method="P2", right_method="B0", metric="AUC-PR",
            metrics_by_method=metrics, records=records,
        ),
    }
    if gates_by_mode:
        expected_ids = {str(row["id"]) for row in records}
        if (
            identical_expert_slots_by_id is None
            or set(map(str, identical_expert_slots_by_id)) != expected_ids
        ):
            raise P2EvaluationError(
                "gate reports require an identical-expert-slot flag for every ID"
            )
    gate_report = summarize_gate_weights(
        gates_by_mode or {}, records, expert_names_by_id or {},
        identical_expert_slots_by_id=identical_expert_slots_by_id or {},
    )
    seed_report = summarize_seed_scores(
        seed_scores_by_mode or {},
        baseline_scores={
            name: scores_by_method[name] for name in ("P1", "B0")
        },
        labels_by_id=labels_by_id,
        raw_x_by_id=raw_x_by_id,
        records=records,
        s4_metrics=s4_metrics,
    )
    return {
        "schema": "s7-p2-oof-evaluation-v1",
        "cohort_n": len(records),
        "primary_P2_minus_P1": p2_p1,
        "secondary_P2_minus_B0": p2_b0,
        "required_P2_contrasts": required_p2_contrasts,
        "descriptive": descriptive,
        "method_performance": summarize_method_performance(metrics, records),
        "gate_weights": gate_report,
        "per_seed_metrics": seed_report,
        "candidate_budget_p1": descriptive_candidate_budget(
            scores_by_method=scores_by_method,
            labels_by_id=labels_by_id,
            records=records,
        ),
        "per_id_metrics": metrics,
        "claim_scope": "nested estimates on exposed development data only",
        "multiple_comparison_adjustment": "none",
    }


def summarize_seed_scores(
    seed_scores_by_mode: Mapping[str, Mapping[int, Mapping[str, np.ndarray]]],
    *,
    baseline_scores: Mapping[str, Mapping[str, np.ndarray]],
    labels_by_id: Mapping[str, np.ndarray],
    raw_x_by_id: Mapping[str, np.ndarray],
    records: Sequence[Mapping],
    s4_metrics,
) -> dict:
    """Report every seed against P1 and B0 without seed-selection decisions."""
    output = {}
    for mode, by_seed in seed_scores_by_mode.items():
        output[mode] = {}
        for seed, scores in sorted(by_seed.items()):
            metrics = official_metrics_by_id(
                records=records,
                scores_by_method={
                    "seed": scores,
                    "P1": baseline_scores["P1"],
                    "B0": baseline_scores["B0"],
                },
                labels_by_id=labels_by_id,
                raw_x_by_id=raw_x_by_id,
                s4_metrics=s4_metrics,
            )
            output[mode][str(int(seed))] = {
                "seed_minus_P1_VUS-PR": summarize_contrast(
                    left_method="seed",
                    right_method="P1",
                    metric="VUS-PR",
                    metrics_by_method=metrics,
                    records=records,
                ),
                "seed_minus_B0_VUS-PR": summarize_contrast(
                    left_method="seed",
                    right_method="B0",
                    metric="VUS-PR",
                    metrics_by_method=metrics,
                    records=records,
                ),
            }
    return output


def summarize_gate_weights(
    gates_by_mode: Mapping[str, Mapping[str, np.ndarray]],
    records: Sequence[Mapping],
    expert_names_by_id: Mapping[str, Sequence[str]],
    *,
    identical_expert_slots_by_id: Mapping[str, bool] | None = None,
) -> dict:
    records_by_id = {str(row["id"]): row for row in records}
    output = {}
    for mode, values_by_id in gates_by_mode.items():
        if set(values_by_id) != set(records_by_id):
            raise P2EvaluationError(f"{mode}: gate-weight IDs differ from the cohort")
        layers = defaultdict(list)
        for sid, raw in values_by_id.items():
            values = np.asarray(raw, dtype=np.float64).reshape(-1)
            names = list(expert_names_by_id.get(sid, ()))
            if mode == "P2":
                names.append("APP")
            if len(names) != len(values) or not np.isfinite(values).all():
                raise P2EvaluationError(f"{sid}/{mode}: gate names/weights mismatch")
            if not np.isclose(values.sum(), 1.0, atol=1e-6):
                raise P2EvaluationError(f"{sid}/{mode}: gate weights do not sum to one")
            identical = bool(
                (identical_expert_slots_by_id or {}).get(sid, False)
            )
            if identical:
                if len(expert_names_by_id.get(sid, ())) != 2:
                    raise P2EvaluationError(
                        f"{sid}/{mode}: identical-slot flag requires two fixed experts"
                    )
                merged_name = "P1+B0 (merged identical experts)"
                merged = float(values[0] + values[1])
                if mode == "P2":
                    values = np.asarray([merged, *values[2:]], dtype=np.float64)
                    names = [merged_name, *names[2:]]
                else:
                    if len(values) != 2:
                        raise P2EvaluationError(
                            f"{sid}/{mode}: gate-only identical slots have invalid width"
                        )
                    values = np.asarray([merged], dtype=np.float64)
                    names = [merged_name]
            for name, value in zip(names, values):
                layers[(name, str(records_by_id[sid]["stratum"]))].append((sid, float(value)))
        mode_rows = {}
        for (name, stratum), rows in sorted(layers.items()):
            by_group = defaultdict(list)
            for sid, value in rows:
                by_group[str(records_by_id[sid]["group_id"])].append(value)
            group_values = np.asarray(
                [np.mean(by_group[group]) for group in sorted(by_group)],
                dtype=np.float64,
            )
            mode_rows[f"{stratum}:{name}"] = {
                "mean": float(group_values.mean()),
                "std_across_groups": float(group_values.std(ddof=0)),
                "n_series": len(rows),
                "n_groups": len(group_values),
                "weight_min": float(min(value for _, value in rows)),
                "weight_max": float(max(value for _, value in rows)),
            }
        output[mode] = mode_rows
    return output


def descriptive_candidate_budget(
    *,
    scores_by_method: Mapping[str, Mapping[str, np.ndarray]],
    labels_by_id: Mapping[str, np.ndarray],
    records: Sequence[Mapping],
) -> dict:
    """Per-series p=1% candidate recall and long-event tercile coverage."""
    s7 = __import__("s7_p1")
    records_by_id = {str(row["id"]): row for row in records}
    result = {}
    for method, score_map in scores_by_method.items():
        if set(score_map) != set(records_by_id):
            raise P2EvaluationError(f"{method}: candidate-budget cohort differs")
        values_by_series = {}
        for sid, scores in score_map.items():
            rows = s7.fixed_candidate_budget_recall(
                np.asarray(scores), np.asarray(labels_by_id[sid]),
                proportions=(0.01,),
            )
            row = rows[0]
            values_by_series[sid] = {
                "event_recall_p1": float(row["event_recall"]),
                "unique_anomaly_point_coverage_p1": float(
                    row["unique_anomaly_point_coverage"]
                ),
                "long_event_recall_p1": (
                    float(row["length_tercile_event_recall"]["length_tercile_3"])
                    if np.isfinite(
                        row["length_tercile_event_recall"]["length_tercile_3"]
                    )
                    else None
                ),
            }
        summaries = {}
        for metric in (
            "event_recall_p1",
            "unique_anomaly_point_coverage_p1",
            "long_event_recall_p1",
        ):
            per_group = defaultdict(list)
            for sid, row in values_by_series.items():
                value = row[metric]
                if value is not None and np.isfinite(float(value)):
                    per_group[str(records_by_id[sid]["group_id"])].append(
                        float(value)
                    )
            group_means = [
                np.mean(per_group[group]) for group in sorted(per_group)
                if per_group[group]
            ]
            summaries[metric] = (
                float(np.mean(group_means)) if group_means else None
            )
            summaries[f"{metric}_n_groups"] = len(group_means)
            summaries[f"{metric}_n_series"] = sum(
                value[metric] is not None for value in values_by_series.values()
            )
        result[method] = {
            "group_macro": summaries,
            "per_series": values_by_series,
            "descriptive_only": True,
            "candidate_proportion": 0.01,
        }
    return result


def summarize_incart_p5_db_transfer(
    *,
    score_by_method: Mapping[str, Mapping[str, np.ndarray]],
    vus_by_method: Mapping[str, Mapping[str, float]],
    patient_by_id: Mapping[str, str],
    p5_db_bootstrap,
) -> dict:
    """Patient-unit P2−P1 transfer contrast using the P5 D-B bootstrap helper.

    Label unsealing, roster checks, and score freezing remain owned by the
    frozen P5 D-B evaluator.  This adapter accepts only its post-custody metric
    rows; it does not open labels or create INCART scores.
    """
    required = {"P2", "P1"}
    if not required.issubset(vus_by_method) or not required.issubset(score_by_method):
        raise P2EvaluationError("INCART transfer requires P2 and P1 D-B score arms")
    ids = set(map(str, vus_by_method["P2"]))
    if (
        ids != set(map(str, vus_by_method["P1"]))
        or ids != set(map(str, score_by_method["P2"]))
        or ids != set(map(str, score_by_method["P1"]))
        or ids != set(map(str, patient_by_id))
    ):
        raise P2EvaluationError("INCART P2/P1 scores, metrics, and patient IDs differ")
    frame_rows = []
    for sid in sorted(ids):
        p2_score = np.asarray(score_by_method["P2"][sid], dtype=np.float64)
        p1_score = np.asarray(score_by_method["P1"][sid], dtype=np.float64)
        if (
            p2_score.shape != p1_score.shape
            or not np.isfinite(p2_score).all()
            or not np.isfinite(p1_score).all()
        ):
            raise P2EvaluationError(f"{sid}: malformed INCART P2/P1 point scores")
        frame_rows.append({
            "record_id": sid,
            "unit": str(patient_by_id[sid]),
            "P2": float(vus_by_method["P2"][sid]),
            "P1": float(vus_by_method["P1"][sid]),
        })
    # The P5 helper receives the same unit-grouped frame shape it uses for D-B.
    frame = __import__("pandas").DataFrame(frame_rows)
    summary = p5_db_bootstrap(frame, "P2", "P1", "INCART")
    return {
        "schema": "s7-p2-incart-transfer-v1",
        "contrast": "P2 - P1",
        "unit": "patient",
        "p5_db_bootstrap": summary,
        "custody_owner": "S7 INCART-only adaptation of frozen S5-P5 D-B evaluator",
    }


def write_evaluation_result(result: Mapping, output_dir: Path) -> dict:
    """Atomically write the full JSON and concise per-ID metric CSV."""
    import pandas as pd

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "s7_p2_oof_evaluation.json"
    staged = json_path.with_name(json_path.name + f".{os.getpid()}.tmp")
    staged.write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    staged.replace(json_path)
    metric_rows = []
    for method, rows in result["per_id_metrics"].items():
        for sid, values in rows.items():
            metric_rows.append({
                "id": sid,
                "method": method,
                "VUS-PR": values["VUS-PR"],
                "AUC-PR": values["AUC-PR"],
            })
    csv_path = output_dir / "s7_p2_oof_metrics.csv"
    frame = pd.DataFrame(metric_rows).sort_values(
        ["method", "id"], kind="stable"
    )
    frame.to_csv(csv_path, index=False)
    import hashlib

    return {
        "json": str(json_path),
        "json_sha256": hashlib.sha256(json_path.read_bytes()).hexdigest(),
        "per_id_csv": str(csv_path),
        "per_id_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }


__all__ = [
    "P2EvaluationError",
    "classify_p2_effect",
    "descriptive_candidate_budget",
    "official_metrics_by_id",
    "summarize_contrast",
    "summarize_gate_weights",
    "summarize_incart_p5_db_transfer",
    "summarize_method_performance",
    "summarize_oof",
    "write_evaluation_result",
]
