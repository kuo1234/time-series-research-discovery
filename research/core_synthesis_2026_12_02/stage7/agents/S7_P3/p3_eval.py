#!/usr/bin/env python3
"""Preregistered S7-P3 OOF evaluation, Holm family, and D-B adapter."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys
from typing import Mapping, Sequence

import numpy as np

P2_DIR = Path(__file__).resolve().parent.parent / "S7_P2"
if str(P2_DIR) not in sys.path:
    sys.path.insert(0, str(P2_DIR))

import p2_eval


P3_BOOTSTRAPS = 10_000
P3_BOOTSTRAP_SEED = 202712111501
STRATA = ("UCR", "TSB-MULTI", "TSB-SINGLE")
ARMS = ("P3-RANK", "P3-PATH")
ALPHA = 0.05


class P3EvaluationError(RuntimeError):
    """P3 scoring, bootstrap, or A7 eligibility input is malformed."""


def holm_adjust(raw_p_values: Mapping[str, float]) -> dict[str, dict]:
    """Holm step-down adjusted p-values with a fixed, deterministic tie order."""
    if not raw_p_values:
        raise P3EvaluationError("Holm family cannot be empty")
    values = {}
    for name, raw in raw_p_values.items():
        value = float(raw)
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise P3EvaluationError(f"{name}: raw p-value must be finite in [0,1]")
        values[str(name)] = value
    arm_order = {name: index for index, name in enumerate(ARMS)}
    ordered = sorted(
        values,
        key=lambda name: (values[name], arm_order.get(name, len(arm_order)), name),
    )
    m = len(ordered)
    adjusted = {}
    running_max = 0.0
    for rank, name in enumerate(ordered):
        candidate = min(1.0, (m - rank) * values[name])
        running_max = max(running_max, candidate)
        adjusted[name] = {
            "raw_p": values[name],
            "holm_adjusted_p": running_max,
            "holm_reject_alpha_0_05": running_max <= ALPHA,
            "holm_rank": rank + 1,
            "holm_family_size": m,
        }
    return adjusted


def _validate_ids(
    deltas: Mapping[str, float],
    records_by_id: Mapping[str, Mapping],
    *,
    name: str,
) -> tuple[dict[str, float], dict[str, str]]:
    if not deltas:
        raise P3EvaluationError(f"{name}: paired contrast is empty")
    values = {str(sid): float(value) for sid, value in deltas.items()}
    if len(values) != len(deltas) or set(values) - set(records_by_id):
        raise P3EvaluationError(f"{name}: contrast IDs are duplicated or unknown")
    if not np.isfinite(np.asarray(list(values.values()), dtype=np.float64)).all():
        raise P3EvaluationError(f"{name}: contrast contains NaN/Inf")
    groups = {}
    for sid in values:
        group_id = str(records_by_id[sid].get("group_id", ""))
        if not group_id:
            raise P3EvaluationError(f"{name}/{sid}: source-group ID is missing")
        groups[sid] = group_id
    return values, groups


def _group_bootstrap_summary(
    deltas: Mapping[str, float],
    records_by_id: Mapping[str, Mapping],
    *,
    name: str,
    seed: int,
) -> tuple[dict, np.ndarray]:
    values, groups = _validate_ids(deltas, records_by_id, name=name)
    try:
        estimate, low, high, samples = __import__("s7_p1").paired_group_bootstrap(
            values,
            groups,
            replicates=P3_BOOTSTRAPS,
            seed=int(seed),
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise P3EvaluationError(f"{name}: group bootstrap failed") from exc
    samples = np.asarray(samples, dtype=np.float64).reshape(-1)
    endpoints = np.asarray((estimate, low, high), dtype=np.float64)
    if (
        samples.shape != (P3_BOOTSTRAPS,)
        or not np.isfinite(samples).all()
        or not np.isfinite(endpoints).all()
        or low > high
    ):
        raise P3EvaluationError(f"{name}: bootstrap returned invalid estimates")
    return (
        {
            "delta": float(estimate),
            "ci95_low": float(low),
            "ci95_high": float(high),
            "n_series": len(values),
            "n_groups": len(set(groups.values())),
            "bootstrap_replicates": P3_BOOTSTRAPS,
            "bootstrap_seed": int(seed),
            "ci_label": "conditional_exploratory_interval",
        },
        samples,
    )


def _centered_bootstrap_p(samples: np.ndarray, estimate: float) -> float:
    values = np.asarray(samples, dtype=np.float64).reshape(-1)
    center = float(estimate)
    if (
        values.size != P3_BOOTSTRAPS
        or not np.isfinite(values).all()
        or not np.isfinite(center)
    ):
        raise P3EvaluationError("centered bootstrap p-value inputs are malformed")
    tail = np.count_nonzero(np.abs(values - center) >= abs(center))
    return float((1 + int(tail)) / (len(values) + 1))


def _contrast(
    *,
    left: Mapping[str, Mapping[str, float]],
    right: Mapping[str, Mapping[str, float]],
    metric: str,
    records: Sequence[Mapping],
    name: str,
) -> tuple[dict, dict[str, float], np.ndarray]:
    expected_ids = {str(row["id"]) for row in records}
    if set(left) != expected_ids or set(right) != expected_ids:
        raise P3EvaluationError(f"{name}: metric IDs differ from the OOF cohort")
    record_by_id = {str(row["id"]): row for row in records}
    delta_by_id = {}
    for sid in sorted(expected_ids):
        try:
            delta = float(left[sid][metric]) - float(right[sid][metric])
        except (KeyError, TypeError, ValueError) as exc:
            raise P3EvaluationError(f"{name}/{sid}: missing metric {metric}") from exc
        if not np.isfinite(delta):
            raise P3EvaluationError(f"{name}/{sid}: non-finite paired metric")
        delta_by_id[sid] = delta

    overall, samples = _group_bootstrap_summary(
        delta_by_id,
        record_by_id,
        name=f"{name}/overall",
        seed=P3_BOOTSTRAP_SEED,
    )
    strata = {}
    for stratum in STRATA:
        subset = {
            sid: value
            for sid, value in delta_by_id.items()
            if str(record_by_id[sid].get("stratum", "")) == stratum
        }
        if not subset:
            raise P3EvaluationError(f"{name}: OOF cohort lacks stratum {stratum}")
        summary, _ = _group_bootstrap_summary(
            subset,
            record_by_id,
            name=f"{name}/{stratum}",
            seed=P3_BOOTSTRAP_SEED,
        )
        strata[stratum] = summary
    return {
        "left": name.split("_minus_", 1)[0],
        "metric": metric,
        "overall": overall,
        "strata": strata,
    }, delta_by_id, samples


def classify_p3_effect(
    overall: Mapping,
    strata: Mapping[str, Mapping],
    *,
    holm_passed: bool,
) -> str:
    """Apply PREREG_S7_P3 §3 in fail-closed priority order."""
    if not isinstance(strata, Mapping) or set(strata) != set(STRATA):
        raise P3EvaluationError(
            f"P3 decision requires exactly these strata: {sorted(STRATA)}"
        )

    def validate(name: str, row: Mapping) -> tuple[float, float, float]:
        if not isinstance(row, Mapping):
            raise P3EvaluationError(f"{name}: missing decision summary")
        try:
            values = (
                float(row["delta"]),
                float(row["ci95_low"]),
                float(row["ci95_high"]),
            )
            n_series, n_groups = int(row["n_series"]), int(row["n_groups"])
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise P3EvaluationError(
                f"{name}: missing estimate, CI endpoint, or counts"
            ) from exc
        if (
            not np.isfinite(values).all()
            or values[1] > values[2]
            or n_series < 1
            or n_groups < 1
        ):
            raise P3EvaluationError(f"{name}: invalid/non-finite decision summary")
        return values

    estimate, low, high = validate("overall", overall)
    stratum_values = {
        name: validate(name, strata[name]) for name in STRATA
    }
    ucr_estimate, ucr_low, ucr_high = stratum_values["UCR"]
    if high < 0.0 or ucr_high < -0.05:
        return "P3_HARMFUL"
    effective = (
        estimate >= 0.02
        and low > 0.0
        and bool(holm_passed)
        and ucr_estimate >= -0.02
        and ucr_low > -0.05
        and stratum_values["TSB-MULTI"][0] >= -0.03
        and stratum_values["TSB-SINGLE"][0] >= -0.03
    )
    if effective:
        return "P3_EFFECTIVE"
    if low > 0.0 and bool(holm_passed):
        return "P3_POSITIVE_SMALL"
    return "P3_NO_GAIN"


def _summarize_gate_weights(
    gates_by_arm: Mapping[str, Mapping[str, np.ndarray]],
    records: Sequence[Mapping],
) -> dict:
    rows_by_id = {str(row["id"]): row for row in records}
    report = {}
    path_names = ("P1", "B0", "local", "contextual")
    for arm, values_by_id in gates_by_arm.items():
        if arm != "P3-PATH":
            continue
        if set(map(str, values_by_id)) != set(rows_by_id):
            raise P3EvaluationError("P3-PATH gate IDs differ from the OOF cohort")
        by_stratum: dict[str, list[np.ndarray]] = defaultdict(list)
        for sid, raw in values_by_id.items():
            weights = np.asarray(raw, dtype=np.float64)
            if (
                weights.shape != (5,)
                or not np.isfinite(weights).all()
                or np.any(weights[:4] < 0.0)
                or not np.isclose(weights[:4].sum(), 1.0, atol=1e-6)
                or not 0.0 <= weights[4] <= np.log(4.0) + 1e-6
            ):
                raise P3EvaluationError(f"{sid}: P3-PATH gate weights malformed")
            by_stratum[str(rows_by_id[str(sid)]["stratum"])].append(weights)
        strata_report = {}
        for stratum, values in sorted(by_stratum.items()):
            matrix = np.stack(values)
            mean = matrix[:, :4].mean(axis=0)
            entropy = float(matrix[:, 4].mean())
            strata_report[stratum] = {
                "mean_weight_by_path": dict(zip(path_names, mean.tolist())),
                "mean_gate_entropy": entropy,
                "entropy_definition": (
                    "mean Shannon entropy per view-column, averaged across OOF views"
                ),
                "n_series": int(len(matrix)),
            }
        report[arm] = strata_report
    return report


def _summarize_seed_performance(
    *,
    seed_scores_by_arm: Mapping[str, Mapping[int, Mapping[str, np.ndarray]]],
    scores_by_method: Mapping[str, Mapping[str, np.ndarray]],
    labels_by_id: Mapping[str, np.ndarray],
    raw_x_by_id: Mapping[str, np.ndarray],
    records: Sequence[Mapping],
    s4_metrics,
) -> dict:
    """Report descriptive per-seed P3−P2/P1/B0 point estimates by stratum."""
    groups_by_id = {
        str(row["id"]): str(row["group_id"]) for row in records
    }
    rows_by_id = {str(row["id"]): row for row in records}
    report = {}
    for arm in ARMS:
        report[arm] = {}
        for seed, seed_scores in sorted(seed_scores_by_arm[arm].items()):
            metrics = p2_eval.official_metrics_by_id(
                records=records,
                scores_by_method={
                    "seed": seed_scores,
                    "P2": scores_by_method["P2"],
                    "P1": scores_by_method["P1"],
                    "B0": scores_by_method["B0"],
                },
                labels_by_id=labels_by_id,
                raw_x_by_id=raw_x_by_id,
                s4_metrics=s4_metrics,
            )
            contrasts = {}
            for baseline in ("P2", "P1", "B0"):
                contrasts[baseline] = {}
                for metric_name in ("VUS-PR", "AUC-PR"):
                    delta_by_id = {
                        sid: float(metrics["seed"][sid][metric_name])
                        - float(metrics[baseline][sid][metric_name])
                        for sid in groups_by_id
                    }
                    strata = {}
                    for stratum in STRATA:
                        subset = {
                            sid: value
                            for sid, value in delta_by_id.items()
                            if str(rows_by_id[sid].get("stratum", "")) == stratum
                        }
                        if not subset:
                            raise P3EvaluationError(
                                f"{arm}/{seed}/{metric_name}: missing {stratum}"
                            )
                        subset_groups = {sid: groups_by_id[sid] for sid in subset}
                        strata[stratum] = {
                            "group_macro_delta": float(
                                __import__("s7_p1").group_macro_mean(
                                    subset, subset_groups
                                )
                            ),
                            "n_series": len(subset),
                            "n_groups": len(set(subset_groups.values())),
                        }
                    contrasts[baseline][metric_name] = {
                        "group_macro_delta": float(
                            __import__("s7_p1").group_macro_mean(
                                delta_by_id, groups_by_id
                            )
                        ),
                        "n_series": len(delta_by_id),
                        "n_groups": len(set(groups_by_id.values())),
                        "strata": strata,
                    }
            report[arm][str(int(seed))] = contrasts
    return report


def evaluate_oof(
    *,
    scores_by_method: Mapping[str, Mapping[str, np.ndarray]],
    labels_by_id: Mapping[str, np.ndarray],
    raw_x_by_id: Mapping[str, np.ndarray],
    records: Sequence[Mapping],
    s4_metrics,
    fold_by_id: Mapping[str, int] | None = None,
    gates_by_arm: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    seed_scores_by_arm: Mapping[
        str, Mapping[int, Mapping[str, np.ndarray]]
    ] | None = None,
    pair_statistics_by_arm: Mapping[str, Sequence[Mapping]] | None = None,
) -> dict:
    """Score both preregistered P3 arms and apply the paired Holm family."""
    expected_methods = {"P2", "P1", "B0", *ARMS}
    if not expected_methods.issubset(scores_by_method):
        raise P3EvaluationError(
            f"P3 evaluation requires methods {sorted(expected_methods)}"
        )
    record_ids = [str(row["id"]) for row in records]
    ids = set(record_ids)
    if len(ids) != len(record_ids):
        raise P3EvaluationError("P3 evaluation records contain duplicate IDs")
    if not ids or set(map(str, labels_by_id)) != ids or set(map(str, raw_x_by_id)) != ids:
        raise P3EvaluationError("P3 labels/raw inputs do not match the OOF cohort")
    if not gates_by_arm or "P3-PATH" not in gates_by_arm:
        raise P3EvaluationError("P3 evaluation requires P3-PATH gate diagnostics")
    required_seeds = {20261208, 20261209, 20261210}
    if (
        not seed_scores_by_arm
        or set(seed_scores_by_arm) != set(ARMS)
        or any(
            set(map(int, seed_scores_by_arm[arm])) != required_seeds
            for arm in ARMS
        )
    ):
        raise P3EvaluationError(
            "P3 per-seed evaluation requires all three frozen seeds for both arms"
        )
    if (
        not pair_statistics_by_arm
        or "P3-RANK" not in pair_statistics_by_arm
        or not pair_statistics_by_arm["P3-RANK"]
    ):
        raise P3EvaluationError("P3-RANK per-epoch pair statistics are required")
    for row in pair_statistics_by_arm["P3-RANK"]:
        if not isinstance(row, Mapping):
            raise P3EvaluationError("P3-RANK pair-statistics row is malformed")
        if "epoch_pair_statistics" in row:
            epochs = row["epoch_pair_statistics"]
        else:
            epochs = [row]
        if not epochs:
            raise P3EvaluationError("P3-RANK has an empty epoch pair-statistics row")
        for epoch in epochs:
            try:
                count = int(epoch["effective_pairs"])
                n_groups = int(epoch["G_pair"])
            except (KeyError, TypeError, ValueError) as exc:
                raise P3EvaluationError(
                    "P3-RANK pair statistics lack effective_pairs/G_pair"
                ) from exc
            if count < 0 or n_groups < 0 or n_groups > count:
                raise P3EvaluationError("P3-RANK pair statistics are invalid")
    metrics = p2_eval.official_metrics_by_id(
        records=records,
        scores_by_method=scores_by_method,
        labels_by_id=labels_by_id,
        raw_x_by_id=raw_x_by_id,
        s4_metrics=s4_metrics,
    )
    expected_fold_assignment = {
        str(sid): int(fold)
        for fold, fold_ids in __import__("s7_p1").make_outer_folds(records).items()
        for sid in fold_ids
    }
    if fold_by_id is None:
        fold_by_id = expected_fold_assignment
    normalized_fold_ids = [str(sid) for sid in fold_by_id]
    if len(set(normalized_fold_ids)) != len(normalized_fold_ids) or set(
        normalized_fold_ids
    ) != ids:
        raise P3EvaluationError("P3 fold assignment does not match the OOF cohort")
    try:
        fold_assignment = {
            str(sid): int(fold) for sid, fold in fold_by_id.items()
        }
    except (TypeError, ValueError, OverflowError) as exc:
        raise P3EvaluationError("P3 fold assignment contains an invalid fold") from exc
    if fold_assignment != expected_fold_assignment:
        raise P3EvaluationError(
            "P3 fold assignment differs from the registered source-group folds"
        )

    primary = {}
    raw_p = {}
    per_fold = {}
    for arm in ARMS:
        summary, deltas, samples = _contrast(
            left=metrics[arm],
            right=metrics["P2"],
            metric="VUS-PR",
            records=records,
            name=f"{arm}_minus_P2",
        )
        samples = np.asarray(samples)
        raw = _centered_bootstrap_p(samples, summary["overall"]["delta"])
        primary[arm] = summary
        raw_p[arm] = raw
        per_fold[arm] = {}
        for fold in range(1, 6):
            fold_values = {
                sid: value
                for sid, value in deltas.items()
                if fold_assignment[sid] == fold
            }
            if not fold_values:
                raise P3EvaluationError(f"{arm}: outer fold {fold} is empty")
            fold_groups = {
                sid: str(next(
                    row["group_id"] for row in records
                    if str(row["id"]) == sid
                ))
                for sid in fold_values
            }
            per_fold[arm][str(fold)] = {
                "group_macro_delta": float(
                    __import__("s7_p1").group_macro_mean(fold_values, fold_groups)
                ),
                "n_series": len(fold_values),
                "n_groups": len(set(fold_groups.values())),
            }

    holm = holm_adjust(raw_p)
    for arm in ARMS:
        primary[arm]["raw_p_centered_group_bootstrap"] = raw_p[arm]
        primary[arm]["holm"] = holm[arm]
        primary[arm]["decision"] = classify_p3_effect(
            primary[arm]["overall"],
            primary[arm]["strata"],
            holm_passed=holm[arm]["holm_reject_alpha_0_05"],
        )

    secondary = {}
    for arm in ARMS:
        against = {}
        for baseline in ("B0", "P1"):
            contrast, _, _ = _contrast(
                left=metrics[arm],
                right=metrics[baseline],
                metric="VUS-PR",
                records=records,
                name=f"{arm}_minus_{baseline}",
            )
            against[f"minus_{baseline}"] = contrast
        ap, _, _ = _contrast(
            left=metrics[arm],
            right=metrics["P2"],
            metric="AUC-PR",
            records=records,
            name=f"{arm}_minus_P2_AP",
        )
        secondary[arm] = {
            **against,
            "minus_P2_AP": ap,
        }

    candidate_budget = p2_eval.descriptive_candidate_budget(
        scores_by_method={
            name: scores_by_method[name]
            for name in ("P1", "B0", "P2", *ARMS)
        },
        labels_by_id=labels_by_id,
        records=records,
    )
    seed_report = _summarize_seed_performance(
        seed_scores_by_arm=seed_scores_by_arm or {},
        scores_by_method=scores_by_method,
        labels_by_id=labels_by_id,
        raw_x_by_id=raw_x_by_id,
        records=records,
        s4_metrics=s4_metrics,
    )
    return {
        "schema": "s7-p3-oof-evaluation-v1",
        "cohort_n": len(records),
        "primary_arm_minus_P2": primary,
        "holm_family": {
            "arms_in_fixed_order": list(ARMS),
            "alpha": ALPHA,
            "adjusted_p_values": holm,
        },
        "secondary": secondary,
        "per_outer_fold_P3_minus_P2": per_fold,
        "method_performance": p2_eval.summarize_method_performance(
            metrics, records
        ),
        "candidate_budget_p1_percent": candidate_budget,
        "per_seed_metrics": seed_report,
        "path_gate_weights": _summarize_gate_weights(
            gates_by_arm or {}, records
        ),
        "rank_pair_statistics": {
            arm: list(rows)
            for arm, rows in (pair_statistics_by_arm or {}).items()
        },
        "per_id_metrics": metrics,
        "bootstrap": {
            "replicates": P3_BOOTSTRAPS,
            "seed": P3_BOOTSTRAP_SEED,
            "p_value": (
                "(1 + #{|Delta_b - Delta_hat| >= |Delta_hat|})/(B + 1)"
            ),
        },
        "claim_scope": "nested estimates on exposed development data only",
    }


def summarize_incart_p5_db_transfer(
    *,
    score_by_method: Mapping[str, Mapping[str, np.ndarray]],
    vus_by_method: Mapping[str, Mapping[str, float]],
    patient_by_id: Mapping[str, str],
    p5_db_bootstrap,
) -> dict:
    """P3−P2 patient-unit transfer contrast using the frozen P5 D-B helper.

    This adapter accepts only post-custody score/metric rows.  It neither opens
    INCART labels nor creates external predictions.
    """
    required = {"P2", *ARMS}
    if not required.issubset(score_by_method) or not required.issubset(vus_by_method):
        raise P3EvaluationError("INCART D-B requires both P3 arms and P2")
    ids = set(map(str, vus_by_method["P2"]))
    if (
        ids != set(map(str, score_by_method["P2"]))
        or ids != set(map(str, patient_by_id))
    ):
        raise P3EvaluationError("INCART D-B P2 score/metric/patient IDs differ")
    output = {}
    import pandas as pd

    for arm in ARMS:
        if (
            ids != set(map(str, score_by_method[arm]))
            or ids != set(map(str, vus_by_method[arm]))
        ):
            raise P3EvaluationError(f"INCART D-B {arm}/P2 ID sets differ")
        frame_rows = []
        for sid in sorted(ids):
            score = np.asarray(score_by_method[arm][sid], dtype=np.float64)
            baseline = np.asarray(score_by_method["P2"][sid], dtype=np.float64)
            if (
                score.ndim != 1
                or score.shape != baseline.shape
                or not np.isfinite(score).all()
                or not np.isfinite(baseline).all()
            ):
                raise P3EvaluationError(
                    f"INCART D-B {sid}/{arm}: score vectors are malformed"
                )
            left = float(vus_by_method[arm][sid])
            right = float(vus_by_method["P2"][sid])
            if not np.isfinite((left, right)).all():
                raise P3EvaluationError(f"INCART D-B {sid}/{arm}: VUS is non-finite")
            frame_rows.append({
                "record_id": sid,
                "unit": str(patient_by_id[sid]),
                arm: left,
                "P2": right,
            })
        frame = pd.DataFrame(frame_rows)
        output[arm] = {
            "schema": "s7-p3-incart-transfer-v1",
            "contrast": f"{arm} - P2",
            "unit": "patient",
            "p5_db_bootstrap": p5_db_bootstrap(frame, arm, "P2", "INCART"),
            "custody_owner": "frozen S5-P5 D-B evaluator",
        }
    return output


def choose_p3_edb_candidate(
    *,
    evaluation: Mapping,
    incart_transfer: Mapping,
    prerequisites_complete: bool,
) -> dict:
    """Apply only the P3 portion of the fixed S7-EDB-A7 selection order."""
    if prerequisites_complete is not True:
        raise P3EvaluationError(
            "S7-EDB-A7 selection stops when any prerequisite is missing/unverified"
        )
    primary = evaluation.get("primary_arm_minus_P2")
    secondary = evaluation.get("secondary")
    if not isinstance(primary, Mapping) or not isinstance(secondary, Mapping):
        raise P3EvaluationError("P3 EDB selection lacks primary/secondary summaries")

    checks = {}
    for arm in ARMS:  # fixed preregistered order: RANK before PATH
        if arm not in primary or arm not in secondary or arm not in incart_transfer:
            raise P3EvaluationError(f"S7-EDB-A7 is missing a required {arm} result")
        primary_row = primary[arm]
        b0 = secondary[arm].get("minus_B0")
        if not isinstance(b0, Mapping) or "overall" not in b0 or "strata" not in b0:
            raise P3EvaluationError(f"{arm}: missing DEV P3−B0 guard")
        incart = incart_transfer[arm]
        if "point_estimate" in incart:
            incart_delta = float(incart["point_estimate"])
        else:
            helper = incart.get("p5_db_bootstrap", {})
            incart_delta = float(
                helper.get(
                    "delta",
                    helper.get(
                        "difference",
                        helper.get("estimate", helper.get("point_estimate", np.nan)),
                    ),
                )
            )
        if not np.isfinite(incart_delta):
            raise P3EvaluationError(f"{arm}: INCART D-B point estimate is missing")
        b0_overall = b0["overall"]
        b0_strata = b0["strata"]
        for stratum in STRATA:
            if stratum not in b0_strata:
                raise P3EvaluationError(f"{arm}: P3−B0 lacks {stratum}")
        ucr = b0_strata["UCR"]
        condition_map = {
            "P3_EFFECTIVE_with_Holm": (
                primary_row.get("decision") == "P3_EFFECTIVE"
                and bool(primary_row.get("holm", {}).get(
                    "holm_reject_alpha_0_05", False
                ))
            ),
            "COMBINATION_EFFECTIVE_vs_B0": (
                float(b0_overall.get("delta", np.nan)) >= 0.02
                and float(b0_overall.get("ci95_low", np.nan)) > 0.0
                and all(
                    float(b0_strata[stratum].get("delta", np.nan)) >= -0.03
                    for stratum in STRATA
                )
            ),
            "UCR_vs_B0_guard": (
                float(ucr.get("delta", np.nan)) >= -0.02
                and float(ucr.get("ci95_low", np.nan)) > -0.05
            ),
            "INCART_P3_minus_P2_guard": incart_delta >= -0.02,
        }
        if any(
            value is None or not np.isfinite(float(value))
            for row in (b0_overall, *b0_strata.values())
            for value in (row.get("delta"), row.get("ci95_low"), row.get("ci95_high"))
        ):
            raise P3EvaluationError(f"{arm}: P3−B0 guard contains non-finite values")
        checks[arm] = {
            **condition_map,
            "incart_point_estimate": incart_delta,
            "eligible": all(condition_map.values()),
        }
        if checks[arm]["eligible"]:
            return {
                "schema": "s7-edb-a7-p3-selection-v1",
                "status": "P3_SELECTED",
                "selected_arm": arm,
                "fixed_arm_order": list(ARMS),
                "checks_by_arm": checks,
                "selection_rule": "first eligible arm in fixed order P3-RANK, P3-PATH",
            }
    return {
        "schema": "s7-edb-a7-p3-selection-v1",
        "status": "NO_P3_ROUTE",
        "selected_arm": None,
        "fixed_arm_order": list(ARMS),
        "checks_by_arm": checks,
        "selection_rule": "first eligible arm in fixed order P3-RANK, P3-PATH",
    }


__all__ = [
    "ARMS",
    "P3_BOOTSTRAPS",
    "P3_BOOTSTRAP_SEED",
    "P3EvaluationError",
    "choose_p3_edb_candidate",
    "classify_p3_effect",
    "evaluate_oof",
    "holm_adjust",
    "summarize_incart_p5_db_transfer",
]
