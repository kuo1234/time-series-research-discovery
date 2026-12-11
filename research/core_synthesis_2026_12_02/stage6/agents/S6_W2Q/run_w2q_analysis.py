#!/usr/bin/env python3
"""Apply fixed Stage 6 OOF and W1-probe estimands to W2-Q score artifacts."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
W0_DIR = HERE.parent / "S6_W0"
E1_DIR = HERE.parent / "S6_E1"
for _path in (W0_DIR, E1_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from e1_analysis import analyze_w1bp
from s6_analysis import (
    BOOTSTRAP_REPLICATES,
    W1_COMMON_ANCHOR_SLOTS,
    average_precision,
    bootstrap_mean,
    fit_method_scale_floor,
    fixed_candidate_budget,
)
from w2q_data import p5_reference_valid_mask
from w2q_store import EXPECTED_LINEAGE_SHA256, sha256_file, verify_frozen_pool

ARMS = ("Q0", "Q1", "Q2", "Q3")
REQUIRED_CONTRASTS = (("Q1", "Q0"), ("Q2", "Q1"), ("Q2", "Q3"))
SEEDS = (20261208, 20261209, 20261210)
BENIGN_FALLBACK_GROUP = "Ga0a2572901d0"

WINDOW = 240
STRIDE = 60
W1A_ZONE = (105, 135)
W1BP_ZONE = (104, 136)
HALO_BINS = (
    ("1-16", 1, 16),
    ("17-60", 17, 60),
    ("61-120", 61, 120),
    ("121-240", 121, 240),
    ("241-960", 241, 960),
    (">960", 961, None),
)
WEAK_TARGET_ZONE = (105, 135)

_NATURAL_WORKER_LAB = None
_NATURAL_THREADPOOL_LIMITER = None


def _average_precision_score(labels: np.ndarray, scores: np.ndarray) -> float:
    """Use Stage 6's sklearn-equivalent AP implementation without sklearn."""
    value = average_precision(scores, labels)
    # sklearn.metrics.average_precision_score returns 0 when no positives exist.
    return 0.0 if np.isnan(value) else float(value)


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load frozen metric module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    module.DEVICE = "cpu"
    if not callable(getattr(module, "vus_pr", None)):
        raise AttributeError(f"{path}: frozen metric module lacks vus_pr")
    return module


def _load_npz(path: Path, expected_sha256: str) -> dict[str, np.ndarray]:
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise ValueError(f"W2-Q score artifact missing or hash-mismatched: {path}")
    with np.load(path, allow_pickle=False) as saved:
        return {key: np.asarray(saved[key]) for key in saved.files}


def _bootstrap(values: dict[str, float], *, seed: int, direction: str = "two-sided") -> dict:
    if not values or not np.isfinite(list(values.values())).all():
        raise ValueError("group bootstrap needs a nonempty finite group-value map")
    result = bootstrap_mean(
        list(values.values()),
        direction=direction,
        seed=int(seed),
        replicates=BOOTSTRAP_REPLICATES,
    ).to_dict()
    result["group_values"] = {str(key): float(value) for key, value in sorted(values.items())}
    if len(values) > 1:
        array = np.asarray(list(values.values()), dtype=np.float64)
        leave_one_out = (array.sum() - array) / (len(array) - 1)
        result["leave_one_group_out_mean_range"] = [
            float(leave_one_out.min()),
            float(leave_one_out.max()),
        ]
    else:
        result["leave_one_group_out_mean_range"] = [
            float(next(iter(values.values()))),
            float(next(iter(values.values()))),
        ]
    return result


def _group_mean(rows: list[dict], *, value_key: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        if row.get(value_key) is not None and np.isfinite(float(row[value_key])):
            grouped.setdefault(str(row["group"]), []).append(float(row[value_key]))
    return {
        group: float(np.mean(values))
        for group, values in sorted(grouped.items())
    }


def _candidate_group_values(
    sequence_rows: list[dict], *, arm: str, fraction: str
) -> dict:
    """Average sequence-level candidate metrics within groups before bootstrap."""
    grouped: dict[str, dict[str, list[float]]] = {}
    for row in sequence_rows:
        result = row["candidate"][arm]
        if result["status"] != "OK":
            continue
        per_fraction = result["fractions"][fraction]
        values = grouped.setdefault(
            str(row["group"]),
            {
                "event_recall": [],
                "unique_point_coverage_fraction": [],
                "mean_candidate_budget": [],
                "mean_selected_candidates": [],
                "short": [],
                "medium": [],
                "long": [],
            },
        )
        values["event_recall"].append(float(per_fraction["event_recall"]))
        values["unique_point_coverage_fraction"].append(
            float(per_fraction["unique_point_coverage_fraction"])
        )
        values["mean_candidate_budget"].append(float(per_fraction["budget"]))
        values["mean_selected_candidates"].append(
            float(len(per_fraction["selected_starts"]))
        )
        for name in ("short", "medium", "long"):
            value = per_fraction["event_recall_by_length_tertile"][name]
            if value is not None:
                values[name].append(float(value))
    result = {}
    for metric in (
        "event_recall",
        "unique_point_coverage_fraction",
        "mean_candidate_budget",
        "mean_selected_candidates",
        "short",
        "medium",
        "long",
    ):
        result[metric] = {
            group: float(np.mean(values[metric]))
            for group, values in sorted(grouped.items())
            if values[metric]
        }
    return result


def _contrast(left: dict[str, float], right: dict[str, float], *, seed: int) -> dict:
    if set(left) != set(right):
        raise ValueError("paired W2-Q group coverage differs between arms")
    return _bootstrap(
        {group: left[group] - right[group] for group in sorted(left)},
        seed=seed,
    )


def _seed_family_summary(rows: list[dict], *, family_key: str) -> dict:
    """Descriptive seed-wise OOF summaries, averaged within source group."""
    metric_names = (
        "vus_pr",
        "point_ap",
        "primary_halo",
        "event_recall_1pct",
        "long_event_coverage_1pct",
    )
    output = {}
    for seed in SEEDS:
        seed_rows = [row for row in rows if int(row["seed"]) == seed]
        families = sorted({str(row[family_key]) for row in seed_rows})
        output[str(seed)] = {}
        for family in families:
            family_rows = [
                row for row in seed_rows if str(row[family_key]) == family
            ]
            arm_values = {}
            for arm in ARMS:
                selected = [row for row in family_rows if row["arm"] == arm]
                metrics = {}
                for metric in metric_names:
                    group_values = _group_mean(
                        [
                            {
                                "group": row["group"],
                                "value": row.get(metric),
                            }
                            for row in selected
                        ],
                        value_key="value",
                    )
                    metrics[metric] = {
                        "n_groups": len(group_values),
                        "n_sequences": len(selected),
                        "estimate": (
                            float(np.mean(list(group_values.values())))
                            if group_values
                            else None
                        ),
                        "group_values": group_values,
                    }
                arm_values[arm] = metrics
            contrasts = {}
            for left, right in REQUIRED_CONTRASTS:
                contrasts[f"{left}-{right}"] = {}
                for metric in metric_names:
                    left_values = arm_values[left][metric]["group_values"]
                    right_values = arm_values[right][metric]["group_values"]
                    common = sorted(set(left_values) & set(right_values))
                    if not common:
                        contrasts[f"{left}-{right}"][metric] = {
                            "status": "NO_COMMON_GROUPS",
                            "n_groups": 0,
                        }
                        continue
                    paired = {
                        group: left_values[group] - right_values[group]
                        for group in common
                    }
                    contrasts[f"{left}-{right}"][metric] = {
                        "n_groups": len(common),
                        "estimate": float(np.mean(list(paired.values()))),
                        "group_values": paired,
                    }
            output[str(seed)][family] = {
                "family_key": family_key,
                "arms": arm_values,
                "paired_contrasts": contrasts,
                "weak_event_ap": {
                    "status": "NOT_SEPARATELY_IDENTIFIABLE_FROM_FROZEN_BINARY_LABELS",
                    "note": (
                        "The frozen natural P5 labels are binary and contain no "
                        "weak-event subtype mask; report the separately labeled "
                        "synthetic W1a weak-probe AP, not as a natural weak-event AP."
                    ),
                },
            }
    return output


def _exclude_group_from_estimate(
    estimate: dict, *, excluded_group: str, seed: int
) -> dict:
    group_values = estimate.get("group_values")
    if not isinstance(group_values, dict):
        return {
            "status": estimate.get("status", "NO_GROUP_VALUES"),
            "excluded_group": excluded_group,
            "excluded_group_removed": False,
            "n_groups": 0,
        }
    filtered = {
        str(group): float(value)
        for group, value in group_values.items()
        if str(group) != excluded_group
    }
    if not filtered:
        return {
            "status": "NO_GROUPS_AFTER_EXCLUSION",
            "excluded_group": excluded_group,
            "excluded_group_removed": excluded_group in group_values,
            "n_groups": 0,
        }
    result = _bootstrap(filtered, seed=seed)
    result["excluded_group"] = excluded_group
    result["excluded_group_removed"] = excluded_group in group_values
    return result


def _benign_pair_group_sensitivity(
    *,
    natural: dict,
    probes: dict,
    primary_all_guards_pass: bool,
    excluded_group: str = BENIGN_FALLBACK_GROUP,
) -> dict:
    """Descriptive drop-group analysis using stored paired group estimates."""
    natural_contrasts = natural["paired_contrasts"]
    w1a_contrasts = probes["W1a"]["ensemble"]["paired_contrasts"]
    w1bp_contrasts = probes["W1b_prime"]["ensemble"]["paired_contrasts"]
    metrics = {
        "Q2-Q1_primary_halo": natural_contrasts["Q2-Q1"]["primary_halo"],
        "Q2-Q3_primary_halo": natural_contrasts["Q2-Q3"]["primary_halo"],
        "Q2-Q1_long_event_coverage_1pct": natural_contrasts["Q2-Q1"][
            "long_event_coverage_1pct"
        ],
        "Q2-Q1_weak_C_probe_AP": w1a_contrasts["Q2-Q1"]["weak_C_ap"],
        "Q2-Q1_W1b_prime_context": w1bp_contrasts["Q2-Q1"]["c_ctx"],
        "Q2-Q1_VUS_PR": natural_contrasts["Q2-Q1"]["vus_pr"],
    }
    bootstrap_seeds = {
        "Q2-Q1_primary_halo": 20261331 + len("primary_halo"),
        "Q2-Q3_primary_halo": 20261331 + 100 + len("primary_halo"),
        "Q2-Q1_long_event_coverage_1pct": 20261431,
        "Q2-Q1_weak_C_probe_AP": 20261541 + len("weak_C_ap"),
        "Q2-Q1_W1b_prime_context": 20261601 + len("c_ctx"),
        "Q2-Q1_VUS_PR": 20261331 + len("vus_pr"),
    }
    estimates = {
        name: _exclude_group_from_estimate(
            estimate,
            excluded_group=excluded_group,
            seed=bootstrap_seeds[name],
        )
        for name, estimate in metrics.items()
    }
    halo_q2_q1 = estimates["Q2-Q1_primary_halo"]
    halo_q2_q3 = estimates["Q2-Q3_primary_halo"]
    long_q2_q1 = estimates["Q2-Q1_long_event_coverage_1pct"]
    weak_ap_q2_q1 = estimates["Q2-Q1_weak_C_probe_AP"]
    w1bp_q2_q1 = estimates["Q2-Q1_W1b_prime_context"]
    vus_q2_q1 = estimates["Q2-Q1_VUS_PR"]
    guards = {
        "Q2_minus_Q1_primary_halo_ci_excludes_zero_below": bool(
            halo_q2_q1.get("ci", [0, 0])[1] < 0
        ),
        "Q2_minus_Q3_primary_halo_ci_excludes_zero_below": bool(
            halo_q2_q3.get("ci", [0, 0])[1] < 0
        ),
        "Q2_minus_Q1_long_event_coverage_at_least_minus_0_02": bool(
            long_q2_q1.get("estimate", -np.inf) >= -0.02
        ),
        "Q2_minus_Q1_w1a_weak_C_probe_ap_nonnegative": bool(
            weak_ap_q2_q1.get("estimate", -np.inf) >= 0.0
        ),
        "Q2_w1bp_context_contrast_not_below_Q1": bool(
            w1bp_q2_q1.get("estimate", -np.inf) >= 0.0
        ),
        "Q2_minus_Q1_vus_pr_at_least_minus_0_01": bool(
            vus_q2_q1.get("estimate", -np.inf) >= -0.01
        ),
    }
    return {
        "status": "DESCRIPTIVE_SENSITIVITY_ONLY",
        "excluded_group": excluded_group,
        "exclusion_scope": (
            "drop the affected source group from group-level estimates; fitted "
            "models and their full shared intervention training pool are unchanged"
        ),
        "estimates": estimates,
        "guard_pass": guards,
        "all_guards_pass": bool(all(guards.values())),
        "primary_all_guards_pass": bool(primary_all_guards_pass),
        "primary_conclusion_changed": bool(
            all(guards.values()) != primary_all_guards_pass
        ),
    }


def _event_intervals(labels: np.ndarray) -> list[tuple[int, int]]:
    padded = np.r_[False, np.asarray(labels, dtype=bool), False].astype(np.int8)
    edges = np.diff(padded)
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def halo_profile(scores: np.ndarray, labels: np.ndarray) -> dict:
    """Sequence-percentile halo profile binned by nearest anomaly boundary."""
    score = np.asarray(scores, dtype=np.float64)
    label = np.asarray(labels)
    if (
        score.ndim != 1
        or score.shape != label.shape
        or not np.isfinite(score).all()
        or not np.isin(label, (0, 1)).all()
    ):
        raise ValueError("halo profile requires matching complete scores/binary labels")
    events = _event_intervals(label)
    if not events:
        return {"status": "NO_EVENTS", "bin_means": {}, "halo": None}
    percentile = rankdata(score, method="average") / len(score) * 100.0
    distance = np.full(len(score), np.iinfo(np.int64).max, dtype=np.int64)
    points = np.arange(len(score), dtype=np.int64)
    for begin, end in events:
        left = points < begin
        right = points >= end
        distance[left] = np.minimum(distance[left], begin - points[left])
        distance[right] = np.minimum(distance[right], points[right] - (end - 1))
    normal = label == 0
    bin_means = {}
    bin_counts = {}
    for name, lower, upper in HALO_BINS:
        mask = normal & (distance >= lower)
        if upper is not None:
            mask &= distance <= upper
        count = int(mask.sum())
        bin_counts[name] = count
        bin_means[name] = float(percentile[mask].mean()) if count else None
    far_count = bin_counts[">960"]
    if far_count < 240 or bin_means["17-60"] is None or bin_means["61-120"] is None:
        return {
            "status": "NOT_APPLICABLE_FAR_NORMAL_LT_240_OR_EMPTY_LOCAL_BIN",
            "event_count": len(events),
            "bin_means": bin_means,
            "bin_counts": bin_counts,
            "halo": None,
        }
    halo = (bin_means["17-60"] + bin_means["61-120"]) / 2.0 - bin_means[">960"]
    return {
        "status": "PASS",
        "event_count": len(events),
        "bin_means": bin_means,
        "bin_counts": bin_counts,
        "halo": float(halo),
    }


def _prediction_path(root: Path, fold: int, seed: int, arm: str, series: str) -> Path:
    import hashlib

    key = hashlib.sha256(str(series).encode("utf-8")).hexdigest()[:24]
    return root / "oof" / f"fold{fold}" / f"seed{seed}" / arm / f"{key}.npz"


def _probe_path(root: Path, fold: int, seed: int, arm: str, group: str) -> Path:
    import hashlib

    key = hashlib.sha256(str(group).encode("utf-8")).hexdigest()[:24]
    return root / "probes" / f"fold{fold}" / f"seed{seed}" / arm / f"{key}.npz"


def _read_oof(
    root: Path,
    *,
    series: str,
    group: str,
    fold: int,
    starts: np.ndarray,
    valid: np.ndarray,
    length: int,
    seed: int,
    arm: str,
    receipt_rows: dict[tuple[str, int, str], dict],
) -> tuple[np.ndarray, np.ndarray]:
    receipt = receipt_rows.get((series, seed, arm))
    if receipt is None:
        raise ValueError(f"{series}/{seed}/{arm}: OOF identity absent from inference receipt")
    path = _prediction_path(root, fold, seed, arm, series)
    arrays = _load_npz(path, str(receipt["sha256"]))
    if (
        int(receipt.get("fold", -1)) != fold
        or str(receipt.get("group")) != group
        or int(receipt.get("sequence_length", -1)) != length
        or str(arrays["series"].item()) != series
        or str(arrays["group"].item()) != group
        or int(arrays["fold"].item()) != fold
        or int(arrays["seed"].item()) != seed
        or str(arrays["arm"].item()) != arm
        or receipt.get("checkpoint_sha256") != str(arrays["checkpoint_sha256"].item())
        or receipt.get("training_receipt_sha256")
        != str(arrays["training_receipt_sha256"].item())
        or not np.array_equal(arrays["starts"].astype(np.int64), starts)
        or not np.array_equal(arrays["valid_windows"].astype(bool), valid)
    ):
        raise ValueError(f"{path}: OOF prediction identity/starts/mask mismatch")
    scores = np.asarray(arrays["point_probabilities"], dtype=np.float32)
    covered = np.asarray(arrays["covered_points"], dtype=bool)
    if scores.shape != (length,) or covered.shape != (length,):
        raise ValueError(f"{path}: OOF score geometry mismatch")
    if not np.array_equal(covered, np.isfinite(scores)):
        raise ValueError(f"{path}: saved point-coverage mask differs from finite scores")
    if (
        not np.isfinite(scores[covered]).all()
        or np.any((scores[covered] < 0.0) | (scores[covered] > 1.0))
        or not covered.any()
    ):
        raise ValueError(f"{path}: OOF point probabilities are invalid")
    return scores, covered


def _load_oof_receipt(inference_root: Path, *, mode: str) -> tuple[dict, dict]:
    path = inference_root / "inference_receipt.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing W2-Q inference receipt: {path}")
    receipt = json.loads(path.read_text())
    status = "PASS_W2Q_OOF_AND_PROBE_SCORES" if mode == "full" else "SMOKE_ONLY_NOT_RESULT"
    if receipt.get("status") != status or receipt.get("mode") != mode:
        raise ValueError("W2-Q inference receipt status/mode mismatch")
    oof_rows = {
        (str(row["series"]), int(row["seed"]), str(row["arm"])): row
        for row in receipt["oof_predictions"]
    }
    probe_rows = {
        (str(row["group"]), int(row["seed"]), str(row["arm"])): row
        for row in receipt["probe_scores"]
    }
    if (
        len(oof_rows) != len(receipt["oof_predictions"])
        or len(probe_rows) != len(receipt["probe_scores"])
        or int(receipt.get("oof_prediction_count", -1)) != len(oof_rows)
        or int(receipt.get("probe_score_count", -1)) != len(probe_rows)
    ):
        raise ValueError("W2-Q inference receipt has duplicate or inconsistent score rows")
    if mode == "full":
        if (
            receipt.get("folds") != [1, 2, 3, 4, 5]
            or receipt.get("seeds") != list(SEEDS)
            or receipt.get("arms") != list(ARMS)
            or len(oof_rows) != 6_132
            or len(probe_rows) != 480
            or int(receipt.get("w1bp_primary_score_count", -1)) != 156
        ):
            raise ValueError("W2-Q full inference inventory is not 511×3×4 plus 40×3×4")
    elif (
        len(receipt.get("folds", [])) != 1
        or len(receipt.get("seeds", [])) != 1
        or receipt.get("arms") != list(ARMS)
        or int(receipt["folds"][0]) not in range(1, 6)
        or int(receipt["seeds"][0]) not in SEEDS
    ):
        raise ValueError("W2-Q smoke inference must contain one fold, one seed, and four arms")
    return receipt, {"oof": oof_rows, "probes": probe_rows}


def _validate_training_provenance(
    *,
    mode: str,
    pool_manifest: Path,
    frozen_fold_map: Path,
    assets_receipt_path: Path,
    inference_receipt: dict,
) -> dict[tuple[int, int, str], dict]:
    grid_path_value = inference_receipt.get("training_grid_path")
    if not grid_path_value:
        raise ValueError("W2-Q inference receipt lacks its training-grid path")
    grid_path = Path(str(grid_path_value))
    if (
        not grid_path.is_file()
        or sha256_file(grid_path) != inference_receipt.get("training_grid_sha256")
    ):
        raise ValueError("W2-Q training-grid receipt is missing or hash-mismatched")
    grid = json.loads(grid_path.read_text())
    full = mode == "full"
    folds = list(range(1, 6)) if full else inference_receipt.get("folds")
    seeds = list(SEEDS) if full else inference_receipt.get("seeds")
    expected_status = "PASS_W2Q_TRAINING_GRID" if full else "SMOKE_ONLY_NOT_RESULT"
    expected_tasks = {
        (int(fold), int(seed), arm)
        for fold in folds
        for seed in seeds
        for arm in ARMS
    }
    tasks = {
        (int(row["fold"]), int(row["seed"]), str(row["arm"])): row
        for row in grid.get("tasks", [])
    }
    if (
        grid.get("status") != expected_status
        or grid.get("mode") != mode
        or grid.get("folds") != folds
        or grid.get("seeds") != seeds
        or grid.get("arms") != list(ARMS)
        or int(grid.get("epochs", -1)) != (10 if full else 1)
        or int(grid.get("task_count", -1)) != len(expected_tasks)
        or len(tasks) != len(grid.get("tasks", []))
        or set(tasks) != expected_tasks
        or grid.get("lineage_sha256") != EXPECTED_LINEAGE_SHA256
        or inference_receipt.get("token_store_receipt_sha256")
        != grid.get("token_store_receipt_sha256")
        or inference_receipt.get("assets_receipt_sha256")
        != grid.get("asset_receipt_sha256")
        or inference_receipt.get("assets_receipt_sha256")
        != sha256_file(assets_receipt_path)
        or inference_receipt.get("pool_manifest_sha256")
        != sha256_file(pool_manifest)
        or inference_receipt.get("frozen_fold_map_sha256")
        != sha256_file(frozen_fold_map)
    ):
        raise ValueError("W2-Q training-grid identity/provenance differs from inference inputs")
    expected_provenance = {
        "pool_manifest_sha256": sha256_file(pool_manifest),
        "frozen_fold_map_sha256": sha256_file(frozen_fold_map),
        "token_store_receipt_sha256": str(grid["token_store_receipt_sha256"]),
        "assets_receipt_sha256": str(grid["asset_receipt_sha256"]),
    }
    mode_root = grid_path.parent
    for key, task in tasks.items():
        fold, seed, arm = key
        expected_task_status = "PASS_TRAINED" if full else "SMOKE_ONLY_NOT_RESULT"
        receipt_path = mode_root / f"fold{fold}" / f"seed{seed}" / f"{arm}.receipt.json"
        checkpoint_path = receipt_path.with_name(f"{arm}.pt")
        if (
            task.get("status") != expected_task_status
            or Path(str(task.get("receipt", ""))).resolve() != receipt_path.resolve()
            or not receipt_path.is_file()
            or sha256_file(receipt_path) != task.get("receipt_sha256")
            or not checkpoint_path.is_file()
        ):
            raise ValueError(f"{key}: training task receipt/checkpoint inventory mismatch")
        training_receipt = json.loads(receipt_path.read_text())
        if (
            training_receipt.get("status") != expected_task_status
            or training_receipt.get("mode") != mode
            or training_receipt.get("training", {}).get("lineage_sha256")
            != EXPECTED_LINEAGE_SHA256
            or int(training_receipt.get("training", {}).get("epochs", -1))
            != (10 if full else 1)
            or training_receipt.get("arm") != arm
            or int(training_receipt.get("fold", -1)) != fold
            or int(training_receipt.get("seed", -1)) != seed
            or Path(str(training_receipt.get("checkpoint", ""))).resolve()
            != checkpoint_path.resolve()
            or training_receipt.get("checkpoint_sha256") != task.get("checkpoint_sha256")
            or sha256_file(checkpoint_path) != task.get("checkpoint_sha256")
            or training_receipt.get("token_store_receipt_sha256")
            != expected_provenance["token_store_receipt_sha256"]
            or training_receipt.get("asset_receipt_sha256")
            != expected_provenance["assets_receipt_sha256"]
            or any(
                training_receipt.get("training", {}).get("provenance", {}).get(name)
                != value
                for name, value in expected_provenance.items()
            )
            or any(
                training_receipt.get("input_sha256", {}).get(name) != value
                for name, value in expected_provenance.items()
            )
        ):
            raise ValueError(f"{key}: training receipt/checkpoint identity or lineage mismatch")
        if arm in ("Q2", "Q3"):
            teacher = training_receipt.get("training", {}).get("teacher") or {}
            teacher_task = tasks.get((fold, seed, "Q1"), {})
            teacher_receipt_path = receipt_path.with_name("Q1.receipt.json")
            if (
                Path(str(teacher.get("path", ""))).resolve()
                != receipt_path.with_name("Q1.pt").resolve()
                or teacher.get("sha256") != teacher_task.get("checkpoint_sha256")
                or Path(str(teacher.get("receipt_path", ""))).resolve()
                != teacher_receipt_path.resolve()
                or teacher.get("receipt_sha256") != teacher_task.get("receipt_sha256")
            ):
                raise ValueError(f"{key}: Q1 preserve-teacher provenance is not same fold/seed")
    return tasks


def _validate_smoke_scores(
    *,
    pool: pd.DataFrame,
    inference_root: Path,
    receipt: dict,
    indexed: dict,
    assets_receipt: dict,
    training_tasks: dict[tuple[int, int, str], dict],
) -> dict:
    fold = int(receipt["folds"][0])
    seed = int(receipt["seeds"][0])
    held_out = pool.loc[pool.fold.astype(int).eq(fold)]
    expected = {
        (str(row.series), seed, arm)
        for row in held_out.itertuples(index=False)
        for arm in ARMS
    }
    if set(indexed["oof"]) != expected:
        raise ValueError("W2-Q smoke OOF score inventory differs from its held-out fold")
    task_by_arm = {
        arm: training_tasks[(fold, seed, arm)] for arm in ARMS
    }
    expected_probe = {
        (str(row["group"]), seed, arm)
        for row in assets_receipt["assets"]
        if int(row["fold"]) == fold
        for arm in ARMS
    }
    if set(indexed["probes"]) != expected_probe:
        raise ValueError("W2-Q smoke probe inventory differs from its held-out fold")
    checked_oof = 0
    for key, row in indexed["oof"].items():
        pool_row = held_out.loc[held_out.series.astype(str).eq(key[0])]
        if len(pool_row) != 1:
            raise ValueError(f"{key}: smoke score does not map to one frozen P5 sequence")
        pool_row = pool_row.iloc[0]
        starts = np.asarray(
            np.load(str(pool_row.starts_path), mmap_mode="r", allow_pickle=False),
            dtype=np.int64,
        )
        valid = p5_reference_valid_mask(starts)
        arrays = _load_npz(
            _prediction_path(inference_root, fold, seed, key[2], key[0]),
            row["sha256"],
        )
        if (
            int(row.get("fold", -1)) != fold
            or str(row.get("group")) != str(pool_row.group)
            or int(row.get("sequence_length", -1)) != int(pool_row["T"])
            or row.get("checkpoint_sha256")
            != task_by_arm[key[2]].get("checkpoint_sha256")
            or row.get("training_receipt_sha256")
            != task_by_arm[key[2]].get("receipt_sha256")
            or str(arrays["series"].item()) != key[0]
            or int(arrays["fold"].item()) != fold
            or int(arrays["seed"].item()) != seed
            or str(arrays["arm"].item()) != key[2]
            or str(arrays["checkpoint_sha256"].item())
            != task_by_arm[key[2]].get("checkpoint_sha256")
            or str(arrays["training_receipt_sha256"].item())
            != task_by_arm[key[2]].get("receipt_sha256")
            or not np.array_equal(arrays["starts"].astype(np.int64), starts)
            or not np.array_equal(arrays["valid_windows"].astype(bool), valid)
            or arrays["point_probabilities"].shape != (int(pool_row["T"]),)
            or arrays["covered_points"].shape != (int(pool_row["T"]),)
            or not np.array_equal(
                arrays["covered_points"].astype(bool),
                np.isfinite(arrays["point_probabilities"]),
            )
            or not np.isfinite(arrays["point_probabilities"]).any()
            or np.any(
                (arrays["point_probabilities"][np.isfinite(arrays["point_probabilities"])] < 0)
                | (arrays["point_probabilities"][np.isfinite(arrays["point_probabilities"])] > 1)
            )
        ):
            raise ValueError(f"{key}: malformed W2-Q smoke OOF output")
        checked_oof += 1
    assets_by_group = {
        str(row["group"]): row for row in assets_receipt["assets"]
    }
    checked_probes = 0
    for key, row in indexed["probes"].items():
        task = task_by_arm[key[2]]
        asset = assets_by_group[key[0]]
        if (
            int(row["fold"]) != fold
            or int(row["seed"]) != seed
            or row.get("checkpoint_sha256") != task.get("checkpoint_sha256")
            or row.get("training_receipt_sha256") != task.get("receipt_sha256")
            or row.get("asset_sha256") != asset.get("sha256")
        ):
            raise ValueError(f"{key}: W2-Q smoke probe belongs to another fold/seed")
        arrays = _load_npz(_probe_path(inference_root, fold, seed, key[2], key[0]), row["sha256"])
        if (
            str(row.get("series")) != str(asset["series"])
            or bool(row.get("w1bp_primary")) != bool(asset["w1bp_primary"])
            or str(arrays["series"].item()) != str(asset["series"])
            or str(arrays["group"].item()) != key[0]
            or int(arrays["fold"].item()) != fold
            or int(arrays["seed"].item()) != seed
            or str(arrays["arm"].item()) != key[2]
            or bool(arrays["w1bp_primary"].item()) != bool(asset["w1bp_primary"])
            or arrays["anchor_probabilities"].shape != (11, WINDOW)
            or str(arrays["checkpoint_sha256"].item()) != task.get("checkpoint_sha256")
            or str(arrays["training_receipt_sha256"].item())
            != task.get("receipt_sha256")
            or str(arrays["asset_sha256"].item()) != asset.get("sha256")
            or any(
                arrays[f"{target}_{condition}"].shape != (WINDOW,)
                for target in ("normal", "weak")
                for condition in ("A", "C")
            )
            or not np.isfinite(arrays["anchor_probabilities"]).all()
            or any(
                not np.isfinite(arrays[f"{target}_{condition}"]).all()
                for target in ("normal", "weak")
                for condition in ("A", "C")
            )
        ):
            raise ValueError(f"{key}: malformed W2-Q smoke probe output")
        if bool(asset["w1bp_primary"]) and any(
            arrays[name].shape != (4, WINDOW)
            or not np.isfinite(arrays[name]).all()
            for name in ("w1bp_q2_cells", "w1bp_q3_cells", "w1bp_masked_cells")
        ):
            raise ValueError(f"{key}: malformed W2-Q smoke W1b' output")
        checked_probes += 1
    return {
        "status": "SMOKE_ONLY_NOT_RESULT",
        "fold": fold,
        "seed": seed,
        "arms": list(ARMS),
        "checked_oof_artifacts": checked_oof,
        "checked_probe_artifacts": checked_probes,
        "metrics_computed": False,
        "smoke_numbers_are_not_results": True,
    }


def _init_natural_oof_worker(lab_path: Path, threads: int) -> None:
    global _NATURAL_WORKER_LAB, _NATURAL_THREADPOOL_LIMITER
    import threadpoolctl

    _NATURAL_THREADPOOL_LIMITER = threadpoolctl.threadpool_limits(limits=threads)
    _NATURAL_WORKER_LAB = _load_module(
        Path(lab_path).resolve(), "s6_w2q_parallel_metric_lab"
    )


def _natural_oof_one_sequence(task: dict) -> dict:
    lab = _NATURAL_WORKER_LAB
    if lab is None:
        raise RuntimeError("natural OOF worker was not initialized")
    row = task["row"]
    inference_root = Path(task["inference_root"])
    receipts = task["receipts"]
    series = str(row["series"])
    group = str(row["group"])
    fold = int(row["fold"])
    length = int(row["T"])
    labels = np.asarray(
        np.load(str(row["label_path"]), mmap_mode="r", allow_pickle=False),
        dtype=np.uint8,
    )
    starts = np.asarray(
        np.load(str(row["starts_path"]), mmap_mode="r", allow_pickle=False),
        dtype=np.int64,
    )
    if labels.shape != (length,) or not np.isin(labels, (0, 1)).all():
        raise ValueError(f"{series}: OOF labels differ from frozen P5 metadata")
    valid = p5_reference_valid_mask(starts)
    per_arm_seeds = {}
    coverage_masks = []
    for arm in ARMS:
        for seed in SEEDS:
            score, covered = _read_oof(
                inference_root,
                series=series,
                group=group,
                fold=fold,
                starts=starts,
                valid=valid,
                length=length,
                seed=seed,
                arm=arm,
                receipt_rows=receipts,
            )
            per_arm_seeds.setdefault(arm, {})[seed] = score
            coverage_masks.append(covered)
    if any(not np.array_equal(coverage_masks[0], mask) for mask in coverage_masks[1:]):
        raise ValueError(f"{series}: OOF point coverage differs across arms/seeds")
    common_coverage = coverage_masks[0]
    if not common_coverage.all():
        return {
            "series": series,
            "coverage_exclusion": {
                "series": series,
                "group": group,
                "covered_points": int(common_coverage.sum()),
                "sequence_length": length,
            },
        }
    if labels.sum() <= 0 or labels.sum() >= len(labels):
        return {"series": series, "coverage_exclusion": None}

    seed_sequence_rows = []
    for seed in SEEDS:
        for arm in ARMS:
            seed_score = per_arm_seeds[arm][seed]
            if not np.isfinite(seed_score).all():
                raise FloatingPointError(
                    f"{series}/{arm}/{seed}: nonfinite natural OOF scores"
                )
            seed_halo = halo_profile(seed_score, labels)
            seed_candidate = fixed_candidate_budget(
                seed_score,
                labels,
                window=WINDOW,
                stride=STRIDE,
                fractions=(1,),
                primary_fraction=1.0,
                nms_distance=120,
            )
            candidate_1pct = seed_candidate["fractions"]["1%"]
            seed_sequence_rows.append(
                {
                    "series": series,
                    "group": group,
                    "fold": fold,
                    "seed": int(seed),
                    "arm": arm,
                    "stratum": str(row.get("stratum", "UNKNOWN")),
                    "source_stem": str(row.get("source_stem", "UNKNOWN")),
                    "vus_pr": float(lab.vus_pr(seed_score, labels, sw=100)),
                    "point_ap": _average_precision_score(labels, seed_score),
                    "primary_halo": seed_halo.get("halo"),
                    "event_recall_1pct": (
                        float(candidate_1pct["event_recall"])
                        if candidate_1pct.get("event_recall") is not None
                        else None
                    ),
                    "long_event_coverage_1pct": (
                        float(
                            candidate_1pct["event_recall_by_length_tertile"]["long"]
                        )
                        if candidate_1pct["event_recall_by_length_tertile"]["long"]
                        is not None
                        else None
                    ),
                }
            )
    ensemble = {
        arm: np.mean(
            np.stack([per_arm_seeds[arm][seed] for seed in SEEDS]), axis=0
        ).astype(np.float32)
        for arm in ARMS
    }
    metrics = {}
    for arm, score in ensemble.items():
        if not np.isfinite(score).all():
            raise FloatingPointError(f"{series}/{arm}: nonfinite ensemble point scores")
        metrics[arm] = {
            "vus_pr": float(lab.vus_pr(score, labels, sw=100)),
            "point_ap": _average_precision_score(labels, score),
        }
        if not np.isfinite([metrics[arm]["vus_pr"], metrics[arm]["point_ap"]]).all():
            raise FloatingPointError(f"{series}/{arm}: nonfinite natural metrics")
    halo = {arm: halo_profile(score, labels) for arm, score in ensemble.items()}
    candidate = {
        arm: fixed_candidate_budget(
            score,
            labels,
            window=WINDOW,
            stride=STRIDE,
            fractions=(0.5, 1, 2, 5, 10),
            primary_fraction=1.0,
            nms_distance=120,
        )
        for arm, score in ensemble.items()
    }
    return {
        "series": series,
        "seed_sequence_rows": seed_sequence_rows,
        "sequence_row": {
            "series": series,
            "group": group,
            "fold": fold,
            "stratum": str(row.get("stratum", "UNKNOWN")),
            "source_stem": str(row.get("source_stem", "UNKNOWN")),
            "positive_points": int(labels.sum()),
            "metrics": metrics,
            "halo": halo,
            "candidate": candidate,
        },
        "coverage_exclusion": None,
    }


def _natural_oof(
    *,
    pool: pd.DataFrame,
    inference_root: Path,
    receipt_rows: dict,
    lab,
    lab_path: Path,
    workers: int = 1,
) -> dict:
    if workers < 1:
        raise ValueError("natural OOF worker count must be positive")
    rows = pool.sort_values("series", kind="stable").to_dict("records")
    tasks = []
    for row in rows:
        series = str(row["series"])
        task_receipts = {
            (series, seed, arm): receipt_rows["oof"][(series, seed, arm)]
            for arm in ARMS
            for seed in SEEDS
        }
        tasks.append(
            {
                "row": row,
                "inference_root": str(inference_root),
                "receipts": task_receipts,
            }
        )
    results_by_index = [None] * len(tasks)
    started = time.monotonic()
    print(
        f"[analysis-progress] natural_oof start sequences={len(tasks)} "
        f"workers={workers} blas_threads_per_worker=1",
        flush=True,
    )
    if workers == 1:
        global _NATURAL_WORKER_LAB, _NATURAL_THREADPOOL_LIMITER
        import threadpoolctl

        _NATURAL_THREADPOOL_LIMITER = threadpoolctl.threadpool_limits(limits=1)
        _NATURAL_WORKER_LAB = lab
        for completed_count, task in enumerate(tasks, 1):
            results_by_index[completed_count - 1] = _natural_oof_one_sequence(task)
            if completed_count % 10 == 0 or completed_count == len(tasks):
                elapsed = time.monotonic() - started
                rate = completed_count / max(elapsed, 1e-9)
                eta = (len(tasks) - completed_count) / max(rate, 1e-9)
                print(
                    f"[analysis-progress] natural_oof complete={completed_count}/"
                    f"{len(tasks)} elapsed_s={elapsed:.1f} eta_s={eta:.1f}",
                    flush=True,
                )
    else:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=_init_natural_oof_worker,
            initargs=(lab_path, 1),
        ) as executor:
            future_to_index = {
                executor.submit(_natural_oof_one_sequence, task): index
                for index, task in enumerate(tasks)
            }
            for completed_count, future in enumerate(as_completed(future_to_index), 1):
                index = future_to_index[future]
                results_by_index[index] = future.result()
                if completed_count % 10 == 0 or completed_count == len(tasks):
                    elapsed = time.monotonic() - started
                    rate = completed_count / max(elapsed, 1e-9)
                    eta = (len(tasks) - completed_count) / max(rate, 1e-9)
                    print(
                        f"[analysis-progress] natural_oof complete={completed_count}/"
                        f"{len(tasks)} elapsed_s={elapsed:.1f} eta_s={eta:.1f}",
                        flush=True,
                    )

    sequence_rows = []
    seed_sequence_rows = []
    coverage_exclusions = []
    for result in results_by_index:
        if result["coverage_exclusion"] is not None:
            coverage_exclusions.append(result["coverage_exclusion"])
        if "sequence_row" in result:
            sequence_rows.append(result["sequence_row"])
            seed_sequence_rows.extend(result["seed_sequence_rows"])
    if not sequence_rows:
        raise ValueError("no common-valid labelled OOF sequences remain")

    summaries = {}
    for arm in ARMS:
        summaries[arm] = {}
        for metric, key in (("vus_pr", "vus_pr"), ("point_ap", "point_ap")):
            group_values = _group_mean(
                [
                    {"group": row["group"], key: row["metrics"][arm][metric]}
                    for row in sequence_rows
                ],
                value_key=key,
            )
            summaries[arm][metric] = _bootstrap(
                group_values, seed=20261231 + ARMS.index(arm) * 10 + (0 if metric == "vus_pr" else 1)
            )
        halo_values = _group_mean(
            [
                {
                    "group": row["group"],
                    "halo": row["halo"][arm].get("halo"),
                }
                for row in sequence_rows
            ],
            value_key="halo",
        )
        summaries[arm]["primary_halo"] = (
            _bootstrap(halo_values, seed=20261301 + ARMS.index(arm))
            if halo_values
            else {"status": "NO_APPLICABLE_SEQUENCES"}
        )
    candidate_curve = {}
    for arm in ARMS:
        candidate_curve[arm] = {}
        for fraction_index, fraction in enumerate(("0.5%", "1%", "2%", "5%", "10%")):
            group_values = _candidate_group_values(
                sequence_rows, arm=arm, fraction=fraction
            )
            candidate_curve[arm][fraction] = {
                "event_recall": _bootstrap(
                    group_values["event_recall"],
                    seed=20261311 + ARMS.index(arm) * 100 + fraction_index,
                ),
                "unique_point_coverage_fraction": _bootstrap(
                    group_values["unique_point_coverage_fraction"],
                    seed=20261341 + ARMS.index(arm) * 100 + fraction_index,
                ),
                "mean_candidate_budget": _bootstrap(
                    group_values["mean_candidate_budget"],
                    seed=20261351 + ARMS.index(arm) * 100 + fraction_index,
                ),
                "mean_selected_candidates": _bootstrap(
                    group_values["mean_selected_candidates"],
                    seed=20261361 + ARMS.index(arm) * 100 + fraction_index,
                ),
                "event_recall_by_sequence_length_tertile": {
                    name: (
                        _bootstrap(
                            group_values[name],
                            seed=20261321
                            + ARMS.index(arm) * 100
                            + fraction_index * 10
                            + bin_index,
                        )
                        if group_values[name]
                        else {"status": "NO_APPLICABLE_EVENTS", "n_groups": 0}
                    )
                    for bin_index, name in enumerate(("short", "medium", "long"))
                },
            }
        summaries[arm]["candidate_recall_1pct"] = candidate_curve[arm]["1%"][
            "event_recall"
        ]
        summaries[arm]["long_event_coverage_1pct"] = candidate_curve[arm]["1%"][
            "event_recall_by_sequence_length_tertile"
        ]["long"]

    contrasts = {}
    for left, right in REQUIRED_CONTRASTS:
        contrasts[f"{left}-{right}"] = {}
        for metric in ("vus_pr", "point_ap", "primary_halo"):
            lmap = (
                {
                    group: value
                    for group, value in summaries[left][metric]["group_values"].items()
                }
                if summaries[left][metric].get("group_values")
                else {}
            )
            rmap = (
                {
                    group: value
                    for group, value in summaries[right][metric]["group_values"].items()
                }
                if summaries[right][metric].get("group_values")
                else {}
            )
            if lmap and rmap:
                contrasts[f"{left}-{right}"][metric] = _contrast(
                    lmap, rmap, seed=20261331 + (0 if right == "Q1" else 100) + len(metric)
                )
            else:
                contrasts[f"{left}-{right}"][metric] = {
                    "status": "NO_COMMON_APPLICABLE_GROUPS"
                }
        for metric in ("long_event_coverage_1pct",):
            left_map = summaries[left][metric].get("group_values", {})
            right_map = summaries[right][metric].get("group_values", {})
            common = sorted(set(left_map) & set(right_map))
            if common:
                contrasts[f"{left}-{right}"][metric] = _contrast(
                    {key: left_map[key] for key in common},
                    {key: right_map[key] for key in common},
                    seed=20261431 + (0 if right == "Q1" else 100),
                )
            else:
                contrasts[f"{left}-{right}"][metric] = {
                    "status": "NO_COMMON_APPLICABLE_GROUPS"
                }
    return {
        "contract": {
            "seed_ensemble": "mean point probabilities across the three seeds before metrics",
            "group_weighting": "sequence metrics averaged within source group, then group bootstrap",
            "vus_pr": "frozen Stage 4 lab.vus_pr(sw=100)",
            "point_ap": "sklearn average_precision_score on fully covered annotated points",
            "candidate_budget": {
                "fractions_percent": [0.5, 1, 2, 5, 10],
                "primary_percent": 1,
                "window_points": WINDOW,
                "window_starts": "240-point windows at stride 60 plus terminal start",
                "nms_minimum_start_distance": 120,
            },
            "halo": {
                "profile": "within-sequence average midrank percentile, rank/N*100",
                "distance": "nearest labeled-event boundary; each normal point assigned once",
                "bins": [[name, lower, upper] for name, lower, upper in HALO_BINS],
                "primary": "mean(17-60,61-120)-mean(>960)",
                "far_eligibility": "at least 240 normal points in >960 bin",
            },
            "event_length_terciles": (
                "per-sequence linear q33/q67, matching the frozen Stage 6 "
                "fixed_candidate_budget helper"
            ),
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        },
        "status": "PASS_NATURAL_OOF_ANALYSIS",
        "sequence_count": len(sequence_rows),
        "group_count": len({row["group"] for row in sequence_rows}),
        "coverage_exclusions": coverage_exclusions,
        "arm_summaries": summaries,
        "candidate_budget_curve": {
            "tercile_definition": (
                "per-sequence event-length q33/q67, as fixed_candidate_budget; "
                "sequence values averaged within group before group bootstrap"
            ),
            "by_arm": candidate_curve,
        },
        "paired_contrasts": contrasts,
        "sequence_rows": sequence_rows,
        "seed_source_stratum_summaries": _seed_family_summary(
            seed_sequence_rows, family_key="stratum"
        ),
        "seed_source_stem_summaries": _seed_family_summary(
            seed_sequence_rows, family_key="source_stem"
        ),
    }


def _mean_zone(values: np.ndarray, zone: tuple[int, int]) -> float:
    array = np.asarray(values, dtype=np.float64)
    begin, end = zone
    if array.shape[-1] != WINDOW or not np.isfinite(array).all():
        raise ValueError("W1 probe probabilities must be finite [N,240]")
    return float(array[..., begin:end].mean())


def w1a_weak_probe_labels(*, include_nuisance_point: bool) -> np.ndarray:
    """Frozen synthetic T-weak target labels, optionally including the +6σ point."""
    labels = np.zeros(WINDOW, dtype=np.uint8)
    labels[105:135] = 1
    if include_nuisance_point:
        labels[60] = 1
    return labels


def _load_probe_archive(
    inference_root: Path,
    *,
    row: dict,
    group: str,
    fold: int,
    seed: int,
    arm: str,
) -> dict:
    path = _probe_path(inference_root, fold, seed, arm, group)
    arrays = _load_npz(path, str(row["sha256"]))
    if (
        str(row.get("series")) != str(arrays["series"].item())
        or str(row.get("group")) != group
        or int(row.get("fold", -1)) != fold
        or int(row.get("seed", -1)) != seed
        or str(row.get("arm")) != arm
        or str(arrays["group"].item()) != group
        or int(arrays["fold"].item()) != fold
        or int(arrays["seed"].item()) != seed
        or str(arrays["arm"].item()) != arm
        or bool(row.get("w1bp_primary"))
        != bool(arrays["w1bp_primary"].item())
        or row.get("checkpoint_sha256") != str(arrays["checkpoint_sha256"].item())
        or row.get("training_receipt_sha256")
        != str(arrays["training_receipt_sha256"].item())
        or row.get("asset_sha256") != str(arrays["asset_sha256"].item())
    ):
        raise ValueError(f"{path}: W1 probe score identity mismatch")
    return arrays


def _w1_probe_analysis(
    *,
    inference_root: Path,
    probe_receipt_rows: dict,
    assets_receipt: dict,
) -> dict:
    asset_by_group = {str(row["group"]): row for row in assets_receipt["assets"]}
    groups = sorted(asset_by_group)
    if len(groups) != 40:
        raise ValueError("W1a probe analysis requires all 40 frozen groups")
    output = {"W1a": {}, "W1b_prime": {}}

    # Per-seed and seed-ensemble W1a scores use the method-specific A-anchor floor.
    for seed_label, selected_seeds in [
        (str(seed), (seed,)) for seed in SEEDS
    ] + [("ensemble", SEEDS)]:
        output["W1a"][seed_label] = {}
        arm_group_records = {}
        for arm in ARMS:
            cached = {}
            for group in groups:
                asset = asset_by_group[group]
                fold = int(asset["fold"])
                archives = [
                    _load_probe_archive(
                        inference_root,
                        row=probe_receipt_rows[(group, int(seed), arm)],
                        group=group,
                        fold=fold,
                        seed=int(seed),
                        arm=arm,
                    )
                    for seed in selected_seeds
                ]
                anchors = np.mean(
                    np.stack([archive["anchor_probabilities"] for archive in archives]),
                    axis=0,
                )
                anchor_values = np.asarray(
                    [_mean_zone(value[None], W1A_ZONE) for value in anchors],
                    dtype=np.float64,
                )
                if anchor_values.shape != (11,):
                    raise ValueError(f"{group}/{arm}: W1a anchor count differs from 11")
                raw_scores = {}
                for target in ("normal", "weak"):
                    for condition in ("A", "C"):
                        score_array = np.mean(
                            np.stack(
                                [archive[f"{target}_{condition}"] for archive in archives]
                            ),
                            axis=0,
                        )
                        raw_scores[f"{target}_{condition}"] = _mean_zone(
                            score_array[None], W1A_ZONE
                        )
                cached[group] = {
                    "anchors": anchor_values,
                    "scores": raw_scores,
                    "weak_A_points": np.mean(
                        np.stack([archive["weak_A"] for archive in archives]), axis=0
                    ),
                    "weak_C_points": np.mean(
                        np.stack([archive["weak_C"] for archive in archives]), axis=0
                    ),
                    "archive_paths": [
                        str(row["path"])
                        for seed in selected_seeds
                        for row in [probe_receipt_rows[(group, int(seed), arm)]]
                    ],
                }
            calibration = fit_method_scale_floor(
                {group: cached[group]["anchors"] for group in groups},
                method=f"W2Q-{arm}-W1a-{seed_label}",
                expected_groups=40,
            )
            group_records = []
            for group in groups:
                anchor = calibration["groups"][group]
                denominator = max(
                    float(anchor["iqr"]), float(calibration["epsilon_m"])
                )
                mad_denominator = max(
                    float(anchor["mad_scaled"]), float(calibration["epsilon_m"])
                )
                scores = cached[group]["scores"]
                group_records.append(
                    {
                        "group": group,
                        "anchor_iqr": float(anchor["iqr"]),
                        "anchor_mad_scaled": float(anchor["mad_scaled"]),
                        "epsilon_m": float(calibration["epsilon_m"]),
                        "iqr_below_epsilon": bool(anchor["below_epsilon"]),
                        "iqr_denominator": float(denominator),
                        "mad_denominator": float(mad_denominator),
                        "a_score_normal": scores["normal_A"],
                        "a_score_weak": scores["weak_A"],
                        "normal_delta_q_raw": scores["normal_C"] - scores["normal_A"],
                        "weak_delta_q_raw": scores["weak_C"] - scores["weak_A"],
                        "normal_delta_q_z": (
                            scores["normal_C"] - scores["normal_A"]
                        )
                        / denominator,
                        "normal_delta_q_mad": (
                            scores["normal_C"] - scores["normal_A"]
                        )
                        / mad_denominator,
                        "weak_delta_q_mad": (
                            scores["weak_C"] - scores["weak_A"]
                        )
                        / mad_denominator,
                        "weak_delta_q_z": (
                            scores["weak_C"] - scores["weak_A"]
                        )
                        / denominator,
                        "weak_A_ap": _average_precision_score(
                            w1a_weak_probe_labels(include_nuisance_point=False),
                            cached[group]["weak_A_points"],
                        ),
                        "weak_C_ap": _average_precision_score(
                            w1a_weak_probe_labels(include_nuisance_point=True),
                            cached[group]["weak_C_points"],
                        ),
                        "weak_C_ap_positive_points": 31,
                    }
                )
            arm_group_records[arm] = group_records
            output["W1a"][seed_label][arm] = {
                "calibration": calibration,
                "group_records": group_records,
                "normal_delta_q_z": _bootstrap(
                    {row["group"]: row["normal_delta_q_z"] for row in group_records},
                    seed=20261501 + ARMS.index(arm),
                ),
                "weak_delta_q_z": _bootstrap(
                    {row["group"]: row["weak_delta_q_z"] for row in group_records},
                    seed=20261511 + ARMS.index(arm),
                ),
                "normal_delta_q_mad_sensitivity": _bootstrap(
                    {row["group"]: row["normal_delta_q_mad"] for row in group_records},
                    seed=20261512 + ARMS.index(arm),
                ),
                "weak_delta_q_mad_sensitivity": _bootstrap(
                    {row["group"]: row["weak_delta_q_mad"] for row in group_records},
                    seed=20261513 + ARMS.index(arm),
                ),
                "weak_A_synthetic_probe_ap": _bootstrap(
                    {row["group"]: row["weak_A_ap"] for row in group_records},
                    seed=20261521 + ARMS.index(arm),
                ),
                "weak_C_plus_nuisance_synthetic_probe_ap": _bootstrap(
                    {row["group"]: row["weak_C_ap"] for row in group_records},
                    seed=20261531 + ARMS.index(arm),
                ),
                "reference_contrasts": {
                    "B_minus_A": "exactly zero by query-only architecture",
                    "D_minus_C": "exactly zero by query-only architecture",
                    "interaction": "exactly zero by query-only architecture",
                },
            }
        output["W1a"][seed_label]["paired_contrasts"] = {}
        for left, right in REQUIRED_CONTRASTS:
            output["W1a"][seed_label]["paired_contrasts"][f"{left}-{right}"] = {}
            by_group_left = {
                row["group"]: row for row in arm_group_records[left]
            }
            by_group_right = {
                row["group"]: row for row in arm_group_records[right]
            }
            for metric in (
                "normal_delta_q_z",
                "normal_delta_q_raw",
                "weak_delta_q_z",
                "weak_A_ap",
                "weak_C_ap",
            ):
                output["W1a"][seed_label]["paired_contrasts"][f"{left}-{right}"][
                    metric
                ] = _bootstrap(
                    {
                        group: by_group_left[group][metric] - by_group_right[group][metric]
                        for group in groups
                    },
                    seed=20261541 + len(metric) + (0 if right == "Q1" else 100),
                )

    # W1b' uses its own zone-specific anchor IQR / epsilon and frozen 13-group subset.
    for seed_label, selected_seeds in [
        (str(seed), (seed,)) for seed in SEEDS
    ] + [("ensemble", SEEDS)]:
        output["W1b_prime"][seed_label] = {}
        arm_records = {}
        for arm in ARMS:
            anchor_scores = {}
            group_cache = {}
            for group in groups:
                asset = asset_by_group[group]
                fold = int(asset["fold"])
                archives = [
                    _load_probe_archive(
                        inference_root,
                        row=probe_receipt_rows[(group, int(seed), arm)],
                        group=group,
                        fold=fold,
                        seed=int(seed),
                        arm=arm,
                    )
                    for seed in selected_seeds
                ]
                anchors = np.mean(
                    np.stack([archive["anchor_probabilities"] for archive in archives]),
                    axis=0,
                )
                anchor_scores[group] = np.asarray(
                    [_mean_zone(value[None], W1BP_ZONE) for value in anchors],
                    dtype=np.float64,
                )
                group_cache[group] = archives
            calibration = fit_method_scale_floor(
                anchor_scores,
                method=f"W2Q-{arm}-W1bprime-{seed_label}",
                expected_groups=40,
            )
            records = []
            for group in groups:
                asset = asset_by_group[group]
                if not bool(asset["w1bp_primary"]):
                    continue
                archives = group_cache[group]
                if len(archives) != len(selected_seeds):
                    raise AssertionError("W1b' seed score inventory mismatch")
                q2_cells = np.mean(
                    np.stack([archive["w1bp_q2_cells"] for archive in archives]),
                    axis=0,
                )
                q3_cells = np.mean(
                    np.stack([archive["w1bp_q3_cells"] for archive in archives]),
                    axis=0,
                )
                masked_cells = np.mean(
                    np.stack([archive["w1bp_masked_cells"] for archive in archives]),
                    axis=0,
                )
                raw_cells = {
                    name: _mean_zone(q2_cells[index][None], W1BP_ZONE)
                    for index, name in enumerate(
                        ("u0_c0", "u0_c1", "u1_c0", "u1_c1")
                    )
                }
                raw_benign_cells = {
                    name: _mean_zone(q3_cells[index][None], W1BP_ZONE)
                    for index, name in enumerate(
                        ("u0_c0", "u0_c1", "u1_c0", "u1_c1")
                    )
                }
                raw_masked = {
                    name: _mean_zone(masked_cells[index][None], W1BP_ZONE)
                    for index, name in enumerate(
                        ("u0_c0", "u0_c1", "u1_c0", "u1_c1")
                    )
                }
                anchor = calibration["groups"][group]
                denominator = max(
                    float(anchor["iqr"]), float(calibration["epsilon_m"])
                )
                baseline = float(anchor_scores[group].mean())
                cells = {
                    name: (value - baseline) / denominator
                    for name, value in raw_cells.items()
                }
                masked = {
                    name: (value - baseline) / denominator
                    for name, value in raw_masked.items()
                }
                mad_denominator = max(
                    float(anchor["mad_scaled"]),
                    float(calibration["epsilon_m"]),
                )
                mad_cells = {
                    name: (value - baseline) / mad_denominator
                    for name, value in raw_cells.items()
                }
                mad_masked = {
                    name: (value - baseline) / mad_denominator
                    for name, value in raw_masked.items()
                }
                benign_cells = {
                    name: (value - baseline) / denominator
                    for name, value in raw_benign_cells.items()
                }
                benign_mad_cells = {
                    name: (value - baseline) / mad_denominator
                    for name, value in raw_benign_cells.items()
                }
                score_rows = [
                    _load_probe_archive(
                        inference_root,
                        row=probe_receipt_rows[(group, int(seed), arm)],
                        group=group,
                        fold=int(asset["fold"]),
                        seed=int(seed),
                        arm=arm,
                    )
                    for seed in selected_seeds
                ]
                clips = json.loads(
                    str(score_rows[0]["w1bp_render_clipping_fractions"].item())
                )
                records.append(
                    {
                        "group_id": group,
                        "period": int(asset["w1bp"]["period"]),
                        "z_cells": cells,
                        "z_masked_cells": masked,
                        "raw_cells": raw_cells,
                        "raw_masked_cells": raw_masked,
                        "mad_cells": mad_cells,
                        "mad_masked_cells": mad_masked,
                        "benign_donor_cells": benign_cells,
                        "benign_donor_raw_cells": raw_benign_cells,
                        "benign_donor_mad_cells": benign_mad_cells,
                        "render_clipping_fractions": clips,
                        "quality_pass": bool(
                            asset["w1bp"]["registered_seam_quality_pass"]
                        ),
                    }
                )
            if len(records) != 13:
                raise ValueError(f"{arm}/{seed_label}: W1b' primary score count is not 13")
            analysis = analyze_w1bp(records, replicates=BOOTSTRAP_REPLICATES)
            arm_records[arm] = {
                row["group_id"]: row for row in analysis["primary"]["groups"]
            }
            output["W1b_prime"][seed_label][arm] = {
                "calibration": calibration,
                "analysis": analysis,
                "c_ctx_group_values": {
                    row["group_id"]: float(row["c_ctx"])
                    for row in analysis["primary"]["groups"]
                },
                "c_ctx_minus_mask_group_values": {
                    row["group_id"]: float(row["c_ctx_minus_mask"])
                    for row in analysis["primary"]["groups"]
                },
                "q3_benign_donor_control": {
                    "group_values": {
                        row["group_id"]: float(
                            (
                                row["benign_donor_cells"]["u0_c1"]
                                - row["benign_donor_cells"]["u0_c0"]
                                + row["benign_donor_cells"]["u1_c0"]
                                - row["benign_donor_cells"]["u1_c1"]
                            )
                            / 2.0
                        )
                        for row in records
                    },
                    "c_ctx": _bootstrap(
                        {
                            row["group_id"]: float(
                                (
                                    row["benign_donor_cells"]["u0_c1"]
                                    - row["benign_donor_cells"]["u0_c0"]
                                    + row["benign_donor_cells"]["u1_c0"]
                                    - row["benign_donor_cells"]["u1_c1"]
                                )
                                / 2.0
                            )
                            for row in records
                        },
                        seed=20261651 + ARMS.index(arm),
                    ),
                    "estimand": (
                        "descriptive balanced context contrast on same-sequence "
                        "benign donor cells; not the W1b' primary"
                    ),
                },
            }
        output["W1b_prime"][seed_label]["paired_contrasts"] = {}
        for left, right in REQUIRED_CONTRASTS:
            if set(arm_records[left]) != set(arm_records[right]):
                raise ValueError("W1b' primary group coverage differs across arms")
            output["W1b_prime"][seed_label]["paired_contrasts"][f"{left}-{right}"] = {}
            for metric in ("c_ctx", "c_ctx_minus_mask"):
                output["W1b_prime"][seed_label]["paired_contrasts"][f"{left}-{right}"][
                    metric
                ] = _bootstrap(
                    {
                        group: float(arm_records[left][group][metric])
                        - float(arm_records[right][group][metric])
                        for group in sorted(arm_records[left])
                    },
                    seed=20261601 + len(metric) + (0 if right == "Q1" else 100),
                )
    return output


def _write_analysis_result(output_path: Path, result: dict) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite W2-Q analysis: {output_path}")
    temporary = output_path.with_name(output_path.name + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(output_path)


def run_analysis(
    *,
    mode: str,
    pool_manifest: Path,
    frozen_fold_map: Path,
    inference_root: Path,
    assets_receipt_path: Path,
    lab_path: Path,
    vendor: Path | None,
    output_path: Path,
    workers: int = 1,
) -> dict:
    if workers < 1:
        raise ValueError("analysis worker count must be positive")
    print("[analysis-progress] validating frozen inputs and score provenance", flush=True)
    pool = pd.read_csv(pool_manifest, dtype={"series": str, "group": str})
    frozen = pd.read_csv(frozen_fold_map, dtype={"series": str, "group": str})
    pool_audit = verify_frozen_pool(pool, frozen)
    inference_receipt, indexed_receipts = _load_oof_receipt(
        inference_root, mode=mode
    )
    if inference_receipt.get("lineage_sha256") != EXPECTED_LINEAGE_SHA256:
        raise ValueError("W2-Q inference lineage receipt differs from frozen P5 pool")
    assets_receipt = json.loads(assets_receipt_path.read_text())
    if (
        assets_receipt.get("status") != "PASS_W2Q_INTERVENTION_ASSETS"
        or assets_receipt.get("encoded_groups") != 40
        or assets_receipt.get("w1bp_primary_encoded") != 13
        or assets_receipt.get("label_preservation_verified") is not True
    ):
        raise ValueError("W2-Q analysis requires full checked W1 intervention/probe assets")
    training_tasks = _validate_training_provenance(
        mode=mode,
        pool_manifest=pool_manifest,
        frozen_fold_map=frozen_fold_map,
        assets_receipt_path=assets_receipt_path,
        inference_receipt=inference_receipt,
    )
    for kind in ("oof", "probes"):
        for key, row in indexed_receipts[kind].items():
            task_key = (int(row["fold"]), int(row["seed"]), str(row["arm"]))
            task = training_tasks.get(task_key)
            if (
                task is None
                or row.get("checkpoint_sha256") != task.get("checkpoint_sha256")
                or row.get("training_receipt_sha256") != task.get("receipt_sha256")
            ):
                raise ValueError(f"{kind} row {key}: score/checkpoint task provenance mismatch")
    assets_by_group = {
        str(row["group"]): row for row in assets_receipt["assets"]
    }
    for (group, seed, arm), row in indexed_receipts["probes"].items():
        asset = assets_by_group.get(group)
        if (
            asset is None
            or int(row.get("fold", -1)) != int(asset["fold"])
            or str(row.get("series")) != str(asset["series"])
            or bool(row.get("w1bp_primary")) != bool(asset["w1bp_primary"])
            or row.get("asset_sha256") != asset.get("sha256")
        ):
            raise ValueError(
                f"W1 probe {(group, seed, arm)}: asset/group/fold inventory mismatch"
            )
    if mode == "smoke":
        smoke = _validate_smoke_scores(
            pool=pool,
            inference_root=inference_root,
            receipt=inference_receipt,
            indexed=indexed_receipts,
            assets_receipt=assets_receipt,
            training_tasks=training_tasks,
        )
        result = {
            "status": "SMOKE_ONLY_NOT_RESULT",
            "mode": "smoke",
            "pool_audit": pool_audit,
            "smoke_validation": smoke,
            "inference_receipt_sha256": sha256_file(
                inference_root / "inference_receipt.json"
            ),
            "assets_receipt_sha256": sha256_file(assets_receipt_path),
            "analysis_runner_sha256": sha256_file(Path(__file__)),
            "metrics_computed": False,
            "smoke_numbers_are_not_results": True,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _write_analysis_result(output_path, result)
        return result
    if mode != "full":
        raise ValueError(f"unknown W2-Q analysis mode: {mode}")
    expected_oof = {
        (str(row.series), seed, arm)
        for row in pool.itertuples(index=False)
        for seed in SEEDS
        for arm in ARMS
    }
    expected_probes = {
        (str(row["group"]), seed, arm)
        for row in assets_receipt["assets"]
        for seed in SEEDS
        for arm in ARMS
    }
    if (
        set(indexed_receipts["oof"]) != expected_oof
        or set(indexed_receipts["probes"]) != expected_probes
    ):
        raise ValueError("W2-Q full OOF/probe score inventory differs from frozen inputs")
    print(
        f"[analysis-progress] provenance passed oof={len(expected_oof)} "
        f"probes={len(expected_probes)}; starting natural OOF metrics",
        flush=True,
    )
    lab = _load_module(lab_path.resolve(), "s6_w2q_analysis_metric_lab")
    if vendor is not None and str(vendor.resolve()) not in sys.path:
        sys.path.insert(0, str(vendor.resolve()))
    natural = _natural_oof(
        pool=pool,
        inference_root=inference_root,
        receipt_rows=indexed_receipts,
        lab=lab,
        lab_path=lab_path,
        workers=workers,
    )
    print(
        f"[analysis-progress] natural OOF complete sequences={natural['sequence_count']} "
        f"groups={natural['group_count']}; starting W1 probes",
        flush=True,
    )
    probes = _w1_probe_analysis(
        inference_root=inference_root,
        probe_receipt_rows=indexed_receipts["probes"],
        assets_receipt=assets_receipt,
    )
    print("[analysis-progress] W1 probes complete; computing paired estimates and guards", flush=True)
    halo_q2_q1 = natural["paired_contrasts"]["Q2-Q1"]["primary_halo"]
    halo_q2_q3 = natural["paired_contrasts"]["Q2-Q3"]["primary_halo"]
    long_q2_q1 = natural["paired_contrasts"]["Q2-Q1"]["long_event_coverage_1pct"]
    vus_q2_q1 = natural["paired_contrasts"]["Q2-Q1"]["vus_pr"]
    w1bp_q2_q1 = probes["W1b_prime"]["ensemble"]["paired_contrasts"]["Q2-Q1"][
        "c_ctx"
    ]
    weak_ap_q2_q1 = probes["W1a"]["ensemble"]["paired_contrasts"]["Q2-Q1"][
        "weak_C_ap"
    ]
    guards = {
        "Q2_minus_Q1_primary_halo_ci_excludes_zero_below": bool(
            halo_q2_q1.get("ci", [0, 0])[1] < 0
        ),
        "Q2_minus_Q3_primary_halo_ci_excludes_zero_below": bool(
            halo_q2_q3.get("ci", [0, 0])[1] < 0
        ),
        "Q2_minus_Q1_long_event_coverage_at_least_minus_0_02": bool(
            long_q2_q1.get("estimate", -np.inf) >= -0.02
        ),
        "Q2_minus_Q1_w1a_weak_C_probe_ap_nonnegative": bool(
            weak_ap_q2_q1.get("estimate", -np.inf) >= 0.0
        ),
        "Q2_w1bp_context_contrast_not_below_Q1": bool(
            w1bp_q2_q1.get("estimate", -np.inf) >= 0.0
        ),
        "Q2_minus_Q1_vus_pr_at_least_minus_0_01": bool(
            vus_q2_q1.get("estimate", -np.inf) >= -0.01
        ),
    }
    benign_pair_sensitivity = _benign_pair_group_sensitivity(
        natural=natural,
        probes=probes,
        primary_all_guards_pass=bool(all(guards.values())),
    )
    result = {
        "status": "PASS_W2Q_ANALYSIS" if mode == "full" else "SMOKE_ONLY_NOT_RESULT",
        "mode": mode,
        "pool_audit": pool_audit,
        "training_inference_receipt_sha256": sha256_file(
            inference_root / "inference_receipt.json"
        ),
        "assets_receipt_sha256": sha256_file(assets_receipt_path),
        "metric_lab_path": str(lab_path),
        "metric_lab_sha256": sha256_file(lab_path),
        "natural_oof": natural,
        "w1_probe_analysis": probes,
        "sensitivity_analysis": {
            "exclude_benign_pair_group": benign_pair_sensitivity,
        },
        "preregistered_guards": {
            "definitions": {
                "weak_event_ap": (
                    "W1a synthetic AP on C, with both the T-weak [105,135) event "
                    "and the injected +6sigma point at 60 labeled positive; not a "
                    "natural weak-event label subset"
                ),
                "long_event_coverage": (
                    "1% NMS event recall in each sequence's long event-length "
                    "tertile, matching the frozen Stage 6 fixed_candidate_budget "
                    "helper; sequence values are averaged within group"
                ),
                "w1bp_context": "primary 13-group seed-ensemble normalized C_ctx' (Q2-Q1)",
            },
            "guard_estimates": {
                "Q2-Q1-halo": halo_q2_q1,
                "Q2-Q3-halo": halo_q2_q3,
                "Q2-Q1-long_event_coverage": long_q2_q1,
                "Q2-Q1-weak_event_probe_AP": weak_ap_q2_q1,
                "Q2-Q1-W1bprime_context": w1bp_q2_q1,
                "Q2-Q1-VUS_PR": vus_q2_q1,
            },
            "guard_pass": guards,
            "all_guards_pass": bool(all(guards.values())),
            "interpretation": (
                "A positive weak-event probe AP contrast is a synthetic W1a safety "
                "diagnostic and cannot establish natural weak-event non-degradation."
            ),
        },
        "analysis_runner_sha256": sha256_file(Path(__file__)),
        "analysis_runtime": {
            "natural_oof_workers": int(workers),
            "blas_threads_per_worker": 1,
            "thread_environment": {
                key: os.environ.get(key)
                for key in (
                    "OPENBLAS_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "OMP_THREAD_LIMIT",
                    "MKL_NUM_THREADS",
                    "BLIS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                )
            },
        },
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write_analysis_result(output_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--frozen-fold-map", type=Path, required=True)
    parser.add_argument("--inference-root", type=Path, required=True)
    parser.add_argument("--assets-receipt", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--vendor", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    result = run_analysis(
        mode=args.mode,
        pool_manifest=args.pool_manifest,
        frozen_fold_map=args.frozen_fold_map,
        inference_root=args.inference_root,
        assets_receipt_path=args.assets_receipt,
        lab_path=args.lab,
        vendor=args.vendor,
        output_path=args.output,
        workers=args.workers,
    )
    if args.mode == "smoke":
        summary = {
            "status": result["status"],
            "mode": result["mode"],
            "smoke_validation": result["smoke_validation"],
        }
    else:
        summary = {
            "status": result["status"],
            "mode": result["mode"],
            "natural_oof": {
                "sequence_count": result["natural_oof"]["sequence_count"],
                "group_count": result["natural_oof"]["group_count"],
            },
            "preregistered_guards": result["preregistered_guards"],
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
