#!/usr/bin/env python3
"""Frozen P5 D-A/D-B evaluation and descriptive mechanism endpoints."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
HOME = Path.home()
P5_ROOT = HOME / "core2612/S5_P5"
P5_RESULTS = P5_ROOT / "results"
P5_CHECKPOINTS = P5_ROOT / "checkpoints/development"
P5_EVAL_ROOT = P5_RESULTS / "development_evaluation"
P5_NONLEARNING_ROOT = P5_ROOT / "features/nonlearning"
P5_FIXED_SCORE_ROOT = P5_ROOT / "scores/nonlearning/FIXED"
LINEAGE_SHA256 = "50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142"
SEEDS = (20261208, 20261209, 20261210)
LEARNED_ARMS = ("EGR-old", "RR-gate-only", "RR-shuffle", "EGR-RR", "APP")
P4_BASELINE_ARMS = ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")
NONLEARNING_ARMS = ("FUSE2", "TD-k3", "LBO-k3")
BASELINE_ARMS = (*P4_BASELINE_ARMS, "FIXED", *NONLEARNING_ARMS)
DA_BOOTSTRAPS = 10_000
DA_BOOT_SEED = 202712100501
DB_BOOTSTRAPS = 10_000
DB_BOOT_SEED = 202712100504

for path in (
    HERE,
    HOME / "core2612/S5_P4/code",
    HOME / "core2612/S4_MAIN/lab_remote/code",
    HOME / "core2612/S5_P2/code",
    HOME / "core2612/S5_P3/code",
):
    if str(path) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(path))

import lab  # noqa: E402
import s5_p4 as p4  # noqa: E402
from p5_development import (  # noqa: E402
    S1_AFFECTED_ARMS,
    _model_paths,
    artifact_phase_for_arm,
    load_pool,
    sha256_file,
    write_json,
)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def require_d_a_models(pool: pd.DataFrame) -> None:
    expected = set(pool.series.astype(str))
    for fold in range(1, 6):
        validation = set(pool.loc[pool.fold.eq(fold), "series"].astype(str))
        for seed in SEEDS:
            task_path = (
                P5_RESULTS
                / "training_tasks"
                / f"oof_s1fix_fold{fold}_seed{seed}.json"
            )
            if not task_path.is_file():
                raise RuntimeError(f"Missing completed frozen OOF task: {task_path}")
            task = read_json(task_path)
            if (
                task.get("status") != "PASS_TRAIN_TASK"
                or task.get("s1_expert_input_fix") is not True
                or task.get("lineage_manifest_sha256") != LINEAGE_SHA256
            ):
                raise RuntimeError(f"Invalid corrected OOF task receipt: {task_path}")
            for arm in LEARNED_ARMS:
                checkpoint, receipt = _model_paths("oof", arm, fold, seed)
                if not checkpoint.is_file() or not receipt.is_file():
                    raise RuntimeError(f"Missing model artifact: {checkpoint}")
                model_receipt = read_json(receipt)
                if (
                    model_receipt.get("status") != "PASS_TRAINED"
                    or model_receipt.get("checkpoint_sha256") != sha256_file(checkpoint)
                    or model_receipt.get("lineage_manifest_sha256") != LINEAGE_SHA256
                    or (
                        arm in S1_AFFECTED_ARMS
                        and model_receipt.get("s1_expert_input_fix") is not True
                    )
                ):
                    raise RuntimeError(f"Invalid checkpoint receipt: {receipt}")
                score_dir = (
                    P5_RESULTS
                    / "scores"
                    / artifact_phase_for_arm("oof", arm)
                    / f"fold{fold}"
                    / arm.replace("-", "_")
                    / f"seed{seed}"
                )
                observed = {path.stem for path in score_dir.glob("*.npz")}
                if observed != validation:
                    raise RuntimeError(
                        f"{arm}/fold{fold}/seed{seed}: OOF scores do not exactly cover the frozen fold"
                    )
        if not validation:
            raise RuntimeError(f"Fold {fold} has no held-out series")
    if set(pool.series.astype(str)) != expected or len(expected) != 511:
        raise RuntimeError("The D-A pool differs from the frozen lineage-filtered set")


def _score_path(arm: str, seed: int, fold: int, series: str) -> Path:
    return (
        P5_RESULTS
        / "scores"
        / artifact_phase_for_arm("oof", arm)
        / f"fold{fold}"
        / arm.replace("-", "_")
        / f"seed{seed}"
        / f"{series}.npz"
    )


def _load_scores(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: np.asarray(archive[key]) for key in archive.files}


def _ensemble_d_a(pool: pd.DataFrame) -> tuple[dict, dict, set[str], dict]:
    models: dict[str, dict[str, np.ndarray]] = {
        arm: {} for arm in LEARNED_ARMS
    }
    details: dict[str, dict[str, dict[str, np.ndarray]]] = {
        arm: {} for arm in LEARNED_ARMS
    }
    valid_window_masks: dict[str, dict[str, np.ndarray]] = {
        arm: {} for arm in LEARNED_ARMS
    }
    for _, row in pool.iterrows():
        name, fold = str(row["series"]), int(row["fold"])
        seed_arrays = {
            arm: [_load_scores(_score_path(arm, seed, fold, name)) for seed in SEEDS]
            for arm in LEARNED_ARMS
        }
        reference_valid = None
        for arm, values in seed_arrays.items():
            masks = [np.asarray(item["valid_windows"], dtype=bool) for item in values]
            if any(not np.array_equal(masks[0], mask) for mask in masks[1:]):
                raise RuntimeError(f"{name}/{arm}: seeds disagree on the c=0 mask")
            if reference_valid is None:
                reference_valid = masks[0]
            elif not np.array_equal(reference_valid, masks[0]):
                raise RuntimeError(f"{name}: learned arms disagree on the c=0 mask")
            probabilities = [np.asarray(item["probabilities"], dtype=np.float32) for item in values]
            if any(value.shape != (int(row["T"]),) for value in probabilities):
                raise RuntimeError(f"{name}/{arm}: OOF probability length mismatch")
            finite_masks = [np.isfinite(value) for value in probabilities]
            if any(not np.array_equal(finite_masks[0], mask) for mask in finite_masks[1:]):
                raise RuntimeError(f"{name}/{arm}: seed point-coverage masks differ")
            models[arm][name] = np.nanmean(np.stack(probabilities), axis=0).astype(
                np.float32
            )
            valid_window_masks[arm][name] = masks[0]
            if arm != "APP":
                detail_keys = (
                    "gate_weights",
                    "gate_entropy",
                    "expert_logits_by_column",
                    "weighted_logit_contributions",
                )
                details[arm][name] = {}
                for key in detail_keys:
                    if any(key not in item for item in values):
                        raise RuntimeError(f"{name}/{arm}: missing required gate detail {key}")
                    arrays = [np.asarray(item[key], dtype=np.float32) for item in values]
                    if any(array.shape != arrays[0].shape for array in arrays[1:]):
                        raise RuntimeError(f"{name}/{arm}: seed detail shape mismatch for {key}")
                    stack = np.stack(arrays)
                    detail_mask = np.isfinite(stack[0])
                    if any(
                        not np.array_equal(detail_mask, np.isfinite(other))
                        for other in stack[1:]
                    ):
                        raise RuntimeError(f"{name}/{arm}: detail coverage differs across seeds")
                    details[arm][name][key] = np.nanmean(stack, axis=0).astype(np.float32)
    # Identical c=0 masks are mandatory; any uncovered points remove the full
    # sequence from every arm before metric calculation.
    common = set(pool.series.astype(str))
    for arm in LEARNED_ARMS:
        common &= {
            name
            for name, score in models[arm].items()
            if np.isfinite(score).all()
        }
    if not common:
        raise RuntimeError("No common-valid D-A series remain after c=0 stitching")
    return models, details, common, valid_window_masks


def load_d_a_baselines(pool: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    baselines = {arm: {} for arm in P4_BASELINE_ARMS}
    for _, row in pool.iterrows():
        matrix = np.asarray(
            np.load(row["baseline_path"], mmap_mode="r"), dtype=np.float32
        )
        if matrix.shape != (int(row["T"]), 4) or not np.isfinite(matrix).all():
            raise RuntimeError(f"{row['series']}: malformed frozen P4 zero-shot scores")
        for index, arm in enumerate(p4.ARMS):
            baselines[arm][str(row["series"])] = matrix[:, index].copy()
    return baselines


def load_d_a_nonlearning(
    pool: pd.DataFrame, p4_baselines: dict[str, dict[str, np.ndarray]]
) -> dict[str, dict[str, np.ndarray]]:
    from p5_nonlearning import fuse2

    report_path = P5_RESULTS / "nonlearning_features_summary.json"
    if not report_path.is_file():
        raise RuntimeError("D-A requires completed label-free non-learning feature grids")
    report = read_json(report_path)
    if (
        report.get("status") != "PASS_NONLEARNING_FEATURES"
        or report.get("lineage_manifest_sha256") != LINEAGE_SHA256
        or report.get("series") != 511
        or report.get("groups") != 381
    ):
        raise RuntimeError("D-A non-learning feature receipt failed validation")
    by_series = {str(item["series"]): item for item in report.get("artifacts", [])}
    if set(by_series) != set(pool.series.astype(str)):
        raise RuntimeError("D-A non-learning feature inventory differs from the frozen pool")
    scores: dict[str, dict[str, np.ndarray]] = {
        arm: {} for arm in NONLEARNING_ARMS
    }
    for row in pool.itertuples(index=False):
        name = str(row.series)
        artifact = by_series[name]
        path = Path(artifact["path"])
        if not path.is_file() or sha256_file(path) != artifact["sha256"]:
            raise RuntimeError(f"{name}: non-learning diagnostic checksum mismatch")
        with np.load(path, allow_pickle=False) as saved:
            if (
                str(saved["series"].item()) != name
                or str(saved["lineage_sha256"].item()) != LINEAGE_SHA256
            ):
                raise RuntimeError(f"{name}: non-learning diagnostic identity mismatch")
            starts = np.asarray(saved["starts"], dtype=np.int64)
            valid = np.asarray(saved["valid"], dtype=bool)
            td_grid = np.asarray(saved["td_k3_grid"], dtype=np.float32)
            lbo_grid = np.asarray(saved["lbo_k3_grid"], dtype=np.float32)
        if (
            starts.shape != valid.shape
            or td_grid.shape != (len(starts), 225)
            or lbo_grid.shape != (len(starts), 225)
            or not np.isfinite(td_grid[valid]).all()
            or not np.isfinite(lbo_grid[valid]).all()
        ):
            raise RuntimeError(f"{name}: non-learning diagnostic arrays are malformed")
        T = int(row.T)
        covered = np.zeros(T, dtype=bool)
        for start in starts[valid]:
            covered[int(start) : min(T, int(start) + 240)] = True
        for arm, grid in (("TD-k3", td_grid), ("LBO-k3", lbo_grid)):
            score = np.asarray(
                lab.readout(grid[valid], starts[valid], T, 240),
                dtype=np.float32,
            )
            if score.shape != (T,):
                raise RuntimeError(f"{name}/{arm}: lab readout returned wrong length")
            score[~covered] = np.nan
            scores[arm][name] = score
        scores["FUSE2"][name] = fuse2(
            p4_baselines["RAW_x30"][name],
            p4_baselines["PCW_x30"][name],
        )
    return scores


def load_d_a_fixed(pool: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    summary_path = P5_RESULTS / "nonlearning_fixed_summary.json"
    if not summary_path.is_file():
        raise RuntimeError("D-A requires the label-free Stage-4 FIXED score freeze")
    summary = read_json(summary_path)
    if (
        summary.get("status") != "PASS_DA_FIXED_SCORES"
        or summary.get("lineage_manifest_sha256") != LINEAGE_SHA256
        or summary.get("n_series") != 511
        or summary.get("n_groups") != 381
        or summary.get("labels_read") is not False
        or summary.get("metrics_computed") is not False
    ):
        raise RuntimeError("D-A FIXED score receipt failed validation")
    by_series = {str(item["series"]): item for item in summary.get("artifacts", [])}
    if set(by_series) != set(pool.series.astype(str)):
        raise RuntimeError("D-A FIXED score inventory differs from the frozen pool")
    scores = {"FIXED": {}}
    for row in pool.itertuples(index=False):
        name = str(row.series)
        item = by_series[name]
        path = Path(item["score_path"])
        if not path.is_file() or sha256_file(path) != item["score_sha256"]:
            raise RuntimeError(f"{name}: D-A FIXED score checksum mismatch")
        values = np.asarray(np.load(path, mmap_mode="r"), dtype=np.float32)
        if values.shape != (int(row.T),) or not np.isfinite(values).all():
            raise RuntimeError(f"{name}: D-A FIXED score is malformed")
        scores["FIXED"][name] = values.copy()
    return scores


def _label(row) -> np.ndarray:
    labels = np.asarray(np.load(row.label_path, mmap_mode="r"), dtype=np.uint8)
    if labels.shape != (int(row["T"]),) or not np.isin(labels, (0, 1)).all():
        raise RuntimeError(f"{row['series']}: malformed DEV point labels")
    return labels


def _metric_rows(
    pool: pd.DataFrame,
    common: set[str],
    scores: dict[str, dict[str, np.ndarray]],
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows = []
    labels_by_series = {}
    pool_by_name = pool.set_index("series", drop=False)
    for name in sorted(common):
        row = pool_by_name.loc[name]
        labels = _label(row)
        if labels.sum() <= 0 or labels.sum() >= len(labels):
            continue
        labels_by_series[name] = labels
        metrics = {}
        for arm, per_series in scores.items():
            score = np.asarray(per_series[name], dtype=np.float64)
            if score.shape != labels.shape or not np.isfinite(score).all():
                raise RuntimeError(f"{name}/{arm}: common-valid score check failed")
            metrics[f"{arm}_VUS_PR"] = float(p4.lab.vus_pr(score, labels, sw=100))
            metrics[f"{arm}_AP"] = float(average_precision_score(labels, score))
        rows.append(
            {
                "series": name,
                "group": str(row.group_id),
                "stratum": str(row.stratum),
                "split": str(row.split),
                "fold": int(row.fold),
                **metrics,
            }
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("No label-defined common-valid D-A series remain")
    return frame, labels_by_series


def _bootstrap_group_difference(
    frame: pd.DataFrame,
    left: str,
    right: str,
    *,
    strata: tuple[str, ...] = ("ALL", "UCR", "MULTI", "NONUCR"),
) -> list[dict]:
    rng = np.random.default_rng(DA_BOOT_SEED)
    result = []
    for stratum in strata:
        subset = frame if stratum == "ALL" else frame[frame.stratum.eq(stratum)]
        grouped = subset.groupby("group", sort=True)[[left, right]].mean()
        values = (grouped[left] - grouped[right]).to_numpy(dtype=np.float64)
        if not len(values) or not np.isfinite(values).all():
            raise RuntimeError(f"Invalid D-A group bootstrap input: {left}-{right}/{stratum}")
        draws = values[
            rng.integers(0, len(values), size=(DA_BOOTSTRAPS, len(values)))
        ].mean(axis=1)
        result.append(
            {
                "stratum": stratum,
                "left": left,
                "right": right,
                "n_groups": int(len(values)),
                "difference": float(values.mean()),
                "ci_low_2_5": float(np.percentile(draws, 2.5)),
                "ci_high_97_5": float(np.percentile(draws, 97.5)),
                "bootstrap_replicates": DA_BOOTSTRAPS,
                "bootstrap_seed": DA_BOOT_SEED,
            }
        )
    return result


def _group_tail(frame: pd.DataFrame, candidate: str, baseline: str) -> dict:
    values = (
        frame.groupby("group", sort=True)[[candidate, baseline]]
        .mean()
        .eval(f"`{candidate}` - `{baseline}`")
        .to_numpy(dtype=np.float64)
    )
    return {
        "n_groups": int(len(values)),
        "worst_group_difference": float(values.min()),
        "loss_gt_0_10_group_fraction": float(np.mean(values < -0.10)),
        "difference_quantiles": {
            str(q): float(np.quantile(values, q))
            for q in (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90)
        },
        "group_differences": values.tolist(),
    }


def evaluate_g1(frame: pd.DataFrame, arm: str) -> dict:
    baseline = "PCW_x30_VUS_PR"
    candidate = f"{arm}_VUS_PR"
    contrasts = _bootstrap_group_difference(frame, candidate, baseline)
    by_stratum = {row["stratum"]: row for row in contrasts}
    overall = by_stratum["ALL"]
    strata_pass = all(
        by_stratum[stratum]["difference"] >= -0.03
        and by_stratum[stratum]["ci_low_2_5"] > -0.10
        for stratum in ("UCR", "MULTI", "NONUCR")
    )
    return {
        "candidate": arm,
        "contrast": f"{arm}-PCW_x30",
        "passed": bool(
            overall["difference"] >= 0.03
            and overall["ci_low_2_5"] > 0
            and strata_pass
        ),
        "overall": overall,
        "strata": {
            stratum: by_stratum[stratum]
            for stratum in ("UCR", "MULTI", "NONUCR")
        },
        "strata_pass": strata_pass,
        "tail": _group_tail(frame, candidate, baseline),
    }


def _event_intervals(labels: np.ndarray) -> list[tuple[int, int]]:
    positive = np.asarray(labels, dtype=bool)
    changes = np.diff(np.r_[False, positive, False].astype(np.int8))
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return [(int(start), int(end)) for start, end in zip(starts, ends)]


def _point_event_endpoints(labels: np.ndarray, score: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=bool)
    values = np.asarray(score, dtype=np.float64)
    if values.shape != labels.shape or not np.isfinite(values).all():
        raise ValueError("Mechanism endpoint requires finite sequence scores")
    intervals = _event_intervals(labels)
    threshold = float(np.quantile(values, 0.95))
    predicted = values > threshold
    predicted_intervals = _event_intervals(predicted)
    percentile = (rankdata(values, method="average") - 0.5) / len(values)

    distance = (
        distance_transform_edt(~labels)
        if intervals
        else np.full(len(labels), np.inf, dtype=np.float64)
    )
    normal = ~labels
    halo_mask = normal & (distance <= 240)
    far_mask = normal & (distance > 960)
    halo = (
        float(100.0 * (percentile[halo_mask].mean() - percentile[far_mask].mean()))
        if halo_mask.any() and far_mask.any()
        else None
    )
    event_rows = []
    for event_index, (start, end) in enumerate(intervals):
        event_mask = np.zeros(len(labels), dtype=bool)
        event_mask[start:end] = True
        coverage = float(np.mean(values[start:end] > threshold))
        matches = []
        for p_start, p_end in predicted_intervals:
            overlap = max(0, min(end, p_end) - max(start, p_start))
            if overlap:
                matches.append((overlap, p_start, p_end))
        if matches:
            _, p_start, p_end = max(matches, key=lambda item: (item[0], -item[1]))
            onset_error = int(p_start - start)
            offset_error = int(p_end - end)
            boundary_error = float((abs(onset_error) + abs(offset_error)) / 2.0)
            matched = True
        else:
            p_start = p_end = None
            onset_error = offset_error = boundary_error = None
            matched = False
        event_rows.append(
            {
                "event_index": event_index,
                "event_start": start,
                "event_end_exclusive": end,
                "coverage_gt_sequence_p95": coverage,
                "matched_by_sequence_p95_component": matched,
                "predicted_start": p_start,
                "predicted_end_exclusive": p_end,
                "onset_error_points_signed": onset_error,
                "offset_error_points_signed": offset_error,
                "mean_absolute_boundary_error_points": boundary_error,
            }
        )
    matched_errors = [
        row["mean_absolute_boundary_error_points"]
        for row in event_rows
        if row["mean_absolute_boundary_error_points"] is not None
    ]
    return {
        "point_AP": float(average_precision_score(labels.astype(np.uint8), values)),
        "sequence_p95_threshold": threshold,
        "n_events": len(intervals),
        "event_internal_coverage_mean": (
            float(np.mean([row["coverage_gt_sequence_p95"] for row in event_rows]))
            if event_rows
            else None
        ),
        "event_internal_coverage_by_event": [row["coverage_gt_sequence_p95"] for row in event_rows],
        "n_events_matched": int(sum(bool(row["matched_by_sequence_p95_component"]) for row in event_rows)),
        "n_events_unmatched": int(sum(not row["matched_by_sequence_p95_component"] for row in event_rows)),
        "event_boundary_error_mean_absolute_points": (
            float(np.mean(matched_errors)) if matched_errors else None
        ),
        "event_boundary_errors": event_rows,
        "halo_index_percentile_points": halo,
        "halo_normal_points": int(halo_mask.sum()),
        "far_normal_points": int(far_mask.sum()),
    }


def evaluate_da() -> dict:
    P5_EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    pool, audit = load_pool()
    if audit["lineage_exclusion"]["manifest_sha256"] != LINEAGE_SHA256:
        raise RuntimeError("D-A evaluator lineage manifest does not match")
    require_d_a_models(pool)
    learned, details, common, _valid_masks = _ensemble_d_a(pool)
    baseline = load_d_a_baselines(pool)
    fixed = load_d_a_fixed(pool)
    nonlearning = load_d_a_nonlearning(pool, baseline)
    scores = {**learned, **baseline, **fixed, **nonlearning}
    score_valid_common = set(pool.series.astype(str))
    for arm_scores in scores.values():
        score_valid_common &= {
            name
            for name, values in arm_scores.items()
            if np.isfinite(np.asarray(values)).all()
        }
    score_invalid_series = sorted(
        set(pool.series.astype(str)) - score_valid_common
    )
    common = score_valid_common
    metric_frame, labels_by_series = _metric_rows(pool, common, scores)
    common_valid_series = set(metric_frame.series.astype(str))
    excluded_label_extreme_series = sorted(common - common_valid_series)
    common_valid_path = P5_EVAL_ROOT / "d_a_common_valid_series.csv"
    pd.DataFrame({"series": sorted(common_valid_series)}).to_csv(
        common_valid_path, index=False
    )
    metrics_path = P5_EVAL_ROOT / "d_a_per_series_metrics.csv"
    metric_frame.to_csv(metrics_path, index=False)

    contrasts = []
    for left, right in (
        ("EGR-old_VUS_PR", "PCW_x30_VUS_PR"),
        ("RR-gate-only_VUS_PR", "EGR-old_VUS_PR"),
        ("EGR-RR_VUS_PR", "RR-gate-only_VUS_PR"),
        ("EGR-RR_VUS_PR", "RR-shuffle_VUS_PR"),
        ("EGR-RR_VUS_PR", "EGR-old_VUS_PR"),
        ("APP_VUS_PR", "PCW_x30_VUS_PR"),
    ):
        contrasts.extend(_bootstrap_group_difference(metric_frame, left, right))
    contrast_frame = pd.DataFrame(contrasts)
    contrast_frame.to_csv(P5_EVAL_ROOT / "d_a_group_bootstrap.csv", index=False)
    by_pair = {}
    for row in contrasts:
        by_pair[(row["left"], row["right"], row["stratum"])] = row
    rr_shuffle = by_pair[("EGR-RR_VUS_PR", "RR-shuffle_VUS_PR", "ALL")]
    rr_old = by_pair[("EGR-RR_VUS_PR", "EGR-old_VUS_PR", "ALL")]
    g1 = {arm: evaluate_g1(metric_frame, arm) for arm in ("EGR-RR", "EGR-old")}

    # Label-conditioned gate/entropy/expert diagnostics use the three-seed mean
    # and OOF-only predictions. They are descriptive and do not change gates.
    pool_by_name = pool.set_index("series", drop=False)
    gate_rows = []
    for arm, per_series in details.items():
        if arm == "APP":
            continue
        for name in sorted(common):
            meta = pool_by_name.loc[name]
            labels = labels_by_series[name]
            detail = per_series[name]
            n_experts = detail["gate_weights"].shape[1]
            for label_class, mask in (
                ("normal", labels == 0),
                ("anomaly", labels == 1),
            ):
                finite = mask & np.isfinite(detail["gate_entropy"])
                if not finite.any():
                    continue
                for expert_i in range(n_experts):
                    gates = detail["gate_weights"][finite, expert_i]
                    expert_logits = detail["expert_logits_by_column"][finite, expert_i]
                    contributions = detail["weighted_logit_contributions"][finite, expert_i]
                    gate_rows.append(
                        {
                            "arm": arm,
                            "series": name,
                            "group": str(meta.group_id),
                            "stratum": str(meta.stratum),
                            "label_class": label_class,
                            "expert_index": expert_i,
                            "n_points": int(finite.sum()),
                            "gate_weight_mean": float(np.mean(gates)),
                            "gate_weight_p50": float(np.quantile(gates, 0.50)),
                            "gate_weight_p95": float(np.quantile(gates, 0.95)),
                            "gate_entropy_mean": float(
                                np.mean(detail["gate_entropy"][finite])
                            ),
                            "expert_logit_mean": float(np.mean(expert_logits)),
                            "weighted_logit_contribution_mean": float(
                                np.mean(contributions)
                            ),
                        }
                    )
    gate_frame = pd.DataFrame(gate_rows)
    gate_frame.to_csv(P5_EVAL_ROOT / "d_a_gate_diagnostics.csv", index=False)

    # Mechanism-specific descriptive endpoints required by E1-C; use point
    # score ensembles first, and report the registered sequence-p95 rule.
    mechanism_rows = []
    for name in sorted(common):
        labels = labels_by_series[name]
        for arm, per_series in scores.items():
            values = _point_event_endpoints(labels, per_series[name])
            meta = pool_by_name.loc[name]
            for event in values.pop("event_boundary_errors"):
                mechanism_rows.append(
                    {
                        "dataset": "D-A",
                        "arm": arm,
                        "series": name,
                        "group": str(meta.group_id),
                        "stratum": str(meta.stratum),
                        **values,
                        "event": event,
                    }
                )
    mechanism_path = P5_EVAL_ROOT / "d_a_mechanism_event_rows.jsonl"
    mechanism_path.parent.mkdir(parents=True, exist_ok=True)
    with mechanism_path.open("w") as stream:
        for row in mechanism_rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    mechanism_summary = {}
    for arm in scores:
        records = [
            _point_event_endpoints(labels_by_series[name], scores[arm][name])
            for name in sorted(common)
        ]
        for stratum in ("ALL", "UCR", "MULTI", "NONUCR"):
            names = sorted(common) if stratum == "ALL" else sorted(
                metric_frame.loc[metric_frame.stratum.eq(stratum), "series"].astype(str)
            )
            local = [
                _point_event_endpoints(labels_by_series[name], scores[arm][name])
                for name in names
            ]
            keys = (
                "point_AP",
                "event_internal_coverage_mean",
                "event_boundary_error_mean_absolute_points",
                "halo_index_percentile_points",
            )
            mechanism_summary[f"{arm}/{stratum}"] = {
                key: {
                    "mean": (
                        float(np.mean(values))
                        if (values := [
                            item[key] for item in local if item[key] is not None
                        ])
                        else None
                    ),
                    "n_defined": int(
                        sum(item[key] is not None for item in local)
                    ),
                }
                for key in keys
            }
    write_json(P5_EVAL_ROOT / "d_a_mechanism_summary.json", mechanism_summary)

    decision_support = {
        "status": "PASS_DA_DEVELOPMENT_EVALUATION",
        "scope": "511 lineage-filtered series; P4 frozen folds; 5 arms; 3 seeds",
        "lineage_manifest_sha256": LINEAGE_SHA256,
        "s1_expert_input_fix": True,
        "metadata_pool_audit": audit,
        "fold_assignment_source": "P4 store/sequence_index.csv unchanged",
        "n_common_valid_series": int(len(metric_frame)),
        "n_common_valid_groups": int(metric_frame.group.nunique()),
        "n_oof_common_valid_series": int(len(common_valid_series)),
        "n_score_common_valid_series": int(len(score_valid_common)),
        "oof_common_valid_series_path": str(common_valid_path),
        "oof_common_valid_series_sha256": sha256_file(common_valid_path),
        "per_series_metrics_path": str(metrics_path),
        "per_series_metrics_sha256": sha256_file(metrics_path),
        "excluded_common_valid_series": sorted(
            set(pool.series.astype(str)) - set(metric_frame.series.astype(str))
        ),
        "excluded_for_incomplete_score_coverage": score_invalid_series,
        "excluded_for_label_extremes": excluded_label_extreme_series,
        "seed_ensemble": "mean point probabilities across seeds before VUS-PR/AP and endpoint calculation",
        "bootstrap": {
            "unit": "source group; within-group series mean before resampling",
            "replicates": DA_BOOTSTRAPS,
            "seed": DA_BOOT_SEED,
        },
        "contrasts": contrasts,
        "G1": g1,
        "RR_selection_DA": {
            "RR_minus_RR_shuffle": rr_shuffle,
            "RR_minus_EGR_old": rr_old,
            "RR_minus_RR_shuffle_pass": bool(rr_shuffle["difference"] >= 0.01),
            "RR_minus_EGR_old_pass": bool(rr_old["difference"] >= 0.01),
            "all_pass": bool(
                rr_shuffle["difference"] >= 0.01
                and rr_old["difference"] >= 0.01
            ),
        },
        "model_arms": list(LEARNED_ARMS),
        "baseline_arms_in_descriptive_metrics": list(BASELINE_ARMS),
        "gate_diagnostics_path": str(P5_EVAL_ROOT / "d_a_gate_diagnostics.csv"),
        "mechanism_summary_path": str(P5_EVAL_ROOT / "d_a_mechanism_summary.json"),
        "metric_table_path": str(P5_EVAL_ROOT / "d_a_per_series_metrics.csv"),
        "labels_read": True,
        "external_data_or_labels_accessed": False,
        "EDB_accessed": False,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(P5_RESULTS / "d_a_evaluation.json", decision_support)
    return decision_support


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("evaluate-da",))
    args = parser.parse_args()
    if args.command == "evaluate-da":
        print(json.dumps(evaluate_da(), indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
