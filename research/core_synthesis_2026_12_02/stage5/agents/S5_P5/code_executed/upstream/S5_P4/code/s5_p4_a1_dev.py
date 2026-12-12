#!/usr/bin/env python3
"""A1-1 descriptive DEV analyses and the one preregistered full-data EGR fit.

This extension calls the frozen S5-P4/P2/P3 implementations without changing
their settings. It reads DEV labels only; no external labels or metrics are
opened or computed here.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import s5_p4 as p4

R5_ROOT = Path.home() / "core2612/S5_P4"
A1_ROOT = R5_ROOT / "A1"
A1_RESULTS = A1_ROOT / "results"
A1_POINTS = A1_ROOT / "points"
A1_CHECKPOINTS = A1_ROOT / "checkpoints"
BOOT_SEED = 202712080401
BOOTSTRAPS = 10_000
METHODS = ("EGRv2", "R4", "RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")
KNOWN_PRE_FIX_A1_SHA256 = "b81493aee6da8c3b35d827c805a5ea7dcbe127e00172b0df1ce4ab066afab930"
KNOWN_COMPLETED_OOF_RUN_SHA256 = "899b3ef8cad7e48550f60af16fb4892885876296a0047288940e750e11b0e80b"
BASELINE_METRICS_PATH = p4.RESULTS / "OOF_PER_SERIES_METRICS.csv"
BASELINE_METRIC_COLUMNS = (
    "EGRv2_VUS_PR",
    "RAW_k3_VUS_PR",
    "RAW_x30_VUS_PR",
    "PCW_k3_VUS_PR",
    "PCW_x30_VUS_PR",
)
_BASELINE_METRICS: pd.DataFrame | None = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def atomic_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, np.asarray(array), allow_pickle=False)
    os.replace(tmp, path)


def atomic_torch_save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def require_gpu() -> None:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A1 EGR fitting requires the shared CUDA slot")
    torch.cuda.set_per_process_memory_fraction(0.08)


def require_dev_scope(index: pd.DataFrame) -> None:
    if (
        len(index) != 523
        or index.series.astype(str).nunique() != 523
        or index.group.astype(str).nunique() != 391
        or set(index.split.astype(str)) != {"DEV-A", "DEV-B"}
    ):
        raise RuntimeError("A1 DEV scope must be the frozen 523-series A+B list")
    if index.groupby("group", sort=False).fold.nunique().max() != 1:
        raise RuntimeError("A1 source groups must remain within one frozen fold")
    if not (index.label_path.map(lambda value: Path(value).is_file())).all():
        raise RuntimeError("Prepared DEV-only labels are incomplete")
    if not (index.target_path.map(lambda value: Path(value).is_file())).all():
        raise RuntimeError("Prepared DEV-only soft targets are incomplete")


def sequence_length(row) -> int:
    # `Series.T` is the transpose property, not the column named "T".
    value = row["T"] if isinstance(row, pd.Series) else getattr(row, "T")
    return int(value)


def load_frozen_baseline_metrics() -> pd.DataFrame:
    """Load the already-frozen P4 OOF metric table; do not recompute baselines."""
    global _BASELINE_METRICS
    if _BASELINE_METRICS is None:
        if not BASELINE_METRICS_PATH.is_file():
            raise RuntimeError("Frozen P4 DEV OOF metric table is missing")
        frame = pd.read_csv(BASELINE_METRICS_PATH)
        required = {"series", *BASELINE_METRIC_COLUMNS}
        if (
            not required.issubset(frame.columns)
            or len(frame) != 523
            or frame.series.astype(str).nunique() != 523
            or not np.isfinite(
                frame[list(BASELINE_METRIC_COLUMNS)].to_numpy(dtype=np.float64)
            ).all()
        ):
            raise RuntimeError("Frozen P4 DEV OOF metric table is incomplete or nonfinite")
        _BASELINE_METRICS = frame.assign(series=frame.series.astype(str)).set_index(
            "series", drop=False
        )
    return _BASELINE_METRICS


def read_dev_label(row) -> np.ndarray:
    if str(row.split) not in {"DEV-A", "DEV-B"}:
        raise RuntimeError("A1 analysis refuses non-DEV rows")
    labels = np.asarray(np.load(row.label_path, mmap_mode="r"), dtype=np.int8)
    if labels.shape != (sequence_length(row),) or not np.isin(labels, (0, 1)).all():
        raise RuntimeError(f"{row.series}: invalid prepared DEV label vector")
    if int(labels.sum()) == 0:
        raise RuntimeError(f"{row.series}: DEV VUS-PR is undefined for zero-positive labels")
    return labels


def baseline_arms(row) -> dict[str, np.ndarray]:
    values = np.asarray(np.load(row.baseline_path, mmap_mode="r"), dtype=np.float32)
    if values.shape != (sequence_length(row), 4) or not np.isfinite(values).all():
        raise RuntimeError(f"{row.series}: malformed prepared zero-shot scores")
    return {arm: values[:, i] for i, arm in enumerate(p4.ARMS)}


def expert_diagnostic(
    *,
    dataset: str,
    series: str,
    arm: str,
    lab_readout: np.ndarray,
    expert_logits: np.ndarray | None = None,
    status: str = "scored",
) -> dict:
    from scipy.stats import spearmanr

    score = np.asarray(lab_readout, dtype=np.float64).reshape(-1)
    out = {
        "dataset": dataset,
        "series": series,
        "arm": arm,
        "status": status,
        "n_points": int(len(score)),
        "constant_lab_readout": False,
        "spearman_onehot_vs_lab_readout": None,
        "clip_modified_points": None,
        "clip_modified_point_fraction": None,
        "clip_added_tie_pairs": None,
        "n_unique_before_clip": None,
        "n_unique_after_clip": None,
    }
    if status != "scored":
        return out
    if not len(score) or not np.isfinite(score).all():
        raise RuntimeError(f"{dataset}/{series}/{arm}: invalid label-free readout")
    low, high = float(score.min()), float(score.max())
    if not high > low:
        out["constant_lab_readout"] = True
        return out
    scaled = (score - low) / (high - low)
    clipped = np.clip(scaled, 1e-4, 1.0 - 1e-4)
    if expert_logits is not None:
        logits = np.asarray(expert_logits, dtype=np.float64).reshape(-1)
        if logits.shape != score.shape or not np.isfinite(logits).all():
            raise RuntimeError(f"{dataset}/{series}/{arm}: invalid saved expert logits")
        onehot = 1.0 / (1.0 + np.exp(-logits))
    else:
        onehot = clipped
    rho = float(spearmanr(onehot, score).statistic)
    if not np.isfinite(rho):
        rho = None
    before, before_counts = np.unique(score, return_counts=True)
    after, after_counts = np.unique(onehot, return_counts=True)
    before_pairs = int(np.sum(before_counts * (before_counts - 1) // 2))
    after_pairs = int(np.sum(after_counts * (after_counts - 1) // 2))
    modified = int(np.count_nonzero((scaled < 1e-4) | (scaled > 1.0 - 1e-4)))
    out.update({
        "spearman_onehot_vs_lab_readout": rho,
        "clip_modified_points": modified,
        "clip_modified_point_fraction": float(modified / len(score)),
        "clip_added_tie_pairs": int(max(0, after_pairs - before_pairs)),
        "n_unique_before_clip": int(len(before)),
        "n_unique_after_clip": int(len(after)),
    })
    return out


def run_label_free_diagnostics(index: pd.DataFrame) -> dict:
    """A1-2 score/readout diagnostics; deliberately never opens label files."""
    rows = []
    for row in index.itertuples(index=False):
        baseline = baseline_arms(row)
        experts = np.asarray(
            np.load(row.expert_path, mmap_mode="r"), dtype=np.float32
        )
        if experts.shape != (sequence_length(row), 4) or not np.isfinite(experts).all():
            raise RuntimeError(f"{row.series}: malformed saved P4 point experts")
        for arm_i, arm in enumerate(p4.ARMS):
            rows.append(expert_diagnostic(
                dataset="DEV",
                series=str(row.series),
                arm=arm,
                lab_readout=baseline[arm],
                expert_logits=experts[:, arm_i],
            ))
    incart_manifest = R5_ROOT / "external/INCART/label_free_manifest.csv"
    mcm_manifest = R5_ROOT / "external/MCM/label_free_manifest.csv"
    if not incart_manifest.is_file() or not mcm_manifest.is_file():
        raise RuntimeError("A1-2 requires the existing INCART/MCM label-free manifests")
    incart = pd.read_csv(incart_manifest, usecols=[
        "record_id", "T", "n_windows", "grid_path",
    ])
    if len(incart) != 75 or incart.record_id.astype(str).nunique() != 75:
        raise RuntimeError("A1-2 requires all 75 INCART label-free records")
    for row in incart.itertuples(index=False):
        length, n_windows = sequence_length(row), int(row.n_windows)
        starts = p4.lab.starts_of(length, p4.W, p4.STRIDE)
        if len(starts) != n_windows:
            raise RuntimeError(f"{row.record_id}: INCART diagnostic window mismatch")
        with np.load(row.grid_path, allow_pickle=False) as grids:
            for arm in p4.ARMS:
                grid = np.asarray(grids[arm])
                if grid.dtype != np.float16 or grid.size != n_windows * 225:
                    raise RuntimeError(f"{row.record_id}/{arm}: invalid INCART float16 grid")
                readout = p4.lab.readout(grid, starts, length, p4.W)
                rows.append(expert_diagnostic(
                    dataset="INCART",
                    series=str(row.record_id),
                    arm=arm,
                    lab_readout=readout,
                ))
    mcm = pd.read_csv(mcm_manifest, usecols=[
        "series_id", "domain", "point_count", "status", "zero_shot_score_path",
    ])
    if len(mcm) != 60 or mcm.series_id.astype(str).nunique() != 60:
        raise RuntimeError("A1-2 requires all 60 metadata-registered MCM candidates")
    for row in mcm.itertuples(index=False):
        if str(row.status) != "prepared":
            for arm in p4.ARMS:
                rows.append(expert_diagnostic(
                    dataset="MCM",
                    series=str(row.series_id),
                    arm=arm,
                    lab_readout=np.empty(0, dtype=np.float32),
                    status=f"not_scored:{row.status}",
                ))
            continue
        score_path = Path(str(row.zero_shot_score_path))
        if not score_path.is_file():
            raise RuntimeError(f"{row.series_id}: MCM label-free score file missing")
        with np.load(score_path, allow_pickle=False) as scores:
            for arm in p4.ARMS:
                if arm not in scores.files:
                    raise RuntimeError(f"{row.series_id}/{arm}: MCM readout missing")
                rows.append(expert_diagnostic(
                    dataset="MCM",
                    series=str(row.series_id),
                    arm=arm,
                    lab_readout=np.asarray(scores[arm], dtype=np.float32),
                ))
    frame = pd.DataFrame(rows)
    if len(frame) != (523 + 75 + 60) * 4:
        raise RuntimeError("A1-2 diagnostics failed complete DEV/external inventory coverage")
    if frame[frame.status.eq("scored")].spearman_onehot_vs_lab_readout.isna().any():
        # A constant series is explicitly reported and has undefined Spearman.
        bad = frame[
            frame.status.eq("scored")
            & frame.spearman_onehot_vs_lab_readout.isna()
            & ~frame.constant_lab_readout
        ]
        if len(bad):
            raise RuntimeError("A1-2 has an unexplained undefined Spearman value")
    diagnostics_path = A1_RESULTS / "label_free_expert_diagnostics.csv"
    frame.to_csv(diagnostics_path, index=False)
    status_counts = frame.groupby(["dataset", "status"], sort=True).size().to_dict()
    summary = {
        "status": "PASS_LABEL_FREE_EXPERT_DIAGNOSTICS",
        "scope": "all 523 DEV, all 75 INCART records, all 60 MCM metadata candidates; four novelty arms",
        "n_rows": int(len(frame)),
        "n_scored_rows": int(frame.status.eq("scored").sum()),
        "n_constant_readout_rows": int(frame.constant_lab_readout.sum()),
        "status_counts": {
            f"{dataset}/{status}": int(count)
            for (dataset, status), count in status_counts.items()
        },
        "per_dataset_arm": frame[frame.status.eq("scored")].groupby(
            ["dataset", "arm"], sort=True
        ).agg(
            n_series=("series", "nunique"),
            median_spearman=("spearman_onehot_vs_lab_readout", "median"),
            min_spearman=("spearman_onehot_vs_lab_readout", "min"),
            max_spearman=("spearman_onehot_vs_lab_readout", "max"),
            total_clip_modified_points=("clip_modified_points", "sum"),
            total_clip_added_tie_pairs=("clip_added_tie_pairs", "sum"),
            constant_series=("constant_lab_readout", "sum"),
        ).reset_index().to_dict("records"),
        "clip_tie_definition": "exact additional equal-score point pairs after min-max clip[1e-4,1-1e-4], relative to lab.readout ties",
        "clip_modified_definition": "points with normalized score strictly outside the registered clipping interval",
        "training_objective_source_lines": {
            "file": str(Path(p4.__file__).resolve()),
            "soft_target_16_point_mean": "203-209",
            "group_weighted_positive_prevalence": "679-689",
            "frozen_optimizer_sampling_and_seed": "692-770",
            "column_logit_mean_and_weighted_soft_BCE": "724-733",
            "overlap_sigmoid_mean_and_tail_coverage": "773-807",
            "p4_source_sha256": sha256_file(Path(p4.__file__)),
        },
        "external_labels_read": False,
        "external_metrics_computed": False,
        "dev_labels_read": False,
        "artifact_sha256": sha256_file(diagnostics_path),
    }
    write_json(A1_RESULTS / "label_free_expert_diagnostics.json", summary)
    return summary


def score_metrics(
    row,
    egr: np.ndarray,
    *,
    egr_metric_override: float | None = None,
) -> dict[str, float]:
    labels = read_dev_label(row)
    if egr.shape != labels.shape or not np.isfinite(egr).all():
        raise RuntimeError(f"{row.series}: malformed EGR point scores")
    if egr_metric_override is None:
        egr_metric = float(p4.lab.vus_pr(egr, labels, sw=100))
    else:
        egr_metric = float(egr_metric_override)
        if not np.isfinite(egr_metric):
            raise RuntimeError(f"{row.series}: frozen EGR-v2 metric is nonfinite")
    baseline_row = load_frozen_baseline_metrics().loc[str(row.series)]
    return {
        "EGRv2_VUS_PR": egr_metric,
        **{
            f"{arm}_VUS_PR": float(baseline_row[f"{arm}_VUS_PR"])
            for arm in p4.ARMS
        },
    }


def group_bootstrap(
    frame: pd.DataFrame,
    left: str,
    right: str,
    *,
    strata: tuple[str, ...] = ("ALL", "UCR", "MULTI", "NONUCR"),
) -> pd.DataFrame:
    rng = np.random.default_rng(BOOT_SEED)
    output = []
    for stratum in strata:
        subset = frame if stratum == "ALL" else frame[frame.stratum.astype(str).eq(stratum)]
        groups = subset.groupby("group", sort=True)[[left, right]].mean()
        values = (groups[left] - groups[right]).to_numpy(dtype=np.float64)
        if not len(values) or not np.isfinite(values).all():
            raise RuntimeError(f"Empty or nonfinite A1 group contrast: {stratum}/{left}-{right}")
        draws = values[
            rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
        ].mean(axis=1)
        output.append({
            "stratum": stratum,
            "n_groups": int(len(values)),
            "difference": float(values.mean()),
            "ci_low_2_5": float(np.percentile(draws, 2.5)),
            "ci_high_97_5": float(np.percentile(draws, 97.5)),
            "bootstrap_replicates": BOOTSTRAPS,
            "bootstrap_seed": BOOT_SEED,
            "left": left,
            "right": right,
        })
    return pd.DataFrame(output)


def group_method_summary(
    frame: pd.DataFrame,
    methods: tuple[str, ...],
    *,
    strata: tuple[str, ...] = ("ALL", "UCR", "MULTI", "NONUCR"),
) -> pd.DataFrame:
    rows = []
    for stratum in strata:
        subset = frame if stratum == "ALL" else frame[frame.stratum.astype(str).eq(stratum)]
        for method in methods:
            means = subset.groupby("group", sort=True)[method].mean()
            rows.append({
                "stratum": stratum,
                "method": method,
                "n_groups": int(len(means)),
                "mean_group_VUS_PR": float(means.mean()),
            })
    return pd.DataFrame(rows)


def nested_bias_bootstrap(compare: pd.DataFrame) -> pd.DataFrame:
    output = []
    for stratum in ("ALL", "UCR", "MULTI", "NONUCR"):
        subset = compare if stratum == "ALL" else compare[compare.stratum.eq(stratum)]
        group_values = subset.groupby("group", sort=True).agg(
            nested=("per_series_R4_difference", "mean"),
            original=("original_per_series_difference", "mean"),
        )
        paired_bias = (group_values.nested - group_values.original).to_numpy(
            dtype=np.float64
        )
        if not len(paired_bias) or not np.isfinite(paired_bias).all():
            raise RuntimeError(f"Nested bias bootstrap has invalid groups in {stratum}")
        rng = np.random.default_rng(BOOT_SEED)
        draws = paired_bias[
            rng.integers(0, len(paired_bias), size=(BOOTSTRAPS, len(paired_bias)))
        ].mean(axis=1)
        output.append({
            "stratum": stratum,
            "n_groups": int(len(paired_bias)),
            "nested_R4_minus_PCW_x30": float(group_values.nested.mean()),
            "original_R4_minus_PCW_x30": float(group_values.original.mean()),
            "nested_minus_original_bias_estimate": float(paired_bias.mean()),
            "bias_ci_low_2_5": float(np.percentile(draws, 2.5)),
            "bias_ci_high_97_5": float(np.percentile(draws, 97.5)),
            "bootstrap_replicates": BOOTSTRAPS,
            "bootstrap_seed": BOOT_SEED,
        })
    return pd.DataFrame(output)


def feature_row(row, egr: np.ndarray, metrics: dict) -> dict:
    baseline = baseline_arms(row)["PCW_k3"]
    context = np.asarray(np.load(row.context_path), dtype=np.float32)
    features = p4.p3.router_features(
        sequence_length(row), int(row.n_windows), context, egr, baseline
    )
    out = {
        "series": str(row.series),
        "group": str(row.group),
        "fold": int(row.fold),
        "stratum": str(row.stratum),
        "split": str(row.split),
        "router_target_EGR_better": int(
            metrics["EGRv2_VUS_PR"] > metrics["PCW_k3_VUS_PR"]
        ),
    }
    out.update({
        name: float(value)
        for name, value in zip(p4.p3.FEATURE_NAMES, features)
    })
    return out


def fit_router(features: pd.DataFrame):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    names = list(p4.p3.FEATURE_NAMES)
    matrix = features[names].to_numpy(dtype=np.float64)
    target = features.router_target_EGR_better.to_numpy(dtype=np.int64)
    groups = features.group.astype(str).to_numpy()
    if matrix.shape != (len(features), 21) or not np.isfinite(matrix).all():
        raise RuntimeError("A1 R4 feature matrix must be complete and finite")
    if len(np.unique(target)) != 2:
        raise RuntimeError("A1 R4 training rows must include both expert choices")
    group_counts = pd.Series(groups).value_counts().to_dict()
    weights = np.asarray([1.0 / group_counts[group] for group in groups], dtype=np.float64)
    scaler = StandardScaler()
    transformed = scaler.fit_transform(matrix)
    classifier = LogisticRegression(C=1.0, penalty="l2", class_weight="balanced")
    classifier.fit(transformed, target, sample_weight=weights)
    return scaler, classifier


def routed_choice(scaler, classifier, feature: dict) -> tuple[str, float]:
    matrix = np.asarray(
        [[feature[name] for name in p4.p3.FEATURE_NAMES]], dtype=np.float64
    )
    probability = float(classifier.predict_proba(scaler.transform(matrix))[0, 1])
    return ("EGRv2" if probability >= 0.5 else "PCW_k3"), probability


def save_router(path: Path, scaler, classifier, scope: dict) -> dict:
    state = {
        "feature_names": list(p4.p3.FEATURE_NAMES),
        "standardizer_mean": scaler.mean_.tolist(),
        "standardizer_scale": scaler.scale_.tolist(),
        "coefficient": classifier.coef_[0].tolist(),
        "intercept": float(classifier.intercept_[0]),
        "classes": classifier.classes_.astype(int).tolist(),
        "C": 1.0,
        "penalty": "l2",
        "class_weight": "balanced",
        "group_sample_weight": "1 / series count in source group",
        "threshold": 0.5,
        **scope,
    }
    write_json(path, state)
    return state


def apply_router_oof(features: pd.DataFrame) -> pd.DataFrame:
    predictions, _manifest = p4.fit_router_oof(features)
    return predictions


class OldTransformStore(p4.P4Store):
    """P4 input store with the unchanged P2 window/column rank-logit experts."""

    def batch(self, refs):
        names = [name for name, _ in refs]
        indexes = [int(i) for _, i in refs]
        xb = np.stack([
            np.asarray(self.array(name, "mean_path")[idx], dtype=np.float32)
            for name, idx in refs
        ])
        nb = np.stack([
            np.asarray(self.array(name, "novelty_path")[idx], dtype=np.float32)
            for name, idx in refs
        ])
        targets = np.stack([
            np.asarray(self.array(name, "target_path")[idx], dtype=np.float32)
            for name, idx in refs
        ])
        contexts = np.stack([
            np.asarray(self.array(name, "context_path"), dtype=np.float32)
            for name in names
        ])
        old_experts = []
        for name, idx in refs:
            columns = np.asarray(
                self.array(name, "old_expert_path")[idx], dtype=np.float32
            )
            if columns.shape != (p4.N_COLS, 4):
                raise RuntimeError(f"{name}: old P2 expert row has invalid shape")
            old_experts.append(np.repeat(columns, p4.COL_POINTS, axis=0))
        return (
            torch.from_numpy(xb),
            torch.from_numpy(nb),
            torch.from_numpy(np.stack(old_experts)),
            torch.from_numpy(targets),
            torch.from_numpy(contexts),
        )


def prepare_old_transform(index: pd.DataFrame) -> pd.DataFrame:
    old_dir = A1_POINTS / "old_transform_experts"
    old_dir.mkdir(parents=True, exist_ok=True)
    updated = index.copy()
    paths = []
    for i, row in enumerate(updated.itertuples(index=False), 1):
        path = old_dir / f"{row.series}.npy"
        if not path.is_file():
            with np.load(row.grid_path, allow_pickle=False) as grids:
                columns = []
                for arm in p4.ARMS:
                    grid = np.asarray(grids[arm], dtype=np.float32).reshape(
                        int(row.n_windows), 15, 15
                    )
                    maxima = grid.max(axis=1)
                    columns.append(p4.p2.rank_logits_per_column(maxima))
                old = np.stack(columns, axis=-1).astype(np.float16)
            if old.shape != (int(row.n_windows), 15, 4) or not np.isfinite(old).all():
                raise RuntimeError(f"{row.series}: invalid P2 old-transform expert tensor")
            atomic_npy(path, old)
        paths.append(str(path))
        if i % 100 == 0 or i == len(updated):
            print(f"A1 old-transform feature preparation {i}/{len(updated)}", flush=True)
    updated["old_expert_path"] = paths
    return updated


def score_old_transform(
    model: p4.EGRv2, row, store: OldTransformStore
) -> np.ndarray:
    name = str(row.series)
    means = store.array(name, "mean_path")
    novelty = store.array(name, "novelty_path")
    experts = store.array(name, "old_expert_path")
    starts = np.asarray(store.array(name, "starts_path"), dtype=np.int32)
    context = np.asarray(np.load(row.context_path), dtype=np.float32)
    sequence_mean = p4.refresh_sequence_means(model, [name], store, "cuda")[name]
    total = np.zeros(sequence_length(row), dtype=np.float64)
    counts = np.zeros(sequence_length(row), dtype=np.int32)
    model.eval()
    with torch.no_grad():
        for begin in range(0, len(starts), 64):
            stop = min(len(starts), begin + 64)
            idx = np.arange(begin, stop, dtype=np.int64)
            xb = torch.from_numpy(np.asarray(means[begin:stop], dtype=np.float32)).cuda()
            nb = torch.from_numpy(np.asarray(novelty[begin:stop], dtype=np.float32)).cuda()
            eb = np.repeat(
                np.asarray(experts[begin:stop], dtype=np.float32),
                p4.COL_POINTS,
                axis=1,
            )
            eb = torch.from_numpy(eb).cuda()
            batch = stop - begin
            sb = torch.from_numpy(np.repeat(context[None, :], batch, axis=0)).cuda()
            hb = torch.from_numpy(
                np.repeat(sequence_mean[None, :], batch, axis=0)
            ).cuda()
            values = torch.sigmoid(model(xb, nb, eb, sb, hb)).float().cpu().numpy()
            for start, score in zip(starts[idx], values):
                start = int(start)
                total[start : start + p4.W] += score.astype(np.float64)
                counts[start : start + p4.W] += 1
    if np.any(counts == 0):
        raise RuntimeError(f"{name}: old-transform score left uncovered DEV points")
    out = (total / counts).astype(np.float32)
    if not np.isfinite(out).all():
        raise RuntimeError(f"{name}: old-transform point scores are nonfinite")
    return out


def train_and_score_partition(
    *,
    index: pd.DataFrame,
    train_index: pd.DataFrame,
    valid_index: pd.DataFrame,
    phase: str,
    seed: int,
    old_transform: bool = False,
    reuse_saved: bool = False,
    expected_checkpoint_code_sha256: str | set[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    if train_index.empty or valid_index.empty:
        raise RuntimeError(f"{phase}: empty A1 train/validation partition")
    checkpoint = A1_CHECKPOINTS / phase / f"seed{seed}.pt"
    summary_path = A1_RESULTS / phase / f"seed{seed}.json"
    existing = checkpoint.exists() or summary_path.exists()
    if existing and not reuse_saved:
        raise RuntimeError(f"{phase}: refusing to overwrite an existing model run")
    if existing and not (checkpoint.is_file() and summary_path.is_file()):
        raise RuntimeError(f"{phase}: incomplete saved checkpoint/summary pair")
    p4.SEED = int(seed)
    original_store_cls = p4.P4Store
    if old_transform:
        p4.P4Store = OldTransformStore
        train_index = prepare_old_transform(train_index)
        valid_index = prepare_old_transform(valid_index)
        index = prepare_old_transform(index)
    try:
        if existing:
            info = json.loads(summary_path.read_text())
            if (
                info.get("status") != "PASS"
                or info.get("phase") != phase
                or int(info.get("seed", -1)) != int(seed)
                or bool(info.get("old_transform")) != bool(old_transform)
                or int(info.get("train_series", -1)) != len(train_index)
                or int(info.get("train_groups", -1)) != train_index.group.nunique()
                or int(info.get("validation_series", -1)) != len(valid_index)
                or int(info.get("validation_groups", -1)) != valid_index.group.nunique()
                or sha256_file(checkpoint) != info.get("checkpoint_sha256")
            ):
                raise RuntimeError(f"{phase}: saved checkpoint metadata/hash mismatch")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            saved_code_sha = str(saved.get("code_sha256", ""))
            expected_code_hashes = (
                {expected_checkpoint_code_sha256}
                if isinstance(expected_checkpoint_code_sha256, str)
                else expected_checkpoint_code_sha256 or set()
            )
            if (
                saved.get("phase") != phase
                or int(saved.get("seed", -1)) != int(seed)
                or bool(saved.get("old_transform")) != bool(old_transform)
                or saved_code_sha != info.get("code_sha256")
                or (
                    expected_code_hashes
                    and saved_code_sha not in expected_code_hashes
                )
            ):
                raise RuntimeError(f"{phase}: saved checkpoint provenance mismatch")
            model = p4.EGRv2().cuda()
            model.load_state_dict(saved["state_dict"], strict=True)
            model.eval()
            if not isinstance(saved.get("training"), dict):
                raise RuntimeError(f"{phase}: saved checkpoint lacks training metadata")
            training = saved["training"]
        else:
            model, training = p4.train_model(train_index, fold=None, epochs=10)
            atomic_torch_save(checkpoint, {
                "state_dict": model.cpu().state_dict(),
                "training": training,
                "phase": phase,
                "seed": int(seed),
                "old_transform": bool(old_transform),
                "code_sha256": sha256_file(Path(__file__)),
            })
            model.cuda()
        store_cls = OldTransformStore if old_transform else original_store_cls
        store = store_cls(index)
        scores: dict[str, np.ndarray] = {}
        for i, row in enumerate(valid_index.itertuples(index=False), 1):
            score = (
                score_old_transform(model, row, store)
                if old_transform
                else p4.score_one(model, row, store)
            )
            scores[str(row.series)] = score
            if i % 50 == 0 or i == len(valid_index):
                print(f"A1 {phase} scoring {i}/{len(valid_index)}", flush=True)
        if existing:
            return scores, info
        info = {
            "status": "PASS",
            "phase": phase,
            "seed": int(seed),
            "old_transform": bool(old_transform),
            "train_series": int(len(train_index)),
            "train_groups": int(train_index.group.nunique()),
            "validation_series": int(len(valid_index)),
            "validation_groups": int(valid_index.group.nunique()),
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "training": training,
            "code_sha256": sha256_file(Path(__file__)),
        }
        write_json(summary_path, info)
        return scores, info
    finally:
        p4.P4Store = original_store_cls
        p4.SEED = 20261208
        if "model" in locals():
            del model
        gc.collect()
        torch.cuda.empty_cache()


def metrics_and_features(
    index: pd.DataFrame,
    scores: dict[str, np.ndarray],
    *,
    egr_metric_overrides: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows, feature_rows = [], []
    indexed = index.set_index("series", drop=False)
    for i, name in enumerate(sorted(scores), 1):
        row = indexed.loc[name]
        metrics = score_metrics(
            row,
            np.asarray(scores[name], dtype=np.float32),
            egr_metric_override=(
                egr_metric_overrides.get(name)
                if egr_metric_overrides is not None
                else None
            ),
        )
        metric_row = {
            "series": str(name),
            "group": str(row.group),
            "fold": int(row.fold),
            "stratum": str(row.stratum),
            "split": str(row.split),
            **metrics,
        }
        metric_rows.append(metric_row)
        feature_rows.append(feature_row(
            row, np.asarray(scores[name], dtype=np.float32), metrics
        ))
        if i % 100 == 0 or i == len(scores):
            print(f"A1 DEV metric/feature rows {i}/{len(scores)}", flush=True)
    return pd.DataFrame(metric_rows), pd.DataFrame(feature_rows)


def evaluate_routed(
    index: pd.DataFrame,
    metrics: pd.DataFrame,
    features: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    metric_by_name = metrics.set_index("series")
    feature_by_name = features.set_index("series")
    prediction_by_name = predictions.set_index("series")
    rows = []
    for row in index.itertuples(index=False):
        name = str(row.series)
        feature = feature_by_name.loc[name].to_dict()
        choice, probability = routed_choice_for_prediction(prediction_by_name.loc[name])
        chosen_metric = (
            "EGRv2_VUS_PR" if choice == "EGRv2" else "PCW_k3_VUS_PR"
        )
        rows.append({
            "series": name,
            "group": str(row.group),
            "fold": int(row.fold),
            "stratum": str(row.stratum),
            "split": str(row.split),
            "R4_choice": choice,
            "R4_probability_EGRv2": probability,
            "R4_VUS_PR": float(metric_by_name.loc[name, chosen_metric]),
            **{
                f"{method}_VUS_PR": float(
                    metric_by_name.loc[name, f"{method}_VUS_PR"]
                )
                for method in ("EGRv2", "RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")
            },
        })
    return pd.DataFrame(rows)


def routed_choice_for_prediction(row) -> tuple[str, float]:
    choice = str(row["router_oof_choice"])
    probability = float(row["router_oof_probability_EGRv2"])
    if choice not in {"EGRv2", "PCW_k3"} or not np.isfinite(probability):
        raise RuntimeError("Malformed A1 router prediction")
    return choice, probability


def run_nested(
    index: pd.DataFrame,
    *,
    resume: bool = False,
    expected_checkpoint_code_sha256: str | set[str] | None = None,
) -> dict:
    output_dir = A1_RESULTS / "nested"
    if output_dir.exists() and any(output_dir.iterdir()) and not resume:
        raise RuntimeError("A1 nested output already exists; refusing a second analysis")
    if resume:
        expected_result_artifacts = {
            f"outer1/inner{fold}/seed20261208.json" for fold in (2, 3, 4, 5)
        }
        expected_checkpoint_artifacts = {
            f"outer1/inner{fold}/seed20261208.pt" for fold in (2, 3, 4, 5)
        }
        observed_result_artifacts = {
            path.relative_to(output_dir).as_posix()
            for path in output_dir.rglob("*")
            if path.is_file()
        }
        checkpoint_root = A1_CHECKPOINTS / "nested"
        observed_checkpoint_artifacts = {
            path.relative_to(checkpoint_root).as_posix()
            for path in checkpoint_root.rglob("*")
            if path.is_file()
        } if checkpoint_root.exists() else set()
        if (
            observed_result_artifacts != expected_result_artifacts
            or observed_checkpoint_artifacts != expected_checkpoint_artifacts
        ):
            raise RuntimeError(
                "A1 nested resume only accepts the verified outer1 inner2-5 checkpoint set"
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    all_router_manifests = []
    for outer in range(1, 6):
        train_outer = index[index.fold.ne(outer)].copy()
        test_outer = index[index.fold.eq(outer)].copy()
        if train_outer.fold.nunique() != 4 or test_outer.empty:
            raise RuntimeError(f"Nested outer fold {outer}: unexpected frozen fold map")
        inner_scores: dict[str, np.ndarray] = {}
        inner_infos = []
        for inner in sorted(train_outer.fold.astype(int).unique()):
            train_inner = train_outer[train_outer.fold.ne(inner)].copy()
            valid_inner = train_outer[train_outer.fold.eq(inner)].copy()
            phase = f"nested/outer{outer}/inner{inner}"
            scores, info = train_and_score_partition(
                index=index,
                train_index=train_inner,
                valid_index=valid_inner,
                phase=phase,
                seed=20261208,
                reuse_saved=resume,
                expected_checkpoint_code_sha256=expected_checkpoint_code_sha256,
            )
            if set(inner_scores) & set(scores):
                raise RuntimeError("Nested inner OOF rows overlap")
            inner_scores.update(scores)
            inner_infos.append(info)
        if set(inner_scores) != set(train_outer.series.astype(str)):
            raise RuntimeError(f"Nested outer fold {outer}: inner OOF coverage mismatch")
        inner_metrics, inner_features = metrics_and_features(train_outer, inner_scores)
        outer_scaler, outer_router = fit_router(inner_features)
        router_path = output_dir / f"outer{outer}_router.json"
        router_state = save_router(router_path, outer_scaler, outer_router, {
            "outer_fold": outer,
            "fit_scope": "four other folds' nested inner-OOF features only",
            "fit_series": int(len(inner_features)),
            "fit_groups": int(inner_features.group.nunique()),
            "inner_models": [
                {
                    "phase": item["phase"],
                    "seed": item["seed"],
                    "checkpoint_sha256": item["checkpoint_sha256"],
                }
                for item in inner_infos
            ],
        })
        outer_summary = json.loads(
            (p4.RESULTS / f"train_fold{outer}.json").read_text()
        )
        if outer_summary.get("status") != "PASS" or int(outer_summary.get("fold", -1)) != outer:
            raise RuntimeError(f"Nested outer fold {outer}: existing base model is incomplete")
        outer_scores = {}
        expected_hashes = outer_summary.get("oof_point_score_sha256", {})
        for row in test_outer.itertuples(index=False):
            name = str(row.series)
            score_path = p4.POINTS / "EGRv2" / f"{name}.npy"
            if (
                name not in expected_hashes
                or sha256_file(score_path) != expected_hashes[name]
            ):
                raise RuntimeError(
                    f"Nested outer fold {outer}: existing OOF score hash mismatch for {name}"
                )
            outer_scores[name] = np.asarray(
                np.load(score_path, mmap_mode="r"), dtype=np.float32
            )
        # The outer base score must be the existing model trained without k.
        feature_rows, metric_rows = [], []
        frozen_metrics = load_frozen_baseline_metrics()
        for row in test_outer.itertuples(index=False):
            name = str(row.series)
            metrics = score_metrics(
                row,
                outer_scores[name],
                egr_metric_override=float(
                    frozen_metrics.loc[name, "EGRv2_VUS_PR"]
                ),
            )
            feature_rows.append(feature_row(row, outer_scores[name], metrics))
            metric_rows.append({
                "series": name,
                "group": str(row.group),
                "fold": int(row.fold),
                "stratum": str(row.stratum),
                "split": str(row.split),
                **metrics,
            })
        outer_features = pd.DataFrame(feature_rows)
        matrix = outer_features[list(p4.p3.FEATURE_NAMES)].to_numpy(dtype=np.float64)
        probabilities = outer_router.predict_proba(
            outer_scaler.transform(matrix)
        )[:, 1]
        prediction_rows = []
        outer_by_name = outer_features.set_index("series")
        for name, probability in zip(outer_features.series.astype(str), probabilities):
            choice = "EGRv2" if float(probability) >= 0.5 else "PCW_k3"
            prediction_rows.append({
                "series": name,
                "router_oof_probability_EGRv2": float(probability),
                "router_oof_choice": choice,
            })
        prediction_frame = pd.DataFrame(prediction_rows)
        metric_frame = pd.DataFrame(metric_rows)
        routed = evaluate_routed(
            test_outer, metric_frame, outer_features, prediction_frame
        )
        routed["outer_fold"] = outer
        all_rows.extend(routed.to_dict("records"))
        all_router_manifests.append({
            "outer_fold": outer,
            "outer_train_series": int(len(train_outer)),
            "outer_test_series": int(len(test_outer)),
            "inner_models": inner_infos,
            "router_sha256": sha256_file(router_path),
            "router_fit_series": int(len(inner_features)),
            "router_fit_groups": int(inner_features.group.nunique()),
            "router_target_counts": inner_features.router_target_EGR_better.value_counts().sort_index().to_dict(),
            "outer_base_model": {
                "source": "existing S5-P4 EGRv2_fold{k} checkpoint / point outputs",
                "checkpoint_sha256": json.loads(
                    (p4.RESULTS / f"train_fold{outer}.json").read_text()
                )["checkpoint_sha256"],
                "oof_scores_used": int(len(outer_scores)),
            },
            "existing_outer_model_summary_sha256": sha256_file(
                p4.RESULTS / f"train_fold{outer}.json"
            ),
            "existing_outer_model_training_config": outer_summary["epochs"],
            "router_state": router_state,
        })
        print(
            f"A1 nested outer fold {outer}/5 complete: "
            f"train={len(train_outer)} test={len(test_outer)}",
            flush=True,
        )
    nested = pd.DataFrame(all_rows).sort_values("series", kind="stable").reset_index(drop=True)
    if len(nested) != 523 or nested.series.nunique() != 523:
        raise RuntimeError("Nested OOF result must contain exactly one row per DEV series")
    nested.to_csv(output_dir / "nested_oof_per_series.csv", index=False)

    original_path = p4.RESULTS / "R4_OOF_PER_SERIES_METRICS.csv"
    original = pd.read_csv(original_path)
    original = original.rename(columns={
        "R4_VUS_PR": "original_R4_VUS_PR",
        "PCW_x30_VUS_PR": "original_PCW_x30_VUS_PR",
    })
    compare = nested.merge(
        original[["series", "original_R4_VUS_PR", "original_PCW_x30_VUS_PR"]],
        on="series", validate="one_to_one",
    )
    bootstrap = group_bootstrap(nested, "R4_VUS_PR", "PCW_x30_VUS_PR")
    original_bootstrap = pd.read_csv(p4.RESULTS / "R4_GROUP_BOOTSTRAP.csv")
    result_rows = []
    for row in bootstrap.itertuples(index=False):
        prior = original_bootstrap.loc[original_bootstrap.stratum.eq(row.stratum)].iloc[0]
        result_rows.append({
            **row._asdict(),
            "original_difference": float(prior.difference),
            "nested_minus_original": float(row.difference - prior.difference),
            "original_ci_low_2_5": float(prior.ci_low_2_5),
            "original_ci_high_97_5": float(prior.ci_high_97_5),
        })
    bootstrap_frame = pd.DataFrame(result_rows)
    bootstrap_frame.to_csv(output_dir / "nested_vs_original_group_bootstrap.csv", index=False)
    compare["per_series_R4_difference"] = (
        compare.R4_VUS_PR - compare.PCW_x30_VUS_PR
    )
    compare["original_per_series_difference"] = (
        compare.original_R4_VUS_PR - compare.original_PCW_x30_VUS_PR
    )
    compare["nested_minus_original_per_series_difference"] = (
        compare.per_series_R4_difference - compare.original_per_series_difference
    )
    bias_bootstrap = nested_bias_bootstrap(compare)
    bias_bootstrap.to_csv(output_dir / "nested_bias_bootstrap.csv", index=False)
    compare.to_csv(output_dir / "nested_vs_original_per_series.csv", index=False)
    summary = {
        "status": "PASS_DESCRIPTIVE_NESTED_CROSSFIT",
        "scope": "A1-1; DEV A+B only; descriptive; does not change the already-recorded go decision",
        "outer_folds": 5,
        "inner_folds_per_outer": 4,
        "base_inner_fit": "train on three original folds; score the fourth; repeat across the four non-outer folds",
        "outer_base_scores": "existing EGRv2 exclude-outer-fold predictions",
        "router": "21 P3 label-free features; StandardScaler + LogisticRegression(L2,C=1,balanced); source-group sample weight",
        "seed": 20261208,
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_seed": BOOT_SEED,
        "baseline_metrics_source": str(BASELINE_METRICS_PATH),
        "baseline_metrics_source_sha256": sha256_file(BASELINE_METRICS_PATH),
        "n_series": int(len(nested)),
        "n_source_groups": int(nested.group.nunique()),
        "nested_group_bootstrap": bootstrap_frame.to_dict("records"),
        "nested_minus_original_bias_bootstrap": bias_bootstrap.to_dict("records"),
        "outer_folds_manifest": all_router_manifests,
        "original_screen_decision_preserved": True,
        "external_labels_read": False,
        "external_scores_or_metrics_read": False,
        "artifacts_sha256": {
            path.name: sha256_file(path)
            for path in (
                output_dir / "nested_oof_per_series.csv",
                output_dir / "nested_vs_original_group_bootstrap.csv",
                output_dir / "nested_bias_bootstrap.csv",
                output_dir / "nested_vs_original_per_series.csv",
            )
        },
    }
    write_json(output_dir / "nested_summary.json", summary)
    return summary


def finalize_nested_from_completed_oof(index: pd.DataFrame) -> dict:
    """Repair only the summary stage after all nested folds already completed."""
    output_dir = A1_RESULTS / "nested"
    raw_oof_path = output_dir / "nested_oof_per_series.csv"
    if not raw_oof_path.is_file():
        raise RuntimeError("Completed nested OOF table is missing")
    raw_bytes = raw_oof_path.read_bytes()
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    preserved_path = output_dir / "nested_oof_per_series_pre_repair.csv"
    recovery_audit_path = output_dir / "nested_summary_recovery_audit.json"
    if recovery_audit_path.is_file():
        previous_recovery_audit = json.loads(recovery_audit_path.read_text())
        pre_repair_sha = previous_recovery_audit.get(
            "pre_repair_nested_oof_sha256"
        )
        if (
            previous_recovery_audit.get("status")
            != "RECOVERED_NESTED_SUMMARY_KEY_MISMATCH"
            or not preserved_path.is_file()
            or sha256_file(preserved_path) != pre_repair_sha
        ):
            raise RuntimeError("Existing nested recovery audit/copy failed validation")
    else:
        pre_repair_sha = raw_sha
    if preserved_path.exists():
        if sha256_file(preserved_path) != pre_repair_sha:
            raise RuntimeError("Preserved pre-repair nested OOF copy differs")
    else:
        preserved_path.write_bytes(raw_bytes)

    expected_inner_results = {
        f"outer{outer}/inner{inner}/seed20261208.json"
        for outer in range(1, 6)
        for inner in range(1, 6)
        if inner != outer
    }
    expected_checkpoints = {
        path.replace("/seed20261208.json", "/seed20261208.pt")
        for path in expected_inner_results
    }
    checkpoint_root = A1_CHECKPOINTS / "nested"
    observed_inner_results = {
        path.relative_to(output_dir).as_posix()
        for path in output_dir.rglob("seed20261208.json")
    }
    observed_checkpoints = {
        path.relative_to(checkpoint_root).as_posix()
        for path in checkpoint_root.rglob("*.pt")
    }
    if (
        observed_inner_results != expected_inner_results
        or observed_checkpoints != expected_checkpoints
    ):
        raise RuntimeError("Nested recovery requires all 20 exact inner-fold checkpoints")

    allowed_training_code = {
        KNOWN_PRE_FIX_A1_SHA256,
        KNOWN_COMPLETED_OOF_RUN_SHA256,
    }
    router_manifests = []
    for outer in range(1, 6):
        train_outer = index[index.fold.ne(outer)].copy()
        test_outer = index[index.fold.eq(outer)].copy()
        router_path = output_dir / f"outer{outer}_router.json"
        if not router_path.is_file():
            raise RuntimeError(f"Completed nested router is missing: outer {outer}")
        router_state = json.loads(router_path.read_text())
        if (
            router_state.get("outer_fold") != outer
            or router_state.get("fit_series") != len(train_outer)
            or router_state.get("fit_groups") != int(train_outer.group.nunique())
            or router_state.get("feature_names") != list(p4.p3.FEATURE_NAMES)
        ):
            raise RuntimeError(f"Nested router metadata is invalid for outer {outer}")
        inner_infos = []
        for inner in sorted(train_outer.fold.astype(int).unique()):
            summary_path = (
                output_dir
                / f"outer{outer}/inner{inner}/seed20261208.json"
            )
            summary = json.loads(summary_path.read_text())
            checkpoint_path = (
                checkpoint_root
                / f"outer{outer}/inner{inner}/seed20261208.pt"
            )
            if (
                summary.get("status") != "PASS"
                or summary.get("phase") != f"nested/outer{outer}/inner{inner}"
                or summary.get("code_sha256") not in allowed_training_code
                or summary.get("checkpoint_sha256") != sha256_file(checkpoint_path)
            ):
                raise RuntimeError(f"Nested inner checkpoint summary is invalid: {summary_path}")
            inner_infos.append(summary)
        router_inner_models = [
            {
                "phase": item["phase"],
                "seed": item["seed"],
                "checkpoint_sha256": item["checkpoint_sha256"],
            }
            for item in inner_infos
        ]
        if router_state.get("inner_models") != router_inner_models:
            raise RuntimeError(f"Nested router/checkpoint map differs for outer {outer}")

        outer_summary_path = p4.RESULTS / f"train_fold{outer}.json"
        outer_summary = json.loads(outer_summary_path.read_text())
        if (
            outer_summary.get("status") != "PASS"
            or int(outer_summary.get("fold", -1)) != outer
        ):
            raise RuntimeError(f"Existing outer-fold P4 model is invalid: fold {outer}")
        outer_score_hashes = outer_summary.get("oof_point_score_sha256", {})
        for row in test_outer.itertuples(index=False):
            score_name = str(row.series)
            score_path = p4.POINTS / "EGRv2" / f"{score_name}.npy"
            if (
                score_name not in outer_score_hashes
                or sha256_file(score_path) != outer_score_hashes[score_name]
            ):
                raise RuntimeError(
                    f"Existing outer-fold P4 score checksum mismatch: {score_name}"
                )
        router_manifests.append({
            "outer_fold": outer,
            "outer_train_series": int(len(train_outer)),
            "outer_test_series": int(len(test_outer)),
            "inner_models": inner_infos,
            "router_sha256": sha256_file(router_path),
            "router_fit_series": int(router_state["fit_series"]),
            "router_fit_groups": int(router_state["fit_groups"]),
            "router_state": router_state,
            "outer_base_model": {
                "source": "existing S5-P4 EGRv2_fold{k} checkpoint / point outputs",
                "checkpoint_sha256": outer_summary["checkpoint_sha256"],
                "oof_scores_used": int(len(test_outer)),
            },
            "existing_outer_model_summary_sha256": sha256_file(outer_summary_path),
            "existing_outer_model_training_config": outer_summary["epochs"],
        })

    recovery_audit = {
        "status": "RECOVERED_NESTED_SUMMARY_KEY_MISMATCH",
        "failure": "KeyError: expected PCW_x30_VUS_PR but evaluate_routed emitted the short column PCW_x30",
        "failure_stage": "post-OOF group-bootstrap summary; all five outer folds and all 20 inner fits had completed",
        "prior_a1_code_sha256": KNOWN_COMPLETED_OOF_RUN_SHA256,
        "pre_repair_nested_oof_sha256": pre_repair_sha,
        "preserved_pre_repair_oof_path": str(preserved_path),
        "preserved_pre_repair_oof_sha256": sha256_file(preserved_path),
        "outer_folds_completed": 5,
        "inner_models_completed": 20,
        "nested_oof_rows": 523,
        "recovery_retrained_models": False,
        "external_labels_read": False,
        "external_scores_or_metrics_read": False,
    }
    if recovery_audit_path.exists():
        if previous_recovery_audit != recovery_audit:
            raise RuntimeError("Existing nested recovery audit differs from validated inputs")
    else:
        write_json(recovery_audit_path, recovery_audit)

    nested = pd.read_csv(raw_oof_path)
    short_to_metric = {
        "EGRv2": "EGRv2_VUS_PR",
        "RAW_k3": "RAW_k3_VUS_PR",
        "RAW_x30": "RAW_x30_VUS_PR",
        "PCW_k3": "PCW_k3_VUS_PR",
        "PCW_x30": "PCW_x30_VUS_PR",
    }
    if set(short_to_metric).issubset(nested.columns):
        nested = nested.rename(columns=short_to_metric)
    required_columns = {
        "series", "group", "fold", "stratum", "split", "outer_fold",
        "R4_choice", "R4_probability_EGRv2", "R4_VUS_PR",
        *short_to_metric.values(),
    }
    if (
        not required_columns.issubset(nested.columns)
        or len(nested) != 523
        or nested.series.astype(str).nunique() != 523
        or set(nested.series.astype(str)) != set(index.series.astype(str))
    ):
        raise RuntimeError("Completed nested OOF table does not cover the frozen 523 DEV series")
    expected_metadata = index[
        ["series", "group", "fold", "stratum", "split"]
    ].copy()
    expected_metadata["series"] = expected_metadata.series.astype(str)
    nested["series"] = nested.series.astype(str)
    metadata_check = nested.merge(
        expected_metadata,
        on="series",
        suffixes=("_saved", "_expected"),
        validate="one_to_one",
    )
    for column in ("group", "fold", "stratum", "split"):
        if not metadata_check[f"{column}_saved"].astype(str).equals(
            metadata_check[f"{column}_expected"].astype(str)
        ):
            raise RuntimeError(f"Nested OOF metadata mismatch for {column}")
    if (
        not np.array_equal(
            nested.outer_fold.to_numpy(dtype=np.int64),
            nested.fold.to_numpy(dtype=np.int64),
        )
        or not nested.R4_choice.isin(("EGRv2", "PCW_k3")).all()
        or not np.isfinite(
            nested[
                ["R4_probability_EGRv2", *short_to_metric.values()]
            ].to_numpy(dtype=np.float64)
        ).all()
    ):
        raise RuntimeError("Completed nested OOF predictions/metrics are malformed")
    baseline = load_frozen_baseline_metrics()
    for column in short_to_metric.values():
        observed = nested.set_index("series")[column].sort_index().to_numpy(dtype=np.float64)
        expected = baseline[column].sort_index().to_numpy(dtype=np.float64)
        if not np.allclose(observed, expected, rtol=0, atol=1e-12):
            raise RuntimeError(f"Nested OOF baseline metric mismatch: {column}")
    selected_metric = np.where(
        nested.R4_choice.eq("EGRv2"),
        nested.EGRv2_VUS_PR,
        nested.PCW_k3_VUS_PR,
    )
    if not np.allclose(
        nested.R4_VUS_PR.to_numpy(dtype=np.float64),
        selected_metric.astype(np.float64),
        rtol=0,
        atol=1e-12,
    ):
        raise RuntimeError("Nested R4 metrics do not match their saved router choices")
    nested = nested.sort_values("series", kind="stable").reset_index(drop=True)
    nested.to_csv(raw_oof_path, index=False)

    original = pd.read_csv(p4.RESULTS / "R4_OOF_PER_SERIES_METRICS.csv")
    original = original.rename(columns={
        "R4_VUS_PR": "original_R4_VUS_PR",
        "PCW_x30_VUS_PR": "original_PCW_x30_VUS_PR",
    })
    compare = nested.merge(
        original[["series", "original_R4_VUS_PR", "original_PCW_x30_VUS_PR"]],
        on="series",
        validate="one_to_one",
    )
    bootstrap = group_bootstrap(nested, "R4_VUS_PR", "PCW_x30_VUS_PR")
    original_bootstrap = pd.read_csv(p4.RESULTS / "R4_GROUP_BOOTSTRAP.csv")
    result_rows = []
    for row in bootstrap.itertuples(index=False):
        prior = original_bootstrap.loc[
            original_bootstrap.stratum.eq(row.stratum)
        ].iloc[0]
        result_rows.append({
            **row._asdict(),
            "original_difference": float(prior.difference),
            "nested_minus_original": float(row.difference - prior.difference),
            "original_ci_low_2_5": float(prior.ci_low_2_5),
            "original_ci_high_97_5": float(prior.ci_high_97_5),
        })
    bootstrap_frame = pd.DataFrame(result_rows)
    bootstrap_frame.to_csv(output_dir / "nested_vs_original_group_bootstrap.csv", index=False)
    compare["per_series_R4_difference"] = (
        compare.R4_VUS_PR - compare.PCW_x30_VUS_PR
    )
    compare["original_per_series_difference"] = (
        compare.original_R4_VUS_PR - compare.original_PCW_x30_VUS_PR
    )
    compare["nested_minus_original_per_series_difference"] = (
        compare.per_series_R4_difference - compare.original_per_series_difference
    )
    bias_bootstrap = nested_bias_bootstrap(compare)
    bias_bootstrap.to_csv(output_dir / "nested_bias_bootstrap.csv", index=False)
    compare.to_csv(output_dir / "nested_vs_original_per_series.csv", index=False)
    summary = {
        "status": "PASS_DESCRIPTIVE_NESTED_CROSSFIT",
        "scope": "A1-1; DEV A+B only; descriptive; does not change the already-recorded go decision",
        "outer_folds": 5,
        "inner_folds_per_outer": 4,
        "base_inner_fit": "train on three original folds; score the fourth; repeat across the four non-outer folds",
        "outer_base_scores": "existing EGRv2 exclude-outer-fold predictions",
        "router": "21 P3 label-free features; StandardScaler + LogisticRegression(L2,C=1,balanced); source-group sample weight",
        "seed": 20261208,
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_seed": BOOT_SEED,
        "baseline_metrics_source": str(BASELINE_METRICS_PATH),
        "baseline_metrics_source_sha256": sha256_file(BASELINE_METRICS_PATH),
        "n_series": int(len(nested)),
        "n_source_groups": int(nested.group.nunique()),
        "nested_group_bootstrap": bootstrap_frame.to_dict("records"),
        "nested_minus_original_bias_bootstrap": bias_bootstrap.to_dict("records"),
        "outer_folds_manifest": router_manifests,
        "original_screen_decision_preserved": True,
        "summary_recovery_audit_path": str(recovery_audit_path),
        "summary_recovery_audit_sha256": sha256_file(recovery_audit_path),
        "pre_repair_nested_oof_sha256": pre_repair_sha,
        "external_labels_read": False,
        "external_scores_or_metrics_read": False,
        "artifacts_sha256": {
            path.name: sha256_file(path)
            for path in (
                raw_oof_path,
                output_dir / "nested_vs_original_group_bootstrap.csv",
                output_dir / "nested_bias_bootstrap.csv",
                output_dir / "nested_vs_original_per_series.csv",
            )
        },
    }
    write_json(output_dir / "nested_summary.json", summary)
    return summary


def run_old_transform(index: pd.DataFrame) -> dict:
    output_dir = A1_RESULTS / "old_transform"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("A1 old-transform output already exists; refusing a second analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    updated = prepare_old_transform(index)
    old_scores: dict[str, np.ndarray] = {}
    fold_infos = []
    for fold in range(1, 6):
        valid = updated[updated.fold.eq(fold)].copy()
        train = updated[updated.fold.ne(fold)].copy()
        scores, info = train_and_score_partition(
            index=updated,
            train_index=train,
            valid_index=valid,
            phase=f"old_transform/fold{fold}",
            seed=20261208,
            old_transform=True,
        )
        if set(old_scores) & set(scores):
            raise RuntimeError("Old-transform OOF folds overlap")
        old_scores.update(scores)
        fold_infos.append(info)

    metrics, features = metrics_and_features(updated, old_scores)
    predictions = apply_router_oof(features)
    routed = evaluate_routed(updated, metrics, features, predictions)
    if len(routed) != 523 or routed.series.nunique() != 523:
        raise RuntimeError("Old-transform R4 must cover exactly 523 DEV series")
    metrics.to_csv(output_dir / "old_transform_oof_metrics.csv", index=False)
    features.to_csv(output_dir / "old_transform_r4_oof_features.csv", index=False)
    predictions.to_csv(output_dir / "old_transform_r4_oof_predictions.csv", index=False)
    routed.to_csv(output_dir / "old_transform_r4_oof_metrics.csv", index=False)
    summary_rows = group_method_summary(
        routed,
        ("EGRv2_VUS_PR", "R4_VUS_PR", "RAW_k3_VUS_PR", "RAW_x30_VUS_PR", "PCW_k3_VUS_PR", "PCW_x30_VUS_PR"),
    )
    summary_rows.to_csv(output_dir / "old_transform_group_summary.csv", index=False)
    faithful = pd.read_csv(p4.RESULTS / "OOF_PER_SERIES_METRICS.csv")
    faithful_routed = pd.read_csv(p4.RESULTS / "R4_OOF_PER_SERIES_METRICS.csv")
    faithful = faithful[["series", "EGRv2_VUS_PR"]].merge(
        faithful_routed[["series", "R4_VUS_PR"]],
        on="series",
        validate="one_to_one",
    ).rename(columns={
        "EGRv2_VUS_PR": "faithful_EGRv2_VUS_PR",
        "R4_VUS_PR": "faithful_R4_VUS_PR",
    })
    ablation = routed.merge(faithful, on="series", validate="one_to_one")
    ablation_summary = group_method_summary(
        ablation,
        (
            "EGRv2_VUS_PR", "faithful_EGRv2_VUS_PR",
            "R4_VUS_PR", "faithful_R4_VUS_PR",
        ),
    )
    ablation_summary.to_csv(
        output_dir / "old_vs_faithful_group_summary.csv", index=False
    )
    bootstrap = pd.concat([
        group_bootstrap(routed, "R4_VUS_PR", "PCW_x30_VUS_PR"),
        group_bootstrap(
            routed.rename(columns={"EGRv2_VUS_PR": "EGRv2"}),
            "EGRv2",
            "PCW_x30_VUS_PR",
        ),
        group_bootstrap(
            ablation,
            "EGRv2_VUS_PR",
            "faithful_EGRv2_VUS_PR",
        ),
        group_bootstrap(
            ablation,
            "R4_VUS_PR",
            "faithful_R4_VUS_PR",
        ),
    ], ignore_index=True)
    bootstrap.to_csv(output_dir / "old_transform_group_bootstrap.csv", index=False)
    result = {
        "status": "PASS_DESCRIPTIVE_OLD_TRANSFORM_ABLATION",
        "scope": "Same 523 DEV A+B rows, same frozen folds, seed, 10 epochs, optimizer, targets, sampling and router; only novelty expert transform is P2 window/column rank-logit",
        "old_transform": "E21 grid y-max per window/column -> P2 per-series average-tie rank -> (rank+0.5)/n -> logit; repeated across the column's 16 points",
        "new_transform": "E21 float16 grid -> lab.readout -> per-series point min-max -> clip[1e-4,1-1e-4] -> logit",
        "folds": fold_infos,
        "n_series": int(len(routed)),
        "n_source_groups": int(routed.group.nunique()),
        "group_method_summary": summary_rows.to_dict("records"),
        "old_vs_faithful_group_summary": ablation_summary.to_dict("records"),
        "group_bootstrap_contrasts": bootstrap.to_dict("records"),
        "external_labels_read": False,
        "external_scores_or_metrics_read": False,
        "artifacts_sha256": {
            path.name: sha256_file(path)
            for path in (
                output_dir / "old_transform_oof_metrics.csv",
                output_dir / "old_transform_r4_oof_metrics.csv",
                output_dir / "old_transform_group_summary.csv",
                output_dir / "old_vs_faithful_group_summary.csv",
                output_dir / "old_transform_group_bootstrap.csv",
            )
        },
    }
    write_json(output_dir / "old_transform_summary.json", result)
    return result


def run_seed_oof(index: pd.DataFrame, seed: int) -> dict:
    output_dir = A1_RESULTS / f"seed_{seed}"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"A1 seed {seed} output already exists; refusing a second analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    scores: dict[str, np.ndarray] = {}
    fold_infos = []
    for fold in range(1, 6):
        train = index[index.fold.ne(fold)].copy()
        valid = index[index.fold.eq(fold)].copy()
        fold_scores, info = train_and_score_partition(
            index=index,
            train_index=train,
            valid_index=valid,
            phase=f"seed_{seed}/fold{fold}",
            seed=seed,
        )
        if set(scores) & set(fold_scores):
            raise RuntimeError(f"A1 seed {seed} OOF fold overlap")
        scores.update(fold_scores)
        fold_infos.append(info)
    if set(scores) != set(index.series.astype(str)):
        raise RuntimeError(f"A1 seed {seed} does not cover all 523 DEV series")
    metrics, features = metrics_and_features(index, scores)
    predictions = apply_router_oof(features)
    routed = evaluate_routed(index, metrics, features, predictions)
    metrics.to_csv(output_dir / "oof_metrics.csv", index=False)
    features.to_csv(output_dir / "r4_oof_features.csv", index=False)
    predictions.to_csv(output_dir / "r4_oof_predictions.csv", index=False)
    routed.to_csv(output_dir / "r4_oof_metrics.csv", index=False)
    groups = group_method_summary(
        routed,
        ("EGRv2_VUS_PR", "R4_VUS_PR", "RAW_k3_VUS_PR", "PCW_k3_VUS_PR", "PCW_x30_VUS_PR"),
    )
    groups.to_csv(output_dir / "group_summary.csv", index=False)
    bootstrap = pd.concat([
        group_bootstrap(routed, "R4_VUS_PR", "PCW_x30_VUS_PR"),
        group_bootstrap(
            routed.rename(columns={"R4_VUS_PR": "R4", "EGRv2_VUS_PR": "EGRv2"}),
            "R4",
            "EGRv2",
        ),
    ], ignore_index=True)
    bootstrap.to_csv(output_dir / "group_bootstrap.csv", index=False)
    result = {
        "status": "PASS_DESCRIPTIVE_SEED_RERUN",
        "scope": "same merged DEV A+B OOF pipeline and registered settings; only seed changed",
        "seed": int(seed),
        "folds": fold_infos,
        "n_series": int(len(routed)),
        "n_source_groups": int(routed.group.nunique()),
        "group_method_summary": groups.to_dict("records"),
        "group_bootstrap_contrasts": bootstrap.to_dict("records"),
        "external_labels_read": False,
        "external_scores_or_metrics_read": False,
    }
    write_json(output_dir / "seed_summary.json", result)
    return result


def run_fuse(index: pd.DataFrame) -> dict:
    output_dir = A1_RESULTS / "fuse"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError("A1 FUSE output already exists; refusing a second analysis")
    output_dir.mkdir(parents=True, exist_ok=True)
    original_routed = pd.read_csv(p4.RESULTS / "R4_OOF_PER_SERIES_METRICS.csv")
    frozen_metrics = load_frozen_baseline_metrics()
    rows = []
    for i, row in enumerate(index.itertuples(index=False), 1):
        name = str(row.series)
        egr = np.asarray(
            np.load(p4.POINTS / "EGRv2" / f"{name}.npy", mmap_mode="r"),
            dtype=np.float32,
        )
        pcwk3 = baseline_arms(row)["PCW_k3"]
        if len(egr) != sequence_length(row):
            raise RuntimeError(f"{name}: FUSE OOF score length mismatch")
        fuse = p4.p3.fixed_rank_fusion(egr, pcwk3).astype(np.float32)
        labels = read_dev_label(row)
        baseline_metrics = frozen_metrics.loc[name]
        rows.append({
            "series": name,
            "group": str(row.group),
            "stratum": str(row.stratum),
            "split": str(row.split),
            "EGRv2_VUS_PR": float(baseline_metrics["EGRv2_VUS_PR"]),
            "PCW_k3_VUS_PR": float(baseline_metrics["PCW_k3_VUS_PR"]),
            "FUSE_VUS_PR": float(p4.lab.vus_pr(fuse, labels, sw=100)),
        })
        if i % 100 == 0 or i == len(index):
            print(f"A1 FUSE OOF metrics {i}/{len(index)}", flush=True)
    frame = pd.DataFrame(rows)
    frame = frame.merge(
        original_routed[["series", "R4_VUS_PR", "PCW_x30_VUS_PR"]],
        on="series", validate="one_to_one",
    )
    frame.to_csv(output_dir / "fuse_oof_per_series.csv", index=False)
    methods = group_method_summary(
        frame,
        ("EGRv2_VUS_PR", "R4_VUS_PR", "FUSE_VUS_PR", "PCW_k3_VUS_PR", "PCW_x30_VUS_PR"),
    )
    methods.to_csv(output_dir / "fuse_group_summary.csv", index=False)
    contrasts = pd.concat([
        group_bootstrap(frame, "R4_VUS_PR", "FUSE_VUS_PR"),
        group_bootstrap(frame, "EGRv2_VUS_PR", "FUSE_VUS_PR"),
        group_bootstrap(frame, "FUSE_VUS_PR", "PCW_x30_VUS_PR"),
    ], ignore_index=True)
    contrasts.to_csv(output_dir / "fuse_group_bootstrap.csv", index=False)
    summary = {
        "status": "PASS_DESCRIPTIVE_FUSE",
        "scope": "merged DEV A+B OOF; post hoc A1-4 fixed fusion; no gate/threshold fitted",
        "definition": "within-sequence percentile rank ((average_rank-1)/(n-1), n=1 maps to 0) of EGR-v2 and PCW_k3; arithmetic mean 0.5/0.5",
        "n_series": int(len(frame)),
        "n_source_groups": int(frame.group.nunique()),
        "baseline_metrics_source": str(BASELINE_METRICS_PATH),
        "baseline_metrics_source_sha256": sha256_file(BASELINE_METRICS_PATH),
        "group_method_summary": methods.to_dict("records"),
        "group_bootstrap_contrasts": contrasts.to_dict("records"),
        "external_labels_read": False,
        "external_scores_or_metrics_read": False,
    }
    write_json(output_dir / "fuse_summary.json", summary)
    return summary


def run_descriptive_dev() -> dict:
    require_gpu()
    index = p4.require_prepared()
    require_dev_scope(index)
    if json.loads((p4.RESULTS / "decision.json").read_text()).get("status") != "PASS_DEV_SCREEN":
        raise RuntimeError("A1 descriptive extension requires the already-recorded PASS screen")
    marker = A1_RESULTS / "a1_dev_started.json"
    if marker.exists() or (A1_RESULTS / "a1_dev_summary.json").exists():
        raise RuntimeError("A1 DEV analysis already started; refusing a second execution")
    A1_RESULTS.mkdir(parents=True, exist_ok=True)
    write_json(marker, {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "DEV A+B only; A1 descriptive analyses; no external labels, scores or metrics",
        "decision_sha256": sha256_file(p4.RESULTS / "decision.json"),
        "preregistration_commit": "4619a73f365fae14d6d3dedfe6b8c0b884735d2c",
        "p4_code_sha256": sha256_file(Path(p4.__file__)),
        "a1_code_sha256": sha256_file(Path(__file__)),
        "labels_source": "prepared DEV-only P4 labels",
        "settings_changed": False,
    })
    summaries = {}
    summaries["label_free_diagnostics"] = run_label_free_diagnostics(index)
    summaries["nested"] = run_nested(index)
    summaries["old_transform"] = run_old_transform(index)
    summaries["seed_20261209"] = run_seed_oof(index, 20261209)
    summaries["seed_20261210"] = run_seed_oof(index, 20261210)
    summaries["fuse"] = run_fuse(index)
    result = {
        "status": "PASS_A1_1_DESCRIPTIVE_DEV",
        "scope": "DEV A+B, already exposed; does not modify the historical screen decision",
        "decision_sha256": sha256_file(p4.RESULTS / "decision.json"),
        "original_decision_status": "PASS_DEV_SCREEN",
        "analyses": summaries,
        "external_labels_read": False,
        "external_scores_or_metrics_read": False,
        "existing_settings_changed": False,
        "code_sha256": sha256_file(Path(__file__)),
        "frozen_baseline_metric_source": str(BASELINE_METRICS_PATH),
        "frozen_baseline_metric_source_sha256": sha256_file(BASELINE_METRICS_PATH),
    }
    write_json(A1_RESULTS / "a1_dev_summary.json", result)
    print(json.dumps({
        "status": result["status"],
        "nested": summaries["nested"]["nested_group_bootstrap"],
        "label_free_diagnostics": summaries["label_free_diagnostics"]["status"],
        "old_transform_status": summaries["old_transform"]["status"],
        "seed_20261209_status": summaries["seed_20261209"]["status"],
        "seed_20261210_status": summaries["seed_20261210"]["status"],
        "fuse_status": summaries["fuse"]["status"],
        "external_labels_read": False,
    }, indent=2), flush=True)
    return result


def resume_descriptive_dev() -> dict:
    """Continue the one interrupted DEV run after validating its known hotfix state."""
    require_gpu()
    index = p4.require_prepared()
    require_dev_scope(index)
    marker_path = A1_RESULTS / "a1_dev_started.json"
    if not marker_path.is_file() or (A1_RESULTS / "a1_dev_summary.json").exists():
        raise RuntimeError("No resumable interrupted A1 DEV run is present")
    marker = json.loads(marker_path.read_text())
    decision_path = p4.RESULTS / "decision.json"
    if (
        marker.get("a1_code_sha256") != KNOWN_PRE_FIX_A1_SHA256
        or marker.get("p4_code_sha256") != sha256_file(Path(p4.__file__))
        or marker.get("decision_sha256") != sha256_file(decision_path)
        or marker.get("labels_source") != "prepared DEV-only P4 labels"
        or marker.get("settings_changed") is not False
        or json.loads(decision_path.read_text()).get("status") != "PASS_DEV_SCREEN"
    ):
        raise RuntimeError("Interrupted A1 marker does not match the verified hotfix run")
    diagnostic_path = A1_RESULTS / "label_free_expert_diagnostics.json"
    diagnostic_csv = A1_RESULTS / "label_free_expert_diagnostics.csv"
    if not diagnostic_path.is_file() or not diagnostic_csv.is_file():
        raise RuntimeError("Interrupted A1 run lacks completed label-free diagnostics")
    diagnostic = json.loads(diagnostic_path.read_text())
    if (
        diagnostic.get("status") != "PASS_LABEL_FREE_EXPERT_DIAGNOSTICS"
        or diagnostic.get("dev_labels_read") is not False
        or diagnostic.get("external_labels_read") is not False
        or diagnostic.get("external_metrics_computed") is not False
        or diagnostic.get("artifact_sha256") != sha256_file(diagnostic_csv)
    ):
        raise RuntimeError("Interrupted A1 label-free diagnostic artifacts failed validation")

    summaries = {"label_free_diagnostics": diagnostic}
    summaries["nested"] = run_nested(
        index,
        resume=True,
        expected_checkpoint_code_sha256={
            KNOWN_PRE_FIX_A1_SHA256,
            sha256_file(Path(__file__)),
        },
    )
    summaries["old_transform"] = run_old_transform(index)
    summaries["seed_20261209"] = run_seed_oof(index, 20261209)
    summaries["seed_20261210"] = run_seed_oof(index, 20261210)
    summaries["fuse"] = run_fuse(index)
    result = {
        "status": "PASS_A1_1_DESCRIPTIVE_DEV",
        "scope": "DEV A+B, already exposed; does not modify the historical screen decision",
        "decision_sha256": sha256_file(decision_path),
        "original_decision_status": "PASS_DEV_SCREEN",
        "analyses": summaries,
        "external_labels_read": False,
        "external_scores_or_metrics_read": False,
        "existing_settings_changed": False,
        "resumed_after_validated_nested_checkpoint_reuse": True,
        "code_sha256": sha256_file(Path(__file__)),
        "frozen_baseline_metric_source": str(BASELINE_METRICS_PATH),
        "frozen_baseline_metric_source_sha256": sha256_file(BASELINE_METRICS_PATH),
    }
    write_json(A1_RESULTS / "a1_dev_summary.json", result)
    print(json.dumps({
        "status": result["status"],
        "nested": summaries["nested"]["nested_group_bootstrap"],
        "label_free_diagnostics": summaries["label_free_diagnostics"]["status"],
        "old_transform_status": summaries["old_transform"]["status"],
        "seed_20261209_status": summaries["seed_20261209"]["status"],
        "seed_20261210_status": summaries["seed_20261210"]["status"],
        "fuse_status": summaries["fuse"]["status"],
        "external_labels_read": False,
    }, indent=2), flush=True)
    return result


def resume_descriptive_dev_postprocess() -> dict:
    """Resume from a completed nested OOF table after a summary-column mismatch."""
    require_gpu()
    index = p4.require_prepared()
    require_dev_scope(index)
    marker_path = A1_RESULTS / "a1_dev_started.json"
    summary_path = A1_RESULTS / "a1_dev_summary.json"
    if not marker_path.is_file() or summary_path.exists():
        raise RuntimeError("No interrupted A1 DEV run is available for postprocess recovery")
    marker = json.loads(marker_path.read_text())
    decision_path = p4.RESULTS / "decision.json"
    if (
        marker.get("a1_code_sha256") != KNOWN_PRE_FIX_A1_SHA256
        or marker.get("p4_code_sha256") != sha256_file(Path(p4.__file__))
        or marker.get("decision_sha256") != sha256_file(decision_path)
        or marker.get("labels_source") != "prepared DEV-only P4 labels"
        or marker.get("settings_changed") is not False
        or json.loads(decision_path.read_text()).get("status") != "PASS_DEV_SCREEN"
    ):
        raise RuntimeError("Interrupted A1 marker does not match the frozen DEV run")
    diagnostic_path = A1_RESULTS / "label_free_expert_diagnostics.json"
    diagnostic_csv = A1_RESULTS / "label_free_expert_diagnostics.csv"
    diagnostic = json.loads(diagnostic_path.read_text())
    if (
        diagnostic.get("status") != "PASS_LABEL_FREE_EXPERT_DIAGNOSTICS"
        or diagnostic.get("dev_labels_read") is not False
        or diagnostic.get("external_labels_read") is not False
        or diagnostic.get("external_metrics_computed") is not False
        or diagnostic.get("artifact_sha256") != sha256_file(diagnostic_csv)
    ):
        raise RuntimeError("A1 label-free diagnostics failed recovery validation")
    nested_oof_path = A1_RESULTS / "nested/nested_oof_per_series.csv"
    if not nested_oof_path.is_file() or nested_oof_path.stat().st_size == 0:
        raise RuntimeError("Completed nested OOF table is missing")
    for name in ("old_transform", "seed_20261209", "seed_20261210", "fuse"):
        path = A1_RESULTS / name
        if path.exists() and any(path.iterdir()):
            raise RuntimeError(f"A1 {name} analysis already has outputs; inspect before recovery")

    nested = finalize_nested_from_completed_oof(index)
    nested_recovery_audit = json.loads(
        (A1_RESULTS / "nested/nested_summary_recovery_audit.json").read_text()
    )
    summaries = {
        "label_free_diagnostics": diagnostic,
        "nested": nested,
        "old_transform": run_old_transform(index),
        "seed_20261209": run_seed_oof(index, 20261209),
        "seed_20261210": run_seed_oof(index, 20261210),
        "fuse": run_fuse(index),
    }
    result = {
        "status": "PASS_A1_1_DESCRIPTIVE_DEV",
        "scope": "DEV A+B, already exposed; does not modify the historical screen decision",
        "decision_sha256": sha256_file(decision_path),
        "original_decision_status": "PASS_DEV_SCREEN",
        "analyses": summaries,
        "external_labels_read": False,
        "external_scores_or_metrics_read": False,
        "existing_settings_changed": False,
        "resumed_after_completed_nested_oof_recovery": True,
        "nested_summary_recovery_audit_path": str(
            A1_RESULTS / "nested/nested_summary_recovery_audit.json"
        ),
        "nested_summary_recovery_audit_sha256": sha256_file(
            A1_RESULTS / "nested/nested_summary_recovery_audit.json"
        ),
        "nested_pre_repair_oof_sha256": nested_recovery_audit[
            "pre_repair_nested_oof_sha256"
        ],
        "code_sha256": sha256_file(Path(__file__)),
        "frozen_baseline_metric_source": str(BASELINE_METRICS_PATH),
        "frozen_baseline_metric_source_sha256": sha256_file(BASELINE_METRICS_PATH),
    }
    write_json(summary_path, result)
    print(json.dumps({
        "status": result["status"],
        "nested": nested["nested_group_bootstrap"],
        "nested_recovery": result["nested_summary_recovery_audit_sha256"],
        "label_free_diagnostics": diagnostic["status"],
        "old_transform_status": summaries["old_transform"]["status"],
        "seed_20261209_status": summaries["seed_20261209"]["status"],
        "seed_20261210_status": summaries["seed_20261210"]["status"],
        "fuse_status": summaries["fuse"]["status"],
        "external_labels_read": False,
    }, indent=2), flush=True)
    return result


def train_full_egr() -> dict:
    require_gpu()
    index = p4.require_prepared()
    require_dev_scope(index)
    decision = json.loads((p4.RESULTS / "decision.json").read_text())
    if decision.get("status") != "PASS_DEV_SCREEN":
        raise RuntimeError("Final EGR-v2 fit is blocked by the recorded DEV decision")
    if not (A1_RESULTS / "a1_dev_summary.json").is_file():
        raise RuntimeError("Complete A1-1 descriptive analyses before the final full-data fit")
    checkpoint = A1_CHECKPOINTS / "EGRv2_all523_seed20261208.pt"
    summary_path = A1_RESULTS / "EGRv2_all523_training.json"
    if checkpoint.exists() or summary_path.exists():
        raise RuntimeError("Final all-523 EGR-v2 fit already exists; refusing another fit")
    p4.SEED = 20261208
    model, training = p4.train_model(index, fold=None, epochs=10)
    atomic_torch_save(checkpoint, {
        "state_dict": model.cpu().state_dict(),
        "training": training,
        "scope": "all 523 registered DEV A+B rows",
        "seed": 20261208,
        "p4_code_sha256": sha256_file(Path(p4.__file__)),
        "a1_code_sha256": sha256_file(Path(__file__)),
    })
    result = {
        "status": "PASS_FINAL_EGRV2_FIT",
        "scope": "all 523 DEV A+B series / 391 source groups; one fit only",
        "seed": 20261208,
        "epochs": 10,
        "training": training,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "p4_code_sha256": sha256_file(Path(p4.__file__)),
        "a1_code_sha256": sha256_file(Path(__file__)),
        "external_labels_read": False,
        "external_metrics_computed": False,
    }
    write_json(summary_path, result)
    print(json.dumps({
        "status": result["status"],
        "checkpoint_sha256": result["checkpoint_sha256"],
        "training_gpu_seconds": training["training_gpu_seconds"],
        "external_labels_read": False,
    }, indent=2), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "phase",
        choices=(
            "descriptive-dev",
            "resume-descriptive-dev",
            "resume-postprocess-dev",
            "full-egr",
        ),
    )
    args = parser.parse_args()
    if args.phase == "descriptive-dev":
        run_descriptive_dev()
    elif args.phase == "resume-descriptive-dev":
        resume_descriptive_dev()
    elif args.phase == "resume-postprocess-dev":
        resume_descriptive_dev_postprocess()
    else:
        train_full_egr()


if __name__ == "__main__":
    main()
