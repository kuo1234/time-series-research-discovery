#!/usr/bin/env python3
"""CPU-only, fixed-sample point-metric audit for existing Yahoo A3 and NAB realAdExchange scores."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import mm_common as mc

RUN = pathlib.Path.home() / "vlm4ts_phase_r"
OUT = pathlib.Path.home() / "tsad_next_round_20261113/real_baselines"
W, STEP = 240, 60
MEDIAN_WINDOW = 7
GROUPS = {"NABDEV_realAdExchange": "realAdExchange", "A3": "YAHOOA3"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def selected() -> dict[str, list[str]]:
    index = RUN / "VLM4TS/data/raw/datasets_multivariate.csv"
    with index.open(newline="") as f:
        datasets = {row[0].strip(): list(ast.literal_eval(row[1])) for row in csv.reader(f)}
    # File order is fixed before metrics are read: sorted lexical names, first five.
    return {dataset: sorted(datasets[dataset])[:5] for dataset in GROUPS.values()}


def load_labels(data_dir: pathlib.Path, series: str, anomalies: dict) -> tuple[np.ndarray, dict]:
    frame = pd.read_csv(data_dir / f"{series}.csv")
    if not {"timestamp", "value"}.issubset(frame.columns):
        raise ValueError(f"Unexpected series schema for {series}: {list(frame.columns)}")
    timestamps = frame["timestamp"].tolist()
    if timestamps != sorted(timestamps):
        raise ValueError(f"timestamps not monotonic for {series}")
    labels = np.zeros(len(frame), dtype=np.uint8)
    events = anomalies.get(series)
    if events is None:
        raise ValueError(f"No anomaly interval entry for {series}")
    intervals = []
    for start, end in events:
        a = int(np.searchsorted(timestamps, start, side="left"))
        b = int(np.searchsorted(timestamps, end, side="right") - 1)
        if a < len(timestamps) and b >= 0 and a <= b:
            labels[a:b + 1] = 1
            intervals.append([a, b])
    contract = {
        "source": "VLM4TS/data/raw/anomalies.csv events JSON; same searchsorted inclusive endpoint mapping as g1_pilot_metrics.labels",
        "timestamp_column": "timestamp",
        "series_length": int(len(frame)),
        "events_source_count": len(events),
        "mapped_event_intervals_inclusive": intervals,
        "positive_label_count": int(labels.sum()),
        "first_timestamp": str(timestamps[0]) if timestamps else None,
        "last_timestamp": str(timestamps[-1]) if timestamps else None,
        "data_csv_sha256": sha256_file(data_dir / f"{series}.csv"),
    }
    return labels, contract


def aligned_vit(z: np.ndarray, T: int, series: str, arm: str) -> tuple[np.ndarray, dict]:
    """Apply the sealed E-confirm align_anomaly_vector interpolation/extrapolation contract."""
    n = int((T - W) / STEP) + 1
    covered = W + (n - 1) * STEP
    if T < W:
        raise ValueError(f"Series shorter than window: {series}: T={T}")
    if z.ndim != 1 or len(z) != covered:
        raise ValueError(f"Unexpected ViT score shape for {series}/{arm}: {z.shape} expected covered span ({covered},)")
    # Exact equivalent of VLM4TS/src/evaluation/evaluation_utils.py:align_anomaly_vector.
    interp = np.interp(np.linspace(0, len(z) - 1, covered), np.arange(len(z)), z)
    if covered < T:
        slope = interp[-1] - interp[-2] if covered > 1 else 0.0
        aligned = np.concatenate([interp, interp[-1] + slope * np.arange(1, T - covered + 1)])
    else:
        aligned = interp[:T]
    return aligned.astype(float), {"source_length": len(z), "window_size": W, "step_size": STEP,
                                   "n_windows": n, "covered_length": covered, "output_length": T,
                                   "extrapolated_tail_points": T - covered,
                                   "alignment": "exact equivalent of repository align_anomaly_vector: interpolate stitched vector to covered span, extrapolate tail with final local slope or truncate"}


def metric_rows(group: str, dataset: str, series: str, labels: np.ndarray, signals: dict[str, np.ndarray],
                source_meta: dict, label_meta: dict, elapsed: float, covered: int) -> tuple[list[dict], list[dict]]:
    if not labels.any() or labels.all():
        raise ValueError(f"AUROC/AP undefined for degenerate labels {series}")
    rows, hashes = [], []
    for method, score in signals.items():
        if score.ndim != 1 or len(score) != len(labels) or not np.isfinite(score).all():
            raise ValueError(f"Score shape/finite check failed for {series}/{method}: {score.shape}")
        rows.append({"group": group, "dataset": dataset, "series": series, "method": method,
                     "T": len(labels), "positive_points": int(labels.sum()),
                     "AP_point": float(average_precision_score(labels, score)),
                     "AUROC_point": float(roc_auc_score(labels, score)),
                     "covered_points": int(covered), "AP_covered_only": float(average_precision_score(labels[:covered], score[:covered])),
                     "AUROC_covered_only": float(roc_auc_score(labels[:covered], score[:covered])),
                     "runtime_series_seconds": elapsed})
        hashes.append({"group": group, "dataset": dataset, "series": series, "method": method,
                       "aligned_score_sha256": sha256_bytes(np.ascontiguousarray(score, dtype="<f8").tobytes()),
                       **source_meta[method], "label_contract": label_meta})
    return rows, hashes


def main() -> None:
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    chosen = selected()
    data_dir = RUN / "VLM4TS/data/raw"
    data_index = data_dir / "datasets_multivariate.csv"
    anomalies_path = data_dir / "anomalies.csv"
    anomalies_df = pd.read_csv(anomalies_path)
    anomalies = dict(zip(anomalies_df["signal"], anomalies_df["events"].apply(json.loads)))
    manifest = json.loads((RUN / "p11ma_20261109/score/scores_manifest.json").read_text())
    vit_root = RUN / "e_align_20261027/scores"
    oewk_root = RUN / "p11ma_20261109/score/scores"
    vit_sources = {"A3": vit_root / "A3_w240", "NABDEV_realAdExchange": vit_root / "NAB_w240"}
    oewk_sources = {"A3": oewk_root / "A3", "NABDEV_realAdExchange": oewk_root / "NAB_AdEx"}
    rows, hashes, selection_rows = [], [], []
    series_times = {}
    for out_group, dataset in GROUPS.items():
        for series in chosen[dataset]:
            tic = time.perf_counter()
            labels, label_meta = load_labels(data_dir, series, anomalies)
            vit_file = vit_sources[out_group] / f"{series}.npz"
            oewk_file = oewk_sources[out_group] / f"{series}.npz"
            if not vit_file.exists() or not oewk_file.exists():
                raise FileNotFoundError(f"Missing score files: {vit_file} / {oewk_file}")
            vit_z = np.load(vit_file)
            if not {"ORIG", "FIXED"}.issubset(vit_z.files):
                raise ValueError(f"Missing ORIG/FIXED in {vit_file}: {vit_z.files}")
            signals, srcmeta = {}, {}
            for arm in ("ORIG", "FIXED"):
                score, align = aligned_vit(np.asarray(vit_z[arm]), len(labels), series, arm)
                signals[arm] = score
                srcmeta[arm] = {"source_path": str(vit_file), "source_file_sha256": sha256_file(vit_file),
                                "source_array_key": arm, "source_array_sha256": sha256_bytes(np.ascontiguousarray(vit_z[arm], dtype="<f8").tobytes()),
                                "alignment_check": align}
            oewk_z = np.load(oewk_file)
            if "AP_k3_ovl" not in oewk_z.files:
                raise ValueError(f"OEWK AP_k3_ovl missing in {oewk_file}: {oewk_z.files}")
            n = int((len(labels) - W) / STEP) + 1
            covered = W + (n - 1) * STEP
            for key in oewk_z.files:
                arr = np.asarray(oewk_z[key], dtype=float)
                if arr.ndim != 1 or len(arr) != covered:
                    raise ValueError(f"OEWK source shape mismatch {series}/{key}: {arr.shape} vs covered={covered}")
            oewk_raw = np.asarray(oewk_z["AP_k3_ovl"], dtype=float)
            oewk_interp = np.interp(np.linspace(0, len(oewk_raw) - 1, covered), np.arange(len(oewk_raw)), oewk_raw)
            if covered < len(labels):
                slope = oewk_interp[-1] - oewk_interp[-2] if covered > 1 else 0.0
                oewk_aligned = np.concatenate([oewk_interp, oewk_interp[-1] + slope * np.arange(1, len(labels) - covered + 1)])
            else:
                oewk_aligned = oewk_interp[:len(labels)]
            signals["OEWK_AP_k3_ovl"] = oewk_aligned.astype(float)
            srcmeta["OEWK_AP_k3_ovl"] = {"source_path": str(oewk_file), "source_file_sha256": sha256_file(oewk_file),
                                          "source_array_key": "AP_k3_ovl",
                                          "source_array_sha256": sha256_bytes(np.ascontiguousarray(oewk_raw, dtype="<f8").tobytes()),
                                          "alignment_check": {"source_length": len(oewk_raw), "window_size": W, "step_size": STEP,
                                                              "n_windows": n, "covered_length": covered, "output_length": len(labels),
                                                              "extrapolated_tail_points": len(labels) - covered,
                                                              "alignment": "existing per-time-point score aligned by repository align_anomaly_vector interpolation/extrapolation contract"}}
            x = pd.read_csv(data_dir / f"{series}.csv")["value"].to_numpy(dtype=float)
            if len(x) != len(labels):
                raise ValueError(f"series value/label length mismatch for {series}")
            diff = np.r_[0.0, np.abs(np.diff(x))]
            rolling_med = pd.Series(x).rolling(window=MEDIAN_WINDOW, min_periods=1, center=False).median().to_numpy()
            residual = np.abs(x - rolling_med)
            period, acf_height = mc.period_estimate(x)
            period_fallback = period is None
            lag = max(1, int(round(period))) if period is not None else 1
            seasonal_diff = np.zeros(len(x), dtype=float)
            if lag < len(x):
                seasonal_diff[lag:] = np.abs(x[lag:] - x[:-lag])
            signals["DIFF_abs_first_difference"] = diff
            signals[f"rolling_median_residual_abs_trailing_w{MEDIAN_WINDOW}"] = residual
            signals["seasonal_lag_abs_difference"] = seasonal_diff
            for method in signals.keys() - srcmeta.keys():
                srcmeta[method] = {"source_path": str(data_dir / f"{series}.csv"),
                                   "source_file_sha256": label_meta["data_csv_sha256"], "source_array_key": "value",
                                   "source_array_sha256": sha256_bytes(np.ascontiguousarray(signals[method], dtype="<f8").tobytes()),
                                   "alignment_check": {"source_length": len(x), "output_length": len(labels), "alignment": "same row index as timestamp labels"},
                                   "baseline_definition": "absolute first difference; first score fixed to 0" if method.startswith("DIFF") else f"absolute residual from causal trailing rolling median, window={MEDIAN_WINDOW}, min_periods=1"}
                if method == "seasonal_lag_abs_difference":
                    srcmeta[method]["baseline_definition"] = "abs(x[t]-x[t-lag]); zero prefix before lag; lag is rounded label-free mm_common.period_estimate(x); deterministic lag=1 fallback if estimator returns None"
                    srcmeta[method]["period_estimate"] = period
                    srcmeta[method]["acf_height"] = acf_height
                    srcmeta[method]["period_fallback_to_lag1"] = period_fallback
                    srcmeta[method]["lag_used"] = lag
            elapsed = time.perf_counter() - tic
            covered = W + (int((len(labels) - W) / STEP)) * STEP
            r, h = metric_rows(out_group, dataset, series, labels, signals, srcmeta, label_meta, elapsed, covered)
            rows.extend(r); hashes.extend(h); series_times[f"{out_group}/{series}"] = elapsed
            array_dir = OUT / "aligned_arrays"
            array_dir.mkdir(exist_ok=True)
            np.savez_compressed(array_dir / f"{out_group}__{series}.npz", labels=labels, **signals,
                                coverage=np.asarray([covered], dtype=np.int64))
            selection_rows.append({"group": out_group, "dataset": dataset, "series": series, "selection_rule": "first five available files after Python lexical sort of dataset index; selection before score inspection"})
    per = pd.DataFrame(rows)
    per.to_csv(OUT / "per_series_point_metrics.csv", index=False, float_format="%.10g")
    pd.DataFrame(hashes).to_json(OUT / "score_hashes_and_alignment.json", orient="records", indent=2)
    pd.DataFrame(selection_rows).to_csv(OUT / "selection.csv", index=False)
    summary = (per.groupby(["group", "dataset", "method"], sort=True)
               .agg(n_series=("series", "nunique"), macro_AP_point=("AP_point", "mean"),
                    macro_AUROC_point=("AUROC_point", "mean"), series_AP_sd=("AP_point", "std"),
                    series_AUROC_sd=("AUROC_point", "std"), macro_AP_covered_only=("AP_covered_only", "mean"),
                    macro_AUROC_covered_only=("AUROC_covered_only", "mean"),
                    series_AP_covered_sd=("AP_covered_only", "std"), series_AUROC_covered_sd=("AUROC_covered_only", "std"),
                    runtime_seconds=("runtime_series_seconds", "sum"))
               .reset_index())
    summary.to_csv(OUT / "macro_by_group.csv", index=False, float_format="%.10g")
    metadata = {
        "purpose": "Descriptive pointwise re-evaluation of existing real-data scores; no new method or independent confirmation claim.",
        "selection": chosen,
        "group_mapping": GROUPS,
        "labels": {"path": str(anomalies_path), "sha256": sha256_file(anomalies_path),
                   "contract": "events parsed as JSON; timestamp interval start/end located with left/right searchsorted; both endpoints inclusive, matching g1_pilot_metrics.labels"},
        "reference_contract_sources": {
            str(p): sha256_file(p) for p in [
                RUN / "e_confirm_scripts/ec_metrics.py",
                RUN / "e_confirm_scripts/ec_sets.py",
                RUN / "e_confirm_scripts/g1_pilot_metrics.py",
                RUN / "VLM4TS/src/evaluation/evaluation_utils.py",
            ]
        },
        "dataset_index_sha256": sha256_file(data_index),
        "OEWK": {"path": str(RUN / "p11ma_20261109/score"), "method_used": "existing AP_k3_ovl score", "source_manifest_entry": "source=MM2 for the selected A3 and NAB_AdEx series", "manifest_sha256": sha256_file(RUN / "p11ma_20261109/score/scores_manifest.json"), "gate_json_sha256": sha256_file(RUN / "p11ma_20261109/score/gate.json")},
        "ViT": {"path": str(RUN / "e_align_20261027/scores"), "arrays": ["ORIG", "FIXED"], "window": W, "step": STEP},
        "metrics": {"AP_point": "sklearn average_precision_score on point labels and raw score", "AUROC_point": "sklearn roc_auc_score on point labels and raw score"},
        "baselines": {"DIFF_abs_first_difference": "abs(x[t]-x[t-1]); score[0]=0", f"rolling_median_residual_abs_trailing_w{MEDIAN_WINDOW}": f"abs(x - trailing rolling median), window={MEDIAN_WINDOW}, min_periods=1, no centered/future samples"},
        "seasonal_lag_baseline": {"score": "abs(x[t]-x[t-lag]) with zero prefix", "lag_source": "mm_common.period_estimate(x), label-free ACF estimator on detrended min-max series", "lag_rule": "round estimate to integer, lower-bounded at 1; deterministic lag 1 fallback when estimate is None", "source_path": str(pathlib.Path(__file__).with_name("mm_common.py")), "source_sha256": sha256_file(pathlib.Path(__file__).with_name("mm_common.py"))},
        "runtime": {"total_seconds_including_io_and_metrics": time.perf_counter() - started, "per_series_seconds": series_times,
                    "interpretation": "audit IO and CPU metric/baseline computation only; not ViT or OEWK detector inference cost"},
        "python": sys.version,
        "scope": "A3 and NABDEV/realAdExchange only; no artificial NAB; macro means over n=5 series/group, not point-pooled; descriptive and selection-limited.",
    }
    (OUT / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(summary.to_string(index=False))
    print(json.dumps(metadata["runtime"], indent=2))


if __name__ == "__main__":
    main()
