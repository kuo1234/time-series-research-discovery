#!/usr/bin/env python3
"""Official metrics, group-level paired bootstrap, waveform diagnostics for S4_ADAPT."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

BOOT_SEED = 202712060202
BOOT_DRAWS = 10_000
W, STEP = 240, 60


def output_key(series_id: str) -> str:
    return hashlib.sha256(series_id.encode()).hexdigest()[:24]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def event_intervals(label: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.r_[False, np.asarray(label, bool), False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def robust_scale(x: np.ndarray) -> float:
    med = np.median(x)
    return float(1.4826 * np.median(np.abs(x - med)) + 1e-12)


def dominant_period(x: np.ndarray) -> float:
    a = np.asarray(x, dtype=np.float64)
    if len(a) < 32 or not np.isfinite(a).all() or np.std(a) < 1e-12:
        return float("nan")
    a = a - np.mean(a)
    p = np.abs(np.fft.rfft(a * np.hanning(len(a)))) ** 2
    if len(p) <= 2:
        return float("nan")
    p[0] = 0.0
    ix = int(np.argmax(p[1:]) + 1)
    return float(len(a) / ix)


def event_shape_features(x: np.ndarray, label: np.ndarray, train_end: int) -> dict:
    """Aggregate label-guided morphology features; never exports event coordinates."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(label, dtype=bool)
    intervals = event_intervals(y)
    cut = max(1, min(int(train_end), len(x)))
    normal = x[:cut]
    base_med = float(np.median(normal))
    base_scale = robust_scale(normal)
    base_std = float(np.std(normal)) + 1e-12
    base_diff = float(np.median(np.abs(np.diff(normal)))) + 1e-12 if len(normal) > 1 else 1e-12
    mean_offsets, std_ratios, diff_ratios, peak_zs, period_ratios = [], [], [], [], []
    for a, b in intervals:
        ev = x[a:b]
        if not len(ev):
            continue
        mean_offsets.append(float((np.mean(ev) - base_med) / base_scale))
        std_ratios.append(float((np.std(ev) + 1e-12) / base_std))
        peak_zs.append(float(np.max(np.abs(ev - base_med)) / base_scale))
        if len(ev) > 1:
            diff_ratios.append(float((np.median(np.abs(np.diff(ev))) + 1e-12) / base_diff))
        L = len(ev)
        p_event = dominant_period(ev)
        if L >= 32 and p_event == p_event:
            # Find the closest all-normal window of equal length, preferring a
            # prior/adjacent segment, without assuming a particular period.
            if L <= len(x):
                counts = np.r_[0, np.cumsum(y.astype(np.int64))]
                starts = np.arange(0, len(x) - L + 1)
                valid = starts[(counts[starts + L] - counts[starts]) == 0]
                if len(valid):
                    nearest = int(valid[np.argmin(np.abs(valid + L / 2 - (a + b) / 2))])
                    p_normal = dominant_period(x[nearest:nearest + L])
                    if p_normal == p_normal and p_normal > 0:
                        period_ratios.append(float(p_event / p_normal))
    max_offset = max((abs(v) for v in mean_offsets), default=float("nan"))
    max_peak = max(peak_zs, default=float("nan"))
    median_std_ratio = float(np.median(std_ratios)) if std_ratios else float("nan")
    median_diff_ratio = float(np.median(diff_ratios)) if diff_ratios else float("nan")
    median_period_ratio = float(np.median(period_ratios)) if period_ratios else float("nan")
    tags = []
    if max_offset == max_offset and max_offset >= 1.5:
        tags.append("level/mean shift candidate")
    if median_std_ratio == median_std_ratio and (median_std_ratio >= 1.5 or median_std_ratio <= 0.67):
        tags.append("amplitude/variance change candidate")
    if max_peak == max_peak and max_peak >= 4.0 and intervals and max(b - a for a, b in intervals) <= max(10, int(0.01 * len(x))):
        tags.append("brief spike candidate")
    if median_period_ratio == median_period_ratio and (median_period_ratio >= 1.5 or median_period_ratio <= 1 / 1.5):
        tags.append("period/frequency change candidate")
    if not tags and intervals:
        tags.append("shape/other; inspect waveform")
    return {
        "event_count": len(intervals),
        "event_len_median": float(np.median([b - a for a, b in intervals])) if intervals else 0.0,
        "max_event_mean_offset_z": max_offset,
        "median_event_std_ratio": median_std_ratio,
        "median_event_absdiff_ratio": median_diff_ratio,
        "max_event_peak_z": max_peak,
        "median_event_period_ratio_event_over_normal": median_period_ratio,
        "event_shape_heuristics": "; ".join(tags) if tags else "no labeled events",
    }


def save_waveform_plot(path: Path, series_id: str, x: np.ndarray, label: np.ndarray,
                       score_npz: dict[str, np.ndarray], delta: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(len(x))
    fig, axes = plt.subplots(2, 1, figsize=(13, 6), sharex=True,
                             gridspec_kw={"height_ratios": [1.2, 1]})
    ax = axes[0]
    ax.plot(t, x, color="black", linewidth=0.7)
    for a, b in event_intervals(label):
        ax.axvspan(a, b, color="tomato", alpha=0.24, linewidth=0)
    ax.set_ylabel("raw value")
    ax.set_title(f"{series_id} | P3 mean − BASE LMP VUS-PR = {delta:+.4f}")
    ax.grid(alpha=0.2)
    ax = axes[1]
    base = score_npz["score_BASE_LMP"]
    p3 = np.mean(np.stack([score_npz[f"score_P3_s{s}_LMP"] for s in range(3)]), axis=0)
    # Robust standardization makes relative temporal patterns readable while
    # preserving the reported scores in the CSV files.
    for name, signal, color in (("BASE LMP", base, "royalblue"), ("P3 seed-mean LMP", p3, "darkorange")):
        med = np.median(signal)
        scale = 1.4826 * np.median(np.abs(signal - med)) + 1e-12
        ax.plot(t, (signal - med) / scale, label=name, color=color, linewidth=0.8)
    for a, b in event_intervals(label):
        ax.axvspan(a, b, color="tomato", alpha=0.24, linewidth=0)
    ax.set_ylabel("score (robust z)")
    ax.set_xlabel("time index")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def paired_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), float(values[0])
    idx = rng.integers(0, len(values), size=(BOOT_DRAWS, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, default=Path.home() / "core2612/S4_ADAPT/selection_dev_a.csv")
    ap.add_argument("--manifest", type=Path, default=Path.home() / "core2612/S4_BENCH/data/dev_series_v1.csv")
    ap.add_argument("--data-dir", type=Path, default=Path.home() / "core2612/S4_BENCH/data/series")
    ap.add_argument("--score-dir", type=Path, default=Path.home() / "core2612/S4_ADAPT/out/series")
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "core2612/S4_ADAPT/out/analysis")
    ap.add_argument("--plots-dir", type=Path, default=Path.home() / "core2612/S4_ADAPT/out/plots")
    args = ap.parse_args()
    args.selection, args.manifest = args.selection.expanduser(), args.manifest.expanduser()
    args.data_dir, args.score_dir = args.data_dir.expanduser(), args.score_dir.expanduser()
    args.out_dir, args.plots_dir = args.out_dir.expanduser(), args.plots_dir.expanduser()

    harness_dir = Path.home() / "core2612/S4_BENCH/code/harness"
    sys.path.insert(0, str(harness_dir))
    import s4_metrics as metrics

    selection = pd.read_csv(args.selection)
    manifest = pd.read_csv(args.manifest)
    joined = selection.merge(manifest, on="id", how="left", suffixes=("_sel", "_bench"),
                             validate="one_to_one")
    if joined["T_bench"].isna().any():
        raise ValueError("selected row is missing from the benchmark manifest")

    methods = ["BASE_LMP", "BASE_P"] + [f"P3_s{s}_{r}" for s in range(3) for r in ("LMP", "P")]
    all_methods = methods + ["P3_MEAN_LMP", "P3_MEAN_P"]
    metric_map = {
        "VUS_PR": ("VUS-PR", "whole_series"),
        "AUC_PR": ("AUC-PR", "whole_series"),
        "VUS_PR_test_only": ("VUS-PR", "test_only"),
        "AUC_PR_test_only": ("AUC-PR", "test_only"),
        "UCR_top1_pm100": ("top1_event_hit_pm100", "whole_series"),
    }
    series_rows, shape_rows = [], []
    plots_data = []
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for i, row in enumerate(joined.to_dict("records"), 1):
        sid = str(row["id"])
        key = output_key(sid)
        score_path = args.score_dir / key / "adapt_scores.npz"
        with np.load(score_path, allow_pickle=False) as archive:
            score_arrays = {k: archive[k] for k in archive.files}
        score_meta = json.loads(str(score_arrays["meta_json"].item()))
        scores: dict[str, np.ndarray] = {
            "BASE_LMP": score_arrays["score_BASE_LMP"],
            "BASE_P": score_arrays["score_BASE_P"],
        }
        for seed in range(3):
            scores[f"P3_s{seed}_LMP"] = score_arrays[f"score_P3_s{seed}_LMP"]
            scores[f"P3_s{seed}_P"] = score_arrays[f"score_P3_s{seed}_P"]
        scores["P3_MEAN_LMP"] = np.mean(
            np.stack([scores[f"P3_s{s}_LMP"] for s in range(3)]), axis=0
        )
        scores["P3_MEAN_P"] = np.mean(
            np.stack([scores[f"P3_s{s}_P"] for s in range(3)]), axis=0
        )
        if not all(np.isfinite(v).all() for v in scores.values()):
            raise FloatingPointError(f"non-finite score in {sid}")

        series_record = metrics.load_record(args.data_dir, sid)
        label = np.asarray(series_record["label"], dtype=np.uint8)
        x = np.asarray(series_record["x"], dtype=np.float64)
        metric_row = SimpleNamespace(
            id=sid,
            dataset=str(row["dataset_bench"]),
            family=str(row["family"]),
            train_end=int(row["train_end_bench"]),
        )
        metric_records = metrics.evaluate_one(metric_row, label, x, scores)
        metric_values = {}
        for record in metric_records:
            if record["metric"] == "official_error":
                continue
            metric_values[(record["method"], record["metric"], record["scope"])] = record["value"]

        base = {
            "id": sid, "series_id": str(row["series_id"]),
            "dataset": str(row["dataset_bench"]),
            "group_id": str(row["group_id"]), "group_family": str(row["group_family"]),
            "source_family": str(row["source_family"]),
            "T": int(row["T_bench"]), "n_views": int(row["n_views"]),
            "train_end": int(row["train_end_bench"]),
            "event_count": len(event_intervals(label)),
            "raw_sha256": score_meta["raw_sha256"],
            "score_output_sha256": sha256_file(score_path),
            "base_token_sha256": score_meta["base_token_sha256"],
            "runner_code_sha256": score_meta["code_sha256"],
            "harness_sha256": score_meta["harness_sha256"],
            "weights_sha256": score_meta["weights_sha256"],
        }
        for seed in range(3):
            base[f"p3_token_sha256_s{seed}"] = score_meta[
                "adapted_token_file_sha256"
            ][f"seed_{seed}"]
        for method in all_methods:
            for metric_name, (metric_key, scope) in metric_map.items():
                value = metric_values.get((method, metric_key, scope), float("nan"))
                base[f"{method}__{metric_name}"] = value
        for metric_name in (
            "VUS_PR", "AUC_PR", "VUS_PR_test_only", "AUC_PR_test_only",
            "UCR_top1_pm100",
        ):
            for method, baseline in (("P3_MEAN_LMP", "BASE_LMP"), ("P3_MEAN_P", "BASE_P")):
                base[f"delta_{method}_minus_{baseline}__{metric_name}"] = (
                    base[f"{method}__{metric_name}"] - base[f"{baseline}__{metric_name}"]
                )
            for seed in range(3):
                for readout, baseline in (("LMP", "BASE_LMP"), ("P", "BASE_P")):
                    name = f"P3_s{seed}_{readout}"
                    base[f"delta_{name}_minus_{baseline}__{metric_name}"] = (
                        base[f"{name}__{metric_name}"] - base[f"{baseline}__{metric_name}"]
                    )
        shapes = event_shape_features(x, label, metric_row.train_end)
        shape_row = {k: base[k] for k in (
            "id", "series_id", "dataset", "group_id", "group_family", "source_family",
            "T", "n_views", "event_count",
        )}
        shape_row.update(shapes)
        for metric_name in ("VUS_PR", "AUC_PR"):
            shape_row[f"delta_P3_MEAN_LMP_minus_BASE_LMP__{metric_name}"] = base[
                f"delta_P3_MEAN_LMP_minus_BASE_LMP__{metric_name}"
            ]
        shape_rows.append(shape_row)
        series_rows.append(base)
        plots_data.append((sid, key, x, label, score_arrays,
                           base.get("delta_P3_MEAN_LMP_minus_BASE_LMP__VUS_PR", np.nan),
                           base["group_id"], base["group_family"], base["source_family"]))
        if i % 10 == 0:
            print(f"evaluated={i}/{len(joined)}", flush=True)

    per_series = pd.DataFrame(series_rows)
    shape_frame = pd.DataFrame(shape_rows)
    per_series.to_csv(args.out_dir / "per_series_metrics.csv", index=False)
    shape_frame.to_csv(args.out_dir / "event_shape_diagnostics.csv", index=False)

    # Reduce to group_id before computing means or bootstrap intervals.
    contrasts = [
        ("BASE_LMP", f"P3_s{s}_LMP", "LMP", s) for s in range(3)
    ] + [("BASE_LMP", "P3_MEAN_LMP", "LMP", "seed_mean")]
    contrasts += [
        ("BASE_P", f"P3_s{s}_P", "P-only", s) for s in range(3)
    ] + [("BASE_P", "P3_MEAN_P", "P-only", "seed_mean")]
    report_metrics = [
        ("VUS_PR", "VUS-PR", "whole_series", False),
        ("AUC_PR", "AUC-PR", "whole_series", False),
        ("UCR_top1_pm100", "top1_event_hit_pm100", "whole_series", True),
    ]
    rng = np.random.default_rng(BOOT_SEED)
    overall_rows, family_rows = [], []

    def summarize(frame: pd.DataFrame, family_value: str, is_family: bool) -> None:
        for metric_name, _, _, ucr_only in report_metrics:
            subset = frame
            if ucr_only:
                subset = subset[subset["dataset"].eq("UCR-Archive-2021")]
            if subset.empty:
                continue
            for baseline, method, readout, seed in contrasts:
                delta_col = f"delta_{method}_minus_{baseline}__{metric_name}"
                cols = ["group_id", delta_col]
                group_deltas = subset[cols].dropna().groupby("group_id", sort=True)[delta_col].mean()
                vals = group_deltas.to_numpy(dtype=np.float64)
                if not len(vals):
                    continue
                low, high = paired_ci(vals, rng)
                row_out = {
                    "scope": "group_family" if is_family else "overall",
                    "group_family": family_value,
                    "metric": metric_name, "readout": readout, "seed": seed,
                    "baseline": baseline, "method": method,
                    "n_group": int(len(vals)), "n_series": int(len(subset)),
                    "base_mean_group": float("nan"),
                    "mean_delta_p3_minus_base": float(vals.mean()),
                    "ci95_low": low, "ci95_high": high,
                    "n_group_positive": int((vals > 0).sum()),
                    "n_group_negative": int((vals < 0).sum()),
                    "bootstrap_draws": BOOT_DRAWS, "bootstrap_seed": BOOT_SEED,
                }
                # Use P3-minus-BASE paired values directly. Add transparent arm
                # means from the original sequence rows at group-equal weighting.
                base_col = f"{baseline}__{metric_name}"
                p3_col = f"{method}__{metric_name}"
                bvals = subset.groupby("group_id", sort=True)[base_col].mean().reindex(group_deltas.index)
                pvals = subset.groupby("group_id", sort=True)[p3_col].mean().reindex(group_deltas.index)
                row_out["base_mean_group"] = float(bvals.mean())
                row_out["p3_mean_group"] = float(pvals.mean())
                if is_family:
                    family_rows.append(row_out)
                else:
                    overall_rows.append(row_out)

    summarize(per_series, "ALL", False)
    for family, fam in per_series.groupby("group_family", sort=True):
        summarize(fam, str(family), True)
    overall = pd.DataFrame(overall_rows)
    families = pd.DataFrame(family_rows)
    overall.to_csv(args.out_dir / "overall_paired_bootstrap.csv", index=False)
    families.to_csv(args.out_dir / "family_paired_bootstrap.csv", index=False)

    # Additional UCR-source-family summaries are descriptive and still bootstrap
    # group means; groups are never treated as independent sequences.
    source_rows = []
    for family, fam in per_series.loc[per_series.dataset.eq("UCR-Archive-2021")].groupby("source_family", sort=True):
        for metric_name, _, _, _ in report_metrics:
            for baseline, method, readout, seed in contrasts:
                delta_col = f"delta_{method}_minus_{baseline}__{metric_name}"
                gd = fam.dropna(subset=[delta_col]).groupby("group_id", sort=True)[delta_col].mean()
                if not len(gd):
                    continue
                low, high = paired_ci(gd.to_numpy(), rng)
                source_rows.append({
                    "source_family": family, "metric": metric_name, "readout": readout,
                    "seed": seed, "baseline": baseline, "method": method,
                    "n_group": int(len(gd)), "mean_delta_p3_minus_base": float(gd.mean()),
                    "ci95_low": low, "ci95_high": high,
                    "bootstrap_draws": BOOT_DRAWS, "bootstrap_seed": BOOT_SEED,
                })
    pd.DataFrame(source_rows).to_csv(args.out_dir / "ucr_source_family_bootstrap.csv", index=False)

    # Choose one representative series per group from the largest positive/negative
    # per-series LMP deltas and potential period-change candidates for visual review.
    delta_col = "delta_P3_MEAN_LMP_minus_BASE_LMP__VUS_PR"
    plot_frame = per_series.loc[per_series[delta_col].notna()].sort_values(delta_col)
    selected_plot_ids: list[str] = []
    for direction, sorted_frame in (("loss", plot_frame), ("gain", plot_frame.iloc[::-1])):
        used_groups = set()
        for row in sorted_frame.itertuples(index=False):
            if row.group_id in used_groups:
                continue
            selected_plot_ids.append(row.id)
            used_groups.add(row.group_id)
            if len(used_groups) >= 3:
                break
    for row in shape_frame.sort_values(
        "median_event_period_ratio_event_over_normal",
        key=lambda s: np.abs(np.log(np.maximum(s, 1e-9))),
        ascending=False,
    ).itertuples(index=False):
        if row.median_event_period_ratio_event_over_normal != row.median_event_period_ratio_event_over_normal:
            continue
        if row.id not in selected_plot_ids:
            selected_plot_ids.append(row.id)
        if len(selected_plot_ids) >= 8:
            break
    plot_lookup = {p[0]: p for p in plots_data}
    for sid in selected_plot_ids:
        _, key, x, label, score_arrays, delta, _, _, _ = plot_lookup[sid]
        save_waveform_plot(args.plots_dir / f"{key}.png", sid, x, label, score_arrays, float(delta))

    metadata = {
        "n_series": int(len(per_series)),
        "n_groups": int(per_series["group_id"].nunique()),
        "bootstrap_draws": BOOT_DRAWS,
        "bootstrap_seed": BOOT_SEED,
        "bootstrap_unit": "group_id; average multiple selected series within a group before resampling",
        "pointwise_seed_mean": "arithmetic mean of P3 s0/s1/s2 point score vectors before computing metrics",
        "primary_metrics": ["TSB-AD official VUS-PR", "TSB-AD official AUC-PR", "UCR top1 +/-100"],
        "sliding_window": "TSB-AD find_length_rank(raw_x.reshape(-1,1), rank=1)",
        "waveform_plots": [f"{output_key(sid)}.png" for sid in selected_plot_ids],
        "notes": "DEV-A only. P-only is a readout of the same BASE/P3 patch tokens; no new forward.",
        "code_sha256": sha256_file(Path(__file__).resolve()),
        "inputs_sha256": {
            "selection": sha256_file(args.selection),
            "manifest": sha256_file(args.manifest),
            "run_manifest": sha256_file(Path.home() / "core2612/S4_ADAPT/out/run_manifest.json"),
            "s4_metrics_harness": sha256_file(harness_dir / "s4_metrics.py"),
        },
        "package_versions": metrics.package_versions(),
        "output_sha256": {
            name: sha256_file(args.out_dir / name)
            for name in (
                "per_series_metrics.csv", "event_shape_diagnostics.csv",
                "overall_paired_bootstrap.csv", "family_paired_bootstrap.csv",
                "ucr_source_family_bootstrap.csv",
            )
        },
        "plot_sha256": {
            f"{output_key(sid)}.png": sha256_file(args.plots_dir / f"{output_key(sid)}.png")
            for sid in selected_plot_ids
        },
    }
    (args.out_dir / "analysis_manifest.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metadata, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
