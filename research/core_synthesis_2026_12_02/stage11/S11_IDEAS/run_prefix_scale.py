#!/usr/bin/env python3
"""CPU-only, preregistered geometry audit for full-series min-max scaling."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.signal import detrend


HEIGHT = 240
PIXEL_SPAN = HEIGHT - 1
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 2026121501
SYNTHETIC_SEED = 2026121502


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def get_column(row: dict[str, str], *names: str) -> str:
    for name in names:
        if name in row:
            return row[name]
    raise KeyError(f"none of the expected columns exist: {names}")


def robust_scale(prefix: np.ndarray) -> tuple[float, float]:
    median = float(np.median(prefix))
    mad = float(np.median(np.abs(prefix - median)))
    sigma = 1.4826 * mad
    return median, sigma


def pixel_height(amplitude: float, span: float) -> float:
    if not math.isfinite(amplitude) or not math.isfinite(span) or span <= 0:
        return math.nan
    return min(float(PIXEL_SPAN), PIXEL_SPAN * abs(amplitude) / span)


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.r_[False, mask.astype(bool), False]
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def one_synthetic_case(seed: int) -> tuple[dict[str, float], dict[str, float]]:
    rng = np.random.default_rng(seed)
    n = 4096
    train_end = 2048
    t = np.arange(n, dtype=np.float64)
    baseline = 0.4 * np.sin((2 * np.pi * t / 127.0) + rng.uniform(-np.pi, np.pi))
    baseline += rng.normal(0.0, 1.0, size=n)

    target_start = int(rng.integers(2500, 3300))
    target_len = 4
    strong_start = int(rng.integers(3650, 3950))
    if target_start + target_len >= strong_start:
        target_start = strong_start - 64

    sigma_ref = float(np.std(baseline[:train_end], ddof=0))
    weak = baseline.copy()
    weak[target_start:target_start + target_len] += 0.5 * sigma_ref
    both = weak.copy()
    both[strong_start] += 64.0 * sigma_ref

    clean_d = detrend(baseline, type="linear")
    weak_d = detrend(weak, type="linear")
    both_d = detrend(both, type="linear")

    def measure(candidate: np.ndarray, target_delta: np.ndarray) -> dict[str, float]:
        prefix = candidate[:train_end]
        median, sigma = robust_scale(prefix)
        if not math.isfinite(sigma) or sigma <= 0:
            raise RuntimeError("synthetic prefix MAD is not positive")
        global_range = float(np.max(candidate) - np.min(candidate))
        weak_amp = float(np.max(np.abs(target_delta[target_start:target_start + target_len])))
        global_px = pixel_height(weak_amp, global_range)
        robust_px = pixel_height(weak_amp, 6.0 * sigma)
        low, high = median - 3.0 * sigma, median + 3.0 * sigma
        prefix_clip = float(np.mean((prefix < low) | (prefix > high)))
        return {
            "global_px": global_px,
            "robust_px": robust_px,
            "prefix_clip": prefix_clip,
        }

    strong = measure(both_d, both_d - clean_d)
    control = measure(weak_d, weak_d - clean_d)
    return strong, control


def synthetic_audit() -> dict[str, object]:
    strong_rows = []
    control_rows = []
    for index in range(256):
        strong, control = one_synthetic_case(SYNTHETIC_SEED + index)
        strong_rows.append(strong)
        control_rows.append(control)
    global_px = np.array([row["global_px"] for row in strong_rows])
    robust_px = np.array([row["robust_px"] for row in strong_rows])
    clip = np.array([row["prefix_clip"] for row in strong_rows])
    control_global = np.array([row["global_px"] for row in control_rows])
    control_robust = np.array([row["robust_px"] for row in control_rows])
    ratios = robust_px / np.maximum(global_px, np.finfo(np.float64).tiny)
    control_ratio = control_robust / np.maximum(
        control_global, np.finfo(np.float64).tiny
    )
    checks = {
        "median_global_weak_height_lt_2px": bool(np.median(global_px) < 2.0),
        "median_robust_weak_height_ge_8px": bool(np.median(robust_px) >= 8.0),
        "at_least_90pct_pairs_gain_ge_2x": bool(np.mean(ratios >= 2.0) >= 0.90),
        "prefix_clipping_lt_1pct": bool(np.median(clip) < 0.01),
        "no_extreme_control_height_loss_le_10pct": bool(
            np.median(control_ratio) >= 0.90
        ),
    }
    return {
        "seed_base": SYNTHETIC_SEED,
        "replicates": len(strong_rows),
        "strong_extreme": {
            "global_weak_height_median_px": float(np.median(global_px)),
            "global_weak_height_p10_px": float(np.quantile(global_px, 0.10)),
            "prefix_robust_weak_height_median_px": float(np.median(robust_px)),
            "prefix_robust_weak_height_p10_px": float(np.quantile(robust_px, 0.10)),
            "height_gain_ratio_median": float(np.median(ratios)),
            "fraction_gain_ge_2x": float(np.mean(ratios >= 2.0)),
            "prefix_clipping_median": float(np.median(clip)),
            "prefix_clipping_p95": float(np.quantile(clip, 0.95)),
        },
        "weak_only_control": {
            "global_weak_height_median_px": float(np.median(control_global)),
            "prefix_robust_weak_height_median_px": float(np.median(control_robust)),
            "height_ratio_median": float(np.median(control_ratio)),
        },
        "checks": checks,
        "pass": bool(all(checks.values())),
    }


def bootstrap_group_mean(
    group_values: dict[str, float],
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAPS,
) -> dict[str, float | int]:
    values = np.asarray([v for v in group_values.values() if math.isfinite(v)])
    if values.size == 0:
        return {
            "groups": 0,
            "estimate": None,
            "ci95_low": None,
            "ci95_high": None,
            "groups_positive": 0,
            "groups_negative": 0,
        }
    draws = rng.integers(0, values.size, size=(n_boot, values.size))
    boot_means = values[draws].mean(axis=1)
    return {
        "groups": int(values.size),
        "estimate": float(values.mean()),
        "ci95_low": float(np.quantile(boot_means, 0.025)),
        "ci95_high": float(np.quantile(boot_means, 0.975)),
        "groups_positive": int(np.count_nonzero(values > 0)),
        "groups_negative": int(np.count_nonzero(values < 0)),
    }


def source_group_summary(
    seq_rows: list[dict[str, object]],
    value_key: str,
    eligible_key: str | None = None,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    by_group: dict[str, list[float]] = {}
    by_stratum: dict[str, dict[str, list[float]]] = {}
    for row in seq_rows:
        value = float(row[value_key])
        if not math.isfinite(value):
            continue
        if eligible_key and not bool(row[eligible_key]):
            continue
        group = str(row["group_id"])
        stratum = str(row["stratum"])
        by_group.setdefault(group, []).append(value)
        by_stratum.setdefault(stratum, {}).setdefault(group, []).append(value)
    group_means = {group: float(np.mean(values)) for group, values in by_group.items()}
    stratum_group_means = {
        stratum: {group: float(np.mean(values)) for group, values in groups.items()}
        for stratum, groups in by_stratum.items()
    }
    return group_means, stratum_group_means


def summarize_metric(
    seq_rows: list[dict[str, object]],
    key: str,
    eligible_key: str | None,
    rng: np.random.Generator,
) -> dict[str, object]:
    groups, strata = source_group_summary(seq_rows, key, eligible_key)
    result: dict[str, object] = {"all": bootstrap_group_mean(groups, rng)}
    result["strata"] = {
        name: bootstrap_group_mean(values, rng) for name, values in sorted(strata.items())
    }
    return result


def audit_pairing(
    data_dir: Path,
    score_dir: Path,
    series_manifest: Path,
) -> dict[str, object]:
    """Check filename/ID availability only; never open score NPZ contents."""
    score_paths = sorted(score_dir.glob("*.npz"))
    score_stems = {path.stem for path in score_paths}
    series_rows = read_csv(series_manifest)
    metadata = {
        Path(get_column(row, "source_file")).stem: row
        for row in series_rows
    }
    available: dict[str, str] = {}
    duplicate_ids: list[str] = []
    for path in sorted(data_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            sid = str(archive["id"].item())
        stem = sid.split("::", 1)[-1]
        if stem in available:
            duplicate_ids.append(stem)
        available[stem] = sid

    matched = score_stems & available.keys() & metadata.keys()
    return {
        "score_filename_count": len(score_paths),
        "manifest_row_count": len(series_rows),
        "manifest_stem_count": len(metadata),
        "series_archive_count": len(list(data_dir.glob("*.npz"))),
        "available_series_id_count": len(available),
        "score_stems_in_manifest": len(score_stems & metadata.keys()),
        "score_stems_with_series_archive": len(matched),
        "score_stems_missing_series_archive": len(score_stems - available.keys()),
        "score_stems_missing_manifest": len(score_stems - metadata.keys()),
        "matched_by_dataset": {
            dataset: sum(metadata[stem]["dataset"] == dataset for stem in matched)
            for dataset in sorted({metadata[stem]["dataset"] for stem in matched})
        },
        "duplicate_series_ids": sorted(duplicate_ids),
        "missing_series_stem_examples": sorted(score_stems - available.keys())[:12],
        "series_manifest_sha256": sha256(series_manifest),
        "score_filenames_only": True,
    }


def find_inputs(
    data_dir: Path,
    score_dir: Path,
    series_manifest: Path,
    split_manifest: Path,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    scores = sorted(score_dir.glob("*.npz"))
    needed = {path.stem for path in scores}
    if len(scores) != 511:
        raise RuntimeError(f"expected 511 exposed P5 score filenames; found {len(scores)}")

    series_rows = read_csv(series_manifest)
    meta_by_stem = {
        Path(get_column(row, "source_file")).stem: row
        for row in series_rows
    }
    split_rows = read_csv(split_manifest)
    split_by_stem = {}
    for row in split_rows:
        stem = Path(get_column(row, "series_id")).stem
        split_by_stem[stem] = row

    data_by_stem: dict[str, Path] = {}
    for path in sorted(data_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            sid = str(archive["id"].item())
        stem = sid.split("::", 1)[-1]
        if stem in needed:
            if stem in data_by_stem:
                raise RuntimeError(f"duplicate DEV data artifact for {stem}")
            data_by_stem[stem] = path

    missing = sorted(needed - data_by_stem.keys())
    if missing:
        raise RuntimeError(f"DEV series artifacts missing: {missing[:5]}")
    absent_meta = sorted(needed - meta_by_stem.keys())
    absent_split = sorted(needed - split_by_stem.keys())
    if absent_meta or absent_split:
        raise RuntimeError(
            f"manifest mapping incomplete: metadata={absent_meta[:5]}, split={absent_split[:5]}"
        )

    rows = []
    for stem in sorted(needed):
        metadata = meta_by_stem[stem]
        split = split_by_stem[stem]
        data_path = data_by_stem[stem]
        with np.load(data_path, allow_pickle=False) as archive:
            sid = str(archive["id"].item())
            x = np.asarray(archive["x"], dtype=np.float64)
            labels = np.asarray(archive["label"], dtype=np.uint8)
            data_sha = str(archive["sha256"].item())
        if x.ndim != 1 or labels.shape != x.shape:
            raise RuntimeError(f"non-1D or mismatched series/label: {stem}")
        if len(x) != int(metadata["T"]):
            raise RuntimeError(f"length mismatch for {stem}: {len(x)} != {metadata['T']}")
        if sid != str(metadata["id"]):
            raise RuntimeError(f"series ID mismatch for {stem}: {sid} != {metadata['id']}")
        if data_sha != str(metadata["sha256"]):
            raise RuntimeError(f"series hash mismatch for {stem}")
        rows.append({
            "stem": stem,
            "id": sid,
            "dataset": str(metadata["dataset"]),
            "group_id": str(split["group_id"]),
            "group_family": str(split["group_family"]),
            "stratum": "UCR" if sid.startswith("UCR2021::") else "NONUCR",
            "train_end": int(metadata["train_end"]),
            "data_path": data_path,
            "series_hash": data_sha,
        })

    return rows, {
        "score_filename_count": len(scores),
        "series_file_count": len(rows),
        "series_manifest_sha256": sha256(series_manifest),
        "split_manifest_sha256": sha256(split_manifest),
        "data_directory": str(data_dir),
        "score_directory": str(score_dir),
        "scored_values_read": False,
    }


def dev_audit(rows: list[dict[str, object]]) -> tuple[dict[str, object], list[dict[str, object]]]:
    per_series: list[dict[str, object]] = []
    exclusion_counts: dict[str, int] = {}
    total_post_events = 0
    for meta in rows:
        reason = ""
        with np.load(Path(meta["data_path"]), allow_pickle=False) as archive:
            x = np.asarray(archive["x"], dtype=np.float64)
            labels = np.asarray(archive["label"], dtype=np.uint8)
        train_end = int(meta["train_end"])
        if not np.isfinite(x).all():
            reason = "non_finite_series"
        elif train_end <= 0 or train_end >= len(x):
            reason = "invalid_train_end"
        else:
            d = detrend(x, type="linear")
            median, sigma = robust_scale(d[:train_end])
            global_range = float(np.max(d) - np.min(d))
            if not math.isfinite(sigma) or sigma <= 0:
                reason = "zero_or_invalid_prefix_mad"
            elif not math.isfinite(global_range) or global_range <= 0:
                reason = "zero_or_invalid_global_range"

        if reason:
            exclusion_counts[reason] = exclusion_counts.get(reason, 0) + 1
            continue

        global_events = []
        robust_events = []
        lengths = []
        crossing_events = 0
        pretrain_events = 0
        for start, end in contiguous_runs(labels == 1):
            if start < train_end:
                if end > train_end:
                    crossing_events += 1
                else:
                    pretrain_events += 1
                continue
            amplitude = float(np.max(np.abs(d[start:end] - median)))
            global_events.append(pixel_height(amplitude, global_range))
            robust_events.append(pixel_height(amplitude, 6.0 * sigma))
            lengths.append(end - start)
        total_post_events += len(global_events)
        short_indices = [i for i, length in enumerate(lengths) if length <= 16]
        short_global = [global_events[i] for i in short_indices]
        short_robust = [robust_events[i] for i in short_indices]
        rescue = [
            float(g < 2.0 and r >= 4.0)
            for g, r in zip(short_global, short_robust)
        ]
        harm = [
            float(g >= 4.0 and r < 2.0)
            for g, r in zip(short_global, short_robust)
        ]
        normals = d[train_end:][labels[train_end:] == 0]
        low, high = median - 3.0 * sigma, median + 3.0 * sigma
        normal_clip = (
            float(np.mean((normals < low) | (normals > high)))
            if normals.size else math.nan
        )

        weak_rescue = math.nan
        strong_weak = False
        if len(global_events) >= 2:
            amplitudes = []
            for start, end in contiguous_runs(labels == 1):
                if start >= train_end:
                    amplitudes.append(float(np.max(np.abs(d[start:end] - median))))
            if len(amplitudes) >= 2:
                smallest, largest = min(amplitudes), max(amplitudes)
                strong_weak = largest >= 4.0 * max(smallest, np.finfo(float).tiny)
                if strong_weak:
                    weak_index = int(np.argmin(amplitudes))
                    if lengths[weak_index] <= 16:
                        weak_rescue = float(
                            global_events[weak_index] < 2.0
                            and robust_events[weak_index] >= 4.0
                        )

        per_series.append({
            "id": str(meta["id"]),
            "stem": str(meta["stem"]),
            "dataset": str(meta["dataset"]),
            "stratum": str(meta["stratum"]),
            "group_id": str(meta["group_id"]),
            "group_family": str(meta["group_family"]),
            "n_post_events": len(global_events),
            "n_short_events": len(short_indices),
            "short_rescue_rate": float(np.mean(rescue)) if rescue else math.nan,
            "short_harm_rate": float(np.mean(harm)) if harm else math.nan,
            "short_rescue_count": int(sum(rescue)),
            "short_harm_count": int(sum(harm)),
            "normal_clip_rate": normal_clip,
            "crossing_events_excluded": crossing_events,
            "pretrain_events_excluded": pretrain_events,
            "has_strong_weak_cooccurrence": bool(strong_weak),
            "weakest_short_event_rescue": weak_rescue,
        })

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    metrics = {
        "short_event_rescue": summarize_metric(
            per_series, "short_rescue_rate", "n_short_events", rng
        ),
        "short_event_harm": summarize_metric(
            per_series, "short_harm_rate", "n_short_events", rng
        ),
        "post_train_normal_clipping": summarize_metric(
            per_series, "normal_clip_rate", None, rng
        ),
        "strong_weak_short_event_rescue": summarize_metric(
            per_series, "weakest_short_event_rescue",
            "has_strong_weak_cooccurrence", rng,
        ),
    }
    def estimate(name: str, field: str) -> float:
        value = metrics[name]["all"][field]
        return float(value) if value is not None else math.nan

    checks = {
        "short_rescue_estimate_ge_10pct": bool(
            estimate("short_event_rescue", "estimate") >= 0.10
        ),
        "short_rescue_ci_lower_gt_0": bool(
            estimate("short_event_rescue", "ci95_low") > 0.0
        ),
        "short_harm_estimate_le_5pct": bool(
            estimate("short_event_harm", "estimate") <= 0.05
        ),
        "normal_clipping_estimate_le_5pct": bool(
            estimate("post_train_normal_clipping", "estimate") <= 0.05
        ),
        "normal_clipping_ci_upper_le_10pct": bool(
            estimate("post_train_normal_clipping", "ci95_high") <= 0.10
        ),
        "no_ucr_or_nonucr_harm_dominates_rescue": True,
    }
    stratum_checks = {}
    for stratum in ("UCR", "NONUCR"):
        rescue = metrics["short_event_rescue"]["strata"].get(stratum, {})
        harm = metrics["short_event_harm"]["strata"].get(stratum, {})
        rescue_estimate = rescue.get("estimate")
        harm_estimate = harm.get("estimate")
        passed = bool(
            rescue_estimate is not None
            and harm_estimate is not None
            and rescue_estimate >= harm_estimate
        )
        stratum_checks[stratum] = passed
        checks["no_ucr_or_nonucr_harm_dominates_rescue"] &= passed

    dev_pass = bool(all(checks.values()))
    summary = {
        "sequence_count_analyzed": len(per_series),
        "source_group_count": len({str(row["group_id"]) for row in per_series}),
        "post_train_event_count": int(total_post_events),
        "short_event_count": int(sum(int(row["n_short_events"]) for row in per_series)),
        "short_rescued_event_count": int(sum(int(row["short_rescue_count"]) for row in per_series)),
        "short_harmed_event_count": int(sum(int(row["short_harm_count"]) for row in per_series)),
        "excluded_series": exclusion_counts,
        "crossing_events_excluded": int(sum(int(row["crossing_events_excluded"]) for row in per_series)),
        "pretrain_events_excluded": int(sum(int(row["pretrain_events_excluded"]) for row in per_series)),
        "metrics": metrics,
        "stratum_checks": stratum_checks,
        "checks": checks,
        "decision": "GEOMETRY_SIGNAL_ONLY" if dev_pass else "DEV_GEOMETRY_FAIL",
    }
    return summary, per_series


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: ("" if isinstance(value, float) and not math.isfinite(value) else value)
                for key, value in row.items()
            })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--score-dir", type=Path)
    parser.add_argument("--series-manifest", type=Path)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--audit-pairing-only", action="store_true")
    parser.add_argument("--code-sha256", default="")
    args = parser.parse_args()

    if args.synthetic_only:
        print(json.dumps({
            "code_sha256": args.code_sha256,
            "synthetic": synthetic_audit(),
        }, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
        return

    if args.audit_pairing_only:
        if not args.data_dir or not args.score_dir or not args.series_manifest:
            parser.error(
                "--audit-pairing-only needs --data-dir, --score-dir, and --series-manifest"
            )
        print(json.dumps(
            audit_pairing(args.data_dir, args.score_dir, args.series_manifest),
            indent=2, ensure_ascii=False, allow_nan=False,
        ), flush=True)
        return

    required = {
        "--data-dir": args.data_dir,
        "--score-dir": args.score_dir,
        "--series-manifest": args.series_manifest,
        "--split-manifest": args.split_manifest,
        "--out-dir": args.out_dir,
    }
    missing_args = [name for name, value in required.items() if value is None]
    if missing_args:
        parser.error(f"full DEV audit requires: {', '.join(missing_args)}")
    args.out_dir.mkdir(parents=True, exist_ok=False)

    rows, inputs = find_inputs(
        args.data_dir, args.score_dir, args.series_manifest, args.split_manifest
    )
    synthetic = synthetic_audit()
    dev, per_series = dev_audit(rows)
    receipt = {
        "plan": "PLAN_PREFIX_SCALE.md",
        "code_sha256": args.code_sha256,
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "height_px": HEIGHT,
        "inputs": inputs,
        "synthetic": synthetic,
        "dev": dev,
        "decision": (
            "ADVANCE_TO_FROZEN_ENCODER_PROPOSAL"
            if synthetic["pass"] and dev["decision"] == "GEOMETRY_SIGNAL_ONLY"
            else "STOP_DO_NOT_ADVANCE"
        ),
    }
    (args.out_dir / "run_receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_csv(args.out_dir / "per_series_summary.csv", per_series)
    print(json.dumps({
        "decision": receipt["decision"],
        "synthetic_pass": synthetic["pass"],
        "dev_decision": dev["decision"],
        "sequence_count": dev["sequence_count_analyzed"],
        "source_group_count": dev["source_group_count"],
        "post_train_event_count": dev["post_train_event_count"],
        "short_event_count": dev["short_event_count"],
        "short_event_rescue": dev["metrics"]["short_event_rescue"]["all"],
        "short_event_harm": dev["metrics"]["short_event_harm"]["all"],
        "normal_clipping": dev["metrics"]["post_train_normal_clipping"]["all"],
    }, indent=2, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
