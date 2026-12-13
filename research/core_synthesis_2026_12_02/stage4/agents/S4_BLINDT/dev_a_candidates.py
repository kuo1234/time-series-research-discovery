#!/usr/bin/env python3
"""CPU-only DEV-A candidate scorers; never opens point labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def robust_scale(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    center = np.median(x)
    scale = 1.4826 * np.median(np.abs(x - center))
    if not np.isfinite(scale) or scale < 1e-10:
        scale = float(np.std(x))
    return max(float(scale) if np.isfinite(scale) else 0.0, 1e-8)


def multiscale_innovation(x: np.ndarray, train_end: int) -> tuple[np.ndarray, dict]:
    """Self-reference local-median innovations, scaled only by normal prefix."""
    x = np.asarray(x, dtype=np.float64)
    cut = min(max(1, int(train_end)), len(x))
    components = []
    scales = []
    used_widths = []
    for requested in (5, 17, 65, 257):
        width = min(requested, max(3, (len(x) // 2) * 2 - 1))
        if width % 2 == 0:
            width -= 1
        width = max(3, width)
        baseline = median_filter(x, size=width, mode="reflect")
        residual = np.abs(x - baseline)
        sigma = robust_scale(residual[:cut])
        components.append(np.log1p(residual / sigma))
        scales.append(sigma)
        used_widths.append(width)
    score = np.maximum.reduce(components)
    return score, {
        "contract": "zero-shot self-reference with train-prefix normal residual calibration",
        "median_widths": used_widths,
        "train_residual_scales": scales,
        "prediction": "centered local median; full series available at test time",
    }


def phase_template(x: np.ndarray, train_end: int) -> tuple[np.ndarray, dict]:
    """Linear-trend plus phase-median forecast trained on the normal prefix."""
    x = np.asarray(x, dtype=np.float64)
    T = len(x)
    cut = min(max(1, int(train_end)), T)
    meta = {
        "contract": "train-prefix-only unsupervised normal fitting",
        "period": None,
        "status": "unavailable",
    }
    zero = np.zeros(T, dtype=np.float64)
    if cut < 24 or not np.isfinite(x).all():
        return zero, meta
    try:
        from TSB_AD.utils.slidingWindows import find_length_rank

        period = int(find_length_rank(x[:cut].reshape(-1, 1), rank=1))
    except Exception as exc:
        meta["error"] = repr(exc)
        return zero, meta
    if period < 4 or period > min(2048, cut // 3):
        meta.update({"period": period, "status": "period_not_supported"})
        return zero, meta

    t_train = np.arange(cut, dtype=np.float64)
    slope, intercept = np.polyfit(t_train, x[:cut], 1)
    detrended = x[:cut] - (intercept + slope * t_train)
    phase = np.arange(cut) % period
    template = np.empty(period, dtype=np.float64)
    for p in range(period):
        values = detrended[phase == p]
        if len(values) < 2:
            meta.update({"period": period, "status": "insufficient_cycles"})
            return zero, meta
        template[p] = np.median(values)
    train_prediction = intercept + slope * t_train + template[phase]
    sigma = robust_scale(x[:cut] - train_prediction)
    t = np.arange(T, dtype=np.float64)
    prediction = intercept + slope * t + template[np.arange(T) % period]
    score = np.log1p(np.abs(x - prediction) / sigma)
    meta.update({
        "period": period,
        "status": "ok",
        "train_cycles_approx": float(cut / period),
        "train_residual_scale": sigma,
        "trend": [float(intercept), float(slope)],
    })
    return score, meta


def rank_percentile(score: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    score = np.asarray(score, dtype=np.float64)
    return (rankdata(score, method="average") - 0.5) / max(1, len(score))


def main() -> None:
    home = Path.home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=home / "core2612/S4_BENCH/data/series")
    ap.add_argument("--baseline-dir", type=Path, default=home / "core2612/S4_BLINDT/out/baselines")
    ap.add_argument("--vit-dir", type=Path, default=home / "core2612/S4_BLINDT/out/vit4ts")
    ap.add_argument("--out-dir", type=Path, default=home / "core2612/S4_BLINDT/out/candidates")
    ap.add_argument("--without-fusion", action="store_true",
                    help="run only the two CPU candidates without requiring anchor outputs")
    args = ap.parse_args()

    selection = pd.read_csv(args.selection)
    if "split" in selection and not selection["split"].eq("DEV-A").all():
        raise RuntimeError("refusing any row outside DEV-A")
    if not args.without_fusion:
        missing = []
        for sid in selection["id"].astype(str):
            key = hashlib.sha256(sid.encode()).hexdigest()[:24]
            if not (args.baseline_dir / f"{key}.npz").exists():
                missing.append(f"baseline:{sid}")
            if not (args.vit_dir / key / "vit4ts.npz").exists():
                missing.append(f"vit4ts:{sid}")
        if missing:
            raise RuntimeError(
                f"fusion requires completed baseline and ViT anchors for every selected group; "
                f"missing={missing[:8]}"
            )
    code_sha = sha256_file(Path(__file__).resolve())
    package_versions = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "stumpy", "numba", "TSB-AD"):
        try:
            package_versions[package] = version(package)
        except PackageNotFoundError:
            package_versions[package] = "not-installed"

    for i, row in enumerate(selection.itertuples(index=False), start=1):
        sid = str(row.id)
        series_path = args.data_dir / (hashlib.sha256(sid.encode()).hexdigest()[:24] + ".npz")
        if not series_path.exists():
            series_path = args.data_dir / hashlib.sha256(sid.encode()).hexdigest()[:24] / "series.npz"
        with np.load(series_path, allow_pickle=False) as record:
            if str(record["id"].item()) != sid:
                raise RuntimeError(f"ID mismatch for {sid}")
            x = np.asarray(record["x"], dtype=np.float64)
            raw_sha = str(record["sha256"].item())
        if len(x) != int(row.T):
            raise RuntimeError(f"length mismatch for {sid}")

        innovation, innovation_meta = multiscale_innovation(x, int(row.train_end))
        phase, phase_meta = phase_template(x, int(row.train_end))
        signals = {
            "multiwindow_innovation": innovation,
            "prefix_phase_residual": phase,
        }

        # Rank-OR fusion tests whether the distinct detectors are complementary.
        # It is a transductive score, not a calibrated p-value or legal threshold.
        candidate_dir = args.out_dir
        candidate_dir.mkdir(parents=True, exist_ok=True)
        baseline_path = args.baseline_dir / f"{hashlib.sha256(sid.encode()).hexdigest()[:24]}.npz"
        vit_path = args.vit_dir / hashlib.sha256(sid.encode()).hexdigest()[:24] / "vit4ts.npz"
        for source_path in (baseline_path, vit_path):
            if not source_path.exists():
                continue
            with np.load(source_path, allow_pickle=False) as source:
                for key in source.files:
                    if key.startswith("score_"):
                        signals[key.removeprefix("score_")] = np.asarray(source[key], dtype=np.float64)
        fusion_candidates = [
            key for key in (
                "multiwindow_innovation", "prefix_phase_residual", "MatrixProfile",
                "Sub_PCA", "AP_k3_ovl",
            )
            if key in signals and (key != "prefix_phase_residual" or phase_meta["status"] == "ok")
            and np.asarray(signals[key]).shape == (len(x),)
            and np.isfinite(signals[key]).all()
        ]
        fusion_inputs = [] if args.without_fusion else fusion_candidates
        fusion = None
        if len(fusion_inputs) >= 2:
            ranks = np.vstack([rank_percentile(signals[key]) for key in fusion_inputs])
            fusion = np.sort(ranks, axis=0)[-2:].mean(axis=0)
            signals["rank2_fusion"] = fusion

        arrays = {
            "score_multiwindow_innovation": innovation.astype(np.float32),
        }
        if phase_meta["status"] == "ok":
            arrays["score_prefix_phase_residual"] = phase.astype(np.float32)
        if fusion is not None:
            arrays["score_rank2_fusion"] = fusion.astype(np.float32)
        metadata = {
            "id": sid,
            "group_id": str(row.group_id),
            "dataset": str(row.dataset),
            "train_end": int(row.train_end),
            "raw_sha256": raw_sha,
            "code_sha256": code_sha,
            "package_versions": package_versions,
            "methods": {
                "multiwindow_innovation": innovation_meta,
                "prefix_phase_residual": phase_meta,
                "rank2_fusion": {
                    "contract": "transductive zero-shot self-reference score; no labels",
                    "inputs": fusion_inputs,
                    "rule": "pointwise mean of the two largest empirical score percentiles",
                },
            },
        }
        arrays["meta_json"] = np.asarray(json.dumps(metadata, sort_keys=True))
        out_path = candidate_dir / f"{hashlib.sha256(sid.encode()).hexdigest()[:24]}.npz"
        np.savez_compressed(out_path, **arrays)
        print(json.dumps({
            "completed": i, "total": len(selection), "id": sid,
            "phase_status": phase_meta["status"], "phase_period": phase_meta["period"],
            "fusion_inputs": fusion_inputs,
            "output_sha256": sha256_file(out_path),
        }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
