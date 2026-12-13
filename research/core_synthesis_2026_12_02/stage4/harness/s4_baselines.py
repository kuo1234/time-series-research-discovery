#!/usr/bin/env python3
"""CPU baseline suite for Stage 4 development series.

TSB-AD-U detectors use the installed TSB-AD optimal hyperparameters and
find_length_rank convention. Output scores are expanded to original point
coordinates by the package wrappers (with a defensive check recorded below).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import detrend
from scipy.spatial import cKDTree
from numpy.lib.stride_tricks import sliding_window_view

SEED = 202712060001
DEFAULT_HOME = Path.home()


def sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def package_versions() -> dict[str, str]:
    out = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "stumpy", "numba", "TSB-AD"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not-installed"
    return out


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    scale = mad if mad > 1e-12 else (np.std(x) or 1.0)
    return (x - med) / scale


def num_knn1_m4(x: np.ndarray) -> np.ndarray:
    """Exact Stage-3 p2x_numeric contract for NUM_knn1_m4."""
    y = detrend(np.asarray(x, dtype=np.float64))
    sigma = 1.4826 * np.median(np.abs(y - np.median(y)))
    y = y / (sigma if sigma > 1e-12 else 1.0)
    m = 4
    X = np.ascontiguousarray(sliding_window_view(y, m), dtype=np.float64)
    n = len(X)
    if n <= m + 1:
        return np.zeros(len(x), dtype=np.float64)
    # The Stage-3 definition is an unnormalised Euclidean self-join with
    # |i-j|<m excluded. A 4-D exact KD-tree avoids materialising an N×N
    # distance matrix (which is not viable under the 8 GB CPU RAM cap).
    tree = cKDTree(X, compact_nodes=True, balanced_tree=True)
    kth = min(2 * m + 2, n)
    dist = np.empty(n, dtype=np.float64)
    for a in range(0, n, 8192):
        b = min(n, a + 8192)
        d, ix = tree.query(X[a:b], k=kth, workers=1)
        if kth == 1:
            d, ix = d[:, None], ix[:, None]
        for j in range(b - a):
            valid = np.abs(ix[j] - (a + j)) >= m
            if not np.any(valid):
                # Grow only the rare pathological query's neighbor list.
                d1, ix1 = tree.query(X[a + j], k=min(n, kth * 2), workers=1)
                valid1 = np.abs(ix1 - (a + j)) >= m
                dist[a + j] = float(np.min(np.asarray(d1)[valid1])) / np.sqrt(m)
            else:
                dist[a + j] = float(np.min(d[j, valid])) / np.sqrt(m)
    # Stage-3 point attribution: max score among subsequences covering point t.
    padded = np.r_[np.full(m - 1, -np.inf), dist, np.full(m - 1, -np.inf)]
    return sliding_window_view(padded, m).max(axis=1)[:len(x)]


def level_deviation(x: np.ndarray, width: int = 17) -> np.ndarray:
    """Stage-3 `lvl`: |median_17(prep(x)) - median(prep(x))|."""
    y = detrend(np.asarray(x, dtype=np.float64))
    scale = 1.4826 * np.median(np.abs(y - np.median(y)))
    y = y / (scale if scale > 1e-12 else 1.0)
    return np.abs(median_filter(y, size=width, mode="nearest") - np.median(y))


def _cover_subsequence(scores: np.ndarray, m: int, T: int) -> np.ndarray:
    """TSB-style center padding for STUMPY's (T-m+1) subsequence scores."""
    scores = np.asarray(scores, dtype=np.float64)
    left = m // 2
    out = np.full(T, float(np.min(scores)) if len(scores) else 0.0)
    right = max(0, T - left - len(scores))
    out[left:left + len(scores)] = scores
    if right:
        out[-right:] = float(np.min(scores)) if len(scores) else 0.0
    return out


def _run_tsb(x: np.ndarray, name: str, hp: dict) -> tuple[np.ndarray, dict]:
    from TSB_AD.model_wrapper import run_Unsupervise_AD
    from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict
    # Use the package's frozen optimal hyperparameter dictionary, without fitting labels.
    params = dict(Optimal_Uni_algo_HP_dict[name])
    params.update(hp)
    raw = run_Unsupervise_AD(name, np.asarray(x, dtype=np.float64).reshape(-1, 1), **params)
    if not isinstance(raw, np.ndarray):
        raise RuntimeError(str(raw))
    score = np.asarray(raw, dtype=np.float64).reshape(-1)
    if len(score) != len(x):
        raise RuntimeError(f"{name} wrapper returned {len(score)} rather than T={len(x)}")
    if not np.isfinite(score).all():
        raise RuntimeError(f"{name} returned non-finite scores")
    return score, {"package_wrapper": name, "hyperparameters": params, "returned_length": len(score)}


def _period(x: np.ndarray) -> int:
    from TSB_AD.utils.slidingWindows import find_length_rank
    return max(3, int(find_length_rank(np.asarray(x).reshape(-1, 1), rank=1)))


def _run_kshape(x: np.ndarray, period: int) -> tuple[np.ndarray, dict]:
    """Use the named TSB-AD KShapeAD estimator, avoiding a broken wrapper alias.

    In the installed TSB-AD version, `run_KShapeAD` dispatches to SAND despite
    the estimator class existing. We therefore call that package estimator
    directly, with its documented cluster count and rank-1 period window.
    """
    from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict
    from TSB_AD.models.KShapeAD import KShapeAD
    hp = dict(Optimal_Uni_algo_HP_dict["KShapeAD"])
    rank = int(hp.get("periodicity", 1))
    from TSB_AD.utils.slidingWindows import find_length_rank
    window = max(3, int(find_length_rank(np.asarray(x).reshape(-1, 1), rank=rank)))
    clf = KShapeAD(n_clusters=20, window_size=window, n_jobs=1)
    data = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    clf.fit(data)
    score = np.asarray(clf.getAnomalyScore(data), dtype=np.float64).reshape(-1)
    if len(score) != len(x) or not np.isfinite(score).all():
        raise RuntimeError(f"KShapeAD invalid score shape/value: {score.shape}")
    return score, {"estimator": "TSB_AD.models.KShapeAD.KShapeAD", "hyperparameters": hp,
                   "n_clusters": 20, "window_size": window, "padding": "package reverse-windowing"}


def discord_multiscale(x: np.ndarray, period: int, scales=(0.5, 1.0, 2.0)) -> tuple[np.ndarray, dict]:
    import stumpy
    T = len(x)
    score_by_scale = {}
    for factor in scales:
        m = int(np.clip(round(period * factor), 3, max(3, min(T // 4, 4096))))
        profile = stumpy.stump(np.asarray(x, dtype=np.float64), m=m, ignore_trivial=True)
        raw = np.asarray(profile[:, 0], dtype=np.float64)
        point = _cover_subsequence(raw, m, T)
        score_by_scale[str(factor)] = robust_z(point)
    # Max of robust-z discord scores across the three predeclared scales.
    combined = np.maximum.reduce(list(score_by_scale.values()))
    return combined, {"period": period, "scale_scores": {k: "robust_z" for k in score_by_scale}}


def ab_join_train_prefix(x: np.ndarray, train_end: int, period: int) -> tuple[np.ndarray, dict]:
    """Subsequence queries against only train-prefix subsequences via STUMPY AB-join."""
    import stumpy
    T = len(x)
    m = int(np.clip(period, 3, max(3, T // 4)))
    train = np.asarray(x[:train_end], dtype=np.float64)
    test = np.asarray(x, dtype=np.float64)
    if len(train) < m or T < m:
        return np.full(T, np.nan), {"period": m, "status": "NA_train_short"}
    train_sub = sliding_window_view(train, m)
    # `T_B` is fixed to the train prefix, so no test subsequence enters the memory.
    profile = stumpy.stump(test, m=m, T_B=train, ignore_trivial=False)
    vals = np.asarray(profile[:, 0], dtype=np.float64)
    vals[~np.isfinite(vals)] = 0.0
    point = _cover_subsequence(vals, m, T)
    return point, {"period": m, "n_train_subsequences": len(train_sub),
                   "n_test_subsequences": len(vals), "reference": "train_prefix_only",
                   "distance": "STUMPY z-normalized Euclidean AB-join"}


def load_series_file(data_dir: Path, row) -> tuple[dict, dict]:
    path = data_dir / (hashlib.sha256(row.id.encode()).hexdigest()[:24] + ".npz")
    if not path.exists():
        path = data_dir / (hashlib.sha256(row.id.encode()).hexdigest()[:24]) / "series.npz"
    with np.load(path, allow_pickle=False) as z:
        required = {"x", "sha256"}
        missing = required.difference(z.files)
        if missing:
            raise ValueError(f"{path}: missing label-free fields {sorted(missing)}")
        # Baselines need only raw numeric values and their input hash. Do not
        # access labels, event metadata, or the source metadata JSON.
        rec = {key: z[key] for key in required}
    return rec, {}


def run_one_array(
    row, x: np.ndarray, raw_sha256: str, out_dir: Path, selected: list[str],
    *, include_auxiliary: bool = True, input_npz_sha256: str | None = None,
    input_file_sha256: str | None = None, include_train_ab_join: bool = True,
    auxiliary_methods: list[str] | None = None,
    omitted_methods: dict[str, str] | None = None,
) -> dict:
    x = np.asarray(x, dtype=np.float64)
    T = len(x)
    train_end = min(int(row.train_end), T)
    period = _period(x)
    scores: dict[str, np.ndarray] = {}
    provenance: dict[str, dict] = {}
    failed: dict[str, str] = {}
    methods = {
        "MatrixProfile": "MatrixProfile",
        "Sub_PCA": "Sub_PCA",
        "POLY": "POLY",
        "IForest": "IForest",
        "KShapeAD": "KShapeAD",
        "Sub_KNN": "Sub_KNN",
    }
    for method in selected:
        if method not in methods:
            continue
        try:
            if method == "KShapeAD":
                score, prov = _run_kshape(x, period)
                scores[method] = score
                provenance[method] = prov
                continue
            hp = {}
            if method == "IForest":
                hp["slidingWindow"] = period
            score, prov = _run_tsb(x, method, hp)
            scores[method] = score
            provenance[method] = prov
        except Exception as exc:
            failed[method] = repr(exc)
    if include_auxiliary:
        default_auxiliary = {
            "discord_multiscale", "train_AB_join", "NUM_knn1_m4", "lvl", "DIFF",
        }
        requested_auxiliary = (
            default_auxiliary if auxiliary_methods is None else set(auxiliary_methods)
        )
        unknown_auxiliary = requested_auxiliary - default_auxiliary
        if unknown_auxiliary:
            raise ValueError(f"unknown auxiliary baseline methods: {sorted(unknown_auxiliary)}")
        if "discord_multiscale" in requested_auxiliary:
            try:
                scores["discord_multiscale"], provenance["discord_multiscale"] = discord_multiscale(x, period)
            except Exception as exc:
                failed["discord_multiscale"] = repr(exc)
        if "train_AB_join" in requested_auxiliary and include_train_ab_join:
            try:
                scores["train_AB_join"], provenance["train_AB_join"] = ab_join_train_prefix(x, train_end, period)
            except Exception as exc:
                failed["train_AB_join"] = repr(exc)
        if "NUM_knn1_m4" in requested_auxiliary:
            scores["NUM_knn1_m4"] = num_knn1_m4(x)
            provenance["NUM_knn1_m4"] = {
                "implementation": "Stage 3 p2x_numeric.knn_profile, m=4, robust detrend scale",
            }
        if "lvl" in requested_auxiliary:
            scores["lvl"] = level_deviation(x)
            provenance["lvl"] = {
                "implementation": "Stage 3 s3_method.ch_lvl, median_filter width=17, nearest edge",
            }
        if "DIFF" in requested_auxiliary:
            scores["DIFF"] = np.abs(np.diff(x, prepend=x[0]))
            provenance["DIFF"] = {"implementation": "abs(diff(x, prepend=x[0]))"}
    for method, score in scores.items():
        if np.asarray(score).shape != (T,):
            raise RuntimeError(f"{row.id} {method} score shape {np.asarray(score).shape}, expected {(T,)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{hashlib.sha256(row.id.encode()).hexdigest()[:24]}.npz"
    payload = {f"score_{k}": np.asarray(v, dtype=np.float32) for k, v in scores.items()}
    payload["meta_json"] = np.asarray(json.dumps({
        "id": row.id, "dataset": row.dataset, "family": row.family, "T": T, "train_end": train_end,
        "raw_sha256": str(raw_sha256), "input_npz_sha256": input_npz_sha256,
        "input_file_sha256": input_file_sha256 or input_npz_sha256,
        "run_seed": SEED, "period": period,
        "code_sha256": args_code_sha256,
        "package_versions": args_package_versions,
        "group_id": getattr(row, "group_id", None),
        "omitted_methods": omitted_methods or {},
        "methods": provenance, "failed": failed, "thread_caps": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "NUMBA_NUM_THREADS": os.environ.get("NUMBA_NUM_THREADS"),
        },
        "labels_read": False,
        "sealed_paths_read": False,
        "metrics_computed": False,
    }, sort_keys=True))
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{target.stem}.", suffix=".npz", dir=out_dir
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        np.savez_compressed(temporary, **payload)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return {"id": row.id, "dataset": row.dataset, "family": row.family, "T": T,
            "status": "ok", "path": str(target), "output_sha256": file_sha256(target),
            "method_count": len(scores), "failed": failed}


def run_one(row, data_dir: Path, out_dir: Path, selected: list[str],
            *, include_auxiliary: bool = True,
            auxiliary_methods: list[str] | None = None) -> dict:
    rec, _source_meta = load_series_file(data_dir, row)
    return run_one_array(
        row, rec["x"], str(rec["sha256"].item()), out_dir, selected,
        include_auxiliary=include_auxiliary,
        auxiliary_methods=auxiliary_methods,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=DEFAULT_HOME / "core2612/S4_BENCH/data/dev_series_v1.csv")
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_HOME / "core2612/S4_BENCH/data/series")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_HOME / "core2612/S4_BENCH/out/baselines")
    ap.add_argument("--dataset", choices=["TSB-AD-U", "UCR-Archive-2021"], default=None)
    ap.add_argument("--unique-only", action="store_true",
                    help="drop UCR-Archive rows already represented in TSB-AD-U (keep TSB keys)")
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--methods", nargs="*", default=["MatrixProfile", "Sub_PCA", "POLY",
                                                       "IForest", "KShapeAD", "Sub_KNN"])
    ap.add_argument("--methods-only", action="store_true",
                    help="run only the explicitly selected TSB-AD methods; skip auxiliary profiles")
    ap.add_argument(
        "--auxiliary-methods", nargs="*",
        choices=("discord_multiscale", "train_AB_join", "NUM_knn1_m4", "lvl", "DIFF"),
        default=None,
        help="select auxiliary profiles when they are enabled (default: all existing auxiliaries)",
    )
    args = ap.parse_args()
    global args_code_sha256, args_package_versions
    args_code_sha256 = file_sha256(Path(__file__).resolve())
    args_package_versions = package_versions()
    np.random.seed(SEED % (2**32))
    manifest = pd.read_csv(
        args.manifest,
        usecols=["id", "dataset", "family", "T", "train_end"],
    )
    if args.dataset:
        manifest = manifest[manifest.dataset == args.dataset]
    if args.unique_only:
        matches = manifest["ucr_archive_match"].fillna("").astype(str)
        manifest = manifest[(manifest.dataset == "TSB-AD-U") |
                            ((manifest.dataset == "UCR-Archive-2021") & matches.eq(""))]
    if args.ids:
        manifest = manifest[manifest.id.isin(args.ids)]
    manifest = manifest.sort_values(["dataset", "family", "id"])
    if args.limit:
        manifest = manifest.head(args.limit)
    rows, t0 = [], time.perf_counter()
    for i, row in enumerate(manifest.itertuples(index=False), start=1):
        tic = time.perf_counter()
        result = run_one(row, args.data_dir, args.out_dir, args.methods,
                         include_auxiliary=not args.methods_only,
                         auxiliary_methods=args.auxiliary_methods)
        result["cpu_seconds"] = time.perf_counter() - tic
        rows.append(result)
        print(json.dumps({"completed": i, "total": len(manifest), **result}, default=str), flush=True)
    summary = {"n_series": len(rows), "cpu_seconds": time.perf_counter() - t0,
               "results": rows, "seed": SEED, "numpy_seed": SEED % (2**32),
               "code_sha256": args_code_sha256, "package_versions": args_package_versions}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"run_{int(time.time())}.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
