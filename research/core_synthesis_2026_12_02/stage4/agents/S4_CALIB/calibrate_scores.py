#!/usr/bin/env python3
"""Train-prefix calibration of the four S4_MAIN E20 ViT4TS arms.

Run only on kuo. This script intentionally reads token cache files directly and
never calls lab.tokens(), so a cache miss cannot trigger a model forward.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if (HERE / "dependencies").is_dir():
    sys.path.insert(0, str(HERE / "dependencies"))
sys.path.insert(0, str(HERE))
import lab  # noqa: E402
from e20_equal_count import R, dist_stats  # noqa: E402
from e8_pw_design import pw  # noqa: E402

W = 240
STRIDE = 60
ALPHAS = (0.01, 0.005)
ARMS = ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")
METHODS = ("Q_prefix", "Conformal_window_p", "Robust_z", "POT")
SEED = 202712070401


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cached_tokens(imgs: np.ndarray) -> tuple[np.ndarray | None, str, str]:
    key = lab._sha(imgs)[:24] + "_12"
    path = lab.CACHE / f"tok_{key}.npz"
    if not path.is_file():
        return None, "cache_miss", str(path)
    try:
        with np.load(path) as data:
            if "L12" not in data:
                return None, "cache_missing_L12", str(path)
            tokens = np.asarray(data["L12"])
    except Exception as exc:  # an in-progress/invalid cache is a skip, never an encode
        return None, f"cache_read_error:{type(exc).__name__}", str(path)
    return tokens, "cache_hit", str(path)


def point_vectors(grids: np.ndarray) -> np.ndarray:
    """Map each 15x15 view grid through the frozen i96 readout to 240 points."""
    import torch
    import i96_core as core

    g = torch.from_numpy(
        np.nan_to_num(np.asarray(grids, dtype=np.float32).reshape(-1, 15, 15),
                      nan=0.0, posinf=0.0, neginf=0.0)
    )
    v = core.grid_to_window_vectors(g, core.coarse_centres()).cpu().numpy()
    return np.asarray(v, dtype=np.float64)


def stitch(vectors: np.ndarray, starts: np.ndarray, total: int) -> tuple[np.ndarray, np.ndarray]:
    out = np.zeros(total, dtype=np.float64)
    count = np.zeros(total, dtype=np.int32)
    for vec, start in zip(vectors, starts):
        start = int(start)
        end = min(start + W, total)
        n = end - start
        if n > 0:
            out[start:end] += np.asarray(vec[:n], dtype=np.float64)
            count[start:end] += 1
    valid = count > 0
    out[valid] /= count[valid]
    return out, count


def window_top10(vectors: np.ndarray) -> np.ndarray:
    n = max(1, int(np.ceil(0.10 * vectors.shape[1])))
    return np.partition(vectors, vectors.shape[1] - n, axis=1)[:, -n:].mean(axis=1)


def event_intervals(y: np.ndarray) -> list[tuple[int, int]]:
    z = np.asarray(y, dtype=bool)
    edges = np.diff(np.r_[False, z, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def count_runs(mask: np.ndarray) -> int:
    z = np.asarray(mask, dtype=bool)
    return int(np.sum(z & ~np.r_[False, z[:-1]]))


def fit_pot(values: np.ndarray, alpha: float) -> tuple[float, str]:
    from scipy.stats import genpareto

    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 40:
        return np.nan, "pot_insufficient_prefix"
    u = float(np.quantile(x, 0.90))
    excess = x[x > u] - u
    if len(excess) < 30 or not np.all(np.isfinite(excess)):
        return np.nan, "pot_fewer_than_30_excesses"
    try:
        shape, loc, scale = genpareto.fit(excess, floc=0.0)
        pu = len(excess) / len(x)
        q = float(genpareto.ppf(1.0 - alpha / pu, shape, loc=0.0, scale=scale))
        threshold = u + q
        if not np.isfinite(threshold):
            return np.nan, "pot_nonfinite_threshold"
        return threshold, "ok"
    except Exception as exc:
        return np.nan, f"pot_fit_error:{type(exc).__name__}"


def classify_point_scores(
    train_scores: np.ndarray, test_scores: np.ndarray, train_end: int, total: int,
    alpha: float,
) -> dict[str, tuple[np.ndarray | None, float, str]]:
    t = np.arange(total)
    train_mask = (t < train_end) & np.isfinite(train_scores)
    test_mask = t >= train_end
    vals = np.asarray(train_scores[train_mask], dtype=float)
    out: dict[str, tuple[np.ndarray | None, float, str]] = {}
    if not len(vals):
        for method in ("Q_prefix", "Robust_z", "POT"):
            out[method] = (None, np.nan, "no_finite_train_point_scores")
        return out

    q = float(np.quantile(vals, 1.0 - alpha))
    pred = test_mask & np.isfinite(test_scores) & (test_scores > q)
    out["Q_prefix"] = (pred, q, "ok")

    from scipy.stats import norm

    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    zthr = med + float(norm.ppf(1.0 - alpha)) * 1.4826 * mad
    pred = test_mask & np.isfinite(test_scores) & (test_scores > zthr)
    out["Robust_z"] = (pred, zthr, "ok")

    pthr, status = fit_pot(vals, alpha)
    if np.isfinite(pthr):
        pred = test_mask & np.isfinite(test_scores) & (test_scores > pthr)
        out["POT"] = (pred, pthr, "ok")
    else:
        out["POT"] = (None, pthr, status)
    return out


def conformal_window_p(
    cal_scores: np.ndarray, cal_starts: np.ndarray,
    query_scores: np.ndarray, query_starts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """LOO/block p-values; temporal-overlap calibration windows are removed."""
    p = np.full(len(query_scores), np.nan, dtype=float)
    nref = np.zeros(len(query_scores), dtype=np.int32)
    valid_cal = np.isfinite(cal_scores)
    for i, (score, start) in enumerate(zip(query_scores, query_starts)):
        keep = valid_cal & (np.abs(cal_starts - start) >= W)
        n = int(keep.sum())
        nref[i] = n
        if n == 0 or not np.isfinite(score):
            continue
        p[i] = (1.0 + np.sum(cal_scores[keep] >= score)) / (n + 1.0)
    return p, nref


def series_rows(
    row: pd.Series, *, pilot: bool,
) -> tuple[list[dict], dict, str]:
    # Labels are touched here only for prefix eligibility and post-train evaluation.
    name = str(row["name"])
    x, y, train_end = lab.load_tsbad(name)
    data_files = list(lab.DATA.glob(name + ".csv"))
    data_path = data_files[0] if data_files else None
    data_sha256 = sha256_file(data_path) if data_path is not None else ""
    if bool(row["crop"]):
        x, y = x[:40000], y[:40000]
    y = np.asarray(y, dtype=np.int8)
    train_end = min(max(int(train_end), 0), len(y))
    starts = lab.starts_of(len(x), W, STRIDE).astype(np.int64)
    train_windows = (starts + W) <= train_end
    n_train_windows = int(train_windows.sum())
    audit = {
        "series": name, "group": str(row["group"]), "stratum": str(row["stratum"]),
        "train_end": train_end, "n_train_windows": n_train_windows,
        "n_train_anomaly_points": int(np.sum(y[:train_end] > 0)),
        "train_prefix_normal": bool(np.all(y[:train_end] == 0)),
        "cache_status": "", "cache_path": "", "data_path": str(data_path or ""),
        "data_sha256": data_sha256, "status": "",
    }
    if not audit["train_prefix_normal"]:
        audit["status"] = "excluded_contaminated_train_prefix"
        return [], audit, "prefix_not_normal"
    if n_train_windows < 2:
        audit["status"] = "excluded_fewer_than_2_train_windows"
        return [], audit, "too_few_train_windows"

    z = lab.own(x)
    imgs = np.stack([lab.draw(z[int(s):int(s) + W]) for s in starts]).astype(np.uint8)
    tok, cache_status, cache_path = load_cached_tokens(imgs)
    audit["cache_status"] = cache_status
    audit["cache_path"] = cache_path
    if tok is None:
        audit["status"] = cache_status
        return [], audit, cache_status
    if len(tok) != len(starts):
        audit["status"] = "cache_shape_mismatch"
        return [], audit, "cache_shape_mismatch"

    # Freeze common train-prefix references, uniformly reducing to R if needed.
    train_idx = np.flatnonzero(train_windows)
    ref_idx = train_idx if len(train_idx) <= R else np.unique(
        np.linspace(0, len(train_idx) - 1, R).round().astype(int)
    )
    ref_idx = train_idx[ref_idx]
    ref_starts = starts[ref_idx]
    query_allowed = np.abs(starts[:, None] - ref_starts[None, :]) >= W
    n_ref_each = query_allowed.sum(axis=1)
    test_query = starts + W > train_end
    cal_query = train_windows & (n_ref_each > 0)
    test_query_scored = test_query & (n_ref_each > 0)

    all_scores: dict[str, np.ndarray] = {}
    spaces = (("RAW", tok.astype(np.float32)), ("PCW", pw(tok, .1).astype(np.float32)))
    for space, features in spaces:
        grids = dist_stats(features, features[ref_idx], query_allowed)
        for stat in ("k3", "x30"):
            all_scores[f"{space}_{stat}"] = np.asarray(grids[stat], dtype=np.float32)

    out_rows: list[dict] = []
    total = len(y)
    test_point_mask = np.arange(total) >= train_end
    normal_test = test_point_mask & (y == 0)
    test_events = [(max(a, train_end), b) for a, b in event_intervals(y) if b > train_end]

    for arm in ARMS:
        grid = all_scores[arm]
        vectors = point_vectors(grid)
        point_train, count_train = stitch(vectors[cal_query], starts[cal_query], total)
        point_test, count_test = stitch(vectors[test_query_scored], starts[test_query_scored], total)
        point_train[count_train == 0] = np.nan
        point_test[count_test == 0] = np.nan

        cal_ix = np.flatnonzero(cal_query & (n_ref_each > 0))
        query_ix = np.flatnonzero(test_query_scored)
        cal_window_scores = window_top10(vectors[cal_ix])
        query_window_scores = window_top10(vectors[query_ix])
        cal_window_starts = starts[cal_ix]
        query_window_starts = starts[query_ix]
        pvalues, p_n = conformal_window_p(
            cal_window_scores, cal_window_starts, query_window_scores, query_window_starts
        )

        point_method_predictions: dict[tuple[str, float], tuple[np.ndarray | None, float, str]] = {}
        for alpha in ALPHAS:
            fitted = classify_point_scores(point_train, point_test, train_end, total, alpha)
            for method, value in fitted.items():
                point_method_predictions[(method, alpha)] = value

            # Window -> point is fixed to OR over query windows covering each test point.
            conf_pred = np.zeros(total, dtype=bool)
            hit = np.isfinite(pvalues) & (pvalues < alpha)
            for s in query_window_starts[hit]:
                lo, hi = max(int(s), train_end), min(int(s) + W, total)
                if hi > lo:
                    conf_pred[lo:hi] = True
            conf_status = "ok" if np.isfinite(pvalues).any() else "no_conformal_reference"
            point_method_predictions[("Conformal_window_p", alpha)] = (
                conf_pred if conf_status == "ok" else None,
                float(np.nanmin(pvalues)) if np.isfinite(pvalues).any() else np.nan,
                conf_status,
            )

        for alpha in ALPHAS:
            for method in METHODS:
                pred, threshold, status = point_method_predictions[(method, alpha)]
                if pred is None:
                    fp = np.nan
                    far = np.nan
                    n_episodes = np.nan
                    episodes_per_1k = np.nan
                    hits = np.nan
                    recall = np.nan
                else:
                    pred = np.asarray(pred, dtype=bool) & test_point_mask
                    fp_mask = pred & normal_test
                    fp = int(fp_mask.sum())
                    far = float(fp / normal_test.sum()) if normal_test.any() else np.nan
                    n_episodes = count_runs(fp_mask)
                    episodes_per_1k = (
                        float(n_episodes * 1000.0 / normal_test.sum())
                        if normal_test.any() else np.nan
                    )
                    hits = int(sum(bool(np.any(pred[a:b])) for a, b in test_events))
                    recall = float(hits / len(test_events)) if test_events else np.nan
                out_rows.append({
                    "series": name, "group": str(row["group"]), "stratum": str(row["stratum"]),
                    "arm": arm, "calibrator": method, "alpha": alpha,
                    "train_end": train_end, "n_train_reference_windows": len(ref_idx),
                    "n_calibration_windows": int(len(cal_ix)),
                    "n_calibration_points": int(np.isfinite(point_train[:train_end]).sum()),
                    "n_test_points": int(test_point_mask.sum()),
                    "n_normal_test_points": int(normal_test.sum()),
                    "n_test_events": int(len(test_events)), "event_hits": hits,
                    "event_recall": recall, "false_positive_points": fp, "point_far": far,
                    "false_positive_episodes": n_episodes,
                    "false_episodes_per_1k": episodes_per_1k,
                    "threshold_or_min_p": threshold, "status": status,
                    "conformal_query_windows": int(len(query_ix)),
                    "conformal_query_windows_scored": int(np.isfinite(pvalues).sum()),
                    "conformal_nonoverlap_cal_n_median": (
                        float(np.median(p_n[np.isfinite(pvalues)]))
                        if np.isfinite(pvalues).any() else 0.0
                    ),
                    "conformal_nonoverlap_cal_n_min": (
                        int(np.min(p_n[np.isfinite(pvalues)]))
                        if np.isfinite(pvalues).any() else 0
                    ),
                    "conformal_nonoverlap_cal_n_max": (
                        int(np.max(p_n[np.isfinite(pvalues)]))
                        if np.isfinite(pvalues).any() else 0
                    ),
                    "conformal_min_p": (
                        float(np.nanmin(pvalues)) if np.isfinite(pvalues).any() else np.nan
                    ),
                })

    audit["status"] = "scored"
    audit["n_cached_windows"] = int(len(tok))
    audit["n_test_events"] = int(len(test_events))
    return out_rows, audit, "scored"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pilot", "full"), required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--manifest", type=Path, default=HERE / "e20_list.csv")
    ap.add_argument("--outdir", type=Path, default=HERE.parent / "results")
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    manifest = pd.read_csv(args.manifest)
    manifest["crop"] = manifest["crop"].astype(str).str.lower().eq("true")
    gpu_seconds = 0.0
    if lab.DEVICE == "cuda":
        import torch
        torch.cuda.set_per_process_memory_fraction(0.08)
        torch.cuda.init()
    if args.mode == "pilot":
        # Pilot eligibility is label-based only for the allowed clean-prefix check.
        selected = []
        for _, r in manifest.iterrows():
            x, y, tr = lab.load_tsbad(str(r["name"]))
            if bool(r["crop"]):
                x, y = x[:40000], y[:40000]
            tr = min(max(int(tr), 0), len(x))
            if tr == 0:
                continue
            # Do not inspect test labels to choose pilot rows.
            if np.all(np.asarray(y[:tr]) == 0):
                z = lab.own(x)
                starts = lab.starts_of(len(x), W, STRIDE)
                imgs = np.stack([lab.draw(z[int(s):int(s) + W]) for s in starts]).astype(np.uint8)
                key = lab._sha(imgs)[:24] + "_12"
                if (lab.CACHE / f"tok_{key}.npz").is_file():
                    selected.append(r)
            if len(selected) >= args.limit:
                break
        rows_iter = selected
    else:
        rows_iter = [r for _, r in manifest.iterrows()]

    per_series: list[dict] = []
    audits: list[dict] = []
    completed = set()
    for i, r in enumerate(rows_iter, 1):
        if lab.DEVICE == "cuda":
            torch.cuda.synchronize()
            gpu_start = torch.cuda.Event(enable_timing=True)
            gpu_end = torch.cuda.Event(enable_timing=True)
            gpu_start.record()
        rows, audit, status = series_rows(r, pilot=args.mode == "pilot")
        if lab.DEVICE == "cuda":
            gpu_end.record()
            torch.cuda.synchronize()
            gpu_seconds += gpu_start.elapsed_time(gpu_end) / 1000.0
        audits.append(audit)
        per_series.extend(rows)
        if status == "scored":
            completed.add(str(r["name"]))
        pd.DataFrame(per_series).to_csv(args.outdir / f"{args.mode}_per_series.csv", index=False)
        pd.DataFrame(audits).to_csv(args.outdir / f"{args.mode}_eligibility_audit.csv", index=False)
        print(json.dumps({
            "mode": args.mode, "i": i, "n": len(rows_iter), "series": str(r["name"]),
            "status": status, "rows": len(rows), "elapsed_s": round(time.time() - t0, 1),
        }), flush=True)

    code_names = [
        "lab.py", "e20_equal_count.py", "e8_pw_design.py",
        "e1_scale_align.py", "e3_whiten_mech.py", "e4_axis_debias.py",
    ]
    code_files = [Path(__file__).resolve()]
    for name in code_names:
        candidate = HERE / name
        if not candidate.exists():
            candidate = HERE / "dependencies" / name
        code_files.append(candidate)
    for module_name in ("i96_core", "i94_pipeline"):
        code_files.extend(lab.SP.glob(f"assets/remote/**/{module_name}.py"))
    code_hashes = {p.name: sha256_file(p) for p in code_files if p.exists()}
    code_hash = hashlib.sha256(
        "".join(f"{k}:{v}\n" for k, v in sorted(code_hashes.items())).encode()
    ).hexdigest()
    input_hashes = [str(a["data_sha256"]) for a in audits if a.get("data_sha256")]
    for a in audits:
        if a["cache_status"] == "cache_hit":
            input_hashes.append(sha256_file(Path(a["cache_path"])))
    manifest_hash = sha256_file(args.manifest)
    input_hash = hashlib.sha256(
        (manifest_hash + "".join(sorted(input_hashes))).encode()
    ).hexdigest()
    import scipy
    import torch

    run = {
        "agent": "S4_CALIB", "mode": args.mode, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
        "n_manifest": len(manifest), "n_considered": len(rows_iter), "n_scored": len(completed),
        "n_metric_rows": len(per_series), "n_cache_misses": sum(a["cache_status"] == "cache_miss" for a in audits),
        "command": sys.argv,
        "encode_forwards": 0, "device": lab.DEVICE, "gpu_seconds": round(gpu_seconds, 3),
        "code_sha256": code_hash, "code_file_sha256": code_hashes,
        "manifest_sha256": manifest_hash, "inputs_sha256": input_hash,
        "versions": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                     "scipy": scipy.__version__, "torch": torch.__version__},
        "seed": SEED, "alphas": ALPHAS, "arms": ARMS, "calibrators": METHODS,
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    output_paths = [
        args.outdir / f"{args.mode}_per_series.csv",
        args.outdir / f"{args.mode}_eligibility_audit.csv",
    ]
    run["outputs_sha256"] = {
        p.name: sha256_file(p) for p in output_paths if p.is_file()
    }
    (args.outdir / f"{args.mode}_run.json").write_text(json.dumps(run, indent=2) + "\n")
    # Required ledger: zero forward, CPU-only scoring from pre-existing tokens.
    entry = {
        "agent": "S4_CALIB", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": f"{args.mode} train-prefix calibration on cached DEV-A tokens; no encode",
        "n_forward": 0, "gpu_seconds": round(gpu_seconds, 3), "device": lab.DEVICE,
        "code_sha256": code_hash, "inputs_sha256": input_hash, "status": "ok",
    }
    ledger = Path(os.environ.get("S4LAB_LEDGER", Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"))
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    agent_ledger = args.outdir / "agent_ledger.jsonl"
    with agent_ledger.open("a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    print(json.dumps(run, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
