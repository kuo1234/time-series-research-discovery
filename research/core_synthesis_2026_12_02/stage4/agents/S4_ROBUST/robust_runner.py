#!/usr/bin/env python3
"""S4_ROBUST: label-free robust-statistics/reference ablations on cached layer-12 tokens.

This runner intentionally never calls lab.tokens(): cache misses are recorded and skipped,
so no forward/encode can occur. Run on kuo with S4LAB_DEVICE=cpu for the pilot.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import multiprocessing as mp
import json
import os
import platform
import sys
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lab  # noqa: E402

R = 400
Q_VALUES = (5, 10, 20)
SEED = 202712070401
_METRIC_POOL = None
_GPU_SECONDS = 0.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def token_cache_path(imgs: np.ndarray) -> Path:
    key = lab._sha(imgs)[:24] + "_12"
    return lab.CACHE / f"tok_{key}.npz"


def uniform_refs(indices: np.ndarray) -> np.ndarray:
    indices = np.asarray(indices, dtype=int)
    if len(indices) <= R:
        return indices
    return indices[np.unique(np.linspace(0, len(indices) - 1, R).round().astype(int))]


def zca(x: np.ndarray, lam: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    mu = x.mean(0)
    xc = x - mu
    cov = xc.T @ xc / len(xc)
    cov = (1 - lam) * cov + lam * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    vals, vecs = np.linalg.eigh(cov)
    return mu, vecs @ np.diag(vals ** -0.5) @ vecs.T


def pcw_fit(tok: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Fit per-position mean + pooled ZCA on keep windows; transform every window."""
    n, npos, dim = tok.shape
    keep = np.asarray(keep, dtype=bool)
    if int(keep.sum()) < 2:
        raise ValueError(f"need >=2 retained windows, got {int(keep.sum())}")
    z = tok.astype(np.float64, copy=False)
    pos_mean = z[keep].mean(axis=0, keepdims=True)
    centered = (z[keep] - pos_mean).reshape(-1, dim)
    mu, wm = zca(centered, 0.1)
    return (((z - pos_mean) - mu) @ wm).reshape(n, npos, dim).astype(np.float32)


def distance_grids(
    feat: np.ndarray,
    starts: np.ndarray,
    ref_ids: np.ndarray,
    *,
    device: str,
    batch: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-query-window [patch] k3 and x30 OEWK distances."""
    import torch
    import torch.nn.functional as F

    global _GPU_SECONDS
    gpu_t0 = None
    if device == "cuda":
        torch.cuda.synchronize()
        gpu_t0 = time.perf_counter()
    torch.set_num_threads(max(1, min(4, int(os.environ.get("OMP_NUM_THREADS", "4")))))
    dev = torch.device(device)
    zq = F.normalize(torch.from_numpy(np.asarray(feat, np.float32)).to(dev), dim=-1)
    zr = F.normalize(torch.from_numpy(np.asarray(feat[ref_ids], np.float32)).to(dev), dim=-1)
    n, npos, dim = zq.shape
    nr = zr.shape[0]
    flat = zr.reshape(nr * npos, dim)
    ref_starts = np.asarray(starts)[ref_ids]
    allowed_np = np.abs(np.asarray(starts)[:, None] - ref_starts[None, :]) >= 240
    allowed = torch.from_numpy(allowed_np).to(dev)
    k3_out, x30_out = [], []

    for a in range(0, n, batch):
        q = zq[a:a + batch]
        sims = (q.reshape(-1, dim) @ flat.T).view(q.shape[0], npos, nr, npos).amax(3)
        d = 0.5 * (1.0 - sims)
        mask = allowed[a:a + batch]
        d = d.masked_fill(~mask[:, None, :], float("inf"))
        srt = torch.sort(d, dim=2).values
        cnt = mask.sum(1).clamp(min=1).long()
        k3 = cnt.clamp(max=3)
        k30 = ((3 * cnt + 9) // 10).clamp(min=1)
        finite = torch.where(torch.isfinite(srt), srt, torch.zeros_like(srt))
        k3g = torch.gather(srt, 2, (k3 - 1)[:, None, None].expand(-1, npos, 1)).squeeze(2)
        k3g = torch.where(torch.isfinite(k3g), k3g, torch.zeros_like(k3g))
        x30g = (finite * (torch.arange(nr, device=dev)[None, None, :] < k30[:, None, None])).sum(2)
        x30g = x30g / k30[:, None]
        k3_out.append(k3g.cpu().numpy().astype(np.float32))
        x30_out.append(x30g.cpu().numpy().astype(np.float32))
    if gpu_t0 is not None:
        torch.cuda.synchronize()
        _GPU_SECONDS += time.perf_counter() - gpu_t0
    return np.concatenate(k3_out), np.concatenate(x30_out)


def window_rank(x30_grid: np.ndarray, q: int) -> tuple[np.ndarray, np.ndarray]:
    """Stable label-free exclusion; per-window score is mean over the 225 patch locations."""
    scores = np.asarray(x30_grid, dtype=np.float64).mean(axis=1)
    finite = np.isfinite(scores)
    ranked = np.flatnonzero(finite)[np.lexsort((np.flatnonzero(finite), -scores[finite]))]
    n_exclude = int(np.ceil(q * len(scores) / 100))
    n_exclude = min(n_exclude, max(0, int(finite.sum()) - 2))
    excluded = np.zeros(len(scores), dtype=bool)
    excluded[ranked[:n_exclude]] = True
    return ~excluded, scores


def _metric_worker(args):
    # Keep the four-process VUS pool from multiplying into an oversubscribed
    # OMP/MKL/Numba thread pool; the parent uses up to four threads for matrix work.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[key] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except ImportError:
        pass
    score, labels = args
    return lab.metrics(score, labels)


def verify_gpu_slot() -> None:
    lock = Path(os.environ.get("S4_GPU_LOCK", ""))
    if lock.name not in ("gpu_slot4.lock", "gpu_slot5.lock") or not lock.is_dir():
        raise SystemExit("CUDA requires an acquired S4_LEDGER gpu_slot4/5 lock (S4_GPU_LOCK).")
    count = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    )
    if sum(bool(line.strip()) for line in count.splitlines()) >= 6:
        raise SystemExit("CUDA refused: six or more compute processes are already running.")
    mem = subprocess.check_output(["free", "-g"], text=True)
    available = int(mem.splitlines()[1].split()[6])
    if available < 20:
        raise SystemExit(f"CUDA refused: only {available} GiB available RAM.")


def score_variant(
    name: str,
    grids: tuple[np.ndarray, np.ndarray],
    starts: np.ndarray,
    T: int,
    labels: np.ndarray,
    row: dict,
    point_scores: dict[str, np.ndarray],
    window_arrays: dict[str, np.ndarray],
    metric_jobs: list[tuple[str, str, np.ndarray, np.ndarray]],
) -> None:
    for stat, arr in zip(("k3", "x30"), grids):
        window_arrays[f"{name}__{stat}"] = np.asarray(arr, dtype=np.float16)
        score = lab.readout(arr, starts, T, 240).astype(np.float32)
        point_scores[f"{name}__{stat}"] = score
        metric_jobs.append((name, stat, score, labels))


def list_for_run(list_csv: Path, pilot: bool) -> pd.DataFrame:
    data = pd.read_csv(list_csv)
    if not pilot:
        return data

    # Length-only pilot selection. Count physical lines without parsing Label values.
    def length_only(name: str, crop: bool) -> int:
        path = Path(lab.DATA) / f"{name}.csv"
        with path.open("rb") as f:
            n = sum(1 for _ in f) - 1
        return min(n, 40000) if crop else n

    data = data.copy()
    data["__length"] = [
        length_only(r["name"], bool(r["crop"])) for _, r in data.iterrows()
    ]
    quotas = {"MULTI": 7, "UCR": 7, "NONUCR": 6}
    selected = []
    for stratum, quota in quotas.items():
        sub = data[data.stratum == stratum].sort_values(["__length", "name"]).head(quota)
        selected.append(sub)
    return pd.concat(selected).drop(columns="__length").reset_index(drop=True)


def process_one(r: pd.Series, arrays_dir: Path, device: str, batch: int) -> tuple[dict | None, str | None]:
    name = str(r["name"])
    x, labels, _ = lab.load_tsbad(name)
    if bool(r["crop"]):
        x, labels = x[:40000], labels[:40000]
    T = len(x)
    z = lab.own(x)
    starts = lab.starts_of(T, 240, 60)
    imgs = np.stack([lab.draw(z[s:s + 240]) for s in starts]).astype(np.uint8)
    cache_file = token_cache_path(imgs)
    if not cache_file.exists():
        return None, f"cache_miss,{name},{len(starts)},{cache_file.name}"
    with np.load(cache_file) as cached:
        tok = cached["L12"].astype(np.float32)
    if tok.shape != (len(starts), 225, 896):
        return None, f"cache_shape,{name},{tok.shape}"
    if not np.any(labels > 0):
        return None, f"no_positive_label,{name}"

    n = len(starts)
    base_ref = uniform_refs(np.arange(n))
    row = {
        "series": name,
        "group": str(r["group"]),
        "stratum": str(r["stratum"]),
        "T": T,
        "n_windows": n,
        "cache_file": cache_file.name,
        "cache_sha256": sha256_file(cache_file),
    }
    windows: dict[str, np.ndarray] = {}
    points: dict[str, np.ndarray] = {}
    metric_jobs: list[tuple[str, str, np.ndarray, np.ndarray]] = []

    # Raw-x30 label-free ranking, and mandated raw baselines.
    raw_grids = distance_grids(tok, starts, base_ref, device=device, batch=batch)
    score_variant("raw", raw_grids, starts, T, labels, row, points, windows, metric_jobs)
    raw_rank_source = raw_grids[1]

    # Full-data PCW and mandatory PCW baselines.
    pcw_full = pcw_fit(tok, np.ones(n, dtype=bool))
    pcw_grids = distance_grids(pcw_full, starts, base_ref, device=device, batch=batch)
    score_variant("PCW", pcw_grids, starts, T, labels, row, points, windows, metric_jobs)

    # Use raw-x30 ordering for T-PCW and for the reference-denoising axis.
    raw_keeps = {}
    for q in Q_VALUES:
        raw_keeps[q], _ = window_rank(raw_rank_source, q)

    # T-PCW: change Sigma only; ordinary reference candidate pool.
    tpcw_features = {}
    tpcw_grids = {}
    for q in Q_VALUES:
        feats = pcw_fit(tok, raw_keeps[q])
        grids = distance_grids(feats, starts, base_ref, device=device, batch=batch)
        if q == 10:
            tpcw_features[q] = feats
            tpcw_grids[q] = grids
        score_variant(f"T-PCW_q{q}", grids, starts, T, labels, row, points, windows, metric_jobs)
        if q != 10:
            del feats

    # IR-PCW: full-PCW initialization; each of two rounds excludes high previous-PCW-x30 windows.
    for q in Q_VALUES:
        previous_x30 = pcw_grids[1]
        for iteration in (1, 2):
            keep, _ = window_rank(previous_x30, q)
            feats = pcw_fit(tok, keep)
            grids = distance_grids(feats, starts, base_ref, device=device, batch=batch)
            score_variant(f"IR{iteration}-PCW_q{q}", grids, starts, T, labels, row, points, windows, metric_jobs)
            previous_x30 = grids[1]

    # SP-REF and the 2x2 sigma x reference factorization. The candidate reference pool
    # is cleaned first, then uniformly subsampled to R, matching the baseline R contract.
    sp_ref_ids = {}
    sp_ref_grids = {}
    for q in Q_VALUES:
        clean, _ = window_rank(raw_rank_source, q)
        sp_ref_ids[q] = uniform_refs(np.flatnonzero(clean))
        sp_ref_grids[q] = distance_grids(pcw_full, starts, sp_ref_ids[q], device=device, batch=batch)
        score_variant(f"SP-REF_q{q}", sp_ref_grids[q], starts, T, labels, row, points, windows, metric_jobs)

    # Factorial q=10: both covariance and references contaminated/cleaned.
    tpcw_ref10 = distance_grids(
        tpcw_features[10], starts, sp_ref_ids[10], device=device, batch=batch
    )
    score_variant("T-PCW+SP-REF_q10", tpcw_ref10, starts, T, labels, row, points, windows, metric_jobs)

    # Parallelize all per-series VUS-PR/AUC computations across four 1-thread workers.
    if _METRIC_POOL is None:
        measured = [lab.metrics(score, y) for _, _, score, y in metric_jobs]
    else:
        measured = list(_METRIC_POOL.map(_metric_worker, [(score, y) for _, _, score, y in metric_jobs]))
    for (variant, stat, _, _), metric in zip(metric_jobs, measured):
        row[f"{variant}|{stat}|VUS_PR"] = metric["VUS_PR"]
        row[f"{variant}|{stat}|AUC_PR"] = metric["AUC_PR"]

    # Save all per-window, per-patch grids and pointwise stitched scores remotely.
    arrays_dir.mkdir(parents=True, exist_ok=True)
    safe_name = hashlib.sha1(name.encode()).hexdigest()[:12]
    np.savez_compressed(
        arrays_dir / f"{safe_name}.npz",
        series=np.asarray(name),
        starts=starts.astype(np.int32),
        **windows,
        **{f"point__{k}": v for k, v in points.items()},
    )
    row["window_array"] = f"window_scores/{safe_name}.npz"
    row["window_array_sha256"] = sha256_file(arrays_dir / f"{safe_name}.npz")
    row["n_excluded_q5"] = int((~raw_keeps[5]).sum())
    row["n_excluded_q10"] = int((~raw_keeps[10]).sum())
    row["n_excluded_q20"] = int((~raw_keeps[20]).sum())
    row["n_ref_sp10"] = int(len(sp_ref_ids[10]))
    return row, None


def main() -> int:
    global _METRIC_POOL
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", default=str(HERE / "e20_list.csv"))
    parser.add_argument("--pilot", action="store_true", help="length-only <=20 series pilot")
    parser.add_argument("--max-series", type=int, default=0)
    parser.add_argument("--device", default=os.environ.get("S4LAB_DEVICE", "cpu"))
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--tag", default="pilot")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(max(1, min(4, int(os.environ.get("OMP_NUM_THREADS", "4")))))
    if args.device == "cuda":
        verify_gpu_slot()
        torch.cuda.set_per_process_memory_fraction(0.08)
    elif args.device != "cpu":
        raise SystemExit("device must be cpu or cuda")
    metric_workers = max(1, min(4, int(os.environ.get("S4_METRIC_WORKERS", "4"))))
    _METRIC_POOL = concurrent.futures.ProcessPoolExecutor(
        max_workers=metric_workers, mp_context=mp.get_context("spawn")
    )

    data = list_for_run(Path(args.list), args.pilot)
    if args.max_series:
        data = data.head(args.max_series)
    out_csv = HERE / f"robust_{args.tag}.csv"
    miss_csv = HERE / f"robust_{args.tag}_skipped.csv"
    arrays_dir = HERE / "window_scores"
    selection_file = HERE / f"robust_{args.tag}_list.csv"
    if args.pilot:
        data.to_csv(selection_file, index=False)
    import sklearn
    manifest_path = HERE / f"robust_{args.tag}_manifest.json"
    manifest = {
        "agent": "S4_ROBUST",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "device": args.device,
        "threads_per_cpu_process": max(1, min(4, int(os.environ.get("OMP_NUM_THREADS", "4")))),
        "metric_workers": metric_workers,
        "seed": SEED,
        "bootstrap_replicates": 10_000,
        "input_list": Path(args.list).name,
        "input_list_sha256": sha256_file(Path(args.list)),
        "runner_sha256": sha256_file(Path(__file__)),
        "prereg_sha256": sha256_file(HERE / "PREREG_S4_ROBUST.md"),
        "pilot": args.pilot,
        "n_requested": int(len(data)),
        "pilot_selection_rule": "shortest by line-count within strata, quotas MULTI=7/UCR=7/NONUCR=6; label column never parsed"
        if args.pilot else None,
        "selection_file": selection_file.name if args.pilot else None,
        "selection_file_sha256": sha256_file(selection_file) if args.pilot else None,
        "output_csv": out_csv.name,
        "cache_policy": "read-only; cache miss skipped; lab.tokens never called",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    done = set()
    if out_csv.exists():
        done = set(pd.read_csv(out_csv)["series"].astype(str))
    rows = []
    if out_csv.exists():
        rows.extend(pd.read_csv(out_csv).to_dict(orient="records"))
    misses = []
    if miss_csv.exists():
        misses.extend(pd.read_csv(miss_csv).astype(str).to_dict(orient="records"))
    t0 = time.time()
    try:
        for i, (_, r) in enumerate(data.iterrows(), 1):
            if str(r["name"]) in done:
                continue
            print(f"[{i}/{len(data)}] {r['stratum']} {r['name']}", flush=True)
            try:
                row, issue = process_one(r, arrays_dir, args.device, args.batch)
            except Exception as exc:  # keep a recoverable per-series log
                row, issue = None, f"error,{r['name']},{type(exc).__name__},{str(exc)}"
            if issue:
                misses.append({"issue": issue})
                pd.DataFrame(misses).to_csv(miss_csv, index=False)
                print(f"SKIP {issue}", flush=True)
                continue
            rows.append(row)
            done.add(str(r["name"]))
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(json.dumps({
                "series": row["series"],
                "PCW_k3": round(row["PCW|k3|VUS_PR"], 4),
                "TPCW10_k3": round(row["T-PCW_q10|k3|VUS_PR"], 4),
                "SPREF10_k3": round(row["SP-REF_q10|k3|VUS_PR"], 4),
                "IR2_10_k3": round(row["IR2-PCW_q10|k3|VUS_PR"], 4),
                "elapsed_s": round(time.time() - t0, 1),
            }), flush=True)
    finally:
        _METRIC_POOL.shutdown(wait=True)
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["n_scored"] = int(len(done))
    manifest["n_skipped"] = int(len(misses))
    manifest["gpu_seconds"] = round(_GPU_SECONDS, 3)
    if out_csv.exists():
        manifest["output_csv_sha256"] = sha256_file(out_csv)
    if miss_csv.exists():
        manifest["skipped_csv_sha256"] = sha256_file(miss_csv)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    ledger_record = {
        "agent": "S4_ROBUST",
        "utc": manifest["finished_utc"],
        "purpose": "label-free T-PCW/IR-PCW/SP-REF cached-token scoring",
        "n_forward": 0,
        "gpu_seconds": round(_GPU_SECONDS, 3),
        "device": args.device,
        "code_sha256": manifest["runner_sha256"],
        "inputs_sha256": manifest["input_list_sha256"],
        "status": "ok" if not misses else "partial_cache_misses",
    }
    lab.LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with lab.LEDGER.open("a") as f:
        f.write(json.dumps(ledger_record) + "\n")
    print(f"done={len(done)} skipped={len(misses)} elapsed_s={time.time()-t0:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
