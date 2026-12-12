"""S4_TRANS fixed, cache-only transition-surprise scoring for DEV-A."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import lab
from e8_pw_design import pw
from e20_equal_count import R, dist_stats

W = 240
STRIDE = 60
K_VALUES = (5, 20)
OUT = Path(os.environ.get("S4TRANS_OUT", Path(__file__).resolve().parent / "out"))
_GPU_LIMIT_SET = False


def _uniform_refs(n: int) -> np.ndarray:
    return np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))


def _timed_torch_call(fn):
    if lab.DEVICE != "cuda":
        return fn(), 0.0
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    result = fn()
    end.record()
    end.synchronize()
    return result, float(start.elapsed_time(end) / 1000.0)


def _cache_path(imgs: np.ndarray) -> Path:
    key = lab._sha(imgs)[:24] + "_12"
    return lab.CACHE / f"tok_{key}.npz"


def _load_cached_tokens(cache: Path, n_windows: int) -> np.ndarray:
    """Load layer-12 tokens directly; never call the lab encoder on a cache miss."""
    with np.load(cache) as z:
        if "L12" not in z.files:
            raise ValueError(f"cache has no L12 array: {cache}")
        tok = np.asarray(z["L12"], dtype=np.float32)
    if tok.ndim != 3 or tok.shape[0] != n_windows or tok.shape[1] != 225:
        raise ValueError(f"unexpected cached token shape {tok.shape}, expected ({n_windows},225,D)")
    return tok


def _space_context_neighbors(z: np.ndarray, starts: np.ndarray, ref: np.ndarray):
    """Top-20 reference antecedents per query, ranked by average-token cosine."""
    n = len(starts)
    pos = {int(s): i for i, s in enumerate(starts)}
    prev = np.asarray([pos.get(int(s) - W, -1) for s in starts], dtype=np.int64)
    succ = np.asarray([pos.get(int(s) + W, -1) for s in starts], dtype=np.int64)
    refs = np.asarray([r for r in ref if succ[r] >= 0], dtype=np.int64)
    neighbors = np.full((n, max(K_VALUES)), -1, dtype=np.int64)
    usable = np.zeros(n, dtype=np.int32)

    # Fixed similarity: cosine between patch-token means for whole windows.
    means = z.mean(axis=1, dtype=np.float32)
    means /= np.maximum(np.linalg.norm(means, axis=1, keepdims=True), 1e-12)
    ref_means = means[refs]
    ref_starts = starts[refs]
    succ_refs = succ[refs]

    for q in range(n):
        c = int(prev[q])
        if c < 0 or len(refs) == 0:
            continue
        qstart, cstart = int(starts[q]), int(starts[c])
        rs = starts[refs]
        ss = starts[succ_refs]
        # Exclude source and successor windows that overlap either query window.
        keep = ((np.abs(rs - qstart) >= W) & (np.abs(rs - cstart) >= W) &
                (np.abs(ss - qstart) >= W) & (np.abs(ss - cstart) >= W))
        local = np.flatnonzero(keep)
        usable[q] = len(local)
        if len(local) < 5:
            continue
        sims = ref_means[local] @ means[c]
        order = np.lexsort((refs[local], -sims))
        chosen = refs[local[order[:20]]]
        neighbors[q, :len(chosen)] = chosen
    return neighbors, usable, prev, succ


def _score_successors(z: np.ndarray, starts: np.ndarray, neighbors: np.ndarray,
                      usable: np.ndarray, fallback: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-patch OEWK k3 over top-k context-matched successor windows."""
    n, p, d = z.shape
    pos = {int(s): i for i, s in enumerate(starts)}
    succ = np.asarray([pos.get(int(s) + W, -1) for s in starts], dtype=np.int64)
    grid = np.asarray(fallback, dtype=np.float32).copy()
    valid = np.flatnonzero(usable >= k)
    if len(valid) == 0:
        return grid, usable
    zn = F.normalize(torch.from_numpy(np.asarray(z, dtype=np.float32)), dim=-1)
    torch.set_num_threads(min(4, max(1, int(os.environ.get("OMP_NUM_THREADS", "4")))))
    for a in range(0, len(valid), 4):
        qidx = valid[a:a + 4]
        rwin = neighbors[qidx, :k]
        sidx = succ[rwin]
        if np.any(sidx < 0):
            raise RuntimeError("internal error: selected antecedent lacks a successor")
        q = zn[torch.as_tensor(qidx, dtype=torch.long)]
        refs = zn[torch.as_tensor(sidx, dtype=torch.long)].reshape(len(qidx), k * p, d)
        sim = torch.bmm(q, refs.transpose(1, 2)).reshape(len(qidx), p, k, p).amax(dim=3)
        dist = 0.5 * (1.0 - sim)
        # k=5/20, so this is always the 3rd-smallest successor-window distance.
        val = torch.sort(dist, dim=2).values[:, :, 2]
        grid[qidx] = val.cpu().numpy()
    return grid, usable


def score_tokens(tok: np.ndarray, starts: np.ndarray, T: int,
                 route_seed: int | None = None) -> tuple[dict[str, np.ndarray], dict]:
    """Compute all frozen arms from cached layer-12 tokens; returns window grids + diagnostics."""
    global _GPU_LIMIT_SET
    if lab.DEVICE == "cuda" and not _GPU_LIMIT_SET:
        torch.cuda.set_per_process_memory_fraction(0.08)
        _GPU_LIMIT_SET = True
    raw = np.asarray(tok, dtype=np.float32)
    pcw = pw(raw, .1)
    ref = _uniform_refs(len(starts))
    allowed = np.abs(starts[:, None] - starts[ref][None, :]) >= W
    raw_stats, gpu_sec_raw = _timed_torch_call(lambda: dist_stats(raw, raw[ref], allowed))
    pcw_stats, gpu_sec_pcw = _timed_torch_call(lambda: dist_stats(pcw, pcw[ref], allowed))
    gpu_sec_ts = 0.0
    grids = {
        "RAW_X30": np.asarray(raw_stats["x30"], dtype=np.float32),
        "RAW_K3": np.asarray(raw_stats["k3"], dtype=np.float32),
        "PCW_K3": np.asarray(pcw_stats["k3"], dtype=np.float32),
    }
    for space, z in (("RAW", raw), ("PCW", pcw)):
        neighbors, usable, prev, succ = _space_context_neighbors(z, starts, ref)
        for k in K_VALUES:
            (g, _), elapsed = _timed_torch_call(
                lambda z=z, neighbors=neighbors, usable=usable, k=k:
                _score_successors(z, starts, neighbors, usable, grids["RAW_X30"], k))
            gpu_sec_ts += elapsed
            grids[f"TS_{space}_K{k}"] = g
        if space == "RAW":
            raw_diag = {"usable": usable, "prev": prev, "succ": succ}
        else:
            pcw_diag = {"usable": usable, "prev": prev, "succ": succ}

    # Point-rank fusion is formed after lab readout in run_one().
    fallback = {
        "TS_RAW_K5": raw_diag["usable"] < 5,
        "TS_RAW_K20": raw_diag["usable"] < 20,
        "TS_PCW_K5": pcw_diag["usable"] < 5,
        "TS_PCW_K20": pcw_diag["usable"] < 20,
    }
    diag = {
        "n_windows": int(len(starts)),
        "n_missing_context": int(np.sum(raw_diag["prev"] < 0)),
        "usable_raw_min": int(raw_diag["usable"].min()) if len(starts) else 0,
        "usable_pcw_min": int(pcw_diag["usable"].min()) if len(starts) else 0,
        "fallback": {k: int(v.sum()) for k, v in fallback.items()},
        "fallback_mask": fallback,
        "usable_raw": raw_diag["usable"],
        "usable_pcw": pcw_diag["usable"],
        "raw_reference_count": allowed.sum(1).astype(np.int32),
        "context_index": raw_diag["prev"],
        "successor_index": raw_diag["succ"],
        "reference_indices": ref,
        "gpu_seconds": gpu_sec_raw + gpu_sec_pcw + gpu_sec_ts,
    }
    if route_seed is not None:
        from e21a_router import routing_stats

        diag["routing_raw"] = routing_stats(raw_stats, allowed.sum(1), starts, route_seed)
        diag["routing_pcw"] = routing_stats(pcw_stats, allowed.sum(1), starts, route_seed)
    return grids, diag


def _rank01(x: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    x = np.asarray(x, dtype=float)
    return (rankdata(x, method="average") - 1.0) / max(1, len(x) - 1)


def _atomic_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _metric_record(score: np.ndarray, y: np.ndarray) -> dict:
    return {k: float(v) for k, v in lab.metrics(score, y).items()}


def _metric_worker(args) -> dict:
    score, y = args
    torch.set_num_threads(1)
    return _metric_record(score, y)


def run_one(row: pd.Series, outdir: Path, metric_pool=None) -> dict:
    name = str(row["name"])
    input_path = lab.DATA / f"{name}.csv"
    x, y, _ = lab.load_tsbad(name)
    if bool(row["crop"]):
        x, y = x[:40000], y[:40000]
    y = np.asarray(y, dtype=np.int64)
    T = len(x)
    starts = lab.starts_of(T, W, STRIDE)
    z = lab.own(x)
    imgs = np.stack([lab.draw(z[a:a + W]) for a in starts]).astype(np.uint8)
    cache = _cache_path(imgs)
    rec = {
        "series": name, "group": str(row["group"]), "stratum": str(row["stratum"]),
        "T": int(T), "n_windows": int(len(starts)), "n_positive": int(y.sum()),
        "cache_path": str(cache), "input_path": str(input_path), "gpu_seconds": 0.0,
        "input_sha256": _file_sha256(input_path),
    }
    if not cache.is_file():
        rec.update(status="cache_miss", cache_sha_key=cache.name)
        return rec

    try:
        tok = _load_cached_tokens(cache, len(starts))
    except Exception as e:
        rec.update(status="cache_invalid", cache_error=f"{type(e).__name__}: {e}")
        return rec
    grids, diag = score_tokens(tok, starts, T)
    points = {key: lab.readout(value, starts, T, W) for key, value in grids.items()}
    points["RANKAVG_TS_RAW_K20_RAW_X30"] = (
        _rank01(points["TS_RAW_K20"]) + _rank01(points["RAW_X30"])) / 2.0
    rec["gpu_seconds"] = float(diag["gpu_seconds"])
    rec["diagnostics"] = {
        k: v for k, v in diag.items()
        if k not in {"fallback_mask", "usable_raw", "usable_pcw", "context_index",
                     "successor_index", "reference_indices", "raw_reference_count",
                     "gpu_seconds"}
    }
    rec["fallback_count"] = diag["fallback"]

    short = hashlib.sha256(name.encode()).hexdigest()[:16]
    _atomic_npz(
        outdir / "windows" / f"{short}.npz",
        series=np.asarray(name), starts=starts, labels=y, reference_indices=diag["reference_indices"],
        context_index=diag["context_index"], successor_index=diag["successor_index"],
        usable_raw=diag["usable_raw"], usable_pcw=diag["usable_pcw"],
        raw_reference_count=diag["raw_reference_count"],
        fallback_raw_k5=diag["fallback_mask"]["TS_RAW_K5"],
        fallback_raw_k20=diag["fallback_mask"]["TS_RAW_K20"],
        fallback_pcw_k5=diag["fallback_mask"]["TS_PCW_K5"],
        fallback_pcw_k20=diag["fallback_mask"]["TS_PCW_K20"],
        **{f"grid_{k}": v for k, v in grids.items()},
        **{f"point_{k}": v for k, v in points.items()},
    )
    if y.sum() == 0:
        rec["status"] = "no_positive"
        return rec
    keys = list(points)
    if metric_pool is None:
        measured = [_metric_record(points[key], y) for key in keys]
    else:
        measured = metric_pool.map(_metric_worker, [(points[key], y) for key in keys])
    rec.update(status="ok", methods=dict(zip(keys, measured)))
    return rec


def write_summary(outdir: Path, manifest: Path):
    rows = []
    for f in sorted((outdir / "series").glob("*.json")):
        rows.append(json.loads(f.read_text()))
    rows.sort(key=lambda r: r["series"])
    flat = []
    for r in rows:
        x = {k: v for k, v in r.items() if k not in {"methods", "diagnostics", "fallback_count"}}
        for method, m in r.get("methods", {}).items():
            for metric, val in m.items():
                x[f"{method}|{metric}"] = val
        for method, count in r.get("fallback_count", {}).items():
            x[f"{method}|fallback_windows"] = count
        flat.append(x)
    csv_tmp = outdir / f"series_metrics.csv.{os.getpid()}.tmp"
    pd.DataFrame(flat).to_csv(csv_tmp, index=False)
    os.replace(csv_tmp, outdir / "series_metrics.csv")
    code_paths = [Path(__file__), Path(__file__).with_name("lab.py"),
                  Path(__file__).with_name("e8_pw_design.py"),
                  Path(__file__).with_name("e20_equal_count.py"),
                  Path(__file__).with_name("e3_whiten_mech.py"),
                  Path(__file__).with_name("e4_axis_debias.py"),
                  Path(__file__).with_name("e1_scale_align.py"),
                  Path(__file__).with_name("e21a_router.py")]
    try:
        import scipy
        import sklearn
        versions = {"numpy": np.__version__, "pandas": pd.__version__, "torch": torch.__version__,
                    "scipy": scipy.__version__, "scikit_learn": sklearn.__version__}
    except Exception as e:
        versions = {"version_error": str(e)}
    summary = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_rows": len(rows),
        "status_counts": {str(k): int(v) for k, v in
                          pd.Series([r["status"] for r in rows]).value_counts().items()},
        "n_forward": 0,
        "gpu_seconds": float(sum(float(r.get("gpu_seconds", 0.0)) for r in rows)),
        "device": lab.DEVICE,
        "resource_config": {
            "main_torch_threads": int(torch.get_num_threads()),
            "metric_workers": int(os.environ.get("S4_METRIC_WORKERS", "3")),
            "metric_worker_torch_threads": 1,
            "max_configured_cpu_threads": int(torch.get_num_threads()) +
                                          int(os.environ.get("S4_METRIC_WORKERS", "3")),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "NUMBA_NUM_THREADS": os.environ.get("NUMBA_NUM_THREADS"),
        },
        "manifest_path": str(manifest),
        "manifest_sha256": _file_sha256(manifest),
        "method_config": {
            "window": W, "stride": STRIDE, "reference_cap": R, "k_values": list(K_VALUES),
            "context_lag": W, "layer": 12, "cache_only": True,
            "similarity": "cosine_of_mean_patch_tokens",
            "fallback": "RAW_X30_when_context_missing_or_usable_candidates_less_than_K",
        },
        "code_sha256": {p.name: _file_sha256(p) for p in code_paths},
        "package_versions": versions,
    }
    _atomic_text(outdir / "run_summary.json", json.dumps(summary, indent=2) + "\n")
    hashed = []
    for p in sorted(list((outdir / "series").glob("*.json")) +
                    list((outdir / "windows").glob("*.npz")) + [outdir / "series_metrics.csv"]):
        hashed.append({"path": str(p.relative_to(outdir)), "bytes": p.stat().st_size,
                       "sha256": _file_sha256(p)})
    hash_tmp = outdir / f"sha256_manifest.csv.{os.getpid()}.tmp"
    pd.DataFrame(hashed).to_csv(hash_tmp, index=False)
    os.replace(hash_tmp, outdir / "sha256_manifest.csv")


def main():
    import sys

    torch.set_num_threads(min(4, max(1, int(os.environ.get("S4_TORCH_THREADS", "4")))))
    outdir = OUT
    (outdir / "series").mkdir(parents=True, exist_ok=True)
    (outdir / "windows").mkdir(parents=True, exist_ok=True)
    manifest = (Path(sys.argv[1]) if len(sys.argv) > 1
                else Path(__file__).with_name("e20_list.csv")).resolve()
    listing = pd.read_csv(manifest)
    done = set()
    for f in (outdir / "series").glob("*.json"):
        try:
            r = json.loads(f.read_text())
            if r.get("status") in {"ok", "no_positive"}:
                done.add(r["series"])
        except Exception:
            continue
    todo = listing[~listing["name"].isin(done)].reset_index(drop=True)
    print(json.dumps({"rows": len(listing), "done": len(done), "todo": len(todo),
                      "device": lab.DEVICE, "cache_only": True}), flush=True)
    workers = max(1, min(3, int(os.environ.get("S4_METRIC_WORKERS", "3"))))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        for _, row in todo.iterrows():
            rec = run_one(row, outdir, pool)
            key = hashlib.sha256(rec["series"].encode()).hexdigest()[:16]
            _atomic_text(outdir / "series" / f"{key}.json", json.dumps(rec, sort_keys=True) + "\n")
            if rec["status"] in {"cache_miss", "cache_invalid"}:
                with open(outdir / "cache_misses.jsonl", "a") as f:
                    item = {k: rec[k] for k in ("series", "cache_path", "status")}
                    if "cache_error" in rec:
                        item["cache_error"] = rec["cache_error"]
                    f.write(json.dumps(item) + "\n")
            print(json.dumps({
                "series": rec["series"], "status": rec["status"],
                "VUS_RAW_X30": rec.get("methods", {}).get("RAW_X30", {}).get("VUS_PR"),
                "VUS_TS_RAW_K20": rec.get("methods", {}).get("TS_RAW_K20", {}).get("VUS_PR"),
            }), flush=True)
    write_summary(outdir, manifest)


if __name__ == "__main__":
    main()
