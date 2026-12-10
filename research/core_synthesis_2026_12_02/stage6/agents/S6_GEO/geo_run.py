#!/usr/bin/env python3
"""S6_GEO runner (PREREG_GEO v1): one forward per sequence, last layer a and b, arms G0-G4.

Only point scores are saved (never tokens).  Resumable: a sequence whose score file exists with the
same code fingerprint is skipped.

Environment (set by launch_geo_lab2.sh):  S4LAB_SP, S4LAB_DEVICE=cuda, S4LAB_WEIGHTS, S4LAB_CACHE,
S4LAB_LEDGER, GEO_ROOT (data root), GEO_OUT (output dir).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STAGE6 = HERE.parents[1]
RESEARCH = STAGE6.parent
for rel in ("stage5/agents/S5_P5", "stage6/agents/S6_E1"):
    path = RESEARCH / rel
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

GEO_ROOT = Path(os.environ.get("GEO_ROOT", Path.home() / "geo_pilot/core2612"))
LAB_CODE = GEO_ROOT / "S4_MAIN/lab_remote/code"
if str(LAB_CODE) not in sys.path:
    sys.path.insert(0, str(LAB_CODE))

BATCH_SIZE = 64  # == lab.enc() / ForkEncoder bs (the PCW_x30 baseline contract)
GPU_FRACTION = 0.30  # 13.8 GB of 46 GB (<= 18 GB budget)
RSS_LIMIT_GIB = 9.5
CODE_FILES = ("geo_core.py", "geo_run.py")
POOL_EXPECTED = (511, 381)
N_WINDOWS_MAX = 700


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2  # Linux: KiB


def code_fingerprint() -> str:
    digest = hashlib.sha256()
    for name in CODE_FILES:
        digest.update((HERE / name).read_bytes())
    digest.update((STAGE6 / "agents/S6_E1/e1_variants.py").read_bytes())
    digest.update((RESEARCH / "stage5/agents/S5_P5/rr_features.py").read_bytes())
    digest.update((LAB_CODE / "lab.py").read_bytes())
    return digest.hexdigest()[:16]


def load_pool() -> pd.DataFrame:
    from p5_data import read_d_a_metadata_pool

    pool, _ = read_d_a_metadata_pool(
        e21_csv=LAB_CODE / "e21_list.csv",
        sequence_index_csv=GEO_ROOT / "S5_P4/store/sequence_index.csv",
        exclusion_csv=GEO_ROOT / "S5_P5/inputs/p5_training_lineage_exclusion_v1.csv",
    )
    if (len(pool), pool.group_id.nunique()) != POOL_EXPECTED:
        raise RuntimeError(f"pool must be 511 series / 381 groups, got {len(pool)}/{pool.group_id.nunique()}")
    return pool


def series_values(lab, name: str, crop: bool) -> np.ndarray:
    """Data column only (same as p5_parity.data_only_series)."""
    frame = pd.read_csv(lab.DATA / f"{name}.csv", usecols=["Data"])
    values = frame["Data"].to_numpy(dtype=np.float64)
    if crop:
        values = values[:40_000]
    if values.ndim != 1 or len(values) < 240 or not np.isfinite(values).all():
        raise RuntimeError(f"{name}: invalid signal")
    return values


def render_windows(lab, values: np.ndarray):
    """Identical to p5_parity.sequence_tokens up to the encoder."""
    starts = lab.starts_of(len(values), 240, 60).astype(np.int64)
    normalized = lab.own(values)
    images = np.stack([lab.draw(normalized[int(s): int(s) + 240]) for s in starts]).astype(np.uint8)
    return starts, images


def encode_ab(visual, images: np.ndarray, *, device: str, batch_size: int = BATCH_SIZE):
    """ONE shared 11-block pass; last block branches into a (standard) and b (no block-input residual)."""
    from e1_variants import encode_variants

    out = encode_variants(visual, images, ["a", "b"], device=device, batch_size=batch_size)
    n = len(images)
    return (out["a"].float().numpy().reshape(n, 225, -1), out["b"].float().numpy().reshape(n, 225, -1))


def process_series(lab, rr, geo_core, row, out_dir: Path, fingerprint: str, device: str) -> dict:
    import torch

    name = str(row.series)
    target = out_dir / "scores" / f"{name}.npz"
    if target.is_file():
        with np.load(target, allow_pickle=False) as saved:
            if str(saved["code_fingerprint"].item()) == fingerprint:
                return {"series": name, "status": "SKIPPED_EXISTING"}
    timing: dict[str, float] = {}
    t0 = time.perf_counter()
    values = series_values(lab, name, bool(row.crop))
    starts, images = render_windows(lab, values)
    if len(starts) != int(row.n_windows) or len(values) != int(row.T):
        raise RuntimeError(f"{name}: window/length mismatch with the P4 index")
    if len(starts) > N_WINDOWS_MAX:
        raise RuntimeError(f"{name}: unexpectedly many windows ({len(starts)})")
    timing["render_s"] = time.perf_counter() - t0

    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev0.record()
    tok_a, tok_b = encode_ab(lab.enc().visual, images, device=device)
    ev1.record()
    torch.cuda.synchronize()
    timing["encode_s"] = time.perf_counter() - t0
    timing["encode_gpu_s"] = ev0.elapsed_time(ev1) / 1000.0
    del images
    tok_a, tok_b = geo_core.round_tokens_fp16(tok_a), geo_core.round_tokens_fp16(tok_b)
    token_stats = {
        "a_mean_norm": float(np.linalg.norm(tok_a, axis=-1).mean()),
        "b_mean_norm": float(np.linalg.norm(tok_b, axis=-1).mean()),
        "a_max_abs": float(np.abs(tok_a).max()),
        "b_max_abs": float(np.abs(tok_b).max()),
    }

    t0 = time.perf_counter()
    ev0.record()
    grids, state_meta = geo_core.compute_arm_grids(tok_a, tok_b, starts, device=device, rr=rr)
    ev1.record()
    torch.cuda.synchronize()
    timing["pcw_grid_s"] = time.perf_counter() - t0
    timing["grid_gpu_s"] = ev0.elapsed_time(ev1) / 1000.0
    del tok_a, tok_b

    t0 = time.perf_counter()
    scores = geo_core.arm_point_scores(grids, starts, len(values), lab.readout)
    timing["readout_s"] = time.perf_counter() - t0

    out_dir.joinpath("scores").mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.stem + ".tmp.npz")
    np.savez(tmp, code_fingerprint=np.asarray(fingerprint), starts=starts,
             **{key: value.astype(np.float64) for key, value in scores.items()})
    os.replace(tmp, target)
    record = {
        "series": name, "status": "DONE", "group": str(row.group_id), "stratum": str(row.stratum),
        "T": int(len(values)), "n_windows": int(len(starts)), "crop": bool(row.crop),
        **timing, **token_stats, **state_meta,
        "gpu_peak_alloc_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
        "rss_peak_gib": rss_gib(),
    }
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("GEO_OUT", Path.home() / "geo_pilot/out")))
    parser.add_argument("--only", type=str, default="", help="comma-separated series names (smoke/parity)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard", type=str, default="", help="i/n: process every n-th series starting at i")
    args = parser.parse_args()

    for var in ("S4LAB_SP", "S4LAB_DEVICE", "S4LAB_WEIGHTS", "S4LAB_CACHE", "S4LAB_LEDGER"):
        if not os.environ.get(var):
            raise RuntimeError(f"{var} must be set (see launch_geo_lab2.sh)")
    if os.environ["S4LAB_DEVICE"] != "cuda":
        raise RuntimeError("GEO runs on CUDA only")
    import torch

    import lab  # noqa: E402  (kuo lab.py, read-only copy)
    import geo_core  # noqa: E402
    import rr_features as rr  # noqa: E402

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    lab.enc()  # builds ForkEncoder (verifies the weight SHA); also sets the 0.08 memory fraction ...
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)  # ... which we raise to 0.30 (13.8 GB)
    pool = load_pool()
    if args.only:
        wanted = [s for s in args.only.split(",") if s]
        pool = pool[pool.series.isin(wanted)]
        if len(pool) != len(wanted):
            raise RuntimeError("some --only series are not in the pool")
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        pool = pool.iloc[i::n]
    if args.limit:
        pool = pool.head(args.limit)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = code_fingerprint()
    log_path = out_dir / "run_log.jsonl"
    started = time.perf_counter()
    done = skipped = 0
    for i, row in enumerate(pool.itertuples(index=False), 1):
        record = process_series(lab, rr, geo_core, row, out_dir, fingerprint, "cuda")
        record["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with log_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        if record["status"] == "SKIPPED_EXISTING":
            skipped += 1
        else:
            done += 1
        if rss_gib() > RSS_LIMIT_GIB:
            raise MemoryError(f"RSS {rss_gib():.2f} GiB exceeds the {RSS_LIMIT_GIB} GiB budget")
        print(json.dumps({"i": i, "of": len(pool), "series": record["series"], "status": record["status"],
                          "elapsed_s": round(time.perf_counter() - started, 1),
                          "rss_gib": round(rss_gib(), 2)}), flush=True)
    summary = {"done": done, "skipped": skipped, "wall_s": time.perf_counter() - started,
               "code_fingerprint": fingerprint, "device_name": torch.cuda.get_device_name(0),
               "torch": torch.__version__}
    print(json.dumps({"summary": summary}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
