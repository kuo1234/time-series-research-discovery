#!/usr/bin/env python3
"""Recompute H0/H-R/H-Q/H-RQ point scores on lab2."""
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

HERE = Path(__file__).resolve().parent
STAGE6 = HERE.parents[1]
RESEARCH = STAGE6.parent
GEO_DIR = STAGE6 / "agents/S6_GEO"
for path in (GEO_DIR, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from headroom_core import (
    SCORE_ARMS,
    compute_h0_hr_grids,
    make_headroom_scores,
    reference_affected_support,
)

import geo_run
import geo_core

GEO_ROOT = Path(os.environ.get("GEO_ROOT", Path.home() / "geo_pilot/core2612"))
LAB_CODE = geo_run.LAB_CODE
GPU_FRACTION = 0.30
RSS_LIMIT_GIB = 9.5
N_WINDOWS_MAX = 700


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2


def code_fingerprint() -> str:
    paths = (
        HERE / "headroom_core.py",
        HERE / "headroom_run.py",
        GEO_DIR / "geo_run.py",
        GEO_DIR / "geo_core.py",
        STAGE6 / "agents/S6_E1/e1_variants.py",
        RESEARCH / "stage5/agents/S5_P5/rr_features.py",
        LAB_CODE / "lab.py",
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def process_series(
    lab, rr, row, out_dir: Path, fingerprint: str, device: str, *, h0_only: bool = False
) -> dict:
    import torch

    name = str(row.series)
    target = out_dir / "scores" / f"{name}.npz"
    if target.is_file():
        with np.load(target, allow_pickle=False) as saved:
            required = (
                {"H0_x30", "H0_k3"}
                if h0_only
                else {f"{arm}_{stat}" for arm in SCORE_ARMS for stat in ("x30", "k3")}
            )
            if (
                str(saved["code_fingerprint"].item()) == fingerprint
                and required.issubset(saved.files)
            ):
                return {"series": name, "status": "SKIPPED_EXISTING"}

    t0 = time.perf_counter()
    values = geo_run.series_values(lab, name, bool(row.crop))
    starts, images = geo_run.render_windows(lab, values)
    if len(starts) != int(row.n_windows) or len(values) != int(row.T):
        raise RuntimeError(f"{name}: window/length mismatch with P4 index")
    if len(starts) > N_WINDOWS_MAX:
        raise RuntimeError(f"{name}: unexpectedly many windows ({len(starts)})")
    label = np.asarray(np.load(GEO_ROOT / f"S5_P4/store/labels/{name}.npy"), dtype=np.uint8)
    if bool(row.crop):
        label = label[:40_000]
    if label.shape != (len(values),) or set(np.unique(label)) - {0, 1}:
        raise RuntimeError(f"{name}: invalid or misaligned label vector")
    render_s = time.perf_counter() - t0

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev0.record()
    tok_a, _tok_b = geo_run.encode_ab(lab.enc().visual, images, device=device)
    ev1.record()
    torch.cuda.synchronize()
    encode_s = time.perf_counter() - t0
    encode_gpu_s = ev0.elapsed_time(ev1) / 1000.0
    del images, _tok_b
    tok_a = geo_core.round_tokens_fp16(tok_a)

    t0 = time.perf_counter()
    pcw_state = rr.fit_pcw_transform(tok_a, shrinkage=0.1)
    pcw_tokens = rr.apply_pcw_transform(tok_a, pcw_state)
    if h0_only:
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        grids_h0 = rr.e21_k3_x30_grids(
            pcw_tokens, starts, device=device, batch_windows=2
        )
        ev1.record()
        torch.cuda.synchronize()
        grid_gpu_s = ev0.elapsed_time(ev1) / 1000.0
        grids_hr = None
        grids_hr_sham = None
        ref_receipt = {}
    else:
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        grids_h0, grids_hr, grids_hr_sham, ref_receipt = compute_h0_hr_grids(
            pcw_tokens,
            starts,
            label,
            rr,
            device=device,
            batch_windows=2,
            sham_seed=20261211,
            series_key=name,
        )
        ev1.record()
        torch.cuda.synchronize()
        grid_gpu_s = ev0.elapsed_time(ev1) / 1000.0
    grids_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    if h0_only:
        scores = {
            f"H0_{stat}": np.asarray(
                lab.readout(grids_h0[stat], starts, len(values), 240), dtype=np.float64
            )
            for stat in ("x30", "k3")
        }
        q_receipts = {}
    else:
        scores, q_receipts = make_headroom_scores(
            lab,
            grids_h0,
            grids_hr,
            starts,
            label,
            len(values),
            grids_hr_sham=grids_hr_sham,
            sham_seed=int(ref_receipt["effective_series_seed"]),
        )
    readout_s = time.perf_counter() - t0
    binary_label = label.astype(bool)
    event_count = int(
        np.count_nonzero(binary_label & ~np.r_[False, binary_label[:-1]])
    )
    normal_points = int(np.count_nonzero(label == 0))
    support_by_arm = {
        "H0": {
            "query_windows": int(len(starts)),
            "events": event_count,
            "normal_points": normal_points,
        }
    }
    if not h0_only:
        h_r_affected = reference_affected_support(starts, label, ref_receipt)
        support_by_arm["H-R"] = {
            **h_r_affected,
            "reference_support": ref_receipt["query_reference_support"],
            "fallback_query_windows": int(ref_receipt["fallback_query_windows"]),
        }
        support_by_arm["H-R-sham"] = {
            "reference_support": ref_receipt["H-R-sham"]["query_reference_support"],
            "fallback_query_windows": int(
                ref_receipt["H-R-sham"]["fallback_query_windows"]
            ),
            "not_applicable_query_windows": int(
                ref_receipt["H-R-sham"]["not_applicable_query_windows"]
            ),
        }
        for stat in ("x30", "k3"):
            for arm in ("H-Q", "H-RQ"):
                support_by_arm.setdefault(arm, {})[stat] = q_receipts[stat][arm]
            support_by_arm.setdefault("H-Q-sham", {})[stat] = q_receipts[stat][
                "H-Q-sham"
            ]
    metadata = {
        "series": name,
        "group_id": str(row.group_id),
        "stratum": str(row.stratum),
        "T": int(len(values)),
        "n_windows": int(len(starts)),
        "crop": bool(row.crop),
        "render_s": render_s,
        "encode_s": encode_s,
        "encode_gpu_s": encode_gpu_s,
        "grid_s": grids_s,
        "grid_gpu_s": grid_gpu_s,
        "readout_s": readout_s,
        **ref_receipt,
        "q_receipts": q_receipts,
        "support_by_arm": support_by_arm,
        "sham_seed": 20261211,
        "series_sham_seed": ref_receipt.get("effective_series_seed"),
        "h0_only": h0_only,
        "gpu_peak_alloc_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "rss_peak_gib": rss_gib(),
    }
    out_dir.joinpath("scores").mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.stem + ".tmp.npz")
    np.savez(
        tmp,
        code_fingerprint=np.asarray(fingerprint),
        starts=starts,
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
        **{key: value.astype(np.float64) for key, value in scores.items()},
    )
    os.replace(tmp, target)
    return {"series": name, "status": "DONE", **metadata}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(os.environ.get("HEADROOM_OUT", Path.home() / "geo_pilot/headroom_a1_full")),
    )
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--shard", type=str, default="")
    parser.add_argument("--h0-only", action="store_true", help="run the preregistered H0/G0 parity pass only")
    args = parser.parse_args()

    for var in ("S4LAB_SP", "S4LAB_DEVICE", "S4LAB_WEIGHTS", "S4LAB_CACHE", "S4LAB_LEDGER"):
        if not os.environ.get(var):
            raise RuntimeError(f"{var} must be set (use launch_headroom_lab2.sh)")
    if os.environ["S4LAB_DEVICE"] != "cuda":
        raise RuntimeError("HEADROOM must run on lab2 CUDA")
    import torch

    import lab

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    lab.enc()
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
    pool = geo_run.load_pool()
    if (len(pool), pool.group_id.nunique()) != geo_run.POOL_EXPECTED:
        raise RuntimeError("P5 pool manifest mismatch")
    if args.only:
        wanted = [item for item in args.only.split(",") if item]
        pool = pool[pool.series.isin(wanted)]
        if len(pool) != len(wanted):
            raise RuntimeError("some --only series are not in the P5 pool")
    if args.shard:
        index, count = (int(item) for item in args.shard.split("/"))
        if count < 1 or not 0 <= index < count:
            raise ValueError("--shard must be i/n with 0 <= i < n")
        pool = pool.iloc[index::count]
    if args.limit:
        pool = pool.head(args.limit)

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = code_fingerprint()
    log_path = out_dir / "run_log.jsonl"
    started = time.perf_counter()
    done = skipped = 0
    import rr_features as rr

    for index, row in enumerate(pool.itertuples(index=False), 1):
        record = process_series(
            lab, rr, row, out_dir, fingerprint, "cuda", h0_only=args.h0_only
        )
        record["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with log_path.open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        if record["status"] == "SKIPPED_EXISTING":
            skipped += 1
        else:
            done += 1
        if rss_gib() > RSS_LIMIT_GIB:
            raise MemoryError(f"RSS {rss_gib():.2f} GiB exceeds {RSS_LIMIT_GIB} GiB")
        print(
            json.dumps(
                {
                    "i": index,
                    "of": len(pool),
                    "series": record["series"],
                    "status": record["status"],
                    "elapsed_s": round(time.perf_counter() - started, 1),
                    "rss_gib": round(rss_gib(), 2),
                }
            ),
            flush=True,
        )
    summary = {
        "done": done,
        "skipped": skipped,
        "wall_s": time.perf_counter() - started,
        "code_fingerprint": fingerprint,
        "device_name": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
    }
    print(json.dumps({"summary": summary}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
