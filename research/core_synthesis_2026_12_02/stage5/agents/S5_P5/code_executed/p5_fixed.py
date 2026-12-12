#!/usr/bin/env python3
"""Cache-label-blind Stage-4 FIXED readout for the frozen P5 DEV pool."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
HOME = Path.home()
P5_ROOT = HOME / "core2612/S5_P5"
P5_RESULTS = P5_ROOT / "results"
S4_CODE = HOME / "core2612/S4_MAIN/lab_remote/code"
P4_CODE = HOME / "core2612/S5_P4/code"
P4_FIXED_CODE = HOME / "core2612/S5_P4/code"
FIXED_SCORE_ROOT = P5_ROOT / "scores/nonlearning/FIXED"
FIXED_RECEIPT_ROOT = P5_RESULTS / "nonlearning_fixed"
FIXED_SUMMARY = P5_RESULTS / "nonlearning_fixed_summary.json"
LINEAGE_SHA256 = "50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142"

for path in (
    HERE,
    P4_CODE,
    S4_CODE,
    HOME / "core2612/S5_P2/code",
    HOME / "core2612/S5_P3/code",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import lab  # noqa: E402
from p5_development import (  # noqa: E402
    append_gpu_ledger,
    host_available_gib,
    load_pool,
    sha256_file,
    write_json,
)
from p5_parity import data_only_series  # noqa: E402
import s5_p4_a1_fixed as p4fixed  # noqa: E402


def require_fixed_gpu() -> dict:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("P5 FIXED inference requires the shared CUDA slot")
    if os.environ.get("S4LAB_WEIGHTS") != str(p4fixed.WEIGHTS):
        raise RuntimeError("P5 FIXED inference requires the pinned Stage-4 weights")
    lock_dir = os.environ.get("S5P5_GPU_LOCK_DIR")
    if not lock_dir or not Path(lock_dir).is_dir():
        raise RuntimeError("P5 FIXED inference requires a shared GPU slot lock")
    available = host_available_gib()
    if available < 20:
        raise RuntimeError(f"Host available memory must be >=20 GiB, found {available}")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.08, device=0)
    return {
        "device": torch.cuda.get_device_name(0),
        "slot_lock_dir": lock_dir,
        "host_available_gib": available,
        "per_process_memory_fraction": 0.08,
        "weights_path": str(p4fixed.WEIGHTS),
        "weights_sha256": sha256_file(p4fixed.WEIGHTS),
    }


def score_development_fixed() -> dict:
    if FIXED_SUMMARY.exists():
        raise FileExistsError(f"Refusing to overwrite FIXED summary: {FIXED_SUMMARY}")
    gpu = require_fixed_gpu()
    P5_ROOT.joinpath("tmp").mkdir(parents=True, exist_ok=True)
    FIXED_SCORE_ROOT.mkdir(parents=True, exist_ok=True)
    FIXED_RECEIPT_ROOT.mkdir(parents=True, exist_ok=True)
    lab.CACHE = HOME / "core2612/S4_MAIN/lab_remote/cache"
    pool, audit = load_pool()
    s4, mu, model, preprocess, draw_image, _upstream_head = p4fixed.init_stage4()
    results = []
    started = time.perf_counter()

    for number, row in enumerate(pool.itertuples(index=False), 1):
        name = str(row.series)
        score_path = FIXED_SCORE_ROOT / f"{name}.npy"
        receipt_path = FIXED_RECEIPT_ROOT / f"{name}.json"
        if score_path.exists() or receipt_path.exists():
            if not (score_path.is_file() and receipt_path.is_file()):
                raise RuntimeError(f"{name}: incomplete existing FIXED artifact pair")
            previous = json.loads(receipt_path.read_text())
            if (
                previous.get("status") != "PASS_FIXED_SCORE"
                or previous.get("lineage_manifest_sha256") != LINEAGE_SHA256
                or previous.get("score_sha256") != sha256_file(score_path)
            ):
                raise RuntimeError(f"{name}: existing FIXED score receipt mismatch")
            results.append(previous)
            continue

        values = data_only_series(name, bool(row.crop), lab)
        row_started = time.perf_counter()
        with tempfile.TemporaryDirectory(
            prefix="s5p5-fixed-", dir=str(P5_ROOT / "tmp")
        ) as temp:
            scratch = Path(temp)
            z, images = s4.render_views(
                values, preprocess, draw_image, 0.1, scratch / "render"
            )
            if not len(images):
                raise RuntimeError(f"{name}: Stage-4 renderer produced no views")
            starts = np.arange(0, len(z) - s4.W + 1, s4.STEP, dtype=np.int64)
            if len(starts) != len(images):
                raise RuntimeError(
                    f"{name}: Stage-4 FIXED renderer view count mismatch"
                )
            event_start = torch.cuda.Event(enable_timing=True)
            event_end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(0)
            event_start.record()
            tokens, masks = s4.encode(
                model,
                images,
                batch_size=16,
                token_dir=scratch / "tokens",
            )
            m0 = s4.score_m0(
                mu,
                tokens,
                masks,
                name,
                16,
                device="cuda",
            )
            vectors = np.asarray(m0["score_views"]["FIXED"], dtype=np.float32)
            stitched = s4.stitch_vectors(vectors, starts, len(values))
            score = np.asarray(
                s4.align_upstream(mu, stitched, len(values), len(starts)),
                dtype=np.float32,
            )
            event_end.record()
            torch.cuda.synchronize(0)
            gpu_seconds = float(event_start.elapsed_time(event_end) / 1000.0)
            if score.shape != (len(values),) or not np.isfinite(score).all():
                raise RuntimeError(f"{name}: malformed Stage-4 FIXED score")
            p4fixed.atomic_npy(score_path, score)
            receipt = {
                "status": "PASS_FIXED_SCORE",
                "series": name,
                "group": str(row.group_id),
                "split": str(row.split),
                "n_windows": int(len(starts)),
                "window_contract": (
                    "Stage-4 FIXED renderer regular stride starts; P4 RR metadata "
                    "may additionally include a terminal coverage window"
                ),
                "p4_rr_starts_sha256": sha256_file(Path(str(row.starts_path))),
                "fixed_renderer_starts_sha256": hashlib.sha256(
                    np.asarray(starts, dtype=np.int64).tobytes()
                ).hexdigest(),
                "sequence_length": int(len(values)),
                "score_path": str(score_path),
                "score_sha256": sha256_file(score_path),
                "weights_sha256": gpu["weights_sha256"],
                "lineage_manifest_sha256": LINEAGE_SHA256,
                "external_data_accessed": False,
                "labels_read": False,
                "metrics_computed": False,
                "gpu_seconds": gpu_seconds,
                "wall_seconds": float(time.perf_counter() - row_started),
                "finished_utc": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                ),
            }
            write_json(receipt_path, receipt)
            append_gpu_ledger(
                purpose="D-A label-free Stage-4 FIXED descriptive scores",
                gpu_seconds=gpu_seconds,
                n_forward=len(images),
                inputs={
                    "series": name,
                    "p4_rr_starts_sha256": receipt["p4_rr_starts_sha256"],
                    "fixed_renderer_starts_sha256": receipt[
                        "fixed_renderer_starts_sha256"
                    ],
                    "lineage_sha256": LINEAGE_SHA256,
                    "weights_sha256": gpu["weights_sha256"],
                },
                status="ok",
                code_paths=(
                    Path(__file__),
                    Path(p4fixed.__file__),
                    Path(s4.__file__),
                ),
            )
            results.append(receipt)
        del values, images, tokens, masks, m0, vectors, stitched, score
        gc.collect()
        torch.cuda.empty_cache()
        if host_available_gib() < 20:
            raise RuntimeError("Host available memory fell below 20 GiB during FIXED")
        print(f"D-A FIXED {number}/{len(pool)} {name}", flush=True)

    if len(results) != 511 or len({item["series"] for item in results}) != 511:
        raise RuntimeError("D-A FIXED artifacts do not exactly cover the frozen pool")
    summary = {
        "status": "PASS_DA_FIXED_SCORES",
        "scope": "511 lineage-filtered DEV series; label-free Stage-4 FIXED inference",
        "lineage_manifest_sha256": LINEAGE_SHA256,
        "n_series": len(results),
        "n_groups": int(pool.group_id.nunique()),
        "window_contract": (
            "Stage-4 FIXED renderer regular stride starts; P4 RR metadata may "
            "additionally include a terminal coverage window"
        ),
        "artifacts": results,
        "pool_audit": audit,
        "new_encoder_forwards": int(sum(item["n_windows"] for item in results)),
        "labels_read": False,
        "metrics_computed": False,
        "external_data_accessed": False,
        "EDB_accessed": False,
        "gpu": gpu,
        "wall_seconds": float(time.perf_counter() - started),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(FIXED_SUMMARY, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("score-da-fixed",))
    args = parser.parse_args()
    if args.command == "score-da-fixed":
        print(json.dumps(score_development_fixed(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
