#!/usr/bin/env python3
"""Build the frozen float32 W2-R token/selection store from cache-only P5 inputs."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from w2r_data import (
    DiskBackedW2RStore,
    assert_rss_limit,
    current_rss_bytes,
    prepare_sequence_features,
)
from w2r_selection import l2_normalize
from w2r_resources import (
    MIN_FREE_GIB_TO_LAUNCH,
    acquire_shared_gpu_slot,
    free_available_gib,
    pause_if_critical,
    pause_if_gpu_budget_exceeded,
    release_shared_gpu_slot,
    wait_for_launch_memory,
)

EXPECTED_LINEAGE_SHA256 = (
    "50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142"
)
RSS_LIMIT_GIB = None
PAUSE_RUNNING_BELOW_GIB = 4


def _peak_rss_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) * 1024
    return current_rss_bytes()


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _verify_manifest(pool_path: Path, fold_path: Path) -> pd.DataFrame:
    pool = pd.read_csv(pool_path, dtype={"series": str, "group": str, "group_id": str})
    required = {
        "series",
        "group_id",
        "group",
        "fold",
        "sequence_index",
        "n_windows",
        "T",
        "crop",
        "starts_path",
        "label_path",
    }
    if not required.issubset(pool.columns):
        raise ValueError(f"P5 pool manifest lacks {sorted(required - set(pool.columns))}")
    if (
        len(pool) != 511
        or pool.series.astype(str).nunique() != 511
        or pool.group.astype(str).nunique() != 381
    ):
        raise ValueError("W2-R store requires the exact frozen 511/381 P5 pool")
    if (
        pool.sequence_index.astype(int).duplicated().any()
        or set(pool.fold.astype(int)) != {1, 2, 3, 4, 5}
        or pool.groupby("group").fold.nunique().max() != 1
    ):
        raise ValueError("P5 sequence indices/folds are not the frozen partition")

    frozen = pd.read_csv(fold_path, dtype=str)
    sequence_column = "series" if "series" in frozen else "sequence"
    required_frozen = {sequence_column, "group", "fold"}
    if not required_frozen.issubset(frozen.columns):
        raise ValueError("frozen fold map lacks sequence/group/fold columns")
    frozen = frozen[[sequence_column, "group", "fold"]].rename(
        columns={sequence_column: "series", "group": "frozen_group", "fold": "frozen_fold"}
    )
    runtime = pool[["series", "group", "fold"]].copy()
    runtime["series"] = runtime.series.astype(str)
    runtime["group"] = runtime.group.astype(str)
    runtime["fold"] = runtime.fold.astype(int)
    frozen["series"] = frozen.series.astype(str)
    frozen["frozen_group"] = frozen.frozen_group.astype(str)
    frozen["frozen_fold"] = frozen.frozen_fold.astype(int)
    merged = runtime.merge(
        frozen, on="series", how="outer", validate="one_to_one", indicator=True
    )
    if (
        not merged._merge.eq("both").all()
        or not merged.group.eq(merged.frozen_group).all()
        or not merged.fold.eq(merged.frozen_fold).all()
    ):
        raise ValueError("P5 manifest differs from the frozen sequence/group/fold map")
    return pool.sort_values("sequence_index", kind="stable").reset_index(drop=True)


def _cached_feature_record(
    row,
    *,
    lab,
    p5_parity,
    rr_root: Path,
    grid_root: Path,
    device: str,
):
    name = str(row.series)
    signal, starts, layer12 = p5_parity.sequence_tokens(
        name, bool(row.crop), lab
    )
    starts = np.asarray(starts, dtype=np.int64)
    expected_starts = np.asarray(
        np.load(str(row.starts_path), mmap_mode="r", allow_pickle=False),
        dtype=np.int64,
    )
    if (
        len(starts) != int(row.n_windows)
        or len(signal) != int(row.T)
        or not np.array_equal(starts, expected_starts)
    ):
        raise ValueError(f"{name}: frozen token/starts/length metadata mismatch")

    token_hash = hashlib.sha256(
        np.ascontiguousarray(layer12, dtype=np.float32).view(np.uint8)
    ).hexdigest()
    rr_path = rr_root / f"{name}.npz"
    if not rr_path.is_file():
        raise FileNotFoundError(f"{name}: frozen P5 RR feature cache missing")
    with np.load(rr_path, allow_pickle=False) as saved:
        if (
            str(saved["series"].item()) != name
            or int(saved["n_windows"].item()) != len(starts)
            or int(saved["sequence_length"].item()) != len(signal)
            or str(saved["token_sha256"].item()) != token_hash
            or str(saved["lineage_sha256"].item()) != EXPECTED_LINEAGE_SHA256
            or not np.array_equal(saved["starts"], starts.astype(np.int32))
        ):
            raise ValueError(f"{name}: frozen P5 RR cache provenance mismatch")
        rr_features = np.asarray(saved["features"], dtype=np.float32)
        rr_valid = np.asarray(saved["valid"], dtype=bool)

    feature = prepare_sequence_features(
        name,
        layer12,
        starts,
        len(signal),
        device=device,
        precomputed_rr_features=rr_features,
        precomputed_rr_valid=rr_valid,
    )
    if not np.array_equal(feature.valid_windows, rr_valid & feature.selection.mask.reshape(
        len(starts), -1
    ).any(axis=1)):
        raise AssertionError(f"{name}: W2-R valid window mask changed after selection")

    grid_path = grid_root / f"{name}.npz"
    if not grid_path.is_file():
        raise FileNotFoundError(f"{name}: frozen E21 grid cache missing")
    with np.load(grid_path, allow_pickle=False) as grid:
        for key, current in (
            ("PCW_k3", _grid_columns_from_e_features(feature.e_features, "k3")),
            ("PCW_x30", _grid_columns_from_e_features(feature.e_features, "x30")),
        ):
            reference = np.asarray(grid[key], dtype=np.float32).reshape(
                len(starts), 15, 15
            ).max(axis=1)
            if reference.shape != current.shape:
                raise ValueError(f"{name}: {key} grid shape mismatch")
            finite_current = np.isfinite(current)
            finite_reference = np.isfinite(reference)
            if not np.array_equal(finite_current, finite_reference):
                raise ValueError(f"{name}: {key} grid finite mask mismatch")
            if finite_current.any():
                max_difference = float(
                    np.max(np.abs(current[finite_current] - reference[finite_current]))
                )
                if max_difference > 2e-3:
                    raise AssertionError(
                        f"{name}: {key} grid parity {max_difference:.6g} > 2e-3"
                    )
    return feature, token_hash


def _grid_columns_from_e_features(e_features: np.ndarray, name: str) -> np.ndarray:
    index = 40 if name == "k3" else 41
    values = np.asarray(e_features, dtype=np.float32)
    return values[:, :, index]


def build_store(
    *,
    pool_manifest: Path,
    frozen_fold_map: Path,
    p5_code: Path,
    lab_path: Path,
    data_dir: Path,
    cache_dir: Path,
    rr_root: Path,
    grid_root: Path,
    store_root: Path,
    receipt_path: Path,
    device: str,
    memory_fraction: float,
    resume_existing: bool = False,
) -> dict:
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA feature-store build requested without CUDA")
        if not (0 < memory_fraction <= 0.25):
            raise ValueError("CUDA store-build memory fraction must be in (0,0.25]")
        torch.cuda.set_per_process_memory_fraction(float(memory_fraction), 0)
    elif memory_fraction != 0:
        raise ValueError("CPU store-build must use memory_fraction=0")

    available_before = wait_for_launch_memory()
    assert_rss_limit(RSS_LIMIT_GIB)
    pool = _verify_manifest(pool_manifest, frozen_fold_map)

    p5_code = p5_code.resolve()
    if str(p5_code) not in sys.path:
        sys.path.insert(0, str(p5_code))
    lab = _load_module(lab_path.resolve(), "s6_w2r_cache_only_lab")
    lab.DATA = data_dir.resolve()
    lab.CACHE = cache_dir.resolve()
    lab.DEVICE = "cpu"
    lab.enc = lambda: (_ for _ in ()).throw(
        RuntimeError("W2-R store construction forbids encoder calls")
    )
    lab.tokens = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("W2-R store construction forbids encoder calls")
    )
    if str(p5_code) not in sys.path:
        sys.path.insert(0, str(p5_code))
    p5_parity = _load_module(p5_code / "p5_parity.py", "s6_w2r_cache_only_p5_parity")
    p5_parity.CACHE_DIR = cache_dir.resolve()

    records = []
    token_hashes = {}
    started = time.perf_counter()

    def feature_records():
        for row in pool.itertuples(index=False):
            pause_if_critical(
                on_pause=lambda value: print(
                    f"PAUSED_STORE_LOW_FREE_GIB={value}", flush=True
                )
            )
            pause_if_gpu_budget_exceeded(
                os.environ.get(
                    "S4LAB_LEDGER",
                    str(
                        Path.home()
                        / "core2612/S4_LEDGER/stage4_ledger.jsonl"
                    ),
                ),
                on_pause=lambda snapshot: print(
                    "PAUSED_STORE_GPU_BUDGET="
                    + json.dumps(snapshot, sort_keys=True),
                    flush=True,
                ),
            )
            feature, token_hash = _cached_feature_record(
                row,
                lab=lab,
                p5_parity=p5_parity,
                rr_root=rr_root,
                grid_root=grid_root,
                device=device,
            )
            token_hashes[str(row.series)] = token_hash
            records.append(
                {
                    "sequence": str(row.series),
                    "group": str(row.group),
                    "fold": int(row.fold),
                    "token_sha256": token_hash,
                    "windows": len(feature.starts),
                }
            )
            yield feature, str(row.group), int(row.fold)
            del feature

    result = DiskBackedW2RStore.build(
        store_root,
        feature_records(),
        total_windows=int(pool.n_windows.astype(int).sum()),
        expected_sequences=len(pool),
        max_rss_gib=RSS_LIMIT_GIB,
        disk_reserve_fraction=0.20,
        resume_existing=resume_existing,
    )
    elapsed = time.perf_counter() - started
    if len(records) != 511:
        raise AssertionError("W2-R store did not consume the complete frozen pool")
    result.update(
        {
            "elapsed_wall_seconds": float(elapsed),
            "effective_store_write_GB_s": float(
                result["estimated_bytes"]["total"] / max(elapsed, 1e-9) / 1e9
            ),
            "current_rss_bytes": current_rss_bytes(),
            "peak_rss_bytes": _peak_rss_bytes(),
            "available_free_gib_before": available_before,
            "minimum_free_gib_to_launch": MIN_FREE_GIB_TO_LAUNCH,
            "pause_running_below_free_gib": PAUSE_RUNNING_BELOW_GIB,
            "device": device,
            "cuda_memory_fraction": float(memory_fraction),
            "encoder_invocations": 0,
            "label_reads": 0,
            "metric_or_score_reads": 0,
            "token_hash_receipts": token_hashes,
            "sequence_receipts": records,
        }
    )
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-manifest", type=Path, required=True)
    parser.add_argument("--frozen-fold-map", type=Path, required=True)
    parser.add_argument("--p5-code", type=Path, required=True)
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--rr-root", type=Path, required=True)
    parser.add_argument("--grid-root", type=Path, required=True)
    parser.add_argument("--store-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--memory-fraction", type=float, default=0.08)
    parser.add_argument("--resume-existing", action="store_true")
    args = parser.parse_args()
    reservation = None
    lock_dir = None
    if args.device == "cuda":
        central_ledger = Path(
            os.environ.get(
                "S4LAB_LEDGER",
                str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
            )
        )
        run_id = f"w2r-store-pid-{os.getpid()}-{time.time_ns()}"
        lock_dir, reservation = acquire_shared_gpu_slot(
            central_ledger,
            run_id=run_id,
            requested_fraction=float(args.memory_fraction),
            wait=True,
        )
    try:
        result = build_store(
            pool_manifest=args.pool_manifest,
            frozen_fold_map=args.frozen_fold_map,
            p5_code=args.p5_code,
            lab_path=args.lab,
            data_dir=args.data_dir,
            cache_dir=args.cache_dir,
            rr_root=args.rr_root,
            grid_root=args.grid_root,
            store_root=args.store_root,
            receipt_path=args.receipt,
            device=args.device,
            memory_fraction=args.memory_fraction,
            resume_existing=args.resume_existing,
        )
        if reservation is not None:
            result["gpu_slot_reservation"] = reservation
    finally:
        if lock_dir is not None:
            release_shared_gpu_slot(lock_dir, run_id=run_id)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
