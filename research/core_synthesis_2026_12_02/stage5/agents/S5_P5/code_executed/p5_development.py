#!/usr/bin/env python3
"""S5-P5 frozen development pipeline: RR features and supervised model fits.

This entry point deliberately keeps feature construction separate from metric
evaluation.  ``rr`` reads only development Data fields, layer-12 token cache,
and metadata; training uses the authorized DEV labels/targets.  D-A/D-B
evaluation and §5 probes are implemented in companion scripts.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
HOME = Path.home()
P5_ROOT = HOME / "core2612/S5_P5"
P5_RESULTS = P5_ROOT / "results"
P5_CHECKPOINTS = P5_ROOT / "checkpoints/development"
RR_ROOT = P5_ROOT / "features/rr"
NONLEARNING_ROOT = P5_ROOT / "features/nonlearning"
RR_SUMMARY = P5_RESULTS / "rr_features_summary.json"
NONLEARNING_SUMMARY = P5_RESULTS / "nonlearning_features_summary.json"
POOL_MANIFEST = P5_ROOT / "inputs/p5_d_a_pool_manifest.csv"
LINEAGE = P5_ROOT / "inputs/p5_training_lineage_exclusion_v1.csv"
EXPECTED_LINEAGE_SHA256 = "50bbd140ba2d78fdf6f34a89aa5343cdaefd14ef71ea477c3cde5d2321973142"
SEEDS = (20261208, 20261209, 20261210)
ARMS = ("EGR-old", "RR-gate-only", "RR-shuffle", "EGR-RR", "APP")
S1_AFFECTED_ARMS = frozenset(("RR-gate-only", "RR-shuffle", "EGR-RR"))
WINDOW = 240
COL_POINTS = 16
N_COLS = 15
RR_BUDGET_WINDOWS = 12_000
HOST_AVAILABLE_MIN_GIB = 20
MEMORY_FRACTION = 0.08
SENTINEL = "/nonexistent/p5_development_encoder_forbidden.pt"
LEDGER = HOME / "core2612/S4_LEDGER/stage4_ledger.jsonl"

for module_path in (
    HERE,
    HOME / "core2612/S5_P4/code",
    HOME / "core2612/S4_MAIN/lab_remote/code",
    HOME / "core2612/S5_P2/code",
    HOME / "core2612/S5_P3/code",
):
    if str(module_path) not in sys.path:
        sys.path.insert(0, str(module_path))

import lab  # noqa: E402
import s5_p4 as p4  # noqa: E402
import s5_p4_a1_dev as p4dev  # noqa: E402
import s5_p2 as p2  # noqa: E402
from p5_data import read_d_a_metadata_pool  # noqa: E402
from p5_models import MODEL_ARMS, count_parameters, create_model, shuffle_rr_windows  # noqa: E402
from p5_parity import E21_CSV, S4_CODE, sequence_tokens  # noqa: E402
from rr_features import (  # noqa: E402
    RRFoldStandardizer,
    compute_rr_features,
    geometry_tokens,
    training_lineage_filter,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def append_gpu_ledger(
    *,
    purpose: str,
    gpu_seconds: float | None,
    n_forward: int,
    inputs: Any,
    status: str,
    code_paths: tuple[Path, ...] | None = None,
) -> None:
    paths = code_paths or (
        Path(__file__),
        HERE / "rr_features.py",
        HERE / "p5_models.py",
        HERE / "p5_data.py",
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    row = {
        "agent": "S5_P5",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": purpose,
        "n_forward": int(n_forward),
        "gpu_seconds": None if gpu_seconds is None else round(float(gpu_seconds), 3),
        "device": "cuda",
        "code_sha256": digest.hexdigest(),
        "inputs_sha256": digest_json(inputs)[:16],
        "status": status,
    }
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(tmp, path)


def atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def host_available_gib() -> int:
    output = subprocess.check_output(["free", "-g"], text=True)
    for line in output.splitlines():
        fields = line.split()
        if fields and fields[0] == "Mem:" and len(fields) >= 7:
            return int(fields[6])
    raise RuntimeError("Unable to parse `free -g` host Mem available")


def require_gpu() -> dict:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("P5 GPU work requires S4LAB_DEVICE=cuda and CUDA")
    if os.environ.get("S4LAB_WEIGHTS") != SENTINEL:
        raise RuntimeError("Development feature/training work must forbid encoder misses")
    available = host_available_gib()
    if available < HOST_AVAILABLE_MIN_GIB:
        raise RuntimeError(
            f"Host `free -g` available must be >=20 GiB, found {available}"
        )
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, device=0)
    return {
        "host_available_gib": available,
        "host_available_min_gib": HOST_AVAILABLE_MIN_GIB,
        "device": torch.cuda.get_device_name(0),
        "slot_lock_dir": os.environ.get("S5P5_GPU_LOCK_DIR"),
        "per_process_memory_fraction": MEMORY_FRACTION,
        "cuda_mem_get_info_free_bytes_informational": int(torch.cuda.mem_get_info(0)[0]),
    }


def load_pool() -> tuple[pd.DataFrame, dict]:
    if not LINEAGE.is_file() or sha256_file(LINEAGE) != EXPECTED_LINEAGE_SHA256:
        raise RuntimeError("The frozen S5_DATA lineage manifest is missing or changed")
    source_index_path = HOME / "core2612/S5_P4/store/sequence_index.csv"
    source_index = pd.read_csv(source_index_path, dtype={"series": str, "group": str})
    e21 = pd.read_csv(E21_CSV, dtype={"name": str, "group": str})
    pool, audit = read_d_a_metadata_pool(
        e21_csv=E21_CSV,
        sequence_index_csv=source_index_path,
        exclusion_csv=LINEAGE,
    )
    if len(pool) != 511 or pool.group_id.nunique() != 381:
        raise RuntimeError("Frozen lineage-filtered D-A pool must be 511 series/381 groups")
    expected_split_counts = {
        "DEV-A": (283, 217),
        "DEV-B": (228, 164),
    }
    for split, expected in expected_split_counts.items():
        subset = pool[pool.split.astype(str).eq(split)]
        actual = (len(subset), int(subset.group_id.nunique()))
        if actual != expected:
            raise RuntimeError(
                f"Frozen {split} pool scope mismatch: expected {expected}, got {actual}"
            )
    if audit["lineage_exclusion"]["manifest_sha256"] != EXPECTED_LINEAGE_SHA256:
        raise RuntimeError("Runtime lineage filter did not use the frozen manifest hash")
    index = source_index.set_index("series", drop=False)
    missing = sorted(set(pool.series.astype(str)) - set(index.index.astype(str)))
    if missing:
        raise RuntimeError(f"P4 prepared metadata is missing filtered series: {missing[:3]}")
    extras = index.loc[pool.series.astype(str)].reset_index(drop=True)
    extras = extras.rename(columns={"group": "group_id"})
    extras = extras[
        [
            "series",
            "group_id",
            "fold",
            "mean_path",
            "novelty_path",
            "starts_path",
            "grid_path",
            "label_path",
            "target_path",
            "expert_path",
            "baseline_path",
            "context_path",
        ]
    ]
    merged = pool.merge(
        extras,
        on=["series", "group_id"],
        how="left",
        validate="one_to_one",
    )
    # Use the immutable P4 fold and prepared feature/label paths.
    if "fold" not in merged or merged.fold.isna().any():
        raise RuntimeError("Frozen P4 fold assignment is missing from the D-A pool")
    merged["fold"] = merged.fold.astype(int)
    if merged.groupby("group_id").fold.nunique().max() != 1:
        raise RuntimeError("A source group crosses frozen P4 folds")
    merged["group"] = merged.group_id.astype(str)
    if set(merged.fold.astype(int)) != {1, 2, 3, 4, 5}:
        raise RuntimeError("Lineage-filtered P4 folds do not cover 1..5")
    required = (
        "mean_path",
        "novelty_path",
        "starts_path",
        "grid_path",
        "label_path",
        "target_path",
        "expert_path",
        "baseline_path",
        "context_path",
    )
    for col in required:
        if col not in merged or not merged[col].map(lambda x: Path(str(x)).is_file()).all():
            raise RuntimeError(f"P4 prepared D-A inputs are incomplete: {col}")
    merged = merged.sort_values("series", kind="stable").reset_index(drop=True)
    merged["sequence_index"] = np.arange(len(merged), dtype=np.int64)
    audit = {
        **audit,
        "source_index_sha256": sha256_file(source_index_path),
        "e21_sha256": sha256_file(E21_CSV),
        "lineage_sha256": sha256_file(LINEAGE),
        "n_series": int(len(merged)),
        "n_groups": int(merged.group_id.nunique()),
        "folds": {
            str(fold): {
                "series": int((merged.fold == fold).sum()),
                "groups": int(merged.loc[merged.fold == fold, "group_id"].nunique()),
            }
            for fold in range(1, 6)
        },
        "labels_read": False,
        "scores_or_metrics_read": False,
    }
    return merged, audit


def rr_batches(pool: pd.DataFrame, window_budget: int = RR_BUDGET_WINDOWS) -> list[list[str]]:
    batches: list[list[str]] = []
    current: list[str] = []
    count = 0
    for row in pool.sort_values("series", kind="stable").itertuples(index=False):
        n = int(row.n_windows)
        if current and count + n > window_budget:
            batches.append(current)
            current, count = [], 0
        current.append(str(row.series))
        count += n
    if current:
        batches.append(current)
    return batches


def compute_rr_batch(batch_id: int) -> dict:
    gpu = require_gpu()
    pool, audit = load_pool()
    batches = rr_batches(pool)
    if batch_id < 0 or batch_id >= len(batches):
        raise ValueError(f"RR batch must be in [0,{len(batches) - 1}]")
    if os.environ.get("S4LAB_WEIGHTS") != SENTINEL:
        raise RuntimeError("Encoder weights sentinel changed before RR extraction")
    lab.CACHE = HOME / "core2612/S4_MAIN/lab_remote/cache"
    names = batches[batch_id]
    lookup = pool.set_index("series", drop=False)
    started = time.perf_counter()
    series_rows = []
    new_forwards = 0
    gpu_total = 0.0
    host_peak = 0
    for n_done, name in enumerate(names, 1):
        row = lookup.loc[name]
        output = RR_ROOT / f"{name}.npz"
        if output.is_file():
            with np.load(output, allow_pickle=False) as saved:
                if (
                    str(saved["series"].item()) != name
                    or str(saved["lineage_sha256"].item()) != EXPECTED_LINEAGE_SHA256
                    or int(saved["n_windows"].item()) != int(row.n_windows)
                ):
                    raise RuntimeError(f"{name}: existing RR artifact provenance mismatch")
            continue

        item_start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats(0)
        values, starts, tokens = sequence_tokens(name, bool(row.crop), lab)
        if len(starts) != int(row.n_windows):
            raise RuntimeError(f"{name}: token cache window count differs from frozen index")
        token_sha = hashlib.sha256(
            np.ascontiguousarray(tokens).view(np.uint8)
        ).hexdigest()
        pcw_start = time.perf_counter()
        geometries = geometry_tokens(tokens)
        pcw_seconds = time.perf_counter() - pcw_start
        torch.cuda.synchronize(0)
        event_start = torch.cuda.Event(enable_timing=True)
        event_end = torch.cuda.Event(enable_timing=True)
        wall_start = time.perf_counter()
        event_start.record()
        result = compute_rr_features(
            geometries,
            starts,
            len(values),
            device="cuda",
            batch_windows=2,
        )
        event_end.record()
        torch.cuda.synchronize(0)
        gpu_seconds = event_start.elapsed_time(event_end) / 1000.0
        rr_wall = time.perf_counter() - wall_start
        gpu_total += gpu_seconds
        append_gpu_ledger(
            purpose="D-A RR feature recomputation",
            gpu_seconds=gpu_seconds,
            n_forward=0,
            inputs={
                "series": name,
                "token_sha256": token_sha,
                "lineage_sha256": EXPECTED_LINEAGE_SHA256,
            },
            status="ok",
        )
        valid_count = int(result.valid.sum())
        if not valid_count or not np.isfinite(result.features[result.valid]).all():
            raise RuntimeError(f"{name}: no finite valid RR query windows")
        atomic_save_npz(
            output,
            series=np.asarray(name),
            features=result.features.astype(np.float32, copy=False),
            valid=result.valid.astype(bool, copy=False),
            reference_counts=result.reference_counts.astype(np.int32, copy=False),
            sequence_context=result.sequence_context.astype(np.float32, copy=False),
            td_k3_grid=result.td_k3_grid.astype(np.float32, copy=False),
            lbo_k3_grid=result.lbo_k3_grid.astype(np.float32, copy=False),
            starts=np.asarray(starts, dtype=np.int32),
            n_windows=np.asarray(len(starts), dtype=np.int32),
            sequence_length=np.asarray(len(values), dtype=np.int64),
            token_sha256=np.asarray(token_sha),
            lineage_sha256=np.asarray(EXPECTED_LINEAGE_SHA256),
            input_series_metadata_sha256=np.asarray(
                digest_json(
                    {
                        "series": name,
                        "group": str(row.group_id),
                        "fold": int(row.fold),
                        "crop": bool(row.crop),
                        "n_windows": int(row.n_windows),
                        "T": int(row["T"]),
                    }
                )
            ),
        )
        row_secs = time.perf_counter() - item_start
        host_peak = max(host_peak, int(torch.cuda.max_memory_allocated(0)))
        series_rows.append(
            {
                "series": name,
                "windows": int(len(starts)),
                "valid_windows": valid_count,
                "pcw_fit_cpu_seconds": pcw_seconds,
                "rr_cuda_event_seconds": gpu_seconds,
                "rr_wall_seconds": rr_wall,
                "total_series_wall_seconds": row_secs,
                "token_sha256": token_sha,
                "artifact_sha256": sha256_file(output),
            }
        )
        del values, starts, tokens, geometries, result
        gc.collect()
        torch.cuda.empty_cache()
        available = host_available_gib()
        if available < HOST_AVAILABLE_MIN_GIB:
            raise RuntimeError(
                f"Host available memory fell below 20 GiB during RR batch: {available}"
            )
        print(
            f"RR batch {batch_id + 1}/{len(batches)} series "
            f"{n_done}/{len(names)} {name} windows={int(row.n_windows)} "
            f"cuda={gpu_seconds:.2f}s wall={rr_wall:.2f}s",
            flush=True,
        )

    finished = time.perf_counter()
    result = {
        "status": "PASS_RR_BATCH",
        "batch_id": int(batch_id),
        "batch_count": int(len(batches)),
        "batch_series": names,
        "batch_windows": int(
            pool.loc[pool.series.astype(str).isin(names), "n_windows"].sum()
        ),
        "series_completed_this_run": series_rows,
        "series_already_complete": int(len(names) - len(series_rows)),
        "cuda_event_seconds": float(gpu_total),
        "wall_seconds": float(finished - started),
        "gpu": gpu,
        "peak_cuda_allocated_bytes": int(host_peak),
        "encoder_forwards": int(new_forwards),
        "external_data_accessed": False,
        "labels_read": False,
        "metrics_computed": False,
        "lineage_manifest_sha256": EXPECTED_LINEAGE_SHA256,
        "metadata_pool_audit": audit,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    batch_path = P5_RESULTS / "rr_feature_batches" / f"batch_{batch_id:02d}.json"
    if batch_path.exists():
        previous = json.loads(batch_path.read_text())
        if previous.get("status") != "PASS_RR_BATCH":
            raise RuntimeError("Existing RR batch receipt has an invalid status")
        # A complete batch is immutable; this only allows a partial retry whose
        # series outputs have since completed.
        if len(names) == int(previous.get("series_count", -1)):
            return previous
    result["series_count"] = len(names)
    write_json(batch_path, result)
    return result


def compute_nonlearning_batch(batch_id: int) -> dict:
    """Cache TD-k3/LBO-k3 diagnostic grids from the same frozen token pool."""
    gpu = require_gpu()
    pool, audit = load_pool()
    batches = rr_batches(pool)
    if batch_id < 0 or batch_id >= len(batches):
        raise ValueError(f"Non-learning batch must be in [0,{len(batches) - 1}]")
    if os.environ.get("S4LAB_WEIGHTS") != SENTINEL:
        raise RuntimeError("Non-learning feature extraction must forbid encoder misses")
    lab.CACHE = HOME / "core2612/S4_MAIN/lab_remote/cache"
    NONLEARNING_ROOT.mkdir(parents=True, exist_ok=True)
    names = batches[batch_id]
    lookup = pool.set_index("series", drop=False)
    rows = []
    started = time.perf_counter()
    for number, name in enumerate(names, 1):
        row = lookup.loc[name]
        output = NONLEARNING_ROOT / f"{name}.npz"
        if output.is_file():
            with np.load(output, allow_pickle=False) as saved:
                if (
                    str(saved["series"].item()) != name
                    or str(saved["lineage_sha256"].item())
                    != EXPECTED_LINEAGE_SHA256
                    or int(saved["n_windows"].item()) != int(row.n_windows)
                ):
                    raise RuntimeError(
                        f"{name}: existing non-learning feature provenance mismatch"
                    )
            continue
        rr_path = RR_ROOT / f"{name}.npz"
        with np.load(rr_path, allow_pickle=False) as cached:
            cached_has_grids = {
                "td_k3_grid",
                "lbo_k3_grid",
            }.issubset(cached.files)
            if (
                str(cached["lineage_sha256"].item()) != EXPECTED_LINEAGE_SHA256
                or int(cached["n_windows"].item()) != int(row.n_windows)
            ):
                raise RuntimeError(f"{name}: RR feature provenance mismatch")
            if cached_has_grids:
                td_grid = np.asarray(cached["td_k3_grid"], dtype=np.float32)
                lbo_grid = np.asarray(cached["lbo_k3_grid"], dtype=np.float32)
                valid = np.asarray(cached["valid"], dtype=bool)
                starts = np.asarray(cached["starts"], dtype=np.int32)
                sequence_length = int(cached["sequence_length"].item())
                token_sha = str(cached["token_sha256"].item())
        if not cached_has_grids:
            values, starts64, tokens = sequence_tokens(name, bool(row.crop), lab)
            geometries = geometry_tokens(tokens)
            result = compute_rr_features(
                geometries,
                starts64,
                len(values),
                device="cuda",
                batch_windows=2,
            )
            td_grid = result.td_k3_grid
            lbo_grid = result.lbo_k3_grid
            valid = result.valid
            starts = np.asarray(starts64, dtype=np.int32)
            sequence_length = len(values)
            token_sha = hashlib.sha256(
                np.ascontiguousarray(tokens).view(np.uint8)
            ).hexdigest()
            del values, starts64, tokens, geometries, result
        if (
            td_grid.shape != (len(starts), 225)
            or lbo_grid.shape != (len(starts), 225)
            or valid.shape != (len(starts),)
            or not np.isfinite(td_grid[valid]).all()
            or not np.isfinite(lbo_grid[valid]).all()
        ):
            raise RuntimeError(f"{name}: malformed TD-k3/LBO-k3 diagnostic grids")
        atomic_save_npz(
            output,
            series=np.asarray(name),
            td_k3_grid=td_grid.astype(np.float32, copy=False),
            lbo_k3_grid=lbo_grid.astype(np.float32, copy=False),
            valid=valid.astype(bool, copy=False),
            starts=np.asarray(starts, dtype=np.int32),
            n_windows=np.asarray(len(starts), dtype=np.int32),
            sequence_length=np.asarray(sequence_length, dtype=np.int64),
            token_sha256=np.asarray(token_sha),
            lineage_sha256=np.asarray(EXPECTED_LINEAGE_SHA256),
        )
        rows.append(
            {
                "series": name,
                "sha256": sha256_file(output),
                "windows": int(len(starts)),
                "valid_windows": int(valid.sum()),
            }
        )
        del td_grid, lbo_grid, valid, starts
        gc.collect()
        torch.cuda.empty_cache()
        if host_available_gib() < HOST_AVAILABLE_MIN_GIB:
            raise RuntimeError(
                "Host available memory fell below 20 GiB during non-learning features"
            )
        print(
            f"Non-learning features batch {batch_id + 1}/{len(batches)} "
            f"series {number}/{len(names)} {name}",
            flush=True,
        )
    receipt = {
        "status": "PASS_NONLEARNING_BATCH",
        "batch_id": int(batch_id),
        "batch_count": int(len(batches)),
        "batch_series": names,
        "series_completed_this_run": rows,
        "series_already_complete": int(len(names) - len(rows)),
        "wall_seconds": float(time.perf_counter() - started),
        "gpu": gpu,
        "lineage_manifest_sha256": EXPECTED_LINEAGE_SHA256,
        "metadata_pool_audit": audit,
        "labels_read": False,
        "metrics_computed": False,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(
        P5_RESULTS / "nonlearning_feature_batches" / f"batch_{batch_id:02d}.json",
        receipt,
    )
    return receipt


def finalize_nonlearning_features() -> dict:
    pool, audit = load_pool()
    artifacts = []
    for row in pool.itertuples(index=False):
        path = NONLEARNING_ROOT / f"{row.series}.npz"
        if not path.is_file():
            raise RuntimeError(f"Missing non-learning diagnostic grids: {row.series}")
        with np.load(path, allow_pickle=False) as saved:
            if (
                str(saved["series"].item()) != str(row.series)
                or str(saved["lineage_sha256"].item()) != EXPECTED_LINEAGE_SHA256
                or int(saved["n_windows"].item()) != int(row.n_windows)
            ):
                raise RuntimeError(
                    f"{row.series}: non-learning diagnostic receipt mismatch"
                )
        artifacts.append(
            {
                "series": str(row.series),
                "path": str(path),
                "sha256": sha256_file(path),
                "n_windows": int(row.n_windows),
            }
        )
    if len(artifacts) != 511:
        raise RuntimeError("Non-learning diagnostic feature scope is not 511 series")
    report = {
        "status": "PASS_NONLEARNING_FEATURES",
        "series": len(artifacts),
        "groups": int(pool.group_id.nunique()),
        "lineage_manifest_sha256": EXPECTED_LINEAGE_SHA256,
        "lineage_exclusion": audit["lineage_exclusion"],
        "artifacts": artifacts,
        "arms": ["TD-k3", "LBO-k3"],
        "labels_read": False,
        "metrics_computed": False,
        "external_data_accessed": False,
        "EDB_accessed": False,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(NONLEARNING_SUMMARY, report)
    return report


def finalize_rr() -> dict:
    pool, audit = load_pool()
    rows = []
    for row in pool.itertuples(index=False):
        path = RR_ROOT / f"{row.series}.npz"
        if not path.is_file():
            raise RuntimeError(f"Missing required D-A RR features: {row.series}")
        with np.load(path, allow_pickle=False) as item:
            if (
                str(item["series"].item()) != str(row.series)
                or str(item["lineage_sha256"].item()) != EXPECTED_LINEAGE_SHA256
                or int(item["n_windows"].item()) != int(row.n_windows)
                or not np.asarray(item["valid"], dtype=bool).any()
            ):
                raise RuntimeError(f"{row.series}: RR artifact failed validation")
        rows.append(
            {
                "series": str(row.series),
                "path": str(path),
                "sha256": sha256_file(path),
                "n_windows": int(row.n_windows),
            }
        )
    summaries = sorted(
        (P5_RESULTS / "rr_feature_batches").glob("batch_*.json")
    )
    report = {
        "status": "PASS_DA_RR_FEATURES",
        "series": len(rows),
        "groups": int(pool.group_id.nunique()),
        "windows": int(pool.n_windows.sum()),
        "lineage_manifest_sha256": EXPECTED_LINEAGE_SHA256,
        "lineage_sha256": EXPECTED_LINEAGE_SHA256,
        "lineage_exclusion": audit["lineage_exclusion"],
        "artifacts": rows,
        "batch_receipts": [
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "status": json.loads(path.read_text()).get("status"),
            }
            for path in summaries
        ],
        "encoder_forwards": 0,
        "labels_read": False,
        "metrics_computed": False,
        "external_data_accessed": False,
        "EDB_accessed": False,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if len(rows) != 511 or report["windows"] != 101_998:
        raise RuntimeError("D-A RR pool does not match frozen 511/101,998 scope")
    write_json(RR_SUMMARY, report)
    return report


class TrainingStore(p4.P4Store):
    """P4 point inputs plus fold-transformed RR inputs and c=0 masking."""

    def __init__(
        self,
        index: pd.DataFrame,
        rr_arrays: dict[str, dict[str, np.ndarray]],
        scaler: RRFoldStandardizer | None,
        shuffle: bool,
    ):
        super().__init__(index)
        self.rr_arrays = rr_arrays
        self.scaler = scaler
        self.shuffle = bool(shuffle)
        self._rr_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def window_indices(self, name: str, *, valid_only: bool = True) -> np.ndarray:
        info = self.rr_arrays[name]
        return (
            np.flatnonzero(info["valid"]).astype(np.int64)
            if valid_only
            else np.arange(len(info["valid"]), dtype=np.int64)
        )

    def rr_for(self, name: str, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if name not in self._rr_cache:
            info = self.rr_arrays[name]
            values = np.asarray(info["features"], dtype=np.float32)
            valid = np.asarray(info["valid"], dtype=bool)
            context = np.asarray(info["context"], dtype=np.float32)
            if self.scaler is not None:
                values, context = self.scaler.transform(values, valid, context)
            if self.shuffle:
                sequence_index = int(self.meta.loc[name, "sequence_index"])
                values, _ = shuffle_rr_windows(values, valid, sequence_index)
                values = values.numpy()
            self._rr_cache[name] = (
                np.asarray(values, dtype=np.float32),
                np.asarray(context, dtype=np.float32),
            )
        values, context = self._rr_cache[name]
        return np.asarray(values[indices], dtype=np.float32), context

    def batch_for_arm(self, refs, arm: str):
        names = [name for name, _ in refs]
        indexes = np.asarray([int(i) for _, i in refs], dtype=np.int64)
        xb = np.stack(
            [
                np.asarray(self.array(name, "mean_path")[idx], dtype=np.float32)
                for name, idx in refs
            ]
        )
        targets = np.stack(
            [
                np.asarray(self.array(name, "target_path")[idx], dtype=np.float32)
                for name, idx in refs
            ]
        )
        if arm == "APP":
            return torch.from_numpy(xb), torch.from_numpy(targets)
        novelty = np.stack(
            [
                np.asarray(self.array(name, "novelty_path")[idx], dtype=np.float32)
                for name, idx in refs
            ]
        )
        contexts = np.stack(
            [
                np.asarray(self.array(name, "context_path"), dtype=np.float32)
                for name in names
            ]
        )
        starts = [
            int(self.array(name, "starts_path")[idx])
            for name, idx in refs
        ]
        if arm != "APP":
            old_columns = np.stack(
                [
                    np.asarray(self.array(name, "old_expert_path")[idx], dtype=np.float32)
                    for name, idx in refs
                ]
            )
            experts = np.repeat(old_columns, COL_POINTS, axis=1)
            if arm == "EGR-old":
                return (
                    torch.from_numpy(xb),
                    torch.from_numpy(novelty),
                    torch.from_numpy(experts),
                    torch.from_numpy(contexts),
                    torch.from_numpy(targets),
                )
        rr_rows = []
        rr_contexts = []
        for name, idx in refs:
            local, context = self.rr_for(name, np.asarray([idx], dtype=np.int64))
            rr_rows.append(local[0])
            rr_contexts.append(context)
        return (
            torch.from_numpy(xb),
            torch.from_numpy(novelty),
            torch.from_numpy(experts),
            torch.from_numpy(contexts),
            torch.from_numpy(np.stack(rr_rows).astype(np.float32)),
            torch.from_numpy(np.stack(rr_contexts).astype(np.float32)),
            torch.from_numpy(targets),
        )


def load_rr_arrays(index: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for row in index.itertuples(index=False):
        with np.load(RR_ROOT / f"{row.series}.npz", allow_pickle=False) as saved:
            if str(saved["lineage_sha256"].item()) != EXPECTED_LINEAGE_SHA256:
                raise RuntimeError(f"{row.series}: RR feature lineage hash mismatch")
            out[str(row.series)] = {
                "features": np.asarray(saved["features"], dtype=np.float32),
                "valid": np.asarray(saved["valid"], dtype=bool),
                "reference_counts": np.asarray(saved["reference_counts"], dtype=np.int32),
                "context": np.asarray(saved["sequence_context"], dtype=np.float32),
                "starts": np.asarray(saved["starts"], dtype=np.int32),
            }
    return out


def fit_fold_scaler(
    train_index: pd.DataFrame, rr_arrays: dict[str, dict[str, np.ndarray]]
) -> RRFoldStandardizer:
    return RRFoldStandardizer().fit(
        [rr_arrays[str(row.series)]["features"] for row in train_index.itertuples(index=False)],
        [rr_arrays[str(row.series)]["valid"] for row in train_index.itertuples(index=False)],
        train_index.group_id.astype(str).tolist(),
        [rr_arrays[str(row.series)]["context"] for row in train_index.itertuples(index=False)],
    )


def build_group_refs(
    index: pd.DataFrame,
    store: TrainingStore,
    *,
    use_valid: bool,
) -> dict[str, list[tuple[str, int]]]:
    refs: dict[str, list[tuple[str, int]]] = {}
    for row in index.itertuples(index=False):
        name = str(row.series)
        indices = store.window_indices(name, valid_only=use_valid)
        if len(indices):
            refs.setdefault(str(row.group_id), []).extend(
                (name, int(index_value)) for index_value in indices
            )
    if not refs:
        raise RuntimeError("No training windows after the registered c=0 mask")
    return refs


def _move_batch(batch, device="cuda"):
    return tuple(value.to(device) for value in batch)


def train_one_model(
    index: pd.DataFrame,
    rr_arrays: dict[str, dict[str, np.ndarray]],
    *,
    arm: str,
    seed: int,
    fold: int | None,
    scaler: RRFoldStandardizer | None,
    phase: str,
) -> tuple[torch.nn.Module, dict]:
    if arm not in MODEL_ARMS or arm not in ARMS:
        raise ValueError(f"Unregistered arm: {arm}")
    gpu = require_gpu()
    train_index = index if fold is None else index[index.fold.ne(fold)].copy()
    valid_index = None if fold is None else index[index.fold.eq(fold)].copy()
    if train_index.empty or (valid_index is not None and valid_index.empty):
        raise RuntimeError(f"{phase}: empty train/validation data")
    old_transform = arm != "APP"
    if old_transform:
        train_index = p4dev.prepare_old_transform(train_index)
        if valid_index is not None:
            valid_index = p4dev.prepare_old_transform(valid_index)
        index = p4dev.prepare_old_transform(index)

    p2.set_seed(seed)
    p4.SEED = int(seed)
    model = create_model(arm).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    # The P4 A1-2 positive-weight estimate and group-equal target aggregation
    # are reused unchanged.  c=0 windows are excluded from sampled loss rows.
    base_store_cls = p4dev.OldTransformStore if old_transform else p4.P4Store
    target_store = base_store_cls(train_index)
    pos_weight = float(p4.p4_pos_weight(train_index, fold=None, store=target_store))

    train_names = sorted(train_index.series.astype(str))
    training_store = TrainingStore(
        index,
        rr_arrays,
        scaler,
        shuffle=(arm == "RR-shuffle"),
    )
    refs = build_group_refs(train_index, training_store, use_valid=True)
    total_draws_per_epoch = 256 * len(refs)
    steps_per_epoch = math.ceil(total_draws_per_epoch / 256)
    rng = np.random.default_rng(int(seed))
    epoch_losses: list[float] = []
    torch.cuda.reset_peak_memory_stats(0)
    torch.cuda.synchronize(0)
    started = time.perf_counter()
    for epoch in range(10):
        sequence_means = (
            {}
            if arm == "APP"
            else p4.refresh_sequence_means(model, train_names, training_store, "cuda")
        )
        samples, weights = p2.sample_group_epoch(refs, rng)
        weighted_loss = 0.0
        model.train()
        for batch_start in range(0, len(samples), 256):
            batch_refs = samples[batch_start : batch_start + 256]
            batch_weights = weights[batch_start : batch_start + 256]
            batch = _move_batch(training_store.batch_for_arm(batch_refs, arm))
            if arm == "APP":
                xb, targets = batch
                logits = model(xb)
            elif arm == "EGR-old":
                xb, novelty, experts, seq_stats, targets = batch
                hidden_mean = torch.from_numpy(
                    np.stack([sequence_means[name] for name, _ in batch_refs]).astype(
                        np.float32
                    )
                ).cuda()
                logits = model(xb, novelty, experts, seq_stats, hidden_mean)
            else:
                xb, novelty, experts, seq_stats, rr_features, rr_context, targets = batch
                hidden_mean = torch.from_numpy(
                    np.stack([sequence_means[name] for name, _ in batch_refs]).astype(
                        np.float32
                    )
                ).cuda()
                logits = model(
                    xb,
                    novelty,
                    experts,
                    seq_stats,
                    hidden_mean,
                    rr_features,
                    rr_context,
                )
            column_logits = logits.reshape(-1, N_COLS, COL_POINTS).mean(dim=-1)
            row_loss = F.binary_cross_entropy_with_logits(
                column_logits,
                targets,
                pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device="cuda"),
                reduction="none",
            ).mean(dim=1)
            batch_weight = torch.as_tensor(
                batch_weights, dtype=torch.float32, device="cuda"
            )
            loss = torch.sum(row_loss * batch_weight) * float(steps_per_epoch)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Nonfinite loss: phase={phase} arm={arm} seed={seed} epoch={epoch + 1}"
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            weighted_loss += float(torch.sum(row_loss.detach() * batch_weight).item())
        epoch_losses.append(weighted_loss)
        print(
            f"P5 {phase} arm={arm} seed={seed} fold={fold} "
            f"epoch={epoch + 1}/10 loss={weighted_loss:.8f}",
            flush=True,
        )
        del sequence_means
        gc.collect()
    torch.cuda.synchronize(0)
    training_seconds = time.perf_counter() - started
    memory = {
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
        "host_available_gib_after_training": host_available_gib(),
    }
    info = {
        "status": "PASS_TRAINED",
        "phase": phase,
        "arm": arm,
        "seed": int(seed),
        "fold": None if fold is None else int(fold),
        "train_series": int(len(train_index)),
        "train_groups": int(train_index.group_id.nunique()),
        "validation_series": 0 if valid_index is None else int(len(valid_index)),
        "validation_groups": 0 if valid_index is None else int(valid_index.group_id.nunique()),
        "epochs": 10,
        "batch_size": 256,
        "steps_per_epoch": int(steps_per_epoch),
        "steps": int(steps_per_epoch * 10),
        "sampling": "256 windows per source group per epoch; equal group loss mass",
        "c0_windows_excluded_from_training_loss": True,
        "positive_weight": pos_weight,
        "optimizer": "AdamW",
        "learning_rate": 1e-3,
        "weight_decay": 1e-2,
        "epoch_weighted_losses": epoch_losses,
        "training_gpu_seconds": float(training_seconds),
        "parameter_count": count_parameters(model),
        "memory": memory,
        "gpu": gpu,
        "rr_standardizer": None if scaler is None else scaler.state_dict(),
        "s1_expert_input_fix": arm in S1_AFFECTED_ARMS,
        "expert_transform": "P2 old column-rank logits expanded across 16 points",
        "lineage_manifest_sha256": EXPECTED_LINEAGE_SHA256,
        "code_sha256": sha256_file(Path(__file__)),
    }
    p4.SEED = 20261208
    return model, info


def _save_model(path: Path, model: torch.nn.Module, info: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "training": info,
            "arm": info["arm"],
            "seed": info["seed"],
            "fold": info["fold"],
            "code_sha256": info["code_sha256"],
            "lineage_manifest_sha256": EXPECTED_LINEAGE_SHA256,
        },
        tmp,
    )
    os.replace(tmp, path)
    model.cuda()
    return sha256_file(path)


def _save_model_receipt(path: Path, checkpoint: Path, info: dict) -> None:
    receipt = {
        **info,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
    }
    write_json(path, receipt)


def _model_paths(phase: str, arm: str, fold: int | None, seed: int):
    if not phase.endswith("_s1fix"):
        phase = artifact_phase_for_arm(phase, arm)
    fold_name = "all511" if fold is None else f"fold{fold}"
    stem = f"{phase}/{fold_name}/{arm.replace('-', '_')}/seed{seed}"
    return P5_CHECKPOINTS / f"{stem}.pt", P5_RESULTS / "models" / f"{stem}.json"


def artifact_phase_for_arm(phase: str, arm: str, *, s1fix: bool = True) -> str:
    """Route corrected RR-arm artifacts away from the preserved invalid S1 run."""
    if s1fix and arm in S1_AFFECTED_ARMS:
        return f"{phase}_s1fix"
    return phase


def _load_trained_model(
    checkpoint: Path,
    *,
    arm: str,
    seed: int,
    fold: int | None,
    device: str = "cuda",
):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (
        payload.get("arm") != arm
        or int(payload.get("seed", -1)) != int(seed)
        or payload.get("fold") != fold
        or payload.get("lineage_manifest_sha256") != EXPECTED_LINEAGE_SHA256
    ):
        raise RuntimeError(f"Checkpoint identity mismatch: {checkpoint}")
    model = create_model(arm).to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload["training"]


def score_partition(
    model: torch.nn.Module,
    index: pd.DataFrame,
    rr_arrays: dict[str, dict[str, np.ndarray]],
    *,
    arm: str,
    scaler: RRFoldStandardizer | None,
    details: bool,
) -> dict[str, dict[str, np.ndarray]]:
    output: dict[str, dict[str, np.ndarray]] = {}
    store = TrainingStore(index, rr_arrays, scaler, shuffle=(arm == "RR-shuffle"))
    model.eval()
    for row in index.itertuples(index=False):
        name = str(row.series)
        rr_info = rr_arrays[name]
        valid_indices = np.flatnonzero(rr_info["valid"]).astype(np.int64)
        starts = rr_info["starts"]
        T = int(row.T)
        point_sum = np.zeros(T, dtype=np.float64)
        point_count = np.zeros(T, dtype=np.int32)
        gate_sum: dict[str, np.ndarray] = {}
        expert_sum: np.ndarray | None = None
        gate_count = np.zeros((T, 1), dtype=np.float32)
        entropy_sum = np.zeros((T, 1), dtype=np.float64)
        contribution_sum: np.ndarray | None = None
        sequence_mean = (
            None
            if arm == "APP"
            else p4.refresh_sequence_means(model, [name], store, "cuda")[name]
        )
        with torch.no_grad():
            for begin in range(0, len(valid_indices), 64):
                selected = valid_indices[begin : begin + 64]
                refs = [(name, int(i)) for i in selected]
                batch = _move_batch(store.batch_for_arm(refs, arm))
                if arm == "APP":
                    xb, _targets = batch
                    logits = model(xb)
                    model_details = None
                elif arm == "EGR-old":
                    xb, novelty, experts, seq_stats, _targets = batch
                    assert sequence_mean is not None
                    hb = torch.from_numpy(
                        np.repeat(sequence_mean[None, :], len(selected), axis=0)
                    ).cuda()
                    logits, gates = model(
                        xb, novelty, experts, seq_stats, hb, return_gate=True
                    )
                    model_details = _egr_old_details(
                        model, xb, novelty, experts, seq_stats, hb, gates
                    )
                else:
                    xb, novelty, experts, seq_stats, rr_features, rr_context, _targets = batch
                    assert sequence_mean is not None
                    hb = torch.from_numpy(
                        np.repeat(sequence_mean[None, :], len(selected), axis=0)
                    ).cuda()
                    model_details = model(
                        xb,
                        novelty,
                        experts,
                        seq_stats,
                        hb,
                        rr_features,
                        rr_context,
                        return_details=True,
                    )
                    logits = model_details["point_logits"]
                probabilities = torch.sigmoid(logits).float().cpu().numpy()
                starts_batch = starts[selected]
                for b, start in enumerate(starts_batch):
                    start = int(start)
                    stop = min(T, start + WINDOW)
                    point_sum[start:stop] += probabilities[b, : stop - start]
                    point_count[start:stop] += 1
                if details and model_details is not None:
                    gates_np = model_details["gate_weights"].float().cpu().numpy()
                    expert_np = model_details["expert_logits_by_column"].float().cpu().numpy()
                    entropy_np = model_details["gate_entropy_by_column"].float().cpu().numpy()
                    contrib_np = model_details[
                        "weighted_logit_contributions"
                    ].float().cpu().numpy()
                    if not gate_sum:
                        n_experts = gates_np.shape[-1]
                        gate_sum = {
                            "gate_weights": np.zeros((T, n_experts), dtype=np.float64)
                        }
                        expert_sum = np.zeros(
                            (T, expert_np.shape[-1]), dtype=np.float64
                        )
                        contribution_sum = np.zeros(
                            (T, contrib_np.shape[-1]), dtype=np.float64
                        )
                    for b, start in enumerate(starts_batch):
                        start = int(start)
                        for col in range(N_COLS):
                            lo = start + col * COL_POINTS
                            hi = min(T, lo + COL_POINTS)
                            gate_sum["gate_weights"][lo:hi] += gates_np[b, col]
                            assert expert_sum is not None
                            expert_sum[lo:hi] += expert_np[b, col]
                            entropy_sum[lo:hi, 0] += entropy_np[b, col]
                            assert contribution_sum is not None
                            contribution_sum[lo:hi] += contrib_np[b, col]
                            gate_count[lo:hi, 0] += 1
        covered = point_count > 0
        point_scores = np.full(T, np.nan, dtype=np.float32)
        point_scores[covered] = (point_sum[covered] / point_count[covered]).astype(
            np.float32
        )
        if covered.any() and not np.isfinite(point_scores[covered]).all():
            raise RuntimeError(f"{name}: model produced nonfinite point probabilities")
        result = {"probabilities": point_scores, "valid_windows": rr_info["valid"].copy()}
        if details and gate_sum:
            denom = gate_count.astype(np.float64)
            gate_covered = denom[:, 0] > 0
            gate_weights = np.full_like(gate_sum["gate_weights"], np.nan, dtype=np.float32)
            gate_weights[gate_covered] = (
                gate_sum["gate_weights"][gate_covered] / denom[gate_covered]
            ).astype(np.float32)
            gate_entropy = np.full(T, np.nan, dtype=np.float32)
            gate_entropy[gate_covered] = (
                entropy_sum[gate_covered, 0] / denom[gate_covered, 0]
            ).astype(np.float32)
            result["gate_weights"] = gate_weights
            result["gate_entropy"] = gate_entropy
            assert expert_sum is not None
            expert_logits = np.full_like(expert_sum, np.nan, dtype=np.float32)
            expert_logits[gate_covered] = (
                expert_sum[gate_covered] / denom[gate_covered]
            ).astype(np.float32)
            result["expert_logits_by_column"] = expert_logits
            assert contribution_sum is not None
            contributions = np.full_like(contribution_sum, np.nan, dtype=np.float32)
            contributions[gate_covered] = (
                contribution_sum[gate_covered] / denom[gate_covered]
            ).astype(np.float32)
            result["weighted_logit_contributions"] = contributions
        output[name] = result
    return output


def _egr_old_details(model, token, novelty, point_experts, sequence_stats, hidden_mean, gates):
    hidden = model.encode_features(token)
    x = hidden + model.position
    for layer in model.layers:
        x = layer(x)
    appearance = model.appearance_head(x).squeeze(-1)
    expert_columns = torch.cat(
        (
            point_experts.reshape(-1, N_COLS, COL_POINTS, 4).mean(dim=2),
            appearance.unsqueeze(-1),
        ),
        dim=-1,
    )
    contributions = gates * expert_columns
    entropy = -torch.sum(
        gates * torch.log(torch.clamp(gates, min=1e-12)), dim=-1
    )
    return {
        "gate_weights": gates,
        "expert_logits_by_column": expert_columns,
        "gate_entropy_by_column": entropy,
        "weighted_logit_contributions": contributions,
    }


def _save_partition_scores(
    phase: str,
    arm: str,
    seed: int,
    fold: int | None,
    scores: dict[str, dict[str, np.ndarray]],
) -> list[dict]:
    base = P5_RESULTS / "scores" / phase / (
        "all511" if fold is None else f"fold{fold}"
    ) / arm.replace("-", "_") / f"seed{seed}"
    rows = []
    for name, arrays in sorted(scores.items()):
        path = base / f"{name}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as existing:
                if set(existing.files) != set(arrays):
                    raise RuntimeError(f"Existing score inventory differs: {path}")
                for key, value in arrays.items():
                    if not np.array_equal(
                        np.asarray(existing[key]),
                        np.asarray(value),
                        equal_nan=True,
                    ):
                        raise RuntimeError(f"Existing score content differs: {path}/{key}")
        else:
            atomic_save_npz(path, **arrays)
        rows.append({"series": name, "path": str(path), "sha256": sha256_file(path)})
    return rows


def _existing_partition_score_receipts(
    phase: str,
    arm: str,
    seed: int,
    fold: int,
    expected_series: set[str],
) -> list[dict] | None:
    base = (
        P5_RESULTS
        / "scores"
        / phase
        / f"fold{fold}"
        / arm.replace("-", "_")
        / f"seed{seed}"
    )
    observed = {path.stem for path in base.glob("*.npz")}
    if not observed:
        return None
    if observed != expected_series:
        raise RuntimeError(
            f"{arm}/fold{fold}/seed{seed}: partial score inventory cannot be reused"
        )
    rows = []
    for name in sorted(expected_series):
        path = base / f"{name}.npz"
        with np.load(path, allow_pickle=False) as archive:
            probabilities = np.asarray(archive["probabilities"])
            valid_windows = np.asarray(archive["valid_windows"], dtype=bool)
            if (
                probabilities.ndim != 1
                or valid_windows.ndim != 1
                or np.isinf(probabilities).any()
                or (
                    valid_windows.any()
                    and not np.isfinite(probabilities).any()
                )
            ):
                raise RuntimeError(
                    f"Existing OOF score has malformed point/window coverage: {path}"
                )
        rows.append({"series": name, "path": str(path), "sha256": sha256_file(path)})
    return rows


def invalidate_legacy_s1_oof_receipts() -> dict:
    """Mark preserved pre-S1 RR OOF artifacts invalid without deleting scores."""
    task_root = P5_RESULTS / "training_tasks"
    model_root = P5_RESULTS / "models" / "oof"
    score_root = P5_RESULTS / "scores" / "oof"
    invalidation_path = (
        P5_RESULTS / "invalidations" / "s1_legacy_oof_invalidation.json"
    )
    if invalidation_path.is_file():
        prior = json.loads(invalidation_path.read_text())
        if (
            prior.get("status") != "INVALID_S1_EXPERT_INPUT"
            or prior.get("lineage_manifest_sha256") != EXPECTED_LINEAGE_SHA256
            or "legacy_checkpoint_artifacts" not in prior
        ):
            raise RuntimeError(
                "Existing S1 invalidation receipt has stale lineage or incomplete inventory"
            )
        for item in (
            *prior.get("score_artifacts", []),
            *prior.get("model_artifacts", []),
            *prior.get("task_artifacts", []),
            *prior.get("legacy_checkpoint_artifacts", []),
            *prior.get("preserved_unaffected_artifacts", []),
        ):
            path = Path(item["path"])
            if not path.is_file() or sha256_file(path) != item["sha256"]:
                raise RuntimeError(f"Preserved invalid S1 artifact changed: {path}")
        return prior

    invalidated_tasks = []
    invalidated_models = []
    invalidated_scores = []
    legacy_checkpoint_artifacts = []
    preserved_unaffected = []
    seen_models: set[Path] = set()
    seen_scores: set[Path] = set()
    seen_checkpoints: set[Path] = set()

    def inventory_checkpoint(arm: str, fold: int, seed: int) -> None:
        checkpoint = (
            P5_CHECKPOINTS
            / "oof"
            / f"fold{fold}"
            / arm.replace("-", "_")
            / f"seed{seed}.pt"
        )
        if checkpoint in seen_checkpoints:
            return
        if checkpoint.is_file():
            legacy_checkpoint_artifacts.append(
                {
                    "arm": arm,
                    "fold": int(fold),
                    "seed": int(seed),
                    "path": str(checkpoint),
                    "sha256": sha256_file(checkpoint),
                }
            )
            seen_checkpoints.add(checkpoint)

    for task_path in sorted(task_root.glob("oof_fold*_seed*.json")):
        task = json.loads(task_path.read_text())
        fold = task.get("fold")
        seed = task.get("seed")
        expected_arms = set(ARMS)
        task_arms = task.get("arms", [])
        if (
            task.get("status") != "PASS_TRAIN_TASK"
            or task.get("lineage_manifest_sha256") != EXPECTED_LINEAGE_SHA256
            or fold not in (1, 2, 3, 4, 5)
            or seed not in SEEDS
            or {str(entry.get("arm")) for entry in task_arms} != expected_arms
        ):
            raise RuntimeError(f"Unexpected legacy OOF task receipt: {task_path}")
        changed = (
            task.get("s1_invalidation", {}).get("status")
            != "INVALID_S1_EXPERT_INPUT"
        )
        for entry in task_arms:
            arm = str(entry.get("arm"))
            if arm not in S1_AFFECTED_ARMS:
                continue
            if entry.get("status") == "INVALID_S1_EXPERT_INPUT":
                continue
            entry["previous_status"] = entry.get("status", "PASS_TRAINED")
            entry["status"] = "INVALID_S1_EXPERT_INPUT"
            entry["invalidation_reason"] = (
                "RR arm used P4 faithful min-max/logit experts instead of the "
                "registered P2 old column-rank expert inputs."
            )
            changed = True
            inventory_checkpoint(arm, int(fold), int(seed))
            model_receipt = (
                model_root
                / f"fold{fold}"
                / arm.replace("-", "_")
                / f"seed{seed}.json"
            )
            if model_receipt.is_file():
                model = json.loads(model_receipt.read_text())
                if model.get("status") != "INVALID_S1_EXPERT_INPUT":
                    model["previous_status"] = model.get("status")
                    model["status"] = "INVALID_S1_EXPERT_INPUT"
                    model["invalidation_reason"] = entry["invalidation_reason"]
                    write_json(model_receipt, model)
                invalidated_models.append(
                    {
                        "arm": arm,
                        "fold": int(fold),
                        "seed": int(seed),
                        "path": str(model_receipt),
                        "sha256": sha256_file(model_receipt),
                    }
                )
                seen_models.add(model_receipt)
            score_dir = (
                score_root
                / f"fold{fold}"
                / arm.replace("-", "_")
                / f"seed{seed}"
            )
            for score_path in sorted(score_dir.glob("*.npz")):
                invalidated_scores.append(
                    {
                        "arm": arm,
                        "fold": int(fold),
                        "seed": int(seed),
                        "series": score_path.stem,
                        "path": str(score_path),
                        "sha256": sha256_file(score_path),
                        "status": "INVALID_S1_EXPERT_INPUT",
                    }
                )
                seen_scores.add(score_path)
        if changed:
            task["s1_invalidation"] = {
                "status": "INVALID_S1_EXPERT_INPUT",
                "previous_task_receipt_sha256": sha256_file(task_path),
                "reason": (
                    "RR-gate-only, RR-shuffle, and EGR-RR used the wrong "
                    "registered expert-input transform."
                ),
            }
            write_json(task_path, task)
        invalidated_tasks.append(
            {
                "path": str(task_path),
                "fold": int(fold),
                "seed": int(seed),
                "invalidated_arms": sorted(S1_AFFECTED_ARMS),
                "sha256": sha256_file(task_path),
            }
        )
    # Inventory legacy RR artifacts independently of task receipts too: a
    # stopped/partial queue may have written score files without its task JSON.
    for fold in range(1, 6):
        for seed in SEEDS:
            for arm in ("EGR-old", "APP"):
                checkpoint = (
                    P5_CHECKPOINTS
                    / "oof"
                    / f"fold{fold}"
                    / arm.replace("-", "_")
                    / f"seed{seed}.pt"
                )
                model_receipt = (
                    model_root
                    / f"fold{fold}"
                    / arm.replace("-", "_")
                    / f"seed{seed}.json"
                )
                score_dir = (
                    score_root
                    / f"fold{fold}"
                    / arm.replace("-", "_")
                    / f"seed{seed}"
                )
                for path in (checkpoint, model_receipt):
                    if path.is_file():
                        preserved_unaffected.append(
                            {
                                "arm": arm,
                                "fold": fold,
                                "seed": seed,
                                "path": str(path),
                                "sha256": sha256_file(path),
                            }
                        )
                for score_path in sorted(score_dir.glob("*.npz")):
                    preserved_unaffected.append(
                        {
                            "arm": arm,
                            "fold": fold,
                            "seed": seed,
                            "path": str(score_path),
                            "sha256": sha256_file(score_path),
                        }
                    )
            for arm in sorted(S1_AFFECTED_ARMS):
                inventory_checkpoint(arm, int(fold), int(seed))
                model_receipt = (
                    model_root
                    / f"fold{fold}"
                    / arm.replace("-", "_")
                    / f"seed{seed}.json"
                )
                if model_receipt.is_file() and model_receipt not in seen_models:
                    model = json.loads(model_receipt.read_text())
                    if model.get("status") != "INVALID_S1_EXPERT_INPUT":
                        model["previous_status"] = model.get("status")
                        model["status"] = "INVALID_S1_EXPERT_INPUT"
                        model["invalidation_reason"] = (
                            "Legacy RR arm used the wrong registered expert transform."
                        )
                        write_json(model_receipt, model)
                    invalidated_models.append(
                        {
                            "arm": arm,
                            "fold": fold,
                            "seed": seed,
                            "path": str(model_receipt),
                            "sha256": sha256_file(model_receipt),
                        }
                    )
                score_dir = (
                    score_root
                    / f"fold{fold}"
                    / arm.replace("-", "_")
                    / f"seed{seed}"
                )
                for score_path in sorted(score_dir.glob("*.npz")):
                    if score_path in seen_scores:
                        continue
                    invalidated_scores.append(
                        {
                            "arm": arm,
                            "fold": fold,
                            "seed": seed,
                            "series": score_path.stem,
                            "path": str(score_path),
                            "sha256": sha256_file(score_path),
                            "status": "INVALID_S1_EXPERT_INPUT",
                        }
                    )
    receipt = {
        "status": "INVALID_S1_EXPERT_INPUT",
        "reason": (
            "Legacy RR-arm OOF checkpoints and scores are retained for audit "
            "but are not eligible for D-A, D-B, decision, or P-REF."
        ),
        "lineage_manifest_sha256": EXPECTED_LINEAGE_SHA256,
        "EDB_accessed": False,
        "invalidated_task_receipts": invalidated_tasks,
        "invalidated_model_receipts": invalidated_models,
        "model_artifacts": invalidated_models,
        "task_artifacts": invalidated_tasks,
        "score_artifacts": invalidated_scores,
        "legacy_checkpoint_artifacts": legacy_checkpoint_artifacts,
        "preserved_unaffected_artifacts": preserved_unaffected,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(invalidation_path, receipt)
    return receipt


def train_task(*, fold: int | None, seed: int, s1fix: bool) -> dict:
    if seed not in SEEDS:
        raise ValueError(f"Seeds are fixed to {SEEDS}")
    if fold is not None and fold not in (1, 2, 3, 4, 5):
        raise ValueError("Fold must be 1..5 or --full")
    rr_summary = json.loads(RR_SUMMARY.read_text()) if RR_SUMMARY.is_file() else {}
    if rr_summary.get("status") != "PASS_DA_RR_FEATURES":
        raise RuntimeError("Complete 511-series RR feature recomputation before fitting")
    pool, pool_audit = load_pool()
    rr_arrays = load_rr_arrays(pool)
    train_index = pool if fold is None else pool[pool.fold.ne(fold)].copy()
    valid_index = None if fold is None else pool[pool.fold.eq(fold)].copy()
    scaler = fit_fold_scaler(train_index, rr_arrays)
    model_receipts = []
    for arm in ARMS:
        artifact_phase = artifact_phase_for_arm(
            "full" if fold is None else "oof", arm, s1fix=s1fix
        )
        checkpoint, receipt_path = _model_paths(
            artifact_phase, arm, fold, seed
        )
        if checkpoint.exists() or receipt_path.exists():
            if not (checkpoint.is_file() and receipt_path.is_file()):
                raise RuntimeError(f"Incomplete model checkpoint/receipt: {checkpoint}")
            receipt = json.loads(receipt_path.read_text())
            if (
                receipt.get("status") != "PASS_TRAINED"
                or receipt.get("checkpoint_sha256") != sha256_file(checkpoint)
                or receipt.get("lineage_manifest_sha256") != EXPECTED_LINEAGE_SHA256
                or (
                    arm in S1_AFFECTED_ARMS
                    and receipt.get("s1_expert_input_fix") is not True
                )
            ):
                raise RuntimeError(f"Existing checkpoint receipt mismatch: {checkpoint}")
            model, info = _load_trained_model(
                checkpoint,
                arm=arm,
                seed=seed,
                fold=fold,
            )
            fit_action = "REUSED_EXISTING"
        else:
            model, info = train_one_model(
                pool,
                rr_arrays,
                arm=arm,
                seed=seed,
                fold=fold,
                scaler=None if arm in ("EGR-old", "APP") else scaler,
                phase="full" if fold is None else "oof",
            )
            fit_action = "TRAINED_NEW"
            checkpoint_sha = _save_model(checkpoint, model, info)
            _save_model_receipt(
                receipt_path,
                checkpoint,
                {**info, "checkpoint_sha256": checkpoint_sha},
            )
        score_receipts = []
        if fold is not None:
            score_index = (
                p4dev.prepare_old_transform(pool)
                if arm != "APP"
                else pool
            )
            score_partition_index = score_index[score_index.fold.eq(fold)].copy()
            score_phase = artifact_phase
            score_receipts = _existing_partition_score_receipts(
                score_phase,
                arm,
                seed,
                fold,
                set(score_partition_index.series.astype(str)),
            ) or []
            if not score_receipts:
                scored = score_partition(
                    model,
                    score_partition_index,
                    rr_arrays,
                    arm=arm,
                    scaler=None if arm in ("EGR-old", "APP") else scaler,
                    details=(arm != "APP"),
                )
                score_receipts = _save_partition_scores(
                    score_phase, arm, seed, fold, scored
                )
                del scored
        else:
            # All-511 models are development-only evaluation models.  Do not
            # produce in-sample DEV scores; only D-B external scoring follows.
            score_receipts = []
        model_receipts.append(
            {
                "arm": arm,
                "status": "PASS_TRAINED",
                "fit_action": fit_action,
                "artifact_phase": artifact_phase,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": sha256_file(checkpoint),
                "training_receipt": str(receipt_path),
                "score_rows": len(score_receipts),
                "score_sha256": digest_json(score_receipts),
            }
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        "status": "PASS_TRAIN_TASK",
        "scope": "all511 full-data DEV fit" if fold is None else f"OOF held-out P4 fold {fold}",
        "fold": fold,
        "seed": int(seed),
        "s1_expert_input_fix": bool(s1fix),
        "expert_transform": "P2 old column-rank logits for every learned arm",
        "arms": model_receipts,
        "train_series": int(len(train_index)),
        "train_groups": int(train_index.group_id.nunique()),
        "validation_series": 0 if valid_index is None else int(len(valid_index)),
        "validation_groups": 0
        if valid_index is None
        else int(valid_index.group_id.nunique()),
        "lineage_manifest_sha256": EXPECTED_LINEAGE_SHA256,
        "pool_audit": pool_audit,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    task_name = (
        "full_s1fix_all511"
        if fold is None
        else f"oof_s1fix_fold{fold}"
    )
    path = P5_RESULTS / "training_tasks" / f"{task_name}_seed{seed}.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get("status") == "PASS_TRAIN_TASK":
            raise FileExistsError(f"Refusing to overwrite completed task: {path}")
    write_json(path, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("preflight")
    sub.add_parser("invalidate-s1-legacy")
    rr = sub.add_parser("rr")
    rr.add_argument("--batch", type=int, required=True)
    sub.add_parser("rr-finalize")
    nonlearning = sub.add_parser("nonlearning")
    nonlearning.add_argument("--batch", type=int, required=True)
    sub.add_parser("nonlearning-finalize")
    train = sub.add_parser("train")
    train.add_argument("--fold", type=int)
    train.add_argument("--full", action="store_true")
    train.add_argument("--seed", type=int, required=True)
    train.add_argument("--s1fix", action="store_true")
    args = parser.parse_args()

    if args.command == "preflight":
        pool, audit = load_pool()
        RR_ROOT.mkdir(parents=True, exist_ok=True)
        P5_RESULTS.mkdir(parents=True, exist_ok=True)
        pool.to_csv(POOL_MANIFEST, index=False)
        print(json.dumps({"pool": audit, "rr_batches": [
            {"batch": i, "series": len(names), "windows": int(
                pool.loc[pool.series.astype(str).isin(names), "n_windows"].sum()
            )}
            for i, names in enumerate(rr_batches(pool))
            ]}, indent=2, sort_keys=True), flush=True)
    elif args.command == "invalidate-s1-legacy":
        print(
            json.dumps(
                invalidate_legacy_s1_oof_receipts(),
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
    elif args.command == "rr":
        print(json.dumps(compute_rr_batch(args.batch), indent=2, sort_keys=True), flush=True)
    elif args.command == "rr-finalize":
        print(json.dumps(finalize_rr(), indent=2, sort_keys=True), flush=True)
    elif args.command == "nonlearning":
        print(
            json.dumps(
                compute_nonlearning_batch(args.batch),
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
    elif args.command == "nonlearning-finalize":
        print(
            json.dumps(
                finalize_nonlearning_features(),
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )
    else:
        if args.full == (args.fold is not None):
            raise ValueError("Specify exactly one of --fold N or --full")
        if not args.s1fix:
            raise ValueError("Training requires the result-blind S1 expert-input correction")
        print(
            json.dumps(
                train_task(
                    fold=None if args.full else args.fold,
                    seed=args.seed,
                    s1fix=True,
                ),
                indent=2,
                sort_keys=True,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
