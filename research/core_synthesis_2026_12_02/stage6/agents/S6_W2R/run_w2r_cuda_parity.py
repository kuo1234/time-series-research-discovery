#!/usr/bin/env python3
"""One bounded CUDA/CPU selection parity check against the registered knn_grid."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from w2r_data import current_rss_bytes
from w2r_selection import (
    PAIR_PARITY_ATOL,
    best_window_distances,
    l2_normalize,
    knn_grid_selection_parity,
    select_reference_pairs,
)
from w2r_resources import (
    acquire_shared_gpu_slot,
    free_available_gib,
    pause_if_critical,
    release_shared_gpu_slot,
)

MAX_RSS_GIB = None
MIN_AVAILABLE_GIB = 6
PARITY_MEMORY_FRACTION = 0.08


def _available_gib() -> float:
    return float(free_available_gib())


def _gpu_processes() -> list[int]:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return sorted({int(value.strip()) for value in output.splitlines() if value.strip()})


def _load_lab(path: Path):
    spec = importlib.util.spec_from_file_location("s6_w2r_parity_lab", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load registered knn_grid from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "knn_grid", None)):
        raise AttributeError(f"{path} does not expose knn_grid")
    return module


def run_parity(lab_path: Path, receipt_path: Path) -> dict:
    pause_if_critical()
    available_before = _available_gib()
    if available_before < MIN_AVAILABLE_GIB:
        raise MemoryError(
            f"`free -g` available={available_before:.0f} GiB; "
            f"requires {MIN_AVAILABLE_GIB:.1f} GiB"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Kuo CUDA is unavailable")
    active_before = _gpu_processes()
    if PARITY_MEMORY_FRACTION > 0.25:
        raise AssertionError("parity fraction exceeds the Kuo diagnostic-slot cap")
    torch.cuda.set_per_process_memory_fraction(PARITY_MEMORY_FRACTION, 0)
    torch.set_num_threads(2)

    lab_cpu = _load_lab(lab_path)
    lab_cuda = _load_lab(lab_path)
    lab_cpu.DEVICE = "cpu"
    lab_cuda.DEVICE = "cuda"

    rng = np.random.default_rng(20261210)
    q = l2_normalize(rng.normal(size=(4, 225, 896)).astype(np.float32))
    r = l2_normalize(rng.normal(size=(9, 225, 896)).astype(np.float32))
    q_starts = np.arange(4, dtype=np.int64) * 60
    r_starts = np.arange(9, dtype=np.int64) * 60 + 240
    excluded = np.abs(q_starts[:, None] - r_starts[None, :]) < 240
    if not (~excluded).any(axis=1).all():
        raise AssertionError("parity fixture has a query without legal references")

    cpu_receipt = knn_grid_selection_parity(
        q, r, excluded, lab_cpu.knn_grid, device="cpu"
    )
    cuda_receipt = knn_grid_selection_parity(
        q, r, excluded, lab_cuda.knn_grid, device="cuda"
    )
    cpu_distances, cpu_argmax = best_window_distances(q, r, device="cpu")
    cuda_distances, cuda_argmax = best_window_distances(q, r, device="cuda")
    max_distance_delta = float(np.max(np.abs(cpu_distances - cuda_distances)))
    cpu_selection = select_reference_pairs(
        q, r, r_starts, q_starts, device="cpu"
    )
    cuda_selection = select_reference_pairs(
        q, r, r_starts, q_starts, device="cuda"
    )
    selected_distance_delta = float(
        np.max(
            np.abs(
                cpu_selection.distances[cpu_selection.mask]
                - cuda_selection.distances[cuda_selection.mask]
            )
        )
    )
    if (
        max_distance_delta > PAIR_PARITY_ATOL
        or selected_distance_delta > PAIR_PARITY_ATOL
        or not np.array_equal(cpu_selection.mask, cuda_selection.mask)
        or not np.array_equal(
            cpu_selection.reference_starts, cuda_selection.reference_starts
        )
        or not np.array_equal(cpu_selection.patch_indices, cuda_selection.patch_indices)
    ):
        raise AssertionError(
            "CUDA/CPU selected-pair parity failed "
            f"(best d={max_distance_delta:.6g}, selected d={selected_distance_delta:.6g})"
        )
    torch.cuda.synchronize(0)
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    result = {
        "status": "PASS_CUDA_CPU_KNN_AND_SELECTION_PARITY",
        "slot_memory_fraction": PARITY_MEMORY_FRACTION,
        "stage7_reference_fraction": 0.25,
        "different_stage7_slot": True,
        "registered_knn_grid_cpu": cpu_receipt,
        "registered_knn_grid_cuda": cuda_receipt,
        "max_cpu_cuda_best_distance_delta": max_distance_delta,
        "max_cpu_cuda_selected_distance_delta": selected_distance_delta,
        "selected_reference_starts_equal": True,
        "selected_argmax_patch_indices_equal": True,
        "active_gpu_pids_before": active_before,
        "active_gpu_pids_after": _gpu_processes(),
        "max_gpu_processes": 6,
        "device_mem_free_bytes_after": int(free_bytes),
        "device_mem_total_bytes_reported": int(total_bytes),
        "available_free_gib_before": available_before,
        "current_process_rss_bytes": current_rss_bytes(),
        "minimum_free_gib_to_launch": MIN_AVAILABLE_GIB,
        "pause_running_work_below_free_gib": 4,
        "single_process_rss_limit_gib": MAX_RSS_GIB,
        "real_labels_or_metric_scores_read": False,
        "synthetic_tokens_only": True,
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument(
        "--central-ledger",
        type=Path,
        default=Path(
            os.environ.get(
                "S4LAB_LEDGER",
                str(Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"),
            )
        ),
    )
    args = parser.parse_args()
    central_ledger = args.central_ledger.resolve()
    os.environ["S4LAB_LEDGER"] = str(central_ledger)
    run_id = f"w2r-parity-pid-{os.getpid()}-{time.time_ns()}"
    lock_dir, reservation = acquire_shared_gpu_slot(
        central_ledger,
        run_id=run_id,
        requested_fraction=PARITY_MEMORY_FRACTION,
        wait=True,
    )
    try:
        result = run_parity(args.lab, args.receipt)
        result["gpu_slot_reservation"] = reservation
        temporary = args.receipt.with_suffix(args.receipt.suffix + ".tmp")
        temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, args.receipt)
    finally:
        release_shared_gpu_slot(lock_dir, run_id=run_id)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
