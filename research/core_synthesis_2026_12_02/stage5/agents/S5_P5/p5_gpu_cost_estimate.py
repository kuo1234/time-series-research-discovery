#!/usr/bin/env python3
"""Optional GPU-only timing of RR recomputation on at most two D-A sequences.

The admission threshold is host ``free -g`` available memory (>=20 GiB), not
``torch.cuda.mem_get_info`` on GB10 unified memory. The script applies the
registered 0.08 per-process CUDA memory fraction.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from p5_parity import (
    E21_CSV,
    P4_ROOT,
    S4_CODE,
    import_lab,
    sequence_tokens,
)
from p5_data import default_lineage_exclusion_path, read_d_a_metadata_pool
from rr_features import compute_rr_features, geometry_tokens

OUT = Path.home() / "core2612/S5_P5/results/rr_gpu_cost_estimate.json"
PARITY_RESULT = Path.home() / "core2612/S5_P5/results/rr_parity_c1/parity_result.json"
S5_DATA_EXCLUSION = default_lineage_exclusion_path()
P4_INDEX = P4_ROOT / "store/sequence_index.csv"
HOST_AVAILABLE_MIN_GIB = 20
MEMORY_FRACTION = 0.08
GPU_LEDGER = Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"
NO_ENCODE_SENTINEL = "/nonexistent/p5_gpu_cost_estimate_encode_forbidden.pt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def host_available_gib() -> int:
    output = subprocess.check_output(["free", "-g"], text=True)
    for line in output.splitlines():
        fields = line.split()
        if fields and fields[0] == "Mem:" and len(fields) >= 7:
            return int(fields[6])
    raise RuntimeError("Could not read the host Mem available value from free -g")


def validate_gpu() -> tuple[int, int, int]:
    lock_dir = os.environ.get("S5P5_GPU_LOCK_DIR")
    if not lock_dir:
        raise RuntimeError("GPU timing must be launched through run_gpu_cost_estimate.sh")
    lock_path = Path(lock_dir)
    owner_path = lock_path / "owner"
    if (
        not lock_path.is_dir()
        or not owner_path.is_file()
        or "agent=S5_P5" not in owner_path.read_text()
    ):
        raise RuntimeError("S5-P5 shared GPU slot lock is missing or invalid")
    if os.environ.get("S4LAB_DEVICE") != "cuda":
        raise RuntimeError("GPU timing requires S4LAB_DEVICE=cuda")
    if os.environ.get("S4LAB_WEIGHTS") != NO_ENCODE_SENTINEL:
        raise RuntimeError("GPU timing requires a no-encode weight sentinel")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    available_gib = host_available_gib()
    if available_gib < HOST_AVAILABLE_MIN_GIB:
        raise RuntimeError(
            "Shared slot requires host free -g available >=20 GiB; "
            f"currently {available_gib} GiB"
        )
    torch.cuda.set_device(0)
    cuda_free, total = torch.cuda.mem_get_info(0)
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION, device=0)
    return available_gib, int(cuda_free), int(total)


def main() -> None:
    host_available, cuda_free_bytes, total_bytes = validate_gpu()
    if not PARITY_RESULT.is_file():
        raise FileNotFoundError(
            "C1 parity result is required before starting the D-A GPU estimate"
        )
    parity = json.loads(PARITY_RESULT.read_text())
    if parity.get("status") != "PASS_C1_RR_PARITY":
        raise RuntimeError("C1 RR parity did not pass; do not run GPU cost estimation")
    if not S5_DATA_EXCLUSION.is_file():
        raise FileNotFoundError(
            f"Required S5_DATA lineage exclusion list missing: {S5_DATA_EXCLUSION}"
        )
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite cost estimate: {OUT}")
    if not P4_INDEX.is_file():
        raise FileNotFoundError(f"Missing metadata-only P4 sequence index: {P4_INDEX}")

    d_a_pool, pool_audit = read_d_a_metadata_pool(
        e21_csv=E21_CSV,
        sequence_index_csv=P4_INDEX,
        exclusion_csv=S5_DATA_EXCLUSION,
    )
    selected = d_a_pool.sort_values(
        ["n_windows", "series"], ascending=[False, True], kind="stable"
    ).head(2)

    lab = import_lab()
    observations = []
    for row in selected.itertuples(index=False):
        values, starts, tokens = sequence_tokens(
            str(row.series), bool(row.crop), lab
        )
        torch.cuda.synchronize(0)
        pcw_begin = time.perf_counter()
        token_geometries = geometry_tokens(tokens)
        pcw_seconds = time.perf_counter() - pcw_begin

        event_begin = torch.cuda.Event(enable_timing=True)
        event_end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(0)
        wall_begin = time.perf_counter()
        event_begin.record()
        result = compute_rr_features(
            token_geometries,
            starts,
            len(values),
            device="cuda",
            batch_windows=2,
        )
        event_end.record()
        torch.cuda.synchronize(0)
        wall_seconds = time.perf_counter() - wall_begin
        gpu_event_seconds = event_begin.elapsed_time(event_end) / 1000.0
        observations.append(
            {
                "series": str(row.series),
                "n_windows": int(len(starts)),
                "valid_windows": int(result.valid.sum()),
                "pcw_fit_cpu_seconds": pcw_seconds,
                "rr_pipeline_wall_seconds": wall_seconds,
                "rr_pipeline_cuda_event_seconds": gpu_event_seconds,
                "rr_wall_seconds_per_window": wall_seconds / len(starts),
                "cuda_event_seconds_per_window": gpu_event_seconds / len(starts),
            }
        )

    candidate_series = int(len(d_a_pool))
    total_windows = int(d_a_pool["n_windows"].sum())
    exclusion_applied = True
    per_window_wall = float(
        np.median([row["rr_wall_seconds_per_window"] for row in observations])
    )
    per_window_gpu = float(
        np.median([row["cuda_event_seconds_per_window"] for row in observations])
    )
    median_pcw_per_sequence = float(
        np.median([row["pcw_fit_cpu_seconds"] for row in observations])
    )
    estimated_gpu = per_window_gpu * total_windows
    estimated_rr_wall = per_window_wall * total_windows
    estimated_pcw_cpu = median_pcw_per_sequence * candidate_series
    report = {
        "status": "PASS_DA_RR_GPU_COST_ESTIMATE",
        "observations": observations,
        "sample_count": len(observations),
        "sample_selection": "two longest sequences in the lineage-filtered D-A metadata pool; conservative for per-window cost; ties by series ID",
        "gpu": {
            "device": torch.cuda.get_device_name(0),
            "slot": 0,
            "host_available_gib_at_start": host_available,
            "host_available_threshold_gib": HOST_AVAILABLE_MIN_GIB,
            "cuda_mem_get_info_free_bytes_informational": cuda_free_bytes,
            "total_bytes_at_start": total_bytes,
            "per_process_memory_fraction": MEMORY_FRACTION,
            "cuda_mem_get_info_free_is_not_the_admission_threshold": True,
        },
        "projection": {
            "candidate_series": candidate_series,
            "candidate_windows": total_windows,
            "lineage_exclusion_manifest": str(S5_DATA_EXCLUSION),
            "lineage_exclusion_manifest_present": S5_DATA_EXCLUSION.is_file(),
            "lineage_exclusion_applied": exclusion_applied,
            "metadata_pool_audit": pool_audit,
            "interpretation": "Projection after applying the frozen S5_DATA lineage exclusion manifest.",
            "estimated_cuda_event_seconds": estimated_gpu,
            "estimated_rr_pipeline_wall_seconds": estimated_rr_wall,
            "estimated_pcw_fit_cpu_seconds": estimated_pcw_cpu,
            "elapsed_hours_estimate": estimated_rr_wall / 3600.0,
        },
        "external_data_accessed": False,
        "labels_read": False,
        "encoder_invocations": 0,
        "training_performed": False,
        "metrics_computed": False,
        "c1_parity_result_sha256": sha256_file(PARITY_RESULT),
        "e21_metadata_sha256": sha256_file(E21_CSV),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    ledger_input = json.dumps(
        [
            {
                "series": row["series"],
                "n_windows": row["n_windows"],
                "valid_windows": row["valid_windows"],
            }
            for row in observations
        ],
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    code_digest = hashlib.sha256()
    for source in (
        Path(__file__),
        Path(__file__).with_name("rr_features.py"),
        Path(__file__).with_name("p5_data.py"),
    ):
        code_digest.update(source.name.encode())
        code_digest.update(source.read_bytes())
    ledger_row = {
        "agent": "S5_P5",
        "utc": report["finished_utc"],
        "purpose": "D-A RR recomputation GPU cost estimate (max two sampled sequences)",
        "n_forward": 0,
        "gpu_seconds": round(
            sum(row["rr_pipeline_cuda_event_seconds"] for row in observations), 3
        ),
        "device": "cuda",
        "code_sha256": code_digest.hexdigest(),
        "inputs_sha256": hashlib.sha256(ledger_input).hexdigest()[:16],
        "status": "ok",
    }
    GPU_LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with GPU_LEDGER.open("a") as stream:
        stream.write(json.dumps(ledger_row, sort_keys=True) + "\n")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
