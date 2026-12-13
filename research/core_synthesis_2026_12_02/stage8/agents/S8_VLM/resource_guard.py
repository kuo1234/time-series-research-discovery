"""Fail-closed RAM/GPU allocation guard for the future kuo vLLM service."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Sequence


def evaluate_resources(
    *,
    available_ram_gib: float,
    gpu_memory_total_mib: Sequence[float],
    gpu_memory_used_mib: Sequence[float],
    requested_gpu_fractions: Sequence[float],
    minimum_available_ram_gib: float = 6.0,
    maximum_gpu_ratio_sum: float = 0.95,
) -> dict:
    """Check remaining host RAM and conservatively sum GPU memory ratios.

    Existing allocated GPU memory is counted as occupied, even when its process
    is idle. No process is inspected, terminated, or modified.
    """
    totals = [float(value) for value in gpu_memory_total_mib]
    used = [float(value) for value in gpu_memory_used_mib]
    requested = [float(value) for value in requested_gpu_fractions]
    if not (len(totals) == len(used) == len(requested)) or not totals:
        raise ValueError("one requested GPU fraction is required per visible GPU")
    if available_ram_gib < 0 or minimum_available_ram_gib < 0:
        raise ValueError("RAM quantities must be nonnegative")
    if not 0 < maximum_gpu_ratio_sum <= 1:
        raise ValueError("maximum_gpu_ratio_sum must be in (0, 1]")
    if any(total <= 0 for total in totals):
        raise ValueError("GPU memory totals must be positive")
    if any(value < 0 for value in used) or any(value < 0 for value in requested):
        raise ValueError("GPU memory and requested ratios must be nonnegative")
    if any(value > 1 for value in requested):
        raise ValueError("each requested GPU fraction must be at most 1")
    if any(occupied > total for occupied, total in zip(used, totals)):
        raise ValueError("used GPU memory exceeds reported total")

    occupied_ratios = [occupied / total for occupied, total in zip(used, totals)]
    occupied_ratio_sum = sum(occupied_ratios)
    requested_ratio_sum = sum(requested)
    combined_ratio_sum = occupied_ratio_sum + requested_ratio_sum
    ram_ok = available_ram_gib >= minimum_available_ram_gib
    gpu_ok = combined_ratio_sum <= maximum_gpu_ratio_sum
    return {
        "status": "PASS" if ram_ok and gpu_ok else "BLOCK",
        "available_ram_gib": float(available_ram_gib),
        "minimum_available_ram_gib": float(minimum_available_ram_gib),
        "ram_ok": bool(ram_ok),
        "occupied_gpu_ratios": occupied_ratios,
        "occupied_gpu_ratio_sum": float(occupied_ratio_sum),
        "requested_gpu_fractions": requested,
        "requested_gpu_fraction_sum": float(requested_ratio_sum),
        "combined_gpu_ratio_sum": float(combined_ratio_sum),
        "maximum_gpu_ratio_sum": float(maximum_gpu_ratio_sum),
        "gpu_ok": bool(gpu_ok),
        "decision": "service may proceed to startup preflight"
        if ram_ok and gpu_ok
        else "do not launch; wait or reduce the planned GPU allocation",
    }


def _available_ram_gib() -> float:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        raise RuntimeError("cannot read /proc/meminfo; resource guard fails closed")
    for line in meminfo.read_text().splitlines():
        if line.startswith("MemAvailable:"):
            kib = float(line.split()[1])
            return kib / (1024.0 * 1024.0)
    raise RuntimeError("MemAvailable is missing; resource guard fails closed")


def _gpu_memory_mib() -> tuple[list[float], list[float]]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        raise RuntimeError("nvidia-smi unavailable; resource guard fails closed") from exc
    totals, used = [], []
    for line in result.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2:
            raise RuntimeError(f"unexpected nvidia-smi row: {line!r}")
        totals.append(float(fields[0]))
        used.append(float(fields[1]))
    if not totals:
        raise RuntimeError("no NVIDIA GPUs visible; resource guard fails closed")
    return totals, used


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu-fractions",
        default="0.80",
        help="comma-separated planned memory fractions, one per visible GPU",
    )
    parser.add_argument("--minimum-ram-gib", type=float, default=6.0)
    parser.add_argument("--maximum-gpu-ratio-sum", type=float, default=0.95)
    args = parser.parse_args(argv)
    try:
        totals, used = _gpu_memory_mib()
        requested = [float(value) for value in args.gpu_fractions.split(",")]
        result = evaluate_resources(
            available_ram_gib=_available_ram_gib(),
            gpu_memory_total_mib=totals,
            gpu_memory_used_mib=used,
            requested_gpu_fractions=requested,
            minimum_available_ram_gib=args.minimum_ram_gib,
            maximum_gpu_ratio_sum=args.maximum_gpu_ratio_sum,
        )
    except (RuntimeError, ValueError) as exc:
        print(json.dumps({"status": "BLOCK", "reason": str(exc)}, sort_keys=True))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
