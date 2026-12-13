#!/usr/bin/env python3
"""Synthetic-only P3 parameter and batch-runtime preflight."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import socket

import numpy as np

import p3_model

HERE = Path(__file__).resolve().parent
KUO_HOST_ALIASES = {"kuo", "spark-3994"}
PREFLIGHT_CODE_FILES = {
    "p3_model.py": HERE / "p3_model.py",
    "p3_pipeline.py": HERE / "p3_pipeline.py",
    "p3_eval.py": HERE / "p3_eval.py",
    "p3_runner.py": HERE / "p3_runner.py",
    "p3_preflight.py": Path(__file__).resolve(),
    "PREREG_S7_P3.md": HERE.parents[1] / "PREREG_S7_P3.md",
}


def run_synthetic_preflight(
    *,
    device: str = "cuda",
    batch_size: int = 8,
    timed_steps: int = 3,
) -> dict:
    """Run no-data parameter/timing checks; never opens labels or score stores."""
    if p3_model.torch is None:
        return {
            "schema": "s7-p3-synthetic-preflight-v1",
            "status": "BLOCKED_TORCH_UNAVAILABLE",
            "synthetic_only": True,
            "parameter_count": "NOT_RUN",
            "batch_benchmark": "NOT_RUN",
            "reason": "PyTorch is not installed in this environment",
        }
    parameters = p3_model.parameter_count_receipt()
    benchmark = p3_model.benchmark_synthetic_batch(
        device=device,
        batch_size=batch_size,
        timed_steps=timed_steps,
    )
    host = socket.gethostname().split(".", 1)[0].lower()
    passed = bool(
        parameters["within_ten_percent"]
        and benchmark["within_limit"]
        and host in KUO_HOST_ALIASES
        and str(benchmark["device"]) == "cuda"
    )
    return {
        "schema": "s7-p3-synthetic-preflight-v1",
        "status": "PASS" if passed else "STOP_HOST_DEVICE_RUNTIME_OR_CAPACITY",
        "synthetic_only": True,
        "host": host,
        "parameter_count": parameters,
        "batch_benchmark": benchmark,
        "code_sha256": {
            name: _sha256(path) for name, path in PREFLIGHT_CODE_FILES.items()
        },
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_synthetic_preflight(receipt: dict) -> dict:
    """Refuse formal entry unless the parameter and runtime gates both pass."""
    if (
        not isinstance(receipt, Mapping)
        or receipt.get("schema") != "s7-p3-synthetic-preflight-v1"
        or receipt.get("status") != "PASS"
        or receipt.get("synthetic_only") is not True
        or receipt.get("host") not in KUO_HOST_ALIASES
    ):
        raise ValueError("P3 synthetic preflight receipt is absent or not PASS")
    parameters = receipt.get("parameter_count", {})
    if (
        not isinstance(parameters, Mapping)
        or parameters.get("schema") != "s7-p3-parameter-count-v1"
        or parameters.get("P2") != 530212
        or parameters.get("P3-RANK") != 530212
        or parameters.get("P3-PATH") != 530277
        or parameters.get("within_ten_percent") is not True
    ):
        raise ValueError("P3 parameter-count receipt differs from preregistration")
    benchmark = receipt.get("batch_benchmark", {})
    if not isinstance(benchmark, Mapping):
        raise ValueError("P3 synthetic benchmark receipt is malformed")
    ratios = benchmark.get("ratio_to_P2", {})
    seconds = benchmark.get("seconds_per_step", {})
    if (
        not isinstance(ratios, Mapping)
        or not isinstance(seconds, Mapping)
        or benchmark.get("schema") != "s7-p3-synthetic-batch-benchmark-v1"
        or benchmark.get("synthetic_only") is not True
        or benchmark.get("device") != "cuda"
        or benchmark.get("within_limit") is not True
        or set(ratios) != {"P3-RANK", "P3-PATH"}
        or set(seconds) != {"P2", "P3-RANK", "P3-PATH"}
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or float(value) <= 0.0
            for value in seconds.values()
        )
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
            or float(value) > 1.5
            for value in ratios.values()
        )
    ):
        raise ValueError("P3 synthetic batch runtime exceeded the preregistered limit")
    code = receipt.get("code_sha256", {})
    if not isinstance(code, Mapping) or set(code) != set(PREFLIGHT_CODE_FILES):
        raise ValueError("P3 preflight does not bind all implementation/prereg files")
    for name, path in PREFLIGHT_CODE_FILES.items():
        if code.get(name) != _sha256(path):
            raise ValueError(f"P3 preflight has a stale {name} SHA-256 binding")
    for arm in ("P3-RANK", "P3-PATH"):
        actual_ratio = float(seconds[arm]) / float(seconds["P2"])
        if not np.isclose(actual_ratio, float(ratios[arm]), rtol=1e-6, atol=1e-9):
            raise ValueError(f"P3 preflight {arm} runtime ratio is inconsistent")
    return {
        "status": "PASS",
        "P2": parameters["P2"],
        "P3-RANK": parameters["P3-RANK"],
        "P3-PATH": parameters["P3-PATH"],
        "ratio_to_P2": dict(ratios),
        "code_sha256": dict(code),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--timed-steps", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    result = run_synthetic_preflight(
        device=args.device,
        batch_size=args.batch_size,
        timed_steps=args.timed_steps,
    )
    payload = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        staged = args.output.with_name(args.output.name + ".tmp")
        staged.write_text(payload, encoding="utf-8")
        staged.replace(args.output)
    else:
        print(payload, end="")
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["run_synthetic_preflight", "validate_synthetic_preflight"]
