#!/usr/bin/env python3
"""Check lab.py encoder-cache and P5/W0 PCW parity on deterministic synthetic images."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from w2q_store import LAYERS, compare_encoder_and_pcw_parity, sha256_file

GPU_FRACTION = 0.08


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _synthetic_images(lab) -> np.ndarray:
    time_axis = np.arange(720, dtype=np.float64)
    signal = (
        np.sin(time_axis / 23.0)
        + 0.35 * np.cos(time_axis / 47.0)
        + 0.0007 * time_axis
    )
    return np.stack(
        [
            lab.draw(
                lab.resample(
                    lab.own(signal[start : start + 240]),
                    240,
                )
            )
            for start in (0, 240, 480)
        ]
    ).astype(np.uint8)


def run_parity(
    *,
    lab_path: Path,
    p5_code: Path,
    w0_code: Path,
    output: Path,
) -> dict:
    if os.environ.get("S4LAB_DEVICE") != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("W2-Q parity requires S4LAB_DEVICE=cuda and CUDA")
    weights = os.environ.get("S4LAB_WEIGHTS", "")
    if not weights or not Path(weights).is_file():
        raise FileNotFoundError("S4LAB_WEIGHTS must name the frozen CLIP weights")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION, device=0)
    torch.set_num_threads(2)
    if str(p5_code) not in sys.path:
        sys.path.insert(0, str(p5_code))
    if str(w0_code) not in sys.path:
        sys.path.insert(0, str(w0_code))

    lab = _load_module(lab_path.resolve(), "s6_w2q_parity_lab")
    lab.DEVICE = "cuda"
    lab.CACHE = Path(os.environ.get("S4LAB_CACHE", str(lab.CACHE))).resolve()
    lab.CACHE.mkdir(parents=True, exist_ok=True)
    p5_rr = _load_module(p5_code / "rr_features.py", "s6_w2q_parity_p5_rr")
    s6_scoring = _load_module(w0_code / "s6_scoring.py", "s6_w2q_parity_s6_scoring")

    images = _synthetic_images(lab)
    encoder = lab.enc()
    started = time.perf_counter()
    with torch.no_grad():
        direct = encoder.tokens(np.ascontiguousarray(images), layers=LAYERS)
    direct_layers = {
        int(layer): direct[layer]
        .detach()
        .float()
        .cpu()
        .numpy()
        .reshape(len(images), 225, 896)
        for layer in LAYERS
    }
    cached = lab.tokens(
        np.ascontiguousarray(images),
        layers=(12,),
        tag="S6_W2Q synthetic parity",
    )
    result = compare_encoder_and_pcw_parity(
        actual_layers=direct_layers,
        cached_layer12=np.asarray(cached[12], dtype=np.float32),
        p5_rr_module=p5_rr,
        s6_scoring_module=s6_scoring,
    )
    torch.cuda.synchronize()
    peak_rss_mib = (
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    )
    payload = {
        "status": result["status"],
        "scope": "synthetic renderer/encoder parity only; no research metrics",
        "host": os.uname().nodename,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_fraction": GPU_FRACTION,
        "renderer": "PASS_lab_draw_resample_own",
        "parity": result,
        "elapsed_wall_seconds": float(time.perf_counter() - started),
        "peak_rss_mib": float(peak_rss_mib),
        "gpu_peak_allocated_mib": float(torch.cuda.max_memory_allocated(0) / 2**20),
        "gpu_peak_reserved_mib": float(torch.cuda.max_memory_reserved(0) / 2**20),
        "input_code_sha256": {
            "lab": sha256_file(lab_path),
            "p5_rr_features": sha256_file(p5_code / "rr_features.py"),
            "s6_scoring": sha256_file(w0_code / "s6_scoring.py"),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite W2-Q parity report: {output}")
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, required=True)
    parser.add_argument("--p5-code", type=Path, required=True)
    parser.add_argument("--w0-code", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_parity(
        lab_path=args.lab,
        p5_code=args.p5_code,
        w0_code=args.w0_code,
        output=args.output,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
