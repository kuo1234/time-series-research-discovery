#!/usr/bin/env python3
"""Apply an explicitly requested CUDA allocator cap before an S6 runner."""
from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("runner", type=Path)
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not 0.08 <= args.fraction <= 1.0:
        raise ValueError("CUDA memory fraction must be between 0.08 and 1.0")
    runner = args.runner.resolve()
    if not runner.is_file():
        raise FileNotFoundError(f"S6 runner does not exist: {runner}")

    import torch

    original_set_fraction = torch.cuda.set_per_process_memory_fraction

    def set_fraction_with_override(fraction, device=None):
        requested = float(fraction)
        effective = args.fraction if requested == 0.08 else requested
        print(
            "S6 CUDA allocator fraction: "
            f"requested={requested:.4f}, effective={effective:.4f}",
            file=sys.stderr,
            flush=True,
        )
        return original_set_fraction(effective, device=device)

    torch.cuda.set_per_process_memory_fraction = set_fraction_with_override
    sys.argv = [str(runner), *args.runner_args]
    runpy.run_path(str(runner), run_name="__main__")


if __name__ == "__main__":
    main()
