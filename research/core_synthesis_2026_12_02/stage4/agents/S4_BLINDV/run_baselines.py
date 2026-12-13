#!/usr/bin/env python3
"""Run the shared CPU baseline harness on the frozen S4_BLINDV selection."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / "core2612/S4_BLINDV"
selection = __import__("pandas").read_csv(ROOT / "inputs/selection_dev_a.csv")
sys.argv = [
    "s4_baselines.py",
    "--manifest", str(Path.home() / "core2612/S4_BENCH/data/dev_series_v1.csv"),
    "--data-dir", str(Path.home() / "core2612/S4_BENCH/data/series"),
    "--out-dir", str(ROOT / "out/baselines"),
    "--ids", *selection.id.astype(str).tolist(),
]
runpy.run_path(str(HERE / "s4_baselines.py"), run_name="__main__")
