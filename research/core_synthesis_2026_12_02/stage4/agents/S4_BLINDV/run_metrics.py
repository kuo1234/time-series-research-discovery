#!/usr/bin/env python3
"""Run the shared official evaluator on the frozen S4_BLINDV selection."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / "core2612/S4_BLINDV"
selection = __import__("pandas").read_csv(ROOT / "inputs/selection_dev_a.csv")
sys.argv = [
    "s4_metrics.py",
    "--manifest", str(Path.home() / "core2612/S4_BENCH/data/dev_series_v1.csv"),
    "--data-dir", str(Path.home() / "core2612/S4_BENCH/data/series"),
    "--vit-dir", str(ROOT / "out/vit4ts"),
    # The official harness's baseline loader reads <baseline-dir>/<id>.npz.
    "--baseline-dir", str(ROOT / "out/baselines"),
    "--out-dir", str(ROOT / "out/results"),
    "--ids", *selection.id.astype(str).tolist(),
]
runpy.run_path(str(HERE / "s4_metrics.py"), run_name="__main__")
