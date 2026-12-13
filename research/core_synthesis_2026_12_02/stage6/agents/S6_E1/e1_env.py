"""Small environment helpers shared by the E1 scripts (new file)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W0_DIR = HERE.parents[0] / "S6_W0"
for path in (W0_DIR, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def get_draw():
    """Stage 4 renderer.

    On kuo (``S4LAB_SP`` set, lab importable) this is exactly ``lab.draw``.  Elsewhere
    (local tests) it is the *same function* from the vendored i94 pipeline that
    ``lab.draw`` wraps (``pl.draw(vals, 0)``), found next to the repo's i96 code.
    """
    if os.environ.get("S4LAB_SP"):
        import lab

        return lab.draw
    for parent in HERE.parents:
        vendor = parent / "research/i96_r1_temporal_refinement_2026_11_27/code/vendor_i94"
        if vendor.is_dir():
            if str(vendor) not in sys.path:
                sys.path.insert(0, str(vendor))
            import i94_pipeline as pl

            return lambda values: pl.draw(np.asarray(values, float), 0)
    raise RuntimeError("cannot locate the Stage 4 renderer (lab.py or vendor_i94)")


__all__ = ["get_draw"]
