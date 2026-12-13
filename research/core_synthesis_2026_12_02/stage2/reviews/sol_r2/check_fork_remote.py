"""Verify staged source-bound gate and raster behavior on remote CPU only."""
import ast
import importlib
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

home = Path.home()
top = home / "core2612/S2_S2C_forkenc"
staged = top / "gpu_gate_cpu_20261203_v2"
sys.path.insert(0, str(staged))
p = importlib.import_module("gpu_pilot")
k = importlib.import_module("s2_fork_encoder")

with patch.object(p, "runtime_manifest", return_value=dict(p.APPROVED_GPU_RUNTIME)):
    try:
        p.validate_render_gate()
    except AssertionError as exc:
        assert "S2C source SHA differs" in str(exc)
        print("Updated code against default OUT: gate rejects old summary:", exc)
    else:
        raise AssertionError("stale summary was not rejected")
    with patch.object(p, "OUT", staged / "out"):
        _, info = p.validate_render_gate()
        print("Updated code and staged artifacts pass source/archive binding:", info["parity_summary_sha256"])
    func = next(node for node in ast.parse(Path(p.__file__).read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == "validate_render_gate")
    scope = dict(vars(p))
    scope["OUT"] = top
    exec(compile(ast.Module(body=[func], type_ignores=[]), "gpu_gate", "exec", optimize=1), scope)
    scope["validate_render_gate"]()
    print("Same stale summary ACCEPTED when gate is compiled with -O")

baseline = 0.35 + 0.12 * np.sin(np.arange(240) / 7.3)
changed = baseline.copy()
changed[45] = 0.80
img1, img2 = k.core.pl.draw(baseline, 60), k.core.pl.draw(changed, 60)
fp = k.raster_diff_footprint(img1, img2)
assert fp.patch_columns.tolist() == [2, 3]
assert fp.token_indices.tolist() == [row * 15 + c for row in range(15) for c in (2, 3)]
print("R1 raster counterexample now correctly covers both patch columns:", fp.patch_columns.tolist())
raw = 0.2 + 0.07 * np.sin(np.arange(480) / 9)
mask = np.zeros(480, dtype=bool)
mask[239] = True
own = k.core.pl.Own()
fit = own.fit(raw)
no_spill = k.repair_render(raw, fit, mask, own=own, starts=(0, 240), spill_px=0)
padded = k.repair_render(raw, fit, mask, own=own, starts=(0, 240), spill_px=1)
assert no_spill.view_indices == (0,) and padded.view_indices == (0, 1)
orig_2 = k.core.pl.draw(own.apply(raw, fit)[240:], 240)
assert k.raster_diff_footprint(orig_2, padded.images_by_view[1]).token_indices.size == 0
print("spill_px=1 adds a redraw at the window boundary; its raster footprint is empty")
open_cls = k.build_forbidden_mask(k.Intervention("identity"), 1, 1, 3)[0]
closed_cls = k.build_forbidden_mask(k.Intervention("identity", include_cls=True), 1, 1, 3)[0]
assert not open_cls[1:, 0].any() and closed_cls[1:, 0].all()
assert np.array_equal(~closed_cls, np.eye(4, dtype=bool))
print("Identity with open CLS vs strict diagonal verified")
