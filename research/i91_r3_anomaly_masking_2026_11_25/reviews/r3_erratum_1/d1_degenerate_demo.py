"""Pure-numpy demonstration (no render, no encoder, no model) of the D1 deployment defect named by the Reviewer:
norm_windows(mode="D1") divides by (q99.5 - q0.5) with no guard, whereas OWN / D2 guard hi>lo.
Usage: python d1_degenerate_demo.py <repo_root>"""
import sys, warnings
from pathlib import Path
import numpy as np
RD = Path(sys.argv[1]) / "research/i91_r3_anomaly_masking_2026_11_25"
sys.path.insert(0, str(RD / "code"))
import r3_common as rc
warnings.simplefilter("ignore")
cases = {"all zeros (detrend range exactly 0)": np.zeros(rc.T),
         "constant 1.0 (detrend range ~1e-16 float noise)": np.ones(rc.T),
         "pure linear ramp (detrend range ~1e-16 float noise)": np.linspace(0, 1, rc.T),
         "ordinary white noise": np.random.default_rng(0).normal(size=rc.T)}
for name, x in cases.items():
    y = x
    for mode in ("OWN", "D1", "D2"):
        z = rc.norm_windows(x, mode)
        zz = np.concatenate(z)
        if mode == "D1":
            from scipy.signal import detrend
            lo_, hi_ = np.quantile(detrend(x), [0.005, 0.995]); print(f"    D1 divisor q99.5-q0.5 = {hi_-lo_:.3g}")
        print(f"{name:52s} {mode:3s} finite={bool(np.isfinite(zz).all())} n_nan={int(np.isnan(zz).sum())} n_inf={int(np.isinf(zz).sum())} min={np.nanmin(zz) if np.isfinite(zz).any() else float('nan'):.3g}")
