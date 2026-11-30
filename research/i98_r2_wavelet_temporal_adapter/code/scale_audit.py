"""Separate fixed normal-reference amplitude from label-free self scaling."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend
from scipy.stats import spearmanr

from bank import fit_scale, profile, representations
from probe import core, fx


def haar(x):
    return representations(x)["HAAR"]


def relative(a, b):
    if np.array_equal(a, b):
        rho = 1.0
    elif np.ptp(a) == 0 or np.ptp(b) == 0:
        rho = np.nan
    else:
        rho = spearmanr(a, b).statistic
    return float(np.max(np.abs(a - b))), float(rho)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bases = fx.bases("DEV")
    ref_by_gen = {}
    for base in bases:
        cases = fx.conditions(base, weak=(), strong=(), pos=())
        normals = [detrend(cases[c]["x"]) for c in ("N0", "N1")]
        ref_by_gen.setdefault(base.gen, []).append((base.name, normals))
    rows = []
    for base in fx.bases("DEV", n_per_gen=2):
        normals = [x for name, xs in ref_by_gen[base.gen] if name != base.name for x in xs]
        scale = fit_scale(np.concatenate([haar(x) for x in normals]))
        healthy_range = np.median([np.ptp(x) for x in normals])
        cases = fx.conditions(base, weak=("SPIKE4_a0.4",), strong=("SHIFT128_a3",), pos=("SAME",))
        data = {c: v["x"] for c, v in cases.items()}
        x = data["N0"]
        data.update(AFFINE_3X=3 * x + 10, NEAR_CONSTANT=1 + 1e-11 * x, ZERO_MAD=np.r_[np.zeros(1439), 1.0])
        reference_x = profile(haar(x))
        for cond, x in data.items():
            residual = detrend(x)
            own = core.pl.Own()(x)
            hx, hr, ho = [haar(v) for v in (x, residual, own)]
            self_r, self_o = profile(hr), profile(ho)
            fixed_r, fixed_o = profile(hr, scale=scale), profile(ho * healthy_range, scale=scale)
            self_abs, self_rho = relative(self_r, self_o)
            xr_abs, xr_rho = relative(profile(hx), self_r)
            rows.append(dict(
                base=base.name, cond=cond, raw_residual_range=float(np.ptp(residual)), normal_median_range=healthy_range,
                own_range=float(np.ptp(own)), raw_profile_vs_n0_maxabs=float(np.max(np.abs(profile(hx) - reference_x))),
                self_raw_vs_detrend_maxabs=xr_abs, self_raw_vs_detrend_rho=xr_rho,
                self_detrend_vs_own_maxabs=self_abs, self_detrend_vs_own_rho=self_rho,
                fixed_detrend_p95=np.quantile(fixed_r, .95), fixed_own_p95=np.quantile(fixed_o, .95),
                scale_methods=";".join(fit_scale(hx).method),
            ))
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
