"""Pure helper functions of the R6 erratum-1 re-check (unit-tested in test_r6_erratum1.py)."""
import numpy as np


def qci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.quantile(x, .025)), float(np.quantile(x, .975))) if len(x) else (np.nan, np.nan)


def ext_ci(x):
    """Extended-real percentile interval: +inf kept as an ordering element (no numeric substitution, no pseudo-count);
    0/0 (nan) draws are excluded as undefined."""
    x = np.asarray(x, float)
    x = np.sort(x[~np.isnan(x)])
    n = len(x)
    if not n:
        return (np.nan, np.nan)
    f = lambda q: x[min(n - 1, max(0, int(np.ceil(q * n)) - 1))]
    return (float(f(.025)), float(f(.975)))


def classify(num, den):
    undefined = np.isnan(num) | np.isnan(den)
    zz = (~undefined) & (den == 0) & (num == 0)
    pz = (~undefined) & (den == 0) & (num > 0)
    nz = (~undefined) & (den > 0) & (num == 0)
    ok = (~undefined) & (den > 0) & (num > 0)
    return {"n_draws": len(num), "n_valid_positive": int(ok.sum()), "n_valid_zero_ratio(num=0,den>0)": int(nz.sum()),
            "n_0_over_0": int(zz.sum()), "n_positive_over_0": int(pz.sum()),
            "n_undefined_empty_subset": int(undefined.sum())}


def f6(x):
    return float(f"{x:.6g}") if np.isfinite(x) else x


def same(x, y):
    """equal within rel tol 2e-5; NaN matches NaN (undefined in both)"""
    if np.isnan(x) or np.isnan(y):
        return bool(np.isnan(x) and np.isnan(y))
    return bool(np.isclose(x, y, rtol=2e-5, atol=1e-9))
