"""E-only prefix calibration. The historical partial-cycle diagnostic is explicit."""
import numpy as np


def calibrate(s, cut, mode='C'):
    p = s[:cut][np.isfinite(s[:cut])]
    info = dict(prefix_n=len(p), distinct=len(np.unique(p)), median=None,
                iqr=None, tolerance=None, scale=None, reason='empty')
    if not len(p):
        return np.full_like(s, np.nan, dtype=float), info
    median = float(np.median(p))
    iqr = float(np.subtract(*np.quantile(p, [.75, .25])))
    tol = 64 * np.finfo(p.dtype).eps * float(np.max(np.abs(p)))
    info.update(median=median, iqr=iqr, tolerance=tol)
    scale, reason = iqr, 'iqr'
    if mode == 'C_partial':  # reproduce prior offline comparison exactly
        if not iqr:
            scale, reason = float(p.std()) or 1., 'legacy_std_or_one'
    elif np.ptp(p) == 0:
        scale, reason = (1., 'constant_unit') if mode == 'C_unit' else (None, 'constant')
    else:
        if not iqr:
            scale, reason = float(p.std()), 'std'
        if scale <= tol:
            scale, reason = None, 'near_zero'
    info.update(scale=scale, reason=reason)
    if scale is None:
        return np.full_like(s, np.nan, dtype=float), info
    return (s - median) / scale, info


def combine(base, other):
    bad = ~np.isfinite(other)
    for method, z in [('mean', (base + other) / 2), ('max', np.maximum(base, other))]:
        z[bad] = base[bad]
        yield method, z
