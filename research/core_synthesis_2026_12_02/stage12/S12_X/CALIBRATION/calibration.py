"""Prefix-only score calibration for the S12-X calibration exploration."""

import numpy as np


def _prefix(scores, cut):
    scores = np.asarray(scores, dtype=np.float64)
    p = scores[:cut]
    return scores, p[np.isfinite(p)]


def z_calibrate(scores, cut):
    """Part E median/IQR calibration; return None for an unusable prefix."""
    scores, p = _prefix(scores, cut)
    if not len(p) or np.ptp(p) == 0:
        return None
    median = float(np.median(p))
    iqr = float(np.subtract(*np.quantile(p, [.75, .25])))
    scale = iqr
    if not scale:
        scale = float(p.std())
    tol = 64 * np.finfo(p.dtype).eps * float(np.max(np.abs(p)))
    if scale <= tol:
        return None
    out = (scores - median) / scale
    out[~np.isfinite(scores)] = np.nan
    return out


def rank_cdf(scores, cut):
    """Map scores to centered prefix mid-ranks, preserving ties and order."""
    scores, p = _prefix(scores, cut)
    if not len(p) or np.ptp(p) == 0:
        return None
    ordered = np.sort(p)
    finite = np.isfinite(scores)
    values = scores[finite]
    left = np.searchsorted(ordered, values, side="left")
    right = np.searchsorted(ordered, values, side="right")
    u = (left + 0.5 * (right - left) + 0.5) / (len(ordered) + 1)
    out = np.full(scores.shape, np.nan, dtype=np.float64)
    out[finite] = u - 0.5
    return out


def ks_distance(left, right):
    """Two-sample Kolmogorov–Smirnov distance using empirical CDFs."""
    left = np.sort(np.asarray(left, dtype=np.float64))
    right = np.sort(np.asarray(right, dtype=np.float64))
    if not len(left) or not len(right):
        return 1.0
    points = np.unique(np.concatenate((left, right)))
    cdf_left = np.searchsorted(left, points, side="right") / len(left)
    cdf_right = np.searchsorted(right, points, side="right") / len(right)
    return float(np.max(np.abs(cdf_left - cdf_right)))


def split_ks_reliability(scores, cut=None):
    """Prefix stability proxy: 1-KS across chronological prefix halves."""
    scores = np.asarray(scores, dtype=np.float64)
    p = scores if cut is None else scores[:cut]
    p = p[np.isfinite(p)]
    if len(p) < 60:
        return 0.0
    mid = len(p) // 2
    return 1.0 - ks_distance(p[:mid], p[mid:])


def weight_from_reliability(base_reliability, branch_reliability):
    """Set branch weight from reliability while reserving >=50% for B0."""
    base = max(0.0, min(1.0, float(base_reliability)))
    branch = max(0.0, min(1.0, float(branch_reliability)))
    total = base + branch
    return 0.5 * branch / total if total > 0 else 0.0


def fuse(base, branch, branch_weight):
    """Fuse calibrated scores; missing branch points fall back to B0."""
    base = np.asarray(base, dtype=np.float64)
    if branch is None:
        return base.copy()
    branch = np.asarray(branch, dtype=np.float64)
    if base.shape != branch.shape:
        raise ValueError("branch score shapes differ")
    out = np.full(base.shape, np.nan, dtype=np.float64)
    base_ok = np.isfinite(base)
    both = base_ok & np.isfinite(branch)
    out[both] = (1.0 - branch_weight) * base[both] + branch_weight * branch[both]
    out[base_ok & ~np.isfinite(branch)] = base[base_ok & ~np.isfinite(branch)]
    return out
