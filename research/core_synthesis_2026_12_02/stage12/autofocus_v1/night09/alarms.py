"""NIGHT09 per-series Bi alarm diagnostic on unnormalized scores."""
import numpy as np
import pandas as pd
from scipy.special import ndtri


def _mask(scores):
    if not scores.size:
        return np.zeros(0, bool)
    span = max(1, len(scores) // 100)

    def ew(x):
        return pd.Series(x, dtype=float).ewm(span=span, adjust=True).mean().to_numpy()

    h = (ew(scores) + ew(scores[::-1])[::-1]) / 2
    threshold = h.mean() + ndtri(0.9) * h.std(ddof=0)
    assert np.isfinite(threshold)
    return h > threshold


def _runs(mask):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return edges[::2], edges[1::2]


def _hits(mask, runs):
    left, right = runs
    prefix = np.r_[0, mask.cumsum()]
    return prefix[right] > prefix[left]


def evaluate(y, baseline, candidate):
    """Count candidate alarms and event coverage changes relative to M2."""
    assert y.ndim == 1 and y.shape == baseline.shape == candidate.shape
    for x in (y, baseline, candidate):
        assert np.isrealobj(x) and np.isfinite(x).all()
    assert ((y == 0) | (y == 1)).all()
    truth = y.astype(bool, copy=False)
    events = _runs(truth)
    lengths = events[1] - events[0]
    old = _hits(_mask(baseline), events)
    mask = _mask(candidate)
    new = _hits(mask, events)
    alarms = _runs(mask)
    out = dict(alarms=len(alarms[0]), empty=int((~_hits(truth, alarms)).sum()),
               normal=int((mask & ~truth).sum()))
    for key, group in [('short', lengths <= 60), ('single', lengths == 1), ('long', lengths > 60)]:
        out['covered_' + key] = int((group & new).sum())
        out['lost_' + key] = int((group & old & ~new).sum())
        out['gain_' + key] = int((group & new & ~old).sum())
    return out
