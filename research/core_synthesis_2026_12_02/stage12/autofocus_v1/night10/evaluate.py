"""NIGHT10 post-blind scoring of one series. No file access or model fitting."""
import numpy as np
import pandas as pd
from scipy.special import ndtri


_ARMS = tuple(f'R{i}' for i in range(8))


def _bi(x):
    span = max(1, len(x) // 100)

    def ew(z):
        return pd.Series(z, dtype=float).ewm(span=span, adjust=True).mean().to_numpy()

    return (ew(x) + ew(x[::-1])[::-1]) / 2


def _runs(mask):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return edges[::2], edges[1::2]


def _overlaps(events, alarms):
    """Count alarm runs intersecting each half-open event, including straddlers."""
    lo, hi = events
    starts, ends = alarms
    return starts.searchsorted(hi) - ends.searchsorted(lo, side='right')


def _record(mask, bi, truth, events, groups):
    alarms = _runs(mask)
    parts = _overlaps(events, alarms)
    hits = parts > 0
    extra = np.maximum(parts[groups['long']] - 1, 0)
    peaks = np.fromiter((a + bi[a:b].argmax() for a, b in zip(*alarms)),
                        dtype=np.intp, count=len(alarms[0]))
    lo, hi = events
    peak_hits = peaks.searchsorted(hi) > peaks.searchsorted(lo)
    row = dict(normal=int((mask & ~truth).sum()), alarms=len(peaks),
               empty=int((_overlaps(alarms, events) == 0).sum()),
               points=int(mask.sum()), active=int(bool(len(peaks))),
               fragmented_long=int((extra > 0).sum()), extra_long=int(extra.sum()),
               peak_normal=int((~truth[peaks]).sum()))
    for name, group in groups.items():
        row[name] = int((hits & group).sum())
        row['peak_' + name] = int((peak_hits & group).sum())
    return row, hits


def evaluate(y, curves):
    """Return additive Python int counts by policy and arm for one file.

    alpha: NIGHT09 Bi, alpha=.1. pts: R0 alpha point budget. fp: longest
    prefix with R0 alpha normal-point budget, using truth for diagnosis only.
    Both prefixes rank Bi descending, ties earliest. Even R0 receives the fp
    rule. References for gains/losses are R0 alpha and R1 of the same policy.

    short (1..60), single (1), long (61+) count distinct truth runs touched.
    fragmented_long counts long events hit by multiple alarm runs; extra_long
    counts runs beyond the first per such event. peak_* uses one earliest Bi
    maximum per alarm run (localization only); peak_normal counts normal peaks.
    """
    y = np.asarray(y)
    if y.ndim != 1 or y.dtype.kind not in 'buif' or not ((y == 0) | (y == 1)).all():
        raise ValueError('expected binary 1D labels')
    if set(curves) != set(_ARMS):
        raise ValueError('expected R0 through R7')
    truth = y.astype(bool, copy=False)
    events = _runs(truth)
    lengths = events[1] - events[0]
    groups = dict(short=lengths <= 60, single=lengths == 1, long=lengths > 60)
    out = {p: {} for p in ('alpha', 'pts', 'fp')}
    hits = {p: {} for p in out}
    for arm in _ARMS:
        x = np.asarray(curves[arm])
        if x.shape != y.shape or x.dtype.kind not in 'buif' or not np.isfinite(x).all():
            raise ValueError(f'expected a finite real aligned curve for {arm}')
        bi = _bi(x)
        threshold = bi.mean() + ndtri(.9) * bi.std(ddof=0) if bi.size else 0.
        if not np.isfinite(threshold):
            raise ValueError(f'nonfinite Bi threshold for {arm}')
        alpha = bi > threshold
        if arm == 'R0':
            point_budget = int(alpha.sum())
            normal_budget = int((alpha & ~truth).sum())
        order = np.argsort(-bi, kind='stable')
        pts = np.zeros_like(truth)
        pts[order[:point_budget]] = True
        fp = np.zeros_like(truth)
        fp[order] = (~truth[order]).cumsum() <= normal_budget
        for policy, mask in [('alpha', alpha), ('pts', pts), ('fp', fp)]:
            out[policy][arm], hits[policy][arm] = _record(mask, bi, truth, events, groups)

    for policy, rows in out.items():
        for arm, row in rows.items():
            now = hits[policy][arm]
            for ref, old in [('R0', hits['alpha']['R0']), ('R1', hits[policy]['R1'])]:
                gained, lost = now & ~old, old & ~now
                for name, group in groups.items():
                    row[f'gain_{name}_{ref}'] = int((gained & group).sum())
                    row[f'lost_{name}_{ref}'] = int((lost & group).sum())
                row[f'lost_any_long_{ref}'] = int(row[f'lost_long_{ref}'] > 0)
    return out
