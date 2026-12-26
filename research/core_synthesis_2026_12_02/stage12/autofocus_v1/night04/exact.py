"""Independent per-series checks for zero-based center edits."""

from bisect import bisect_left

import numpy as np


def _indices(name, values, n):
    if not isinstance(values, list):
        raise ValueError(f"{name} must be a list")
    result = set()
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} requires integer indices")
        p = int(value)
        if not 0 <= p < n or p in result:
            raise ValueError(f"{name}: out-of-range or repeated index {p}")
        result.add(p)
    return result


def _check_windows(n, removed, final):
    # A missed window must contain a removed point. Such a window exists
    # iff the final-center-free gap containing that point has length >= 61.
    if not removed:
        return
    bounds = [-1, *sorted(final), n]
    for p in removed:
        i = bisect_left(bounds, p)
        if bounds[i] - bounds[i - 1] - 1 >= 61:
            raise ValueError(f"lost a 61-point window containing {p}")


def verify(y, old, p0, drop, take, add) -> dict[str, int]:
    """Raise ValueError on invalid edits; report hits and changes by event ID.

    Events are maximal runs of ones. Singleton counts also enter short counts.
    Only complete, in-bounds 61-point windows are protected.
    """
    if not isinstance(y, np.ndarray) or y.ndim != 1 or y.dtype.kind not in 'buif':
        raise ValueError("y must be a one-dimensional binary array")
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("nonbinary y")
    if not isinstance(add, bool):
        raise ValueError("add must be bool")

    n = len(y)
    old = _indices('old', old, n)
    p0 = _indices('p0', p0, n)
    drop = _indices('drop', drop, n)
    take = _indices('take', take, n)
    if len(take) > 4 or len(drop) != (0 if add else len(take)):
        raise ValueError("invalid edit budget")
    if not p0 <= old or not drop <= old - p0:
        raise ValueError("invalid or unlocked main peak, or unknown drop")
    if take & old:
        raise ValueError("take must contain only new centers")
    final = (old - drop) | take
    if len(final) != len(old) + (len(take) if add else 0):
        raise ValueError("incorrect K")
    _check_windows(n, drop, final)

    # Both center sets use the same run indices, even for equal-length events.
    edges = np.flatnonzero(np.diff(y.astype(bool, copy=False), prepend=False, append=False))
    starts = edges[::2]
    lengths = edges[1::2] - starts

    def hits(points):
        pts = np.fromiter(points, dtype=np.intp)
        positive = pts[y[pts] == 1]
        ids = np.searchsorted(starts, positive, side='right') - 1
        return set(ids.tolist()), len(pts) - len(positive)

    before, old_normal = hits(old)
    after, normal = hits(final)
    out = {'K': len(final)}
    for key, ids in [('hit', after), ('gain', after - before), ('lost', before - after)]:
        sizes = lengths[list(ids)]
        short = int(np.count_nonzero(sizes <= 60))
        out[key + '_s'] = short
        out[key + '_l'] = len(ids) - short
        out[key + '_i'] = int(np.count_nonzero(sizes == 1))
    out['normal'] = normal
    out['dup'] = len(final) - normal - len(after)
    out['normal_up'] = int(normal > old_normal)
    return out
