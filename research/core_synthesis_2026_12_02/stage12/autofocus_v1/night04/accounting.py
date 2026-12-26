"""Per-file accounting for up to two five-point windows outside Bi boxes."""

import numpy as np


def _indices(values):
    if not isinstance(values, list) or len(values) > 2:
        raise ValueError('expected a list of at most two indices')
    for v in values:
        if type(v) is not int and not (isinstance(v, np.integer) and v.dtype.kind in 'iu'):
            raise ValueError('indices must be integers')
    return [int(v) for v in values]


def score(y, boxes, seeds, centers) -> dict[str, int]:
    """Count distinct previously uncovered runs; windows are [seed-2, seed+3)."""
    if not isinstance(y, np.ndarray) or y.ndim != 1 or y.dtype.kind not in 'buif':
        raise ValueError('expected binary ndarray [T]')
    if np.ma.is_masked(y) or not np.all((y == 0) | (y == 1)):
        raise ValueError('nonbinary y')
    if (not isinstance(boxes, np.ndarray) or boxes.ndim != 2 or boxes.shape[1] != 2
            or boxes.dtype.kind not in 'iu' or np.ma.is_masked(boxes)):
        raise ValueError('expected integer ndarray [B,2]')
    left, right = np.asarray(boxes).T
    if np.any((left < 0) | (left >= right) | (right > len(y))):
        raise ValueError('invalid half-open box')

    def overlaps(a, b):
        return np.any((left < b) & (right > a))

    seeds, centers = _indices(seeds), _indices(centers)
    if len(seeds) != len(centers) or len(set(s // 60 for s in seeds)) != len(seeds):
        raise ValueError('need one center per seed and distinct cells')
    for s, c in zip(seeds, centers):
        a, b = s - 2, s + 3
        if not 0 <= a <= c < b <= len(y) or a // 60 != (b - 1) // 60:
            raise ValueError('invalid five-point window or center')
        if overlaps(a, b):
            raise ValueError('window overlaps a Bi box')

    # Extract runs before excluding boxes: a partial overlap excludes the whole run.
    positive = np.asarray(y, dtype=bool)
    edges = np.flatnonzero(np.diff(positive, prepend=False, append=False))
    starts, stops = edges[::2], edges[1::2]
    hits = set()
    touched = set()
    windows_s = windows_i = normal = empty = normal5 = 0
    for s, c in zip(seeds, centers):
        a, b = s - 2, s + 3
        npos = int(np.count_nonzero(positive[a:b]))
        normal += int(not positive[c])
        empty += int(npos == 0)
        normal5 += 5 - npos
        # Runs with stop > a and start < b form a contiguous range of IDs.
        has_s = has_i = False
        for j in range(stops.searchsorted(a, side='right'), starts.searchsorted(b)):
            lo, hi = int(starts[j]), int(stops[j])
            if overlaps(lo, hi):
                continue
            touched.add(j)
            if lo <= c < hi:
                hits.add(j)
            has_s |= hi - lo <= 60
            has_i |= hi - lo == 1
        windows_s += has_s
        windows_i += has_i

    def counts(ids):
        lengths = stops[list(ids)] - starts[list(ids)]
        return int(np.count_nonzero(lengths <= 60)), int(np.count_nonzero(lengths == 1))

    short, single = counts(hits)
    touch_s, touch_i = counts(touched)
    # With <=2 windows, two nonempty neighborhoods admit distinct choices
    # exactly when their union has >=2 events. Apply independently per class.
    return dict(sent=len(seeds), active=int(bool(seeds)), short=short, single=single,
                long=len(hits) - short, normal=normal, empty=empty, normal5=normal5,
                cap_s=min(windows_s, touch_s), cap_i=min(windows_i, touch_i),
                touch_s=touch_s, touch_i=touch_i, files_s=int(short > 0),
                files_i=int(single > 0), files_fp=int(normal > 0))
