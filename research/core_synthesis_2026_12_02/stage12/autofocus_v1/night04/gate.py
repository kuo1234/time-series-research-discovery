"""Fixed, veto-only visual gates for proposed five-point windows."""

import numpy as np


def _fence(values):
    """Tukey outer fence, with a floor for numerically flat references."""
    if values.size < 8 or not np.isfinite(values).all():
        return np.inf
    q1, q3 = np.percentile(values, [25, 75])
    return q3 + max(3.0 * (q3 - q1), 1e-8 * max(1.0, abs(q1), abs(q3)))


def _stroke(cells, gaps, origins, center):
    # First covering W60, then its four-point cell (also for overlapping tails).
    hits = np.flatnonzero((origins <= center) & (center < origins + 4))
    if not hits.size:
        return False
    i = hits[0]
    cell = cells[i]
    if not np.isfinite(cell).all() or cell[center - origins[i]] != cell.max():
        return False
    # Exclude the cell itself and any overlapping copies of its points.
    others = np.abs(origins - origins[i]) >= 4
    return bool(gaps[i] > _fence(gaps[others]))


def decide(x, seeds, centers):
    """Return one Python bool per proposal per arm, preserving input order."""
    if len(seeds) != len(centers) or len(seeds) > 2:
        raise ValueError('expected zero to two paired proposals')
    support, stroke = [], []
    out = {'SUPPORT': support, 'STROKE': stroke, 'BOTH': []}
    if not seeds:
        return out

    curves = [np.asarray(x[k], dtype=float) for k in ('d', 'fine', 'local')]
    fences = [_fence(v) for v in curves]
    starts = np.asarray(x['starts'], dtype=np.int64).reshape(-1)
    origins = (starts[:, None] + np.arange(0, 60, 4)).ravel()
    cells = np.asarray(x['dual'], dtype=float).reshape(-1, 4)
    ranked = np.sort(cells, axis=1)
    gaps = ranked[:, -1] - ranked[:, -2]

    for seed, center in zip(seeds, centers):
        lo, hi = seed - 2, seed + 3
        valid = (0 <= lo <= center < hi <= len(curves[0]) and
                 not any(a < hi and lo < b for a, b in x['boxes']))
        if not valid:
            support.append(False)
            stroke.append(False)
            continue
        votes = [v[lo:hi] > f for v, f in zip(curves, fences)]
        support.append(bool(np.any(np.sum(votes, axis=0) >= 2)))
        stroke.append(_stroke(cells, gaps, origins, center))

    out['BOTH'] = [a and b for a, b in zip(support, stroke)]
    return out
