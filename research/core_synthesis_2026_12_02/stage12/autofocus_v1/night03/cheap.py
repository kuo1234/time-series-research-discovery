"""Independent vetoes on fixed swaps, using only cached visual evidence."""

import numpy as np


def _gain(w):
    # w[old/new, pair, offset]. Equal neighbors (including padding) contribute 0.
    if not np.isfinite(w).all():
        raise ValueError('non-finite visual evidence')
    center = w[..., 2:3]
    prominence = (center > w).sum(axis=-1) - (center < w).sum(axis=-1)
    return (w[1, :, 2] > w[0, :, 2]) & (prominence[1] >= prominence[0])


def select(x, drop: list[int], take: list[int]) -> dict[str, list[int]]:
    """Return approved pair indices, without changing or reordering the proposals."""
    if len(drop) != len(take) or len(drop) > 4:
        raise ValueError('expected up to four paired swaps')
    if not drop:
        return {'STROKE': [], 'CACHE': [], 'HYBRID': []}

    n = len(x['d'])
    pairs = np.asarray([drop, take])
    if pairs.dtype.kind not in 'iu' or np.any(pairs < 0) or np.any(pairs >= n):
        raise ValueError('expected in-range integer centers')
    pos = np.clip(pairs.astype(np.intp)[..., None] + np.arange(-2, 3), 0, n - 1)

    # Resolve each sample separately, taking the first covering 60-column row
    # even in the overlap with the final row (as in night01/refine.py).
    starts = x['starts'].astype(np.intp, copy=False)
    dual = x['dual']
    if starts.ndim != 1 or dual.shape != (len(starts), 60):
        raise ValueError('expected one 60-column dual row per start')
    row = np.searchsorted(starts + 60, pos, side='right')
    if np.any(row == len(starts)) or np.any(starts[row] > pos):
        raise ValueError('missing dual coverage')
    stroke = _gain(dual[row, pos - starts[row]])

    # Within a channel, direct comparisons exactly preserve midrank order
    # and ties. No need to rank the entire series for at most 40 samples.
    votes = [_gain(x[key][pos]) for key in ('d', 'fine', 'local')]
    cache = np.sum(votes, axis=0) >= 2
    return {
        'STROKE': np.flatnonzero(stroke).tolist(),
        'CACHE': np.flatnonzero(cache).tolist(),
        'HYBRID': np.flatnonzero(stroke & cache).tolist(),
    }
