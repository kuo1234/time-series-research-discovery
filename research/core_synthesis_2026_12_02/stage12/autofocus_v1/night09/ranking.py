"""NIGHT09 point rankings from one file of visual maps; see RANKING.md."""
import numpy as np


def _rank(a):
    # Equal observations receive the same percentile. Flat maps cast no vote.
    _, index, counts = np.unique(a, return_inverse=True, return_counts=True)
    if counts.size <= 1:
        return np.zeros_like(a)
    return ((counts.cumsum() - 0.5 * counts) / a.size)[index.reshape(-1)]


def predict(x):
    """Return C1, C2, C3 point scores, larger first. No alarm decisions."""
    n = x['d'].size
    for key in ('d', 'fine', 'local', 'c', 'c2', 'deep', 'ink'):
        a = x[key]
        if a.shape != (n,) or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError(f'{key}: expected {n} finite float64 scores in one dimension')
    boxes = x['boxes']
    if (boxes.ndim != 2 or boxes.shape[1] != 2 or boxes.dtype.kind not in 'iu'
            or np.any(boxes[:, 0] < 0) or np.any(boxes[:, 0] >= boxes[:, 1])
            or np.any(boxes[:, 1] > n)):
        raise ValueError('boxes: expected integer [start, stop) intervals within the file')

    coarse = np.minimum(_rank(x['c']), _rank(x['c2']))
    long = 0.5 * (coarse + _rank(x['deep']))
    agreement = np.minimum(_rank(x['fine']), _rank(x['local']))
    ink = np.where(x['ink'] > 0, _rank(x['ink']), 0.0)
    short = agreement * (0.5 + 0.5 * ink)

    c1 = long + 0.5 * (1.0 - long) * short
    c2 = np.maximum(long, short)

    # One M2 standard deviation of upward headroom. Scale before squaring
    # and saturate the sum so even extreme finite inputs stay finite.
    d = x['d']
    scale = 1.0
    if n and d.min() != d.max():
        peak = np.max(np.abs(d))
        scale = peak * min(1.0, np.std(d / peak))
    with np.errstate(over='ignore'):
        c3 = np.minimum(d + scale * c2, np.finfo(float).max)
    return {'C1': c1, 'C2': c2, 'C3': c3}
