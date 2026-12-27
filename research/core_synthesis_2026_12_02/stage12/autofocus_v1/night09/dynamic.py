"""NIGHT09: whole-sequence visual proposals. See DYNAMIC.md for rules."""
import numpy as np


_KEYS = ('c', 'c2', 'deep', 'd', 'fine', 'local', 'ink')


def _strength(a):
    # Rescale first so even differences of opposite finite extremes are safe.
    v = a / max(np.max(np.abs(a)), np.finfo(float).tiny)
    delta = v - np.median(v)
    scale = 1.4826 * np.median(np.abs(delta))
    if scale == 0:  # sparse excursions above a tied background
        scale = delta.max() / 12
    return np.clip(delta / max(scale, 1e-12), 0., 12.)


def _sustained(z):
    if len(z) < 61:
        return np.empty(0)
    # Each of the 47 inner means must support the long candidate.
    means = np.convolve(z, np.ones(15), mode='valid') / 15
    return np.lib.stride_tricks.sliding_window_view(means, 47).min(axis=1)


def _select(score, offset, floor, spacing, locked=(), marginal=False):
    """Rank maximal plateaus, taking the lower midpoint on ties."""
    if not score.size:
        return []
    start = np.r_[0, np.flatnonzero(score[1:] != score[:-1]) + 1]
    values = score[start]
    peak = (values >= floor) & np.r_[True, values[1:] > values[:-1]]
    peak &= np.r_[values[:-1] > values[1:], True]
    mid = ((start + np.r_[start[1:], score.size] - 1) // 2)[peak]
    blocked = np.zeros(score.size + 2 * offset, dtype=bool)

    def block(p):
        blocked[max(0, p - spacing + 1):p + spacing] = True

    for p in locked:
        block(p)
    out = []
    for i in mid[np.argsort(-score[mid], kind='stable')]:
        p = int(i + offset)
        if blocked[p]:
            continue
        if marginal and score[i] < floor + 0.5 * np.log2(1 + len(out)):
            break
        out.append(p)
        block(p)
    return out


def _arms(experts, offset, locked=None):
    # Require both long experts or at least three of four short experts.
    long_stage = locked is None
    z = np.sort(experts, axis=0)
    consensus = z[0] if long_stage else z[1]
    n = z.shape[1] + 2 * offset
    scan = np.sqrt(2 * np.log(100 * n))
    rules = {'B1': (z[-1], 3.5 if long_stage else 5.),
             'B2': (consensus, 3.),
             'B3': ((z[-1] + z[-2]) / 2, 3.),
             'B4': (consensus, scan)}
    return {name: _select(s, offset, floor, 61 if long_stage else 5,
                          () if long_stage else locked[name], name == 'B3')
            for name, (s, floor) in rules.items()}


def propose(x):
    """Return {arm: (long centers, short centers)}; never consult boxes."""
    n = x['d'].size
    for key in _KEYS:
        a = x[key]
        if a.shape != (n,) or a.dtype != np.float64 or not np.isfinite(a).all():
            raise ValueError(f'{key}: expected {n} finite float64 scores in one dimension')
    if n < 5:
        return {k: ([], []) for k in ('B1', 'B2', 'B3', 'B4')}

    coarse = np.minimum(_strength(x['c']), _strength(x['c2']))
    longs = _arms([_sustained(coarse), _sustained(_strength(x['deep']))], 30)
    fine = [_strength(x[k])[2:-2] for k in ('d', 'fine', 'local', 'ink')]
    fine[-1][x['ink'][2:-2] <= 0] = 0.
    shorts = _arms(fine, 2, longs)
    return {k: (longs[k], shorts[k]) for k in longs}
