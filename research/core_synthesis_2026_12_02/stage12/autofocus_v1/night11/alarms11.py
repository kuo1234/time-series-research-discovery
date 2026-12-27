"""NIGHT11 frozen one-box exchanges, per series, without labels or fitting.

Hypothesis: a shallow, narrow Bi excursion with neither persistent coarse
support nor a fine consensus is cheaper to lose than an isolated raw peak
is to miss. Width alone cannot identify a long event. Protect every run
over 60 points, and veto even a partial overlap with strong support.

z = NIGHT10 positive median/MAD strength (including sparse fallback).
S = third largest of z(d), z(fine), z(local), z(ink) with nonpositive ink
silenced. L at each 61-window center = max over min(z(c),z(c2)) and z(deep)
of the weakest 15-point mean inside that window, separately per expert.
P broadcasts L to all 61 covered samples by max. For B = standardised Bi,
donate the earliest minimum run maximum of max(B/2, S/3, P/2), strictly
below one. All constants are engineering hypotheses, not loss guarantees.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from night10.evaluate import _bi, _runs
from night10.locate import _best, _strength

ARMS = ('Xdrop', 'Xshort', 'Xpoints', 'Xstrict', 'Xlong', 'Xw2')
_MAPS = set('d w2 c c2 deep fine local ink'.split())
_CURVES = set('M2 R1 R6 R7 U2 N1 N2 N3'.split())


def _evidence(x):
    votes = [_strength(x[k]) for k in ('d', 'fine', 'local', 'ink')]
    votes[-1][x['ink'] <= 0] = 0
    short = np.partition(votes, 1, axis=0)[1]
    long = np.zeros_like(short)
    if len(long) >= 61:
        coarse = np.minimum(_strength(x['c']), _strength(x['c2']))
        for expert in (coarse, _strength(x['deep'])):
            means = np.convolve(expert, np.ones(15), 'valid') / 15
            sustained = minimum_filter1d(means, 47)[23:-23]
            np.maximum(long[30:-30], sustained, out=long[30:-30])
    return short, long


def propose(x, curves) -> dict[str, np.ndarray]:
    """Return independent bool[T] masks keyed by ARMS; no peak fields.

    Xdrop removes only the donor, even without a target. All others keep
    the original box count, and except Xshort also the exact point count.
    Xshort / Xpoints center min(5,width) / width samples at the best S>=3.
    Xstrict requires the same donor's B<1.6, S<2, P<1.5 and new S>=3.5.
    Xlong uses L>=3.5 with its full support clear. Xw2 takes raw R1 on
    exactly the files and legal centers available for the Xpoints search.
    All swaps require a one-sample gap from every original box. No donor
    or no legal target means unchanged M2. Ties: first plateau, lower mid.
    """
    if set(x) != _MAPS or set(curves) != _CURVES:
        raise ValueError('expected eight NIGHT10 maps and eight NIGHT11 curves')
    d = curves['M2']
    if d.ndim != 1 or not d.size or any(
            a.shape != d.shape or a.dtype != np.float64 or not np.isfinite(a).all()
            for group in (x, curves) for a in group.values()):
        raise ValueError('expected aligned finite nonempty float64 vectors')
    b = _bi(d)
    mean, std = b.mean(), b.std()
    base = b > mean + ndtri(.9) * std
    out = {arm: base.copy() for arm in ARMS}
    left, right = _runs(base)
    narrow = right - left <= 60
    if not narrow.any() or std == 0:
        return out

    z = (b - mean) / std
    short, long = _evidence(x)
    support = maximum_filter1d(long, 61, mode='constant')
    risk = np.maximum(np.maximum(z / 2, short / 3), support / 2)
    # Reduce disjoint runs and gaps once. No per-box scan of the series.
    edges = np.column_stack((left, right)).ravel()
    maxima = np.maximum.reduceat(risk, edges[edges < len(b)])[::2]
    maxima[~narrow] = np.inf
    i = maxima.argmin()
    if maxima[i] >= 1:
        return out
    a, h = left[i], right[i]
    width = h - a
    out['Xdrop'][a:h] = False
    prefix = np.r_[0, maximum_filter1d(base, 3).cumsum()]

    def swap(arm, score, floor, size, clear):
        # A half-open box of even width has its lower midpoint at p.
        legal = np.zeros_like(base)
        offset = (clear - 1) // 2
        legal[offset:offset + len(b) - clear + 1] = prefix[clear:] == prefix[:-clear]
        target = _best(score, legal, floor)
        if not target:
            return False
        start = target[0] - (size - 1) // 2
        out[arm][a:h] = False
        out[arm][start:start + size] = True
        return True

    small = min(5, width)
    swap('Xshort', short, 3., small, small)
    if swap('Xpoints', short, 3., width, width):
        swap('Xw2', curves['R1'], -np.inf, width, width)
        if z[a:h].max() < 1.6 and short[a:h].max() < 2 and support[a:h].max() < 1.5:
            swap('Xstrict', short, 3.5, width, width)
    if len(b) >= 61:
        swap('Xlong', long, 3.5, width, 61)
    return out
