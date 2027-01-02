"""NIGHT10. Only one file of visual maps enters this module."""
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import maximum_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'night09'))
from ranking import _rank
from dynamic import _strength, _sustained

KEYS = set('d w2 c c2 deep fine local ink'.split())
ARMS = tuple(f'R{i}' for i in range(8))


def low(a):
    q05, q20 = np.quantile(a, [.05, .20])
    s = (q20 - q05) / .80323
    if s <= 1e-12:
        return _strength(a)
    return np.clip((a - q20) / s - .84162, 0., 12.)


def persistence(x, strength):
    # Broadcast each 61-sample window's weakest inner mean to its support.
    z = np.zeros_like(x['d'])
    if len(z) >= 61:
        coarse = np.minimum(strength(x['c']), strength(x['c2']))
        z[30:-30] = np.minimum(_sustained(coarse), _sustained(strength(x['deep'])))
    return maximum_filter1d(np.clip((z - 2.) / 2., 0., 1.), 61, mode='constant')


def evidence(x):
    coarse = np.minimum(_rank(x['c']), _rank(x['c2']))
    long = .5 * (coarse + _rank(x['deep']))
    ink = np.where(x['ink'] > 0, _rank(x['ink']), 0.)
    short = np.minimum(_rank(x['fine']), _rank(x['local'])) * (.5 + .5 * ink)
    # A boost must also have room above the existing W2 rank.
    room = 1. - _rank(x['w2'])
    l6 = long * persistence(x, _strength) * room
    l7 = long * persistence(x, low) * room
    s = np.clip((short - .90) / .10, 0., 1.) * room
    return long, short, l6, l7, s


def predict(x):
    if set(x) != KEYS or x['d'].ndim != 1 or not x['d'].size:
        raise ValueError('expected exactly eight nonempty visual maps')
    d, w = x['d'], x['w2']
    if any(a.shape != d.shape or a.dtype != np.float64 or not np.isfinite(a).all()
           for a in x.values()):
        raise ValueError('invalid map')
    long, short, l6, l7, s = evidence(x)
    scale = 1.
    if d.min() != d.max():
        peak = np.max(np.abs(d))
        scale = peak * min(1., np.std(d / peak))

    def boost(base, extra):
        with np.errstate(over='ignore'):
            return np.minimum(base + scale * extra, np.finfo(float).max)

    both = np.maximum(long, short)
    return dict(R0=d, R1=w, R2=boost(d, both), R3=boost(w, both),
                R4=boost(w, long), R5=boost(w, short),
                R6=boost(w, np.maximum(l6, s)), R7=boost(w, np.maximum(l7, s)))
