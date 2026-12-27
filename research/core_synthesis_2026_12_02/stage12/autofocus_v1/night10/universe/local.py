"""Only this file and the frozen pilot rules transform visual scores."""
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import distance_transform_edt

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / name) for name in ('night10', 'night10b', 'safe')] + [str(root)]
from guard import guard, mask
from evaluate import _bi


def repair(d, target):
    """Return curve and step: 0..8 local, 9 global shrink, 10 full fallback."""
    fixed = mask(d)
    width = 2 * max(1, len(d)//100)
    x = target
    for i in range(9):
        equal = fixed == mask(x)
        if equal.all():
            return x, i
        if i < 8:
            weight = np.minimum(1., distance_transform_edt(equal) / width)
            x = np.where(weight < 1., d + weight * (x-d), x)
    x, fraction = guard(d, x)
    return x, 9 if fraction else 10


def extra(src):
    d = src['R0']

    def high(a):
        return a - _bi(a-d)

    out = dict(U0=d, U1=src['R1'], U2=high(src['R6']))
    steps = {}
    for k, t in enumerate([src['R6'], out['U2'], high(src['R3']), high(src['R4']), src['R1']], 3):
        out[f'U{k}'], steps[f'U{k}'] = repair(d, t)
    return out, steps
