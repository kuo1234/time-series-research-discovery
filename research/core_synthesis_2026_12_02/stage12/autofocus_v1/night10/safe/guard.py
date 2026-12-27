"""A per-file equality constraint on the actual Bi decision."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import ndtri

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluate import _bi


def mask(x):
    b = _bi(x)
    return b > b.mean() + ndtri(.9) * b.std()


def guard(d, target):
    base = mask(d)
    for i in range(9):
        x = target if i == 0 else d + (target - d) * 2.**-i
        if np.array_equal(mask(x), base):
            return x, 2.**-i
    return d, 0


def variants(src):
    d, w, broad, r = (src[k] for k in ('R0', 'R1', 'R3', 'R6'))
    high = r - _bi(r - d)
    scores, weights = dict(S0=d, S1=w, S2=r, S6=high), {}
    for k, t in dict(S3=w, S4=r, S5=high, S7=broad - _bi(broad - d)).items():
        scores[k], weights[k] = guard(d, t)
    return scores, weights
