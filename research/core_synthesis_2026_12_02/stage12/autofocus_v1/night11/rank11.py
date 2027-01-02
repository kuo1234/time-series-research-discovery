"""Training-free, single-series ranking and Bi readout."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'night10'), str(ROOT/'night09')]
from evaluate import _bi, _runs

ARMS = ('M2','R1','R6','R7','U2','N1','N2','N3')


def ranges(mask):
    return np.column_stack(_runs(mask))


def peaks(b, mask):
    return np.asarray([i+np.argmax(b[i:j]) for i,j in ranges(mask)],dtype=np.int64)


def top(b, k):
    if not k:
        return np.zeros(len(b),bool)
    threshold = np.partition(b, len(b)-k)[len(b)-k]
    out = b > threshold
    out[np.flatnonzero(b == threshold)[:k-int(out.sum())]] = True
    return out


def new_curves(c):
    w, d = c['R1'], c['M2']
    a, b = c['R6']-w, c['R7']-w
    # Consensus keeps common evidence, halves support found only by the lower tail.
    n1 = w + .5*(b + np.minimum(a,b))
    n2 = c['R7'] - .25*_bi(c['R7']-d)
    # Cap the sum of the boost in any continuous island at 61 full-strength votes.
    budget = 61*d.std()
    boost = b.copy()
    i,j = _runs(b > 0)
    if len(i):
        sums = np.add.reduceat(b,i)
        factor = np.minimum(1.,budget/sums)
        boost[b>0] *= np.repeat(factor,j-i)
    return dict(N1=n1,N2=n2,N3=w+boost)


def decisions(curves):
    masks, centers = {}, {}
    def add(key, b, m):
        masks[key] = m
        centers[key] = peaks(b,m)

    base = _bi(curves['M2'])
    m0 = base > base.mean()+ndtri(.9)*base.std()
    add('M2',base,m0)
    k, count = int(m0.sum()), len(centers['M2'])
    for a,x in curves.items():
        if a == 'M2':
            continue
        b = _bi(x)
        add(a,b,b > b.mean()+ndtri(.9)*b.std())
        m = top(b,k)
        add('P_'+a,b,m)
        if a in ('U2','R7','N2'):
            for weight in (1.,.5,.25,.125,.0625,0.):
                h = b if weight == 1. else base + weight*(b-base)
                candidate = m if weight == 1. else top(h,k)
                if len(_runs(candidate)[0]) == count:
                    add('Y_'+a,h,candidate)
                    break
            assert 'Y_'+a in masks
    return masks,centers
