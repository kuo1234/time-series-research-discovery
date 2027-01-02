"""Evaluation only, after predictions are sealed. Never import into the blind job."""
import itertools
import numpy as np
from review25 import apply, need, vector


def ceiling(base, boxes, eligible, labels, native, levels=(0,1,2), caps=None):
    """Exact max for the specified action set, with *all* true contacts protected.
    native(x) must evaluate one complete file, independent thresholds, original frozen window.
    A constrained oracle, not the actual reviewer. Does not protect a re-smoothed alarm.
    """
    y = np.asarray(labels)
    x = vector(base)
    need(y.shape == x.shape and np.isin(y,[0,1]).all() and 0 < y.sum() < len(y), 'labels')
    ok = np.asarray(eligible)
    need(ok.dtype == np.bool_ and ok.shape == (len(boxes),), 'support')
    need(len(boxes) <= 10 and levels in ((0,1,2),(0,2),(0,1)), 'domain')
    valid = [bool(u) and not y[l:r].any() for u,(l,r,p) in zip(ok,boxes)]
    if caps is None:
        caps = [2]*len(boxes)
    need(len(caps)==len(boxes) and all(c in (0,1,2) for c in caps), 'caps')
    allowed = [tuple(v for v in levels if v<=cap) if u else (0,)
               for u,cap in zip(valid,caps)]
    best = -np.inf
    count = 0
    for z in itertools.product(*allowed):
        q = apply(x,boxes,z)
        need(np.array_equal(x[y==1],q[y==1]), 'touched truth')
        v = float(native(q))
        need(np.isfinite(v), 'native score')
        if not count:
            baseline = v
        if v > best:
            best,witness = v,z
        if z == tuple(max(a) for a in allowed):
            all_empty = v
        count += 1
    need(count == int(np.prod([len(a) for a in allowed])), 'enumeration')
    return dict(base=baseline, all_empty=all_empty, upper=best, choices=count, witness=witness)
