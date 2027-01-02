"""Score-side helpers; no prediction modules or file-level selection by labels."""
import numpy as np


def paired(values, sources, direction=1, seed=16, draws=10000):
    v = np.asarray(values, float)
    if v.shape != (len(sources),) or not np.isfinite(v).all() or direction not in (-1, 1):
        raise ValueError("bad paired observations")
    labels, ix, n = np.unique(sources, return_inverse=True, return_counts=True)
    m = len(labels)
    if m < 2:
        return dict(status="INSUFFICIENT", sources=m)
    y = np.bincount(ix, weights=v, minlength=m)
    b = np.random.default_rng(seed).multinomial(m, [1/m]*m, size=draws)
    avg = v.mean()
    boot = (b@y)/(b@n)
    lo, hi = np.quantile(boot, [.025, .975])
    omit = (y.sum()-y)/(len(v)-n)
    top = np.argsort(-direction*y, kind="stable")[:2]
    keep = ~np.isin(ix, top[direction*y[top] > 0])
    return dict(status="OK", sources=m, mean=float(avg), lo=float(lo), hi=float(hi),
                equal=float((y/n).mean()), leave_low=float(omit.min()), leave_high=float(omit.max()),
                trim=float(v[keep].mean()) if keep.any() else None,
                worst10=float(np.sort(direction*v)[:10].mean()*direction),
                wins=int((direction*v > 0).sum()), losses=int((direction*v < 0).sum()),
                p=float((1+np.count_nonzero(abs(boot-avg) >= abs(avg)))/(1+draws)))


def holm(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("p values")
    order = np.argsort(p, kind="stable")
    out = np.empty_like(p)
    out[order] = np.minimum(1., np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
    return out
