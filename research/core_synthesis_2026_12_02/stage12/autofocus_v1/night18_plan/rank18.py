"""NIGHT18 blind host kernel. NumPy and SciPy. No scoring or label access."""
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.stats import rankdata


def mid(x):
    return (rankdata(x, method="average") - .5) / len(x)


def inputs(x, j14):
    j = np.asarray(j14, dtype=np.float64)
    a = {k: np.asarray(x[k], dtype=np.float64) for k in ("fine", "local", "c", "c2", "deep")}
    if j.ndim != 1 or not j.size or any(v.shape != j.shape or not np.isfinite(v).all()
                                       for v in (j, *a.values())):
        raise ValueError("invalid maps")
    fine = np.minimum(mid(a["fine"]), mid(a["local"]))
    wide = np.minimum.reduce([mid(a[k]) for k in ("c", "c2", "deep")])
    return j, mid(j), fine, wide


def support(f, w):
    flank = np.zeros_like(f)
    for lag in (3, 9, 30):
        if len(f) > 2*lag:
            ix = slice(lag, -lag)
            d = f[ix] - np.maximum(f[:-2*lag], f[2*lag:])
            flank[ix] = np.maximum(flank[ix], d)
    band = uniform_filter1d(w, 61, mode="nearest")
    return f * flank, band


def pairs(j, u, cue, band, width=241, protect=True):
    """At most one score exchange per block, bounded in empirical rank."""
    free = u < .995
    if protect:
        free &= band < .75
    # Use only surplus above J14. Avoid lowering other strong local peaks.
    bid = u + .15*cue
    out = []
    for start in range(0, len(j), width):
        ids = np.arange(start, min(start+width, len(j)))
        ids = ids[free[ids]]
        if not ids.size:
            continue
        i = ids[np.argmax(cue[ids])]
        donors = ids[(u[ids] > u[i]) & (u[ids] <= u[i]+.04) &
                     (bid[ids] < bid[i]) & (cue[ids] < .25*cue[i])]
        if donors.size:
            k = donors[np.argmax(u[donors])]
            out.append((int(i), int(k)))
    return out


def exchange(j, plans):
    y = j.copy()
    if plans:
        a, b = np.array(plans, dtype=int).T
        if len(np.unique([a, b])) != 2*len(a) or min(a.min(), b.min()) < 0 or max(a.max(), b.max()) >= len(j):
            raise ValueError("not a disjoint exchange")
        y[a], y[b] = j[b], j[a]
    return y


def predict(x, j14):
    j, u, f, w = inputs(x, j14)
    cue, band = support(f, w)
    plans = dict(R18=pairs(j, u, cue, band),
                 R18_UNLOCK=pairs(j, u, cue, band, protect=False),
                 R18_SHIFT=pairs(j, u, np.roll(cue, len(j)//2), band),
                 R18_SMALL=pairs(j, u, cue, band, width=61))
    curves = {name: exchange(j, plan) for name, plan in plans.items()}
    # A different hypothesis. Accumulate support across a coherent plateau.
    # Unlike the exchange, this intentionally changes the histogram.
    shoulders = np.zeros_like(w)
    for h in (15, 60, 240):
        if len(w) <= 2*h:
            continue
        ac = np.r_[0., np.cumsum(w)]
        t = np.arange(h, len(w)-h)
        q = np.minimum(ac[t]-ac[t-h], ac[t+h+1]-ac[t+1])/h
        shoulders[t] = np.maximum(shoulders[t], q)
    ridge = np.maximum(shoulders-.70, 0.) * w
    lock = (u >= .995) | ((f >= .975) & (f == maximum_filter1d(f, 9, mode="nearest")))
    for key, signal in (("R18_BAND", ridge), ("R18_WRONG", np.roll(ridge, len(j)//2))):
        target = np.minimum(u+.12*signal, .994)
        raised = np.interp(target, (np.arange(len(j))+.5)/len(j), np.sort(j))
        curves[key] = np.where(lock | (signal <= 0), j, np.maximum(j, raised))
    return curves, plans
