"""Blind NIGHT15 rank proposals. Only previously frozen, full-length visual scores."""
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d
from scipy.special import ndtri
from scipy.stats import rankdata

BASE = ("M2", "W2", "LOCAL", "P1_CORE", "P1_TAPER", "J_STRONG", "J14", "CAP240")
NEW = ("R_TAPER", "R_ALL", "R_IN", "R_OUT", "R15", "R_SWAP", "R_NO_SHORT",
       "R_STRONG", "R_FLOOR", "R_SAFE")


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def mid(a):
    return (rankdata(a, method="average") - .5) / len(a)


def support(x):
    q = np.minimum.reduce([mid(x[k]) for k in ("c", "c2", "deep")])
    band = np.zeros(len(q), bool)
    for a, b in runs(q >= .70):
        if b-a >= 61:
            band[a:b] = True
    return q, band


def smooth(v, cap):
    s = max(1, len(v)//100)
    if cap:
        s = min(240, s)
    def avg(y):
        return pd.Series(y, dtype=float).ewm(span=s, adjust=True).mean().to_numpy()
    return (avg(v)+avg(v[::-1])[::-1])*.5


def alarm(v, cap):
    h = smooth(v, cap)
    return h > h.mean()+ndtri(.9)*h.std()


def lost_possible(old, new):
    """Can any >=61 interval touch old but miss new? Include both file ends."""
    return any(b-a >= 61 and old[a:b].any() for a, b in runs(~new))


def protect(m2, proposal):
    # One raw curve, one step size for both readouts. Recompute the ACTUAL thresholds.
    masks = [alarm(m2, cap) for cap in (False, True)]
    for w in (1., .5, .25, .125, .0625):
        v = proposal if w == 1 else m2+w*(proposal-m2)
        if all(not lost_possible(mask, alarm(v, cap))
               for cap, mask in zip((False, True), masks)):
            return v.copy(), w
    return m2.copy(), 0.


def rank(x, old):
    w, j, core = old["W2"], old["J14"], old["P1_CORE"]
    if not all(v.shape == w.shape and np.isfinite(v).all() for v in old.values()):
        raise ValueError("rank inputs")
    if not (np.array_equal(w, x["w2"]) and np.array_equal(old["M2"], x["d"])):
        raise ValueError("wrong baseline")
    cap = old["CAP240"]
    if not np.allclose(cap, smooth(w, True), atol=1e-12, rtol=0):
        raise ValueError("CAP240 replay")
    q, band = support(x)
    f = np.minimum(mid(x["fine"]), mid(x["local"]))
    lock = (f >= .975) & (f == maximum_filter1d(f, 9, mode="nearest"))
    h = j-core
    if (h < 0).any() or np.count_nonzero(h) > 25:
        raise ValueError("unexpected J14 boost")
    kept = maximum_filter1d((lock | (h > 0)).astype(np.uint8), 9, mode="constant") > 0
    # Independent of labels, file names, official window and source. Flat inputs abstain.
    top = mid(w) >= .95
    share = float(band[top].mean()) if top.any() else 0.
    gate = float(np.clip((share-.25)/.50, 0., 1.))
    # Only apply full-file CAP inside a band. Outside it never raise the valley.
    rim = np.zeros(len(w))
    for a, b in runs(band):
        k = np.arange(b-a)
        rim[a:b] = np.minimum(1., np.minimum(k, k[::-1])/30.)
    move = np.where(band, rim*(cap-core), np.minimum(0., cap-core))
    move[kept] = 0.
    change = gate*move
    rng = np.random.default_rng(15)
    shuffled = np.zeros_like(change)
    for region in (band, ~band):
        ids = np.flatnonzero(region & ~kept)
        shuffled[ids] = rng.permutation(change[ids])
    out = dict(R_TAPER=old["P1_TAPER"]+h,
               R_ALL=j+move, R_IN=j+change*band, R_OUT=j+change*(~band),
               R15=j+change, R_SWAP=j+shuffled, R_NO_SHORT=core+change,
               R_STRONG=old["J_STRONG"]+change,
               R_FLOOR=j+np.maximum(0., change))
    # R_NO_SHORT is a subtraction at fixed geometry; it still inherits the J14 mask.
    out["R_SAFE"], weight = protect(old["M2"], out["R15"])
    if (tuple(out) != NEW or not np.array_equal(out["R15"][kept], j[kept])
            or np.any(out["R15"][~band] > j[~band])
            or not all(np.isfinite(v).all() for v in out.values())):
        raise ValueError("rank contract")
    return out, dict(share=share, gate=gate, protected=int(kept.sum()),
                     supported=int(band.sum()), duplicate_scale=bool(np.array_equal(x["c"], x["c2"])),
                     inner=int(np.count_nonzero(change[band])),
                     outer=int(np.count_nonzero(change[~band])), safe_weight=weight)
