"""Isolated evaluation side ONLY after S2. Never import in a prediction process."""
import numpy as np


def check(ok):
    if not ok:
        raise ValueError("bound contract")


def upper_window(base, group, truth, extended, regions, thresholds=250):
    """One window. 'extended' and inclusive 'regions' from the pinned TSB_AD.
    Group -1 entries fixed; others exchange their own scores, with no crossovers.
    Small reference for checking a production prefix-sum implementation.
    """
    b, g = np.asarray(base, float), np.asarray(group)
    y, z = np.asarray(truth), np.asarray(extended, float)
    check(b.ndim == 1 and len(b) and b.shape == y.shape == z.shape == g.shape)
    check(g.dtype.kind == "i" and (g >= -1).all() and np.isfinite(b).all())
    check(np.isin(y, [0, 1]).all() and 0 < y.sum() < len(b))
    check(np.all((z >= y) & (z <= 1)) and len(regions) > 0 and thresholds >= 2)
    covered = np.zeros(len(b), bool)
    for i, j in regions:
        check(0 <= i <= j < len(b) and not covered[i:j+1].any())
        covered[i:j+1] = True
    check(np.all(covered == (z > 0)))
    classes = []
    for t in np.unique(g[g >= 0]):
        ids = np.flatnonzero(g == t)
        classes.append((ids, np.r_[0., np.sort(z[ids])[::-1].cumsum()]))
    ranks = np.linspace(0, len(b)-1, thresholds).astype(int)
    pmax, rmax = [], []
    for cut in np.sort(b)[::-1][ranks]:
        selected = b >= cut
        forced = selected & (g == -1)
        slots, best = 0, 0.
        for ids, gains in classes:
            k = int(selected[ids].sum())
            if k == len(ids):
                forced[ids] = True
            else:
                slots += k
                best += gains[k]
        tp = best + z[forced].sum()
        hits = sum(forced[i:j+1].any() for i, j in regions)
        exist = min(1., (hits+slots)/len(regions))
        denom = y.sum() + .5*z[forced & (y == 0)].sum()
        pmax.append(min(1., tp/selected.sum()))
        rmax.append(min(1., tp/denom)*exist)
    q = np.r_[np.maximum.accumulate(pmax[::-1])[::-1], 0.]
    return float(np.dot(q[:-1]-q[1:], rmax))


def paired(counts, totals):
    """For source aggregate replays only. Sort once as in NIGHT21 before calling."""
    n, s = np.asarray(counts), np.asarray(totals, float)
    check(n.ndim == 1 and n.shape == s.shape and n.dtype.kind in "iu"
          and len(n) and (n > 0).all() and np.isfinite(s).all())
    m = len(n)
    mean = float(s.sum()/n.sum())
    result = dict(mean=mean, equal=float((s/n).mean()), lo=None, hi=None,
                  macro_lo=None, macro_hi=None, p=None, omit1=None, omit2=None)
    if m < 2:
        return result
    weights = np.random.Generator(np.random.PCG64(16)).multinomial(m, [1/m]*m, 10000)
    boot = (weights*s).sum(1)/(weights@n)
    equal = (weights*(s/n)).sum(1)/m
    result["lo"], result["hi"] = np.quantile(boot, [.025, .975], method="linear")
    result["macro_lo"], result["macro_hi"] = np.quantile(equal, [.025, .975], method="linear")
    result["p"] = (1+int((abs(boot-mean) >= abs(mean)).sum()))/10001
    result["omit1"] = float(((s.sum()-s)/(n.sum()-n)).min())
    if m > 2:
        i, j = np.triu_indices(m, 1)
        result["omit2"] = float(((s.sum()-s[i]-s[j])/(n.sum()-n[i]-n[j])).min())
    return result


def holm3(pvalues):
    names = ("PATH_SET", "STATE_SET", "JOINT_SET")
    check(set(pvalues) <= set(names))
    raw = np.array([pvalues.get(k, 1.) for k in names], dtype=float)
    check(np.all((raw >= 0) & (raw <= 1)))
    order = np.argsort(raw, kind="stable")
    adj = np.minimum(1., np.maximum.accumulate(raw[order]*[3, 2, 1]))
    return {names[k]: float(p) for k, p in zip(order, adj)}
