"""Evaluation enclave ONLY. Never import this module in a blind job."""
from math import comb
import numpy as np
from visual26 import intervals, select, vector

LENGTHS = ("1", "2-15", "16-60", "61-240", "241-960", "961+")
FACTORS = ("A_missed", "B_incomplete", "C_inside", "D_competitor")


def truth(labels, n):
    a = np.asarray(labels)
    if a.shape != (n,) or not np.isin(a, [0, 1]).all() or not 0 < a.sum() < n:
        raise ValueError("check label axes and original degenerate-file policy")
    return a.astype(bool)


def event_bins(y):
    ab = intervals(y)
    lengths = ab[:, 1] - ab[:, 0]
    return ab, np.searchsorted([1, 15, 60, 240, 960], lengths, side="left")


def classify(base, labels, code="floor", peak_only=False, mask=None):
    """Immutable assignment on base. 0..3 = A..D, -1 = outside intervention.
    Returns (action, owner length-bin, base top set). D uses nearest lower score,
    not nearest time. Earlier index wins equal owner distances or scores.
    """
    x = vector(base)
    y = truth(labels, len(x))

    if mask is None:
        top = np.zeros(len(x), bool)
        top[select(x, code)] = True
    else:
        top = np.asarray(mask)
        if top.dtype.kind != 'b' or top.shape != x.shape:
            raise ValueError("fixed alarm mask must be Boolean and aligned")
        top = top.copy()
    factor = np.full(len(x), -1, np.int8)
    owner = np.full(len(x), -1, np.int8)
    ab, bins = event_bins(y)
    for (a, b), band in zip(ab, bins):
        owner[a:b] = band
        if not top[a:b].any():
            if peak_only:
                factor[a + np.argmax(x[a:b])] = 0
            else:
                factor[a:b] = 0
        else:
            factor[a:b] = np.where(top[a:b], -1, 1)
    for a, b in intervals(top):
        touched = np.flatnonzero(y[a:b]) + a
        if not len(touched):
            continue
        idx = np.flatnonzero(~y[a:b]) + a
        # Use nearest true point in this component, earlier on ties.
        j = np.searchsorted(touched, idx)
        left = touched[np.maximum(j-1, 0)]
        right = touched[np.minimum(j, len(touched)-1)]
        near = np.where(abs(idx-left) <= abs(idx-right), left, right)
        owner[idx], factor[idx] = owner[near], 2
    pos = np.flatnonzero(y)
    levels, first = np.unique(x[pos], return_index=True)
    outside = np.flatnonzero(top & ~y & (factor < 0))
    lower = np.searchsorted(levels, x[outside], side="left") - 1
    ok = lower >= 0
    owner[outside[ok]] = owner[pos[first[lower[ok]]]]
    factor[outside[ok]] = 3
    if np.any((factor >= 0) & (owner < 0)):
        raise RuntimeError("unowned edit")
    return factor, owner, top


def edit(base, factor, owner, subset, band=None, mode="hist", shift=0):
    """Extreme relocation, never a calibrated upper bound. Always start from base."""
    x = vector(base)
    f, o = np.asarray(factor), np.asarray(owner)
    if (f.shape != x.shape or o.shape != x.shape or type(subset) is not int
            or subset not in range(16) or (band is not None and band not in range(6))
            or mode not in ("hist", "lex")):
        raise ValueError("coalition, band, mode or axis")
    tier = np.zeros(len(x), np.int8)
    for i in range(4):
        if subset & (1 << i):
            chosen = f == i
            if band is not None:
                chosen &= o == band
            tier[chosen] = 1 if i < 2 else -1
    if shift:
        tier = np.roll(tier, shift)
    if not tier.any():
        return x.copy()
    p = np.lexsort((np.arange(len(x)), -x, -tier))
    if mode == "hist":
        out = np.empty_like(x)
        out[p] = np.sort(x)[::-1]
    else:
        # Rank-only sensitivity: a tie may split across tiers. No alert replay.
        boundary = (np.diff(tier[p]) != 0) | (np.diff(x[p]) != 0)
        out = np.empty_like(x)
        out[p] = np.r_[0, -np.cumsum(boundary)]
    return out


def factorial(base, labels, score_fn, code="floor", band=None, mode="hist", peak_only=False):
    """score_fn(s) -> 1-D metrics, always on full labels and original window.
    Keep the cache local to this file/protocol in the private scoring adapter.
    """
    f, o, _ = classify(base, labels, code, peak_only)
    results = []
    for subset in range(16):
        v = edit(base, f, o, subset, band, mode)
        results.append(np.atleast_1d(score_fn(v)))
    values = np.stack(results).astype(float)
    return values, shapley(values)


def shapley(values, players=4):
    v = np.asarray(values, float)
    if players not in (4,6) or v.ndim != 2 or len(v) != 2**players or not np.isfinite(v).all():
        raise ValueError("all finite coalition rows required")
    phi = np.zeros((players, v.shape[1]))
    for i in range(players):
        for subset in range(2**players):
            if not subset & (1 << i):
                diff = v[subset | (1 << i)] - v[subset]
                phi[i] += diff / (players * comb(players-1, subset.bit_count()))
    if not np.allclose(phi.sum(0), v[-1] - v[0], rtol=0, atol=1e-10):
        raise RuntimeError("Shapley conservation")
    return phi


def capacity(labels, base_mask, pool_mask, protect="AE"):
    """Equal K on a ranking copy. Exact for these event constraints only."""
    old, pool = np.asarray(base_mask), np.asarray(pool_mask)
    y = truth(labels, len(old))
    if (old.shape != y.shape or pool.shape != y.shape or old.dtype.kind != "b"
            or pool.dtype.kind != "b" or np.any(old & ~pool)
            or protect not in ("AE", "all", "coverage")):
        raise ValueError("pool must contain the entire base, invalid protection or axes")
    charged = missing = available = 0
    for a, b in intervals(y):
        hits = int(old[a:b].sum())
        if b-a == 1 and not hits:
            missing += 1
            available += int(pool[a])
        elif hits and (b-a == 1 or b-a >= 61 or protect != "AE"):
            charged += hits if (protect == "coverage" and b-a >= 61) else 1
    free = int(old.sum()) - charged
    return dict(reserved=charged, free=free, missed=missing, available=available,
                quota_gap=missing-min(free, missing),
                supply_gap=min(free, missing)-min(free, available),
                max_new=min(free, available))


def paired(source_sums, source_sizes):
    """Original 23 sources on All870, or entire eligible groups on a specified panel.
    Sufficient statistics are computed AFTER per-file pairing, before grouping.
    """
    x = vector(source_sums)
    n = vector(source_sizes, len(x))
    m = len(n)
    if m < 2 or (n <= 0).any() or (n != np.floor(n)).any():
        raise ValueError("need at least two nonempty groups")
    w = np.random.Generator(np.random.PCG64(16)).multinomial(m, [1/m]*m, 10000)
    b = np.sum(w*x, axis=1)/(w @ n)
    e = np.sum(w*(x/n), axis=1)/m
    mu = x.sum()/n.sum()
    single = (x.sum()-x)/(n.sum()-n)
    i, j = np.triu_indices(m, 1)
    two = ((x.sum()-x[i]-x[j])/(n.sum()-n[i]-n[j])).min() if m > 2 else None
    exceed = int(np.count_nonzero(abs(b-mu) >= abs(mu)))
    return dict(mean=mu, interval=np.quantile(b, [.025,.975]).tolist(),
                macro=float(np.mean(x/n)), macro_interval=np.quantile(e, [.025,.975]).tolist(),
                omit_one_min=float(single.min()), omit_two_min=two,
                exceed=exceed, p=(exceed+1)/10001)


def holm3(p):
    if set(p) != {"L", "S", "J"}:
        raise ValueError("explicitly enter p=1 for every missing arm")
    out, bound = {}, 0.
    for factor, key in zip((3, 2, 1), sorted(p, key=p.get)):
        if not 0 <= p[key] <= 1:
            raise ValueError("bad p")
        bound = min(1., max(bound, p[key]*factor))
        out[key] = bound
    return out


def by_length(base, labels, score_fn):
    """Six-player ownership attribution, separately conserved from the four causes."""
    f, o, _ = classify(base, labels)
    values = []
    for mask in range(64):
        band_on = np.array([(mask >> i) & 1 for i in range(6)], bool)
        included = (o >= 0) & band_on[np.maximum(0, o)]
        predicted = edit(base, np.where(included, f, -1), o, 15)
        values.append(np.atleast_1d(score_fn(predicted)))
    rows = np.stack(values).astype(float)
    return rows, shapley(rows, players=6)
