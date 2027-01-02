"""NIGHT26 blind functions. One file, original time axis. No scoring or file I/O."""
import numpy as np


def vector(x, n=None):
    v = np.asarray(x)
    if (v.ndim != 1 or not v.size or v.dtype.kind not in "iuf"
            or (n is not None and len(v) != n) or not np.isfinite(v).all()):
        raise ValueError("expected finite aligned vector")
    return v.astype(np.float64, copy=False)


def intervals(mask):
    m = np.asarray(mask)
    if m.ndim != 1 or m.dtype.kind != "b":
        raise ValueError("expected Boolean support")
    return np.flatnonzero(np.diff(np.r_[False, m, False])).reshape(-1, 2)


def budget(n, code="floor"):
    if type(n) is not int or n < 1:
        raise ValueError("axis")
    return {"half": (n+199)//200, "double": (n+49)//50,
            "floor": n//100, "late_floor": n//100,
            "ceil": (n+99)//100, "late_ceil": (n+99)//100}[code]


def order(x, late=False):
    v = vector(x)
    t = np.arange(len(v))
    return np.lexsort((-t if late else t, -v))


def select(x, code="floor"):
    v = vector(x)
    return order(v, code.startswith("late"))[:budget(len(v), code)]


def rank(x):
    """Descending midrank, best single point = 1. No artificial time tie break."""
    v = vector(x)
    _, inv, c = np.unique(-v, return_inverse=True, return_counts=True)
    return (c.cumsum() - (c - 1) * .5)[inv.ravel()]


def wide_pair(x, n):
    v = np.asarray(x, dtype=float)
    if (v.shape != (2, n) or np.isinf(v).any()
            or np.any((v < 0) | (v > 1))):
        raise ValueError("two aligned XA percentile tracks, NaN only for structural absence")
    return np.min(v, axis=0)


def route(half_set, rx, xa960):
    h = vector(half_set)
    s = vector(rx, len(h))
    supported = bool(np.isfinite(wide_pair(xa960, len(h))).any())
    return (h if supported else s).copy(), supported


def surround(xa960, n, control="both"):
    """Multi-scale inner support versus two exterior flanks. Each block casts one vote."""
    q = wide_pair(xa960, n)
    if control not in ("both", "inside"):
        raise ValueError("contrast control")
    out = np.zeros(n)
    ok = np.isfinite(q)
    count = np.r_[0, np.cumsum(ok)]
    sums = np.r_[0., np.cumsum(np.where(ok, q, 0.))]
    for width in (256, 512, 1024):
        # One flank of half width on each side. Reject partial borders.
        h = width // 2
        step = width // 4
        for a in range(h, n-width-h+1, step):
            b = a + width
            if count[b+h] - count[a-h] != 2*width:
                continue
            weakest = min((sums[i+step] - sums[i])/step for i in range(a, b, step))
            outer = max((sums[a] - sums[a-h])/h, (sums[b+h] - sums[b])/h)
            strength = weakest - (max(.5, outer) if control == "both" else .5)
            if strength > 0:
                out[a:b] = np.maximum(out[a:b], strength)
    return out


def local(rx, rms, morph):
    """Two out of three must be in their own top decile. All are image readouts."""
    n = len(vector(rx))
    r = np.stack([rank(vector(x, n)) for x in (rx, rms, morph)])
    second = np.sort(r, axis=0)[1]
    return np.maximum(0., 1. - 10.*second/n)


def promote(base, evidence, lock_lists=False):
    """One-sided rank bids paid for by reassigning the original sorted scores."""
    x = vector(base)
    n = len(x)
    e = vector(evidence, n)
    if (e < 0).any():
        raise ValueError("nonnegative evidence")
    r, q = rank(x), rank(e)
    eligible = (e > 0) & (q < r) & (x < x.max())
    bid = r.copy()
    bid[eligible] = np.sqrt(r[eligible] * q[eligible])
    if not eligible.any():
        return x.copy()
    top = x == x.max()
    # In a list lock, only permute the intersection and the exterior.
    if lock_lists:
        votes = np.zeros(n, np.int8)
        for s in ("floor", "ceil", "late_floor", "late_ceil"):
            votes[select(x, s)] += 1
        partitions = (votes == 4, votes == 0)
    else:
        partitions = (np.ones(n, bool),)
    out = x.copy()
    for region in partitions:
        idx = np.flatnonzero(region & ~top)
        o = np.lexsort((idx, -x[idx], bid[idx]))
        out[idx[o]] = np.sort(x[idx])[::-1]
    if not np.array_equal(out == out.max(), top) or not np.array_equal(np.sort(out), np.sort(x)):
        raise RuntimeError("top or histogram drift")
    if lock_lists:
        for s in ("floor", "ceil", "late_floor", "late_ceil"):
            if not np.array_equal(np.sort(select(x, s)), np.sort(select(out, s))):
                return x.copy()
    return out


def evidence_pair(xa960, rx, rms, morph):
    s = local(rx, rms, morph)
    return surround(xa960, len(s)), s


def combine(left, right):
    # Percentile-strength comparison before ranking the union.
    a = vector(left)
    b = vector(right, len(a))
    return np.maximum(np.where(a > 0, 1 - (rank(a)-1)/len(a), 0.),
                      np.where(b > 0, 1 - (rank(b)-1)/len(b), 0.))


def rankings(w_rx, xa960, rx, rms, morph):
    """Yield (arm, score). Caller verifies W_RX and W_SPLIT receipts independently."""
    x = vector(w_rx)
    a, b = evidence_pair(xa960, vector(rx, len(x)), rms, morph)
    joint = combine(a, b)
    for name, e in (("L", a), ("S", b), ("J", joint)):
        yield name, promote(x, e)
        yield name + "_SHIFT", promote(x, np.roll(e, len(x)//2))
    yield "L_INSIDE", promote(x, surround(xa960, len(x), "inside"))
    yield "J_KEEP", promote(x, joint, True)


def summit_controls(w_rx, res, half_wide, xa960):
    """Separate exploratory gate. Frozen file-level options. No labels or metric windows."""
    x = vector(w_rx)
    y, h = vector(res, len(x)), vector(half_wide, len(x))
    has = bool(np.isfinite(wide_pair(xa960, len(x))).any())
    a = surround(xa960, len(x))
    t = y == y.max()
    def gate(e):
        return bool(has and t.sum() > 1 and 2*np.count_nonzero(e[t]) >= t.sum())
    return {name: choice.copy() for name, choice in (
        ("RES_RX", y if has else x), ("WIDE_RX", h if has else x),
        ("GATE", y if gate(a) else x),
        ("GATE_SHIFT", y if gate(np.roll(a, len(x)//2)) else x))}
