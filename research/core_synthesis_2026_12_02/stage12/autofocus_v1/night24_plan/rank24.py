"""Blinded adapter for one file. Inputs are the J14 curve and regular g21 L4 grids.
This slow reference does not build the cache, open archives, see labels or calibrate
across files. Every index is zero based. NaN is used ONLY for internal abstentions.
"""
import numpy as np
from path24 import need, path_grid
from state24 import state_grid

PRIMARY = ("PATH_SET", "STATE_SET", "JOINT_SET")


def vector(v):
    v = np.asarray(v, dtype=np.float64)
    need(v.ndim == 1 and len(v) and np.isfinite(v).all(), "finite vector")
    return v


def rank(v):
    v = vector(v)
    a = np.sort(v)
    return (np.searchsorted(a, v)+np.searchsorted(a, v, side="right"))/(2*len(v))


def calibrate(v, groups, policy="matched"):
    """Pool sparse bins, leave missing observations unsupported."""
    v = np.asarray(v, dtype=float)
    g = np.asarray(groups)
    need(v.ndim == 1 and g.shape == v.shape and g.dtype.kind in "iu"
         and policy in ("matched", "pooled", "sham"), "calibration")
    good = np.isfinite(v)
    need(not np.isinf(v).any() and np.all(v[good] >= 0), "opportunities")
    out = np.full_like(v, np.nan)
    if good.sum() < 16:
        return out
    def assign(mask):
        # Never promote a flat group or give a zero-contrast location a boost.
        a = v[mask]
        out[mask] = np.where(a > 0, rank(a), 0.) if np.ptp(a) else 0.
    assign(good)
    if policy == "pooled":
        return out
    g = g.copy()
    if policy == "sham":
        g[good] = np.random.default_rng(2405).permutation(g[good])
    for value in np.unique(g[good]):
        mask = good & (g == value)
        if mask.sum() >= 16:
            assign(mask)
    return out


def fuse(arrays, policy="matched", both=False):
    m = np.stack(arrays)
    need(m.ndim == 2 and not np.isinf(m).any(), "views")
    count = np.isfinite(m).sum(0)
    if both:
        return np.minimum.reduce(m)  # propagate NaN on missing phase
    v = np.fmax.reduce(m)
    return calibrate(v, count, policy)


def regular(n, width, phase, t, x):
    """Subselect original NIGHT21 geometry. Drop the special tail, never pad it."""
    t, x = np.asarray(t), np.asarray(x)
    need(type(n) is int and width in (60, 240) and phase in (0, 1)
         and n >= width and t.ndim == 1 and t.dtype.kind == "i"
         and np.all(np.diff(t) > 0) and x.shape == (len(t), 15, 30)
         and np.isfinite(x).all(), "g21")
    expected = np.unique(np.r_[np.arange(0, n-width+1, width//2), n-width])
    need(np.array_equal(t, expected), "incomplete original N21 time axis")
    start = phase*(width//2)
    grid = np.arange(start, n-width+1, width)
    if phase and len(grid) and grid[-1] == n-width:
        grid = grid[:-1]  # N21 assigns a coincident B tail only to A
    i = np.searchsorted(t, grid)
    need(np.all(i < len(t)) and np.array_equal(t[i], grid), "missing frame")
    return grid, x[i].reshape(-1, 30).astype(float)


def paint(n, w, grid, cols):
    need(len(cols) == 15*len(grid), "axis length")
    y = np.full(n, np.nan)
    u = np.arange(w)
    c = np.minimum(14, 240*u//(w-1)//16)
    y[grid[:, None]+u] = cols.reshape(-1, 15)[:, c]
    return y


def evidence(n, bank, branch, mode=None, policy="matched", cap=96, widths=(60, 240)):
    """bank[w] = (starts, g21 descriptors); do not drop missing widths silently."""
    need(branch in ("PATH", "STATE"), "branch")
    grids, logs = [], {}
    need(widths in ((60,), (240,), (60, 240)), "widths")
    for w in widths:
        if n < w:
            continue
        need(w in bank, "missing width")
        pair = []
        for phase in (0, 1):
            starts, x = regular(n, w, phase, *bank[w])
            if not len(starts):
                pair.append(np.full(n, np.nan))
                continue
            if branch == "PATH":
                raw, cnt, info = path_grid(x, mode or "path", cap)
                group = (cnt >= 2).astype(int)
            else:
                if mode in ("single", "shuffle"):
                    fixed = state_grid(x)[2]["cuts"]
                else:
                    fixed = None
                raw, cnt, info = state_grid(x, mode or "ordered", fixed)
                group = (cnt >= 4).astype(int)
            logs[w, phase] = (starts, raw, cnt, info)
            q = calibrate(np.where(cnt > 0, raw, np.nan), group, policy)
            pair.append(paint(n, w, starts, q))
        grids.append(fuse(pair, policy, both=True))
    return (fuse(grids, policy) if grids else np.full(n, np.nan)), logs


def budgets(n):
    return sorted({k for k in (n//100, (n+99)//100) if 0 < k < n})


def groups(base, support, mode="SET"):
    """-1 marks immutable locations. Boundary plateaus stay exactly in place."""
    b = vector(base)
    mask = np.asarray(support)
    need(mask.dtype.kind == "b" and mask.shape == b.shape and
         mode in ("SET", "HEAD", "TAIL", "OPEN"), "groups")
    g = np.zeros(len(b), dtype=np.int64)
    frozen = ~mask
    if mode != "OPEN":
        order = np.argsort(-b, kind="stable")
        for k in budgets(len(b)):
            high, low = b[order[k-1]], b[order[k]]
            if high == low:
                frozen |= b == high
            g += b <= low
            if mode == "HEAD":
                frozen[order[k:]] = True
            if mode == "TAIL":
                frozen[order[:k]] = True
    g[frozen] = -1
    return g


def rerank(base, q, mode="SET", control=None):
    """Return a permutation of base scores. Control shifts stay within groups."""
    b = vector(base)
    q = np.asarray(q, dtype=float)
    valid = np.isfinite(q)
    need(q.shape == b.shape and not np.isinf(q).any() and
         np.all((q[valid] >= 0) & (q[valid] <= 1)), "evidence")
    need(control in (None, "shift", "random"), "control")
    g = groups(b, valid, mode)
    out = b.copy()
    original = rank(b)
    rng = np.random.default_rng(2407)
    for j in np.unique(g[g >= 0]):
        ix = np.flatnonzero(g == j)
        v = q[ix]
        if control == "shift":
            v = np.roll(v, len(ix)//2)
        if control == "random":
            v = rng.permutation(v)
        key = np.maximum(original[ix], v)
        order = np.lexsort((ix, -b[ix], -key))
        out[ix[order]] = np.sort(b[ix])[::-1]
    check_locks(b, out, g, mode)
    return out, g


def check_locks(b, out, g, mode):
    need(np.array_equal(out[g < 0], b[g < 0]), "frozen position moved")
    for j in np.unique(g[g >= 0]):
        need(np.array_equal(np.sort(out[g == j]), np.sort(b[g == j])), "values")
    if mode == "OPEN":
        return
    for sign in (1, -1):
        old = np.argsort(-b[::sign], kind="stable")
        new = np.argsort(-out[::sign], kind="stable")
        for k in budgets(len(b)):
            need(np.array_equal(np.sort(new[:k]), np.sort(old[:k])), "budget")


def predict(j14, bank):
    """The three registered ranking outputs, before any smoothing or thresholding."""
    b = vector(j14)
    p, plog = evidence(len(b), bank, "PATH")
    s, slog = evidence(len(b), bank, "STATE")
    signals = {"PATH": p, "STATE": s, "JOINT": fuse([p, s])}
    curves = {k+"_SET": rerank(b, v)[0] for k, v in signals.items()}
    return curves, signals, (plog, slog)
