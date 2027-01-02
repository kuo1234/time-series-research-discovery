"""NIGHT24. Single-file reference, small arrays only. No fitting, labels or I/O."""
import numpy as np


def need(condition, what):
    if not condition:
        raise ValueError(what)


def matrix(x):
    x = np.asarray(x, dtype=np.float64)
    need(x.ndim == 2 and min(x.shape) > 0 and np.isfinite(x).all(), "matrix")
    return x


def trace_cost(cost, band=2):
    """Anchored monotone path. Returns excess at each row, not absolute cost."""
    d = matrix(cost)
    m = len(d)
    need(d.shape == (m, m) and (d >= 0).all() and band >= 0, "path costs")
    dp = np.full_like(d, np.inf)
    prev = np.full(d.shape, -1, dtype=int)
    dp[0, 0] = d[0, 0]
    for i in range(1, m):
        for j in range(max(0, i-band), min(m, i+band+1)):
            lo = max(0, j-2)
            p = lo + np.argmin(dp[i-1, lo:j+1])
            dp[i, j] = dp[i-1, p] + d[i, j]
            prev[i, j] = p
    route = np.empty(m, dtype=int)
    route[-1] = m-1
    for i in range(m-1, 0, -1):
        route[i-1] = prev[i, route[i]]
    need(route[0] == 0 and np.isin(np.diff(route), [0, 1, 2]).all(), "route")
    free = d.min(axis=1)
    return d[np.arange(m), route] - free, free, route


def disjoint(x, y):
    """Closed form for two 15-column footprints on a regular image grid."""
    return (x+14)//15 < y//15 or (y+14)//15 < x//15


def pool(n, q, cap=96, include=None):
    """Sample full-footprint starts in legal time order, never trim the query."""
    need(n % 15 == 0 and 0 <= q <= n-15 and cap >= 2, "grid")
    # earlier starts <= first column of q's first image minus 15
    left = max(0, q//15*15-14)
    right = ((q+14)//15+1)*15
    size = left + max(0, n-14-right)
    ix = np.linspace(0, size-1, min(cap, size), dtype=int)
    out = np.where(ix < left, ix, ix-left+right)
    if include is not None:
        need(0 <= include <= n-15 and disjoint(q, include), "reverse")
        out = np.union1d(out, [include])
    return out


FLANK = np.array([0, 1, 2, 12, 13, 14])


def anchors(z, q, ids):
    diff = z[ids[:, None] + FLANK] - z[q + FLANK]
    return np.mean(diff*diff, axis=(1, 2))


def nominate(z, q, cap=96, reciprocal=True):
    ids = pool(len(z), q, cap)
    if len(ids) < 2:
        return [], len(ids)
    costs = anchors(z, q, ids)
    limit = np.median(costs)
    picked = []
    for i in np.argsort(costs, kind="stable")[:8]:
        r = int(ids[i])
        if costs[i] > limit or any(not disjoint(r, old) for old in picked):
            continue
        if reciprocal:
            rev = pool(len(z), r, cap, q)
            d = anchors(z, r, rev)
            # Count strictly closer alternatives. Exact ties qualify.
            if np.count_nonzero(d < d[rev == q][0]) >= 3:
                continue
        picked.append(r)
        if len(picked) == 2:
            break
    return picked, len(ids)


def path_grid(z, mode="path", cap=96):
    """z: [regular_frames * 15, D]. No special tail or concatenated phases."""
    z = matrix(z)
    need(len(z) % 15 == 0 and mode in
         ("path", "free", "fixed", "scramble", "nocycle", "warp"), "grid")
    sums = np.zeros(len(z))
    hits = np.zeros(len(z), dtype=int)
    ledger = []
    for q in range(0, len(z)-14, 3):
        refs, count = nominate(z, q, cap, mode != "nocycle")
        row = dict(q=q, eligible=count, refs=refs, routes=[])
        ledger.append(row)
        if len(refs) < 2:
            continue
        x = z[q+3:q+12]
        vals = []
        for r in refs:
            y = z[r+3:r+12]
            if mode == "scramble":
                y = y[[4, 1, 7, 0, 8, 3, 6, 2, 5]]
            cost = ((x[:, None] - y[None, :])**2).mean(axis=2)
            excess, free, route = trace_cost(cost, 0 if mode == "fixed" else 2)
            row["routes"].append(route.tolist())
            if mode == "free":
                vals.append(free)
            elif mode == "warp":
                vals.append(np.abs(route-np.arange(9)).astype(float))
            else:
                vals.append(excess)
        sums[q+3:q+12] += np.minimum(vals[0], vals[1])
        hits[q+3:q+12] += 1
    return sums / np.maximum(1, hits), hits, ledger
