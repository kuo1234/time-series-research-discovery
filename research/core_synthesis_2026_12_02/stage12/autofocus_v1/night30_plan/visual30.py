"""Blind CPU primitives. Zero-based half-open intervals on one original time axis."""
import math
import numpy as np


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def array(x, shape, kind="iuf", gaps=False):
    x = np.asarray(x)
    check(x.shape == shape and x.dtype.kind in kind, f"expected {shape} {kind}")
    check(not np.isinf(x).any() and (gaps or np.isfinite(x).all()), "nonfinite")
    return x


def vec(x):
    x = np.asarray(x)
    check(x.ndim == 1 and x.size > 0, "nonempty axis")
    return array(x, x.shape).astype(float, copy=False)


def tracks(x, shape):
    a = array(x, shape, gaps=True).astype(float, copy=False)
    check(not ((a < 0) | (a > 1)).any(), "percentile")
    return a


def intervals(m):
    m = array(m, (len(m),), "b")
    return np.flatnonzero(np.diff(np.r_[False, m, False])).reshape(-1, 2)


def pct(x):
    x = vec(x)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return ((counts.cumsum() - .5*counts) / len(x))[inv.ravel()]


def paint(n, w, p, starts, frames, mode):
    """mode E: one layer's blank-corrected RMS. F: same G21 features as F29."""
    check(type(n) is int and n > 0 and w in (60, 240, 960) and p in (0, 1), "axis")
    first = p*w//2
    grid = np.arange(first, n-w+1, w)
    g = len(grid)
    check(np.array_equal(array(starts, (g,), "iu"), grid), "missing or extra frame")
    check(mode in ("E", "F") and (mode != "E" or w == 240), "mode")
    shape = (g, 15) if mode == "E" else (g, 15, 30)
    x = array(frames, shape).astype(float, copy=False)
    out = np.full(n, np.nan)
    if g < 4:
        return out
    if mode == "E":
        check((x >= 0).all(), "negative energy")
        vals = np.column_stack([pct(col) for col in x.T]).ravel()
    else:
        x = (x - np.median(x, axis=0)).reshape(-1, 30)
        keys = np.random.Generator(np.random.PCG64(2910)).standard_normal((16, 30, 6))
        vals = np.zeros(15*g)
        for proj in keys:
            code = (((x @ proj) > 0) @ (1 << np.arange(6))).reshape(g, 15)
            present = np.zeros((g, 64), bool)
            present[np.arange(g)[:, None], code] = True
            # One vote per image per code, including this image, independent of column.
            table = np.array([math.log(g/int(k)) if k else 0. for k in present.sum(0)])
            vals += table[code.ravel()]
        vals = pct(vals / len(keys))
    out[first:first+g*w] = np.repeat(vals, w//15)
    return out


def peaks(q):
    """Plateau, strict on both exterior samples. No peak against padding or a gap."""
    x = array(q, (len(q),), gaps=True)
    for a, b in intervals(np.isfinite(x)):
        edges = np.r_[a, a+1+np.flatnonzero(np.diff(x[a:b])), b]
        for l, r in zip(edges[1:-2], edges[2:-1]):
            if x[l-1] < x[l] > x[r]:
                yield int(l), int(r)


def depth(e, n):
    x = tracks(e, (3, 2, n))
    check(np.all(np.isfinite(x) == np.isfinite(x[:1])), "layer domains differ")
    return x.mean(1)  # require both phases


SLOTS = {"SPLIT": (4, 8, 12, 0), "MEAN": (0,)*4, "L4": (4,)*4,
         "L8": (8,)*4, "L12": (12,)*4, "PAIR": (4, 8, 4, 8),
         "NO4": (0, 8, 12, 0), "NO8": (4, 0, 12, 0), "NO12": (4, 8, 0, 0),
         "CONSENSUS": (-1,)*4}


def pools(e, q60, u, reader="u", veto=False):
    """Return independent ordered lists of (l,r,t,layer) before four-seat selection."""
    u = vec(u)
    n = len(u)
    d = depth(e, n)
    q = tracks(q60, (2, n)).min(0)
    check(reader in ("u", "center"), "reader")
    banks = {4: d[0], 8: d[1], 12: d[2], 0: d.mean(0), -1: d.min(0)}
    output = {}
    for k, s in banks.items():
        result = []
        for l, r in peaks(s):
            ids = l + np.flatnonzero(np.isfinite(q[l:r]))
            if not len(ids):
                continue
            if reader == "u":
                t = int(ids[u[ids].argmax()])
            else:
                t = int(ids[np.abs(2*ids-(l+r-1)).argmin()])
            if veto and q[t] < .75:
                continue
            result.append((l, r, t, k))
        output[k] = sorted(result, key=lambda a: (-s[a[0]], a[2]))
    return output


def seats(banks, layout=SLOTS["SPLIT"]):
    check(len(layout) == 4 and set(layout) <= banks.keys(), "four seats")
    used, chosen, skips = set(), [], []
    for key in layout:
        skip = 0
        for row in banks[key]:
            if row[2] not in used:
                used.add(row[2])
                chosen.append(row)
                break
            skip += 1
        else:
            chosen.append((-1, -1, -1, key))
        skips.append(skip)
    return np.asarray(chosen, dtype=np.int64), np.asarray(skips, dtype=np.int64)


def stretches(e, freq, f60=None, f960=None):
    """Rows l,r,edges,cross60,cross960,low_middle. Require edges OR at least one cross for MAIN."""
    n = np.shape(freq)[-1]
    a = depth(e, n).mean(0)
    f = tracks(freq, (2, n)).min(0)
    others = [None if x is None else tracks(x, (2, n)).min(0) for x in (f60, f960)]
    summits = np.zeros(n, bool)
    for l, r in peaks(a):
        if a[l] >= .75:
            summits[(l+r-1)//2] = True
    rows = []
    for l, r in intervals(f >= .75):
        if r-l < 33 or f[l:r].max() < .90:
            continue
        left, right = slice(l, l+16), slice(r-16, r)
        ed = summits[left].any() and summits[right].any()
        low = (ed and np.isfinite(a[l:r]).all() and
               np.median(a[l+16:r-16]) < min(a[left].max(), a[right].max()))
        cross = [v is not None and (v[l:r] >= .75).all() and v[l:r].max() >= .90
                 for v in others]
        rows.append([l, r, ed, *cross, low])
    return np.asarray(rows, dtype=np.int64).reshape(-1, 6)


def supported(rows, arm="MAIN"):
    rows = array(rows, (len(rows), 6), "iu")
    ed, m, w, low = rows[:, 2:].astype(bool).T
    select = {"FREQ": np.ones(len(rows), bool), "EDGES": ed, "CROSS": m | w,
              "LOW": low, "MAIN": ed | m | w, "BOTH": ed & (m | w)}
    return rows[select[arm], :2]


def flanks(main, freq):
    """Stricter L30 control. Both 16-point outer shoulders must look common."""
    n = np.shape(freq)[-1]
    f = tracks(freq, (2, n)).min(0)
    windows = array(main, (len(main), 2), "iu")
    occupied = np.zeros(n, bool)
    for a, b in windows:
        check(0 <= a < b <= n, "segment")
        occupied[a:b] = True
    out = []
    for a, b in windows:
        a, b = int(a), int(b)
        if a < 16 or b+16 > n:
            continue
        sides = (slice(a-16, a), slice(b, b+16))
        if all(not occupied[s].any() and np.isfinite(f[s]).all()
               and np.median(f[s]) < .5 for s in sides):
            out.append((a, b))
    return np.array(out, dtype=np.int64).reshape(-1, 2)
