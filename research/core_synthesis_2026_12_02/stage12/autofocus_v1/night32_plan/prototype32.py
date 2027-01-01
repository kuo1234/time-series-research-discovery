"""NIGHT32 reference kernels. Offline per-file, no labels, weights, IO or raw series."""
from collections import defaultdict
import numpy as np


def vec(x, n=None, mask=False):
    a = np.asarray(x)
    if a.ndim != 1 or not a.size or (n is not None and len(a) != n):
        raise ValueError("axis")
    if mask:
        if a.dtype.kind != "b":
            raise ValueError("boolean")
        return a
    if a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("finite")
    return a.astype(np.float64, copy=False)


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def pct(x):
    _, inverse, count = np.unique(x, return_inverse=True, return_counts=True)
    return ((np.cumsum(count) - count / 2) / len(x))[inverse.ravel()]


def axes(q, f, n):
    for a in (q, f):
        if (a.shape != (2, n) or a.dtype.kind != 'f' or
                not (np.isnan(a) | ((a >= 0) & (a <= 1))).all()):
            raise ValueError("two aligned percentiles, NaN for missing")
    return np.vstack((q, f)).astype(float)


def body(q, f, single_view=None):
    """Score whole blocks in both offsets at each scale, never pad a block."""
    n = q.shape[-1]
    views = axes(q, f, n)
    if single_view == 'xa':
        views = views[:2]
    elif single_view == 'freq':
        views = views[2:]
    elif single_view is not None:
        raise ValueError("view")
    out = np.zeros(n)
    scale = np.zeros(n, int)
    length = 16
    while length * 4 <= n:
        pair = []
        for start in (0, length // 2):
            k = (n - start) // length
            blocks = views[:, start:start+k*length].reshape(len(views), k, length)
            means = blocks.mean(axis=2)
            valid = np.flatnonzero(np.isfinite(means).all(axis=0))
            raw = np.zeros(n)
            if len(valid) >= 4:
                v = np.zeros(k)
                v[valid] = np.minimum.reduce([pct(a[valid]) for a in means])
                raw[start:start+k*length] = np.repeat(v, length)
            pair.append(raw)
        evidence = np.minimum(*pair)
        scale[evidence > out] = length
        out = np.maximum(out, evidence)
        length *= 4
    return out, scale


def bids(x, q, f, turn, kind="BOTH"):
    """turn = nonnegative W240 projected return strength at each time."""
    x = vec(x)
    v = vec(turn, len(x))
    if v.min() < 0 or kind not in ('BOTH','BODY','PEAK','XA','FREQ','SHIFT'):
        raise ValueError("channel")
    n = len(x)
    live = np.isfinite(axes(q, f, n)).all(axis=0)
    h, scale = body(q, f, {'XA':'xa','FREQ':'freq'}.get(kind))
    d = np.zeros(n)
    peaks = 1 + np.flatnonzero((v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:]))
    d[peaks] = pct(v)[peaks]
    if kind == 'PEAK':
        h[:] = 0
    if kind in ('BODY', 'XA', 'FREQ'):
        d[:] = 0
    if kind == 'SHIFT':
        j = np.flatnonzero(live)
        h[j], d[j] = h[np.roll(j, len(j)//2)], d[np.roll(j, len(j)//2)]
    s = np.maximum(h, d)
    p = pct(x)
    b = np.maximum(p, 1 - np.sqrt((1-p)*(1-s)))
    b[~live] = p[~live]
    return b, h, d, live, scale


def head(x, k):
    if type(k) is not int or not 0 <= k <= len(x):
        raise ValueError("k")
    m = np.zeros(len(x), bool)
    m[np.argsort(-x, kind="stable")[:k]] = True
    return m


def closed(x, k):
    return x >= np.partition(x, len(x)-k)[len(x)-k] if k else np.zeros(len(x), bool)


def reorder(x, b, lock, live, mode='SIX'):
    x = vec(x)
    n = len(x)
    b = vec(b, n)
    if mode not in ('SIX','ONE','OPEN'):
        raise ValueError("mode")
    k = {'SIX': (2*n+99)//100, 'ONE': n//100, 'OPEN': 0}[mode]
    fixed = vec(lock, n, True) | ~vec(live, n, True) | (x == x.max()) | closed(x,k)
    j = np.flatnonzero(~fixed)
    z = x.copy()
    z[j[np.lexsort((j,-x[j],-b[j]))]] = np.sort(x[j])[::-1]
    return z


def run_exchange(x, b, lock, live, protect):
    """Shadow only. One recipient per original free gap. Reject unequal lengths."""
    x = vec(x)
    n = len(x)
    b = vec(b,n)
    guard = vec(protect,n,True)
    fixed = vec(lock,n,True) | ~vec(live,n,True) | (x == x.max())
    old = head(x,n//100)
    if not old.any():
        return x.copy(), []
    edge = x[old].min()
    if (x[~old] == edge).any():
        fixed = fixed | (x == edge)
    wish = head(reorder(x,b,fixed,live,'OPEN'),n//100)
    free = ~old & ~fixed
    free[1:] &= ~old[:-1]
    free[:-1] &= ~old[1:]
    give, take = defaultdict(list), defaultdict(list)
    for i,j in runs(old):
        if not (fixed[i:j] | guard[i:j]).any():
            give[j-i].append((float(b[i:j].mean()),i))
    # At most one intact wish run per free interval, separated from all old runs.
    gaps = np.cumsum(free & ~np.r_[False,free[:-1]])
    best = {}
    for i,j in runs(wish & free):
        key = gaps[i]
        item = (-float(b[i:j].mean()),i,j)
        best[key] = min(best.get(key,item),item)
    for cost,i,j in best.values():
        take[j-i].append((cost,i))
    z, log = x.copy(), []
    for width in sorted(set(give) & set(take)):
        for (c,i),(t,j) in zip(sorted(give[width]),sorted(take[width])):
            if -t <= c:
                break
            z[i:i+width], z[j:j+width] = x[j:j+width], x[i:i+width]
            log.append((int(i),int(j),int(width),c,-t))
    now = head(z,n//100)
    if len(runs(now)) != len(runs(old)) or (z[fixed] != x[fixed]).any():
        raise AssertionError("run or lock")
    return z,log


def translate(mask, recut, must, protect, b):
    """Fixed-size alert boxes. A box may translate only on one-sided evidence."""
    old = vec(mask, mask=True)
    n = len(old)
    a = vec(recut,n,True)
    keep = vec(must,n,True) | vec(protect,n,True)
    b = vec(b,n)
    out = old.copy()
    boxes = runs(old)
    moves = []
    for k,(l,r) in enumerate(boxes):
        low = 0 if not k else boxes[k-1,1]+1
        high = n if k+1 == len(boxes) else boxes[k+1,0]-1
        options = []
        for side in (-1,1):
            gain = 0.
            for dist in range(1,min(16,r-l-1)+1):
                u,v = (r-dist,l-dist) if side < 0 else (l+dist-1,r+dist-1)
                if v < low or v >= high or keep[u] or a[u] or not a[v]:
                    break
                gain += b[v]-b[u]
                if gain > 0:
                    options.append((-gain,dist,side))
        if options:
            cost,dist,direction = min(options)
            moves.append((cost,dist,l,r,direction))
    # Resolve collisions by highest aggregate gain, then shorter move and early box.
    accepted = []
    for cost,dist,l,r,direction in sorted(moves):
        i,j = l+direction*dist,r+direction*dist
        if (i and out[i-1] and not l <= i-1 < r) or (j<n and out[j] and not l <= j < r):
            continue
        if out[i:l].any() or out[r:j].any():
            continue
        out[l:r] = False
        out[i:j] = True
        accepted.append((int(l),int(r),int(direction*dist),-cost))
    if (out.sum()!=old.sum() or len(runs(out))!=len(boxes) or (old & keep & ~out).any()):
        raise AssertionError("alert contract")
    return out,accepted


def long_certificate(old, new, limit=61):
    """Every interval of length >= limit hit by old must still intersect new."""
    old = vec(old, mask=True)
    new = vec(new,len(old),True)
    if type(limit) is not int or limit <= 0:
        raise ValueError("length")
    return all(j-i < limit or not old[i:j].any() for i,j in runs(~new))


def refine(mask, original, hint, d, protect):
    """An independently described display pointer. The host retains historical anchors."""
    mask = vec(mask, mask=True)
    n = len(mask)
    guard = vec(protect,n,True)
    d = vec(d,n)
    old, offer = np.asarray(original), np.asarray(hint)
    if (old.ndim!=1 or old.dtype.kind!='i' or offer.dtype.kind!='i' or offer.shape!=old.shape
            or (old<0).any() or (old>=n).any() or not mask[old].all()
            or (np.diff(old)<2).any() or (offer < -1).any() or (offer>=n).any()):
        raise ValueError("markers")
    box = np.cumsum(mask & ~np.r_[False,mask[:-1]])
    result = old.copy()
    for i,(t,q) in enumerate(zip(old,offer)):
        if (q<0 or t==q or abs(t-q)>4 or guard[t] or not mask[q]
                or box[q]!=box[t] or d[q]<=d[t]):
            continue
        if (i and result[i-1]+2>q) or (i+1<len(old) and old[i+1]<q+2):
            continue
        result[i]=q
    return result
