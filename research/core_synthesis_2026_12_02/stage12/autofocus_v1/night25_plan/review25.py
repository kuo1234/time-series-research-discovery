"""NIGHT25 blind reference. One file, half-open coordinates. No labels, IDs or I/O."""
import numpy as np


def need(cond, message):
    if not cond:
        raise ValueError(message)


def vector(x):
    a = np.asarray(x, dtype=np.float64)
    need(a.ndim == 1 and a.size and np.isfinite(a).all(), 'finite curve')
    return a


def runs(mask):
    a = np.asarray(mask)
    need(a.ndim == 1 and a.dtype == np.bool_, 'boolean mask')
    return np.flatnonzero(np.diff(np.r_[False, a, False])).reshape(-1, 2)


def queue(j14, cap_mask, k=5):
    """Pass the *original* alpha=.1 J14 CAP240 mask. Never score edited candidates again."""
    x = vector(j14)
    need(np.shape(cap_mask) == x.shape and type(k) is int and 1 <= k <= 10, 'queue')
    boxes = [(int(l), int(r), int(l + np.argmax(x[l:r]))) for l, r in runs(cap_mask)]
    return sorted(boxes, key=lambda z: (-x[z[2]], z[0]))[:k]


def layout(n, box):
    """Return a query and <=24 disjoint donor contexts. Columns L,start,end,R,micro_start,micro_end."""
    l, r, p = map(int, box)
    need(0 <= l <= p < r <= n, 'box')
    c = max(8, r-l)
    f = min(64, max(8, (c+3)//4))
    a = l-(c-(r-l))//2
    b = a+c
    if a-f < 0 or b+f > n:
        return None
    w = c+2*f
    before = np.arange(a-f-w, -1, -w, dtype=np.int64)[::-1]
    after = np.arange(b+f, n-w+1, w, dtype=np.int64)
    starts = np.r_[before, after]
    if len(starts) < 8:
        return None
    if len(starts) > 24:
        starts = starts[np.linspace(0, len(starts)-1, 24, dtype=int)]
    h = min(16, c)
    u = min(max(0, p-a-h//2), c-h)
    s = np.r_[a-f, starts]
    return np.stack([s, s+f, s+f+c, s+w, s+f+u, s+f+u+h], axis=1)


def panel(v):
    v = np.asarray(v, dtype=np.float64)
    need(v.ndim == 2 and v.shape[1] > 0 and np.isfinite(v).all(), 'features')
    z = np.linalg.norm(v, axis=1, keepdims=True)
    need((z > 0).all(), 'zero descriptor')
    return v / z


def peers(geometry, blank_features):
    """Only the two flanks visible. Frame 0 stays the query. Earlier donor wins ties."""
    g = np.asarray(geometry)
    x = panel(blank_features)
    need(g.shape == (len(x), 6) and len(x) >= 9 and g.dtype.kind in 'iu', 'bank')
    i = np.argsort(g[:, 0])
    need(np.all(g[i[:-1], 3] <= g[i[1:], 0]), 'overlap')
    d = np.sum((x[1:] - x[0])**2, axis=1)
    return np.r_[0, 1 + np.lexsort((g[1:, 0], d))[:8]]


def rarity(features):
    """Symmetric three-neighbour distance; upper tie rank is deliberately conservative."""
    x = panel(features)
    need(len(x) == 9, 'one query and eight donors')
    d2 = np.sum((x[:, None] - x[None])**2, axis=2)
    np.fill_diagonal(d2, np.inf)
    d = np.sort(d2, axis=1)[:, :3].mean(1)
    return int((d <= d[0]).sum())


def decide(views, query_only=False):
    """views: whole and micro, then three hosts, nine transported cores and feature dimension.
    A missing *legal* view abstains. A missing job/invalid array is a technical failure.
    """
    if views is None:
        return 0
    v = np.asarray(views, dtype=float)
    need(v.ndim == 4 and v.shape[:3] == (2, 3, 9) and np.isfinite(v).all(), 'views')
    q = np.array([[rarity(host) for host in scale] for scale in v])
    z = q[:, :1] if query_only else q
    if np.max(z) >= 8:
        return 0
    # Full view must look routine; the small view can veto a narrow surprising peak.
    if z[0].max() <= 4 and z[1].max() <= 6:
        return 2
    return int(np.median(z[0]) <= 5 and np.median(z[1]) <= 6)


def cached(box, wide, short):
    """Cheap comparator. Percentiles are the two XA W960 views and R22 W60 max."""
    l,r,p = map(int, box)
    w = np.asarray(wide, dtype=float)
    s = np.asarray(short, dtype=float)
    need(w.shape == (2, len(s)) and s.ndim == 1 and 0 <= l <= p < r <= len(s), 'axes')
    for v in (w,s):
        need(not np.isinf(v).any() and np.all((v[np.isfinite(v)] >= 0) &
             (v[np.isfinite(v)] <= 1)), 'rank')
    a = w[:, l:r]
    if not np.isfinite(a).all() or not np.isfinite(s[p]) or s[p] >= .90:
        return 0
    if np.max(w[:,p]) >= .75:
        return 0
    strength = np.max(np.median(a,axis=1))
    return 2 if strength <= .25 else int(strength <= .50)


def apply(base, boxes, actions):
    """Keep, move halfway towards file minimum, or move to the minimum. Original axes only."""
    x = vector(base)
    need(len(boxes) == len(actions), 'actions')
    y = x.copy()
    taken = np.zeros(len(x), bool)
    bottom = x.min()
    for (l,r,p),level in zip(boxes,actions):
        need(0 <= l <= p < r <= len(x) and not taken[l:r].any()
             and level in (0,1,2), 'action domain')
        taken[l:r] = True
        if level == 2:
            y[l:r] = bottom
        elif level == 1:
            y[l:r] = bottom + .5*(x[l:r]-bottom)
    return y


def x960(j14, wide, short):
    """Single width X_960, including NIGHT23 divisor two. Work from XA percentiles."""
    x = vector(j14)
    v, s = np.asarray(wide, dtype=float), np.asarray(short, dtype=float)
    need(v.shape == (2,len(x)) and s.shape == x.shape, 'width')
    for a in (v,s):
        b = a[np.isfinite(a)]
        need(not np.isinf(a).any() and ((b >= 0) & (b <= 1)).all(), 'percentile')
    lo,hi = v.min(0),v.max(0)
    e = np.where(lo > .5, 2*lo-1, np.where(hi < .5, 2*hi-1, 0.))/2
    e[(e < 0) & ((s >= .90) | ~np.isfinite(s))] = 0.
    return x+.10*np.ptp(x)*e if np.ptp(x) else x.copy()


def revised(base_j14, base_960, q, cached_actions, forward, mirrored, one_sided):
    """Three fixed outputs, all on the J14 queue. Geometry is NOT a signed score."""
    x,y = vector(base_j14),vector(base_960)
    need(x.shape==y.shape and len(q)<=5, 'native base')
    for seq in [cached_actions,forward,mirrored]:
        need(len(seq)==len(q) and all(v in (0,1,2) for v in seq), 'review')
    need(len(one_sided)==len(q) and all(isinstance(s,(bool,np.bool_)) for s in one_sided),
         'side flags')
    agree = [min(f,b) for f,b in zip(forward,mirrored)]
    # Half steps only on missing flanks, unless both renderings AND cached evidence agree.
    careful = [min(1,a) if side and c<2 else a for a,c,side
               in zip(agree,cached_actions,one_sided)]
    return {'CACHE5':apply(x,q,cached_actions), 'REVIEW5':apply(x,q,agree),
            'BRIDGE5':apply(sustained(x,y),q,careful)},agree,careful


def sustained(j14, base_960):
    """Only original W960 corrections sustained for >=61 consecutive points.
    A correction is tested AFTER the W60 veto. Never bridge gaps.
    """
    x,y=vector(j14),vector(base_960)
    need(x.shape==y.shape,'base')
    z=x.copy()
    for active in (y>x,y<x):
        for l,r in runs(active):
            if r-l>=61:
                z[l:r]=y[l:r]
    return z
