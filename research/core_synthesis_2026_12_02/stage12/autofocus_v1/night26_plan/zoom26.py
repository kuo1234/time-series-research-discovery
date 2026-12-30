"""Optional blind zoom. Frozen render and encoder are supplied on the original machine."""
import numpy as np
from visual26 import order, vector, rank


def anchors(w_rx, rx, rms, morph, pool, parent):
    """At most four legal image centers. No use of labels or evaluation windows."""
    x = vector(w_rx)
    n = len(x)
    u, p = np.asarray(pool), np.asarray(parent)
    if any(m.shape != (n,) or m.dtype.kind != 'b' for m in (u,p)):
        raise ValueError("AE four-list floor pool and Bi alpha=.1 parent mask")
    r = np.stack([rank(vector(v, n)) for v in (rx, rms, morph)])
    strength = -np.sort(r, axis=0)[1]
    legal = np.zeros(n, bool)
    legal[32:n-32] = True
    result = []
    priority = order(strength)
    # Reserve two searches outside the old pool and parent, two outside the pool inside.
    for inside in (False, True):
        count = 0
        for i in priority:
            if not legal[i] or u[i] or p[i] != inside:
                continue
            if any(abs(i-j) < 64 for j in result):
                continue
            result.append(int(i))
            count += 1
            if count == 2:
                break
    return result


def views(n, center, width):
    if width not in (15, 30, 60) or center < 32 or center >= n-32:
        raise ValueError("crop")
    a = center - width//2
    # A half patch shift for 30/60. At W15 a full point, not a half patch.
    return [(a, a+width), (a + max(1, width//30), a + max(1, width//30) + width)]


def column_scores(tokens, blank):
    """FP64 readout of L4 after removal of CLS. Nearby columns, same row."""
    def norm(grid):
        z = np.asarray(grid, dtype=float)
        if z.ndim != 3 or z.shape[:2] != (15, 15) or not np.isfinite(z).all():
            raise ValueError("expected H,W,D token grid")
        scale = np.linalg.norm(z, axis=2, keepdims=True)
        if (scale == 0).any():
            raise ValueError("bad token")
        return z/scale
    if np.shape(tokens) != np.shape(blank):
        raise ValueError("white reference")
    v = norm(tokens) - norm(blank)
    # Interior column excess relative to both neighbors. No edge padding.
    z = v[:, 1:-1] - (v[:, :-2] + v[:, 2:])*.5
    return np.r_[np.nan, (z*z).sum(axis=(0,2)), np.nan]


def nominate(center, base, pool, width, encoded, blank):
    """Return same-cost proposals. Coordinates relative to full time axis."""
    x = vector(base)
    m = np.asarray(pool)
    if m.shape != x.shape or m.dtype.kind != 'b' or len(encoded) != 2:
        raise ValueError("bad mask or view pair")
    positions = np.arange(center-4, center+5)
    keys = []
    for (a,b), image in zip(views(len(x), center, width), encoded):
        col = ((positions-a)*15)//(b-a)
        if not ((col >= 1) & (col <= 13)).all():
            raise ValueError("column support")
        s = column_scores(image, blank)
        # Comparable percentiles over all 13 interior columns.
        keys.append((14-rank(s[1:-1]))[col-1]/13)
    ids = positions[~m[positions]]
    if not len(ids):
        return {}
    q = np.minimum(*keys)[~m[positions]]
    # Same geometry and count. An unchanged foil is explicitly recorded.
    def pick(values):
        return int(ids[np.lexsort((ids, -x[ids], -values))[0]])
    return {"image":pick(q), "shift":pick(np.roll(q, len(q)//2)),
            "old":pick(np.zeros_like(q)), "options":int(len(ids))}
