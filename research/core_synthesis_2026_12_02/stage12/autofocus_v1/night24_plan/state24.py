"""Transition embeddings, restricted exact partition, independent episode checks."""
import numpy as np
from path24 import matrix, need


def embed(z, mode="ordered"):
    z = matrix(z)
    need(len(z) % 15 == 0 and mode in ("ordered", "single", "shuffle"), "state")
    u = z / np.maximum(1e-12, np.linalg.norm(z, axis=1, keepdims=True))
    u = u.reshape(-1, 5, z.shape[1])
    if mode == "single":
        return u.mean(axis=1)
    if mode == "shuffle":
        u = u[:, [2, 4, 1, 3, 0]]
    return np.einsum("nti,ntj->nij", u[:, :-1], u[:, 1:]).reshape(len(u), -1)/4


def cuts(x, limit=192):
    x = matrix(x)
    n = len(x)
    s = np.vstack((np.zeros(x.shape[1]), x.cumsum(0)))
    value = np.zeros(n+1)
    for h in (2, 8):
        i = np.arange(h, n-h+1)
        d = (2*s[i]-s[i-h]-s[i+h])/h
        value[i] = np.maximum(value[i], (d*d).sum(axis=1))
    keep = []
    for i in np.argsort(-value, kind="stable"):
        if value[i] <= 0 or len(keep) == limit:
            break
        if all(abs(i-j) >= 2 for j in keep):
            keep.append(int(i))
    return np.array([0, *sorted(keep), n], dtype=int)


def partition(x, candidates, penalty=None):
    x = matrix(x)
    c = np.asarray(candidates)
    need(c.ndim == 1 and c.dtype.kind in "iu" and len(c) >= 2 and c[0] == 0
         and c[-1] == len(x) and np.all(np.diff(c.astype(np.int64)) > 0)
         and len(x) >= 2, "cut grid")
    if penalty is None:
        scale = np.median((np.diff(x, axis=0)**2).sum(axis=1))
        penalty = max(1e-12, scale)*np.log1p(len(x))
    need(np.isfinite(penalty) and penalty >= 0, "penalty")
    s = np.vstack((np.zeros(x.shape[1]), x.cumsum(0)))[c]
    e = np.r_[0., (x*x).sum(axis=1).cumsum()][c]
    # Tuple order: objective, number of segments, earlier previous cut.
    best = [(0., 0, -1)]
    for j in range(1, len(c)):
        options = []
        for i in range(j):
            width = int(c[j]-c[i])
            if width < 2 or not np.isfinite(best[i][0]):
                continue
            delta = s[j]-s[i]
            loss = max(0., e[j]-e[i]-np.dot(delta, delta)/width)
            options.append((best[i][0]+loss+(penalty if i else 0.),
                            best[i][1]+1, i))
        best.append(min(options, default=(np.inf, 0, -1)))
    chain = [len(c)-1]
    while chain[-1]:
        chain.append(best[chain[-1]][2])
        need(chain[-1] >= 0, "no legal partition")
    return c[chain[::-1]], penalty


def state_grid(z, mode="ordered", fixed=None):
    need(mode in ("ordered", "single", "shuffle", "flat", "no_vote"), "mode")
    x = embed(z, mode if mode in ("single", "shuffle") else "ordered")
    if fixed is None:
        b, penalty = partition(x, cuts(x))
    else:
        b, penalty = np.asarray(fixed), None
        need(b.ndim == 1 and b.dtype.kind == "i" and len(b) >= 2 and b[0] == 0
             and b[-1] == len(x) and np.all(np.diff(b) >= 2), "fixed segments")
    v = np.stack([x[l:r].mean(0) for l, r in zip(b, b[1:])])
    strength = np.zeros(len(x))
    count = np.zeros(len(x), dtype=int)
    ledger = []
    for j in range(1, len(v)-1):
        l, r = b[j:j+2]
        # Three tiles per frame. Exclude every segment sharing a center frame.
        pool = [h for h in range(len(v))
                if (b[h+1]-1)//3 < l//3 or b[h]//3 > (r-1)//3]
        # One vote per independent episode, regardless of its duration.
        ref = []
        for h in pool:
            if not ref or (b[ref[-1]+1]-1)//3 < b[h]//3:
                ref.append(h)
        if len(ref) < 2:
            continue
        dist = ((v-v[j])**2).sum(1)
        near = min(dist[j-1], dist[j+1])
        outer = ((v[j-1]-v[j+1])**2).sum()
        margin = max(0., near-outer)
        support = np.mean(dist[ref] < near/2) if near > 0 else 0.
        raw = margin*(1. if mode == "no_vote" else 1.-support)
        pos = np.arange(l, r)
        taper = np.minimum(1., np.minimum(pos-l+1, r-pos)/2)
        strength[l:r] = raw if mode == "flat" else raw*taper
        count[l:r] = len(ref)
        ledger.append((int(j), list(ref), float(margin), float(support)))
    return strength.repeat(5), count.repeat(5), dict(
        cuts=b.tolist(), penalty=penalty, votes=ledger)
