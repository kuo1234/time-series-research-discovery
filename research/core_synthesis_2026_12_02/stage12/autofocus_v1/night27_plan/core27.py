"""NIGHT27 blind primitives. One file, no labels, no evaluation window."""
import numpy as np

FOUR = ("floor", "ceil", "late_floor", "late_ceil")
SIX = FOUR + ("half", "double")


def score(x, n=None):
    v = np.asarray(x)
    if (v.dtype.kind not in "iuf" or v.ndim != 1 or not len(v)
            or (n is not None and len(v) != n) or not np.isfinite(v).all()):
        raise ValueError("expected one finite aligned score")
    return v.astype(np.float64, copy=False)


def mask(m, n):
    v = np.asarray(m)
    if v.dtype.kind != "b" or v.shape != (n,):
        raise ValueError("expected Boolean mask on the original axis")
    return v


def ids(points, n):
    a = np.asarray(points)
    if (a.ndim != 1 or (a.size and a.dtype.kind not in "iu")
            or (a < 0).any() or (a >= n).any() or len(np.unique(a)) != len(a)):
        raise ValueError("invalid or duplicated point")
    return a.astype(np.int64, copy=False)


def runs(m):
    a = mask(m, len(m))
    return np.flatnonzero(np.diff(np.r_[False,a,False])).reshape(-1,2)


def top(x, code="floor"):
    a = score(x)
    n = len(a)
    k = dict(floor=n//100, late_floor=n//100, ceil=(n+99)//100,
             late_ceil=(n+99)//100, half=(n+199)//200, double=(n+49)//50)[code]
    t = np.arange(n)
    keep = np.zeros(n, dtype=bool)
    keep[np.lexsort((-t if code.startswith("late") else t, -a))[:k]] = True
    return keep


def four(x):
    return np.stack([top(x,c) for c in FOUR])


def peak_ids(m, x):
    v = score(x)
    return np.array([a+np.argmax(v[a:b]) for a,b in runs(mask(m,len(v)))], dtype=int)


def reorder(x, destinations):
    """Redistribute the original sorted scores to a given sequence of positions."""
    a = score(x)
    d = ids(destinations, len(a))
    out = a.copy()
    out[d] = np.sort(a[d])[::-1]
    return out


def mid(u):
    """Ascending empirical mid-distribution. Never assign arbitrary tie order."""
    x = score(u)
    _, inv, c = np.unique(x, return_inverse=True, return_counts=True)
    return ((np.cumsum(c) - .5*c)/len(x))[inv.ravel()]


def locked(x, z):
    x = score(x)
    v = score(z,len(x))
    return (np.array_equal(four(x),four(v)) and np.array_equal(v==v.max(),x==x.max())
            and np.array_equal(np.sort(v),np.sort(x)))


def projection(half_wide, half_set, cross, j14):
    """P27-P, supported files only. Input HALF_SET must be the sealed output."""
    h = score(half_wide)
    b,c,j = [score(x,len(h)) for x in (half_set,cross,j14)]
    lists = four(j)
    if not np.array_equal(four(b),lists):
        raise ValueError("HALF_SET does not preserve the J14 lists")
    # Keep the wide summit. Preserve the projected ordering and ties elsewhere.
    peak = h == h.max()
    capped = b.copy()
    capped[peak] = np.nextafter(b.max(), np.inf)
    if not np.isfinite(capped).all():
        raise ValueError("score overflow")
    _, inv = np.unique(capped, return_inverse=True)
    cap = inv.ravel().astype(float)
    ok = np.array_equal(four(cap), lists) and np.array_equal(cap==cap.max(), peak)
    i = np.flatnonzero(~lists.any(0) & (b < b.max()))
    outer = reorder(b, i[np.lexsort((i,-b[i],-h[i]))])
    outside_ok = locked(b,outer)
    # Distinct levels ascending. Only top-level ties can be split.
    split = np.unique(h, return_inverse=True)[1].ravel().astype(float)
    split[peak] += np.unique(c[peak], return_inverse=True)[1].ravel()
    return {"WIDE": h.copy(), "PROJECT": b.copy(), "CAP": cap if ok else b.copy(),
            "OUT": outer if outside_ok else b.copy(), "SPLIT": split}, {
                "cap_conflict": not ok, "out_conflict": not outside_ok}


def _view(pair, n, shift):
    q, keys = map(np.asarray, pair)
    if (q.shape!=(2,n) or q.dtype.kind not in "iuf" or keys.shape!=(2,n)
            or keys.dtype.kind != "i" or np.isinf(q).any()
            or ((q<0)|(q>1)).any() or not np.array_equal(np.isfinite(q),keys>=0)):
        raise ValueError("two phase percentiles, unique frame/column keys, negative if missing")
    ok = np.isfinite(q).all(0)
    if shift:
        # Keep structural gaps fixed. Move paired phase values over valid indices only.
        q = q.copy()
        q[:,ok] = np.roll(q[:,ok], int(ok.sum())//2, axis=1)
    return ok, runs(ok & (np.min(q,axis=0)>=.75)), keys


def route(tracks, v240, v960, mode="main"):
    """R27. Keys are globally distinct within a phase for distinct physical columns."""
    if mode not in ("main","binary","shift"):
        raise ValueError("route control")
    x = score(tracks["W_RX"])
    n = len(x)
    q = {k:score(tracks[k],n) for k in ("RES","RX","RMS","MORPH","S")}
    views = [_view(pair,n,mode=="shift") for pair in (v240,v960)]
    votes = sum(top(q[k]).astype(int) for k in ("RX","RMS","MORPH"))
    peaks = peak_ids(four(x).all(0),x)
    peaks = peaks[np.lexsort((peaks,-x[peaks]))][:4]
    log = []
    for p in peaks:
        if not all(ok[p] for ok,_,_ in views):
            log.append((int(p),"missing",0))
            continue
        start, end, spans = 0,n,True
        for _,intervals,k in views:
            here = intervals[(intervals[:,0]<=p) & (p<intervals[:,1])]
            if not len(here):
                start,end,spans = p,p,False
                break
            a,b = here[0]
            start,end = max(start,a),min(end,b)
            spans &= all(np.unique(phase[a:b]).size>=2 for phase in k)
        w = int(end-start)
        tag = "persistent" if spans and w>=64 else (
            "spike" if w<16 and votes[p]>=2 else "uncertain")
        log.append((int(p),tag,w))
    tags = {row[1] for row in log} - {"missing"}
    persistent, spike = "persistent" in tags, "spike" in tags
    if not tags:
        choice = "W_RX"
    elif mode=="binary":
        choice = "RES" if persistent else "S"
    else:
        choice = {(True,True):"RX",(True,False):"RES",
                  (False,True):"S",(False,False):"W_RX"}[persistent,spike]
    return choice, (x if choice=="W_RX" else q[choice]).copy(), log
