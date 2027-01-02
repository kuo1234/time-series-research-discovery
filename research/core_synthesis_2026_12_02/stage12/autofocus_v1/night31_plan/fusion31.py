"""NIGHT31 blind single-file reference. No private renderer, labels, fit or metric.
Host: rank -> original smoothing/threshold -> decide. All masks use original coordinates.
"""
import numpy as np

WIDTHS = (60, 90, 120)


def require(test, msg):
    if not test:
        raise ValueError(msg)


def vec(v, n=None, mask=False):
    a = np.asarray(v)
    require(a.ndim == 1 and len(a) and (n is None or len(a) == n), "axis")
    if mask:
        require(a.dtype.kind == "b", "boolean mask")
        return a
    require(a.dtype.kind in "fiu" and np.isfinite(a).all(), "finite score")
    return a.astype(np.float64, copy=False)


def phases(x, n):
    a = np.asarray(x)
    require(a.shape == (2, n) and a.dtype.kind == 'f', "two aligned phases")
    v = a.min(axis=0)
    require(np.all(np.isnan(a) | ((a >= 0) & (a <= 1))), "phase support")
    return v


def runs(m):
    return np.flatnonzero(np.diff(np.r_[False, m, False])).reshape(-1, 2)


def pct(x):
    _, ids, c = np.unique(x, return_inverse=True, return_counts=True)
    return ((np.cumsum(c) - .5*c)/len(x))[ids.ravel()]


def rank(width, res, short, point, q, freq, lock, ablate="joint"):
    """q is the matched XA pair at width; freq is the W240 F_FREQ pair.
    Route 0 keep, 1 short, 2 point, 3 sustained, 4 conflict, 5 unsupported.
    Locked points retain the RES score. Other locations can change rank indirectly.
    """
    require(type(width) is int and width in WIDTHS, "width")
    require(ablate in ("joint", "no_s", "no_u", "no_long", "no_q", "stay",
                       "p_only", "drop_point", "shift", "top_relax"), "variant")
    x = vec(res)
    n = len(x)
    s = vec(short, n)
    u = vec(point, n) if ablate != "drop_point" else np.zeros(n)
    qmin, f = phases(q, n), phases(freq, n)
    fixed = vec(lock, n, True).copy()
    if ablate != "top_relax":
        fixed |= x == x.max()
    pr, ps, pu = map(pct, (x, s, u))
    live = np.isfinite(qmin) & np.isfinite(f)
    sustained = np.zeros(n, dtype=bool)
    for a, b in runs(f >= .75):
        if b-a >= 33 and f[a:b].max() >= .90:
            sustained[a:b] = True
    if ablate == "no_long":
        sustained[:] = False
    ids = np.flatnonzero(~fixed & live & ~sustained)
    if ablate == "shift":
        src = np.roll(ids, len(ids)//2)
        qmin[ids], ps[ids], pu[ids] = qmin[src], ps[src], pu[src]
    agree = live & ((qmin >= .75) | (ablate == "no_q"))
    # Never count S and U as two independent votes.
    local = agree & (pu >= .90)
    if ablate == "drop_point":
        local = agree & (ps >= .90)
    coherent = local & (ps >= .90)
    route = np.zeros(n, np.int8)
    route[coherent & ~sustained] = 1
    route[local & ~coherent & ~sustained] = 2
    route[live & sustained & ~local] = 3
    route[local & sustained] = 4
    route[~live] = 5
    if ablate == 'p_only':
        route[route == 1] = 2
    if ablate == 'no_s':
        route[route == 1] = 0
    if ablate == 'no_u':
        route[route == 2] = 0
    if ablate == 'stay':
        route[:] = 0
    dest = np.where(route == 1, ps, np.where(route == 2, pu, pr))
    # Only locations with an S/U request are assigned another target rank.
    # The tradable inventory also includes other eligible, non-protected points.
    target = (pr + dest) * .5
    order = ids[np.lexsort((ids, -x[ids], -target[ids]))]
    z = x.copy()
    z[order] = np.sort(x[ids])[::-1]
    require(np.array_equal(z[fixed | sustained | ~live], x[fixed | sustained | ~live]), "fixed")
    require(np.array_equal(np.sort(z), np.sort(x)), "inventory")
    return dict(score=z, route=route, held=sustained, agree=agree,
                valid=live, fixed=fixed, moved=z != x)


def decide(score, old, new, must, held, candidates, valley=True, admit=None):
    """old=M2 mask, new=host recut of score, must=immutable historical support.
    candidates are filtered, ordered four seats from this width. -1 for empty.
    admit is a blind Boolean confirmation mask. None means trim-only control.
    """
    z = vec(score)
    n = len(z)
    old, new, must, held = (vec(x, n, True) for x in (old, new, must, held))
    c = np.asarray(candidates)
    require(c.shape == (4,) and c.dtype.kind == "i" and np.all((c >= -1) & (c < n)), "seats")
    ids = c[c >= 0]
    require(len(np.unique(ids)) == len(ids), "duplicate")
    before = runs(old)
    mask = old.copy()
    for a, b in before:
        require(must[a:b].any(), "missing mandatory original peak")
        for i in range(a, min(a+16, b)):
            if must[i] or new[i] or held[i]:
                break
            mask[i] = False
        for i in range(b-1, max(b-17, a-1), -1):
            if must[i] or new[i] or held[i]:
                break
            mask[i] = False
    boxes = runs(mask)
    require(len(boxes) == len(before) and np.all(mask[old & must]), "protection")
    # One extra component at most. It consumes one of the four proposal slots.
    admitted = -1
    if admit is not None:
        confirm = vec(admit, n, True)
        components = runs(new)
        for t in ids:
            if old[t] or not new[t] or not confirm[t]:
                continue
            k = np.searchsorted(components[:,0], t, side="right")-1
            a, b = components[k]
            if old[max(a-1,0):min(b+1,n)].any() or t != a+np.argmax(z[a:b]):
                continue
            mask[a:b] = True
            admitted = int(t)
            break
        boxes = runs(mask)
        require(len(boxes)==len(before)+int(admitted>=0), "component collision")
    primary = np.array([a+np.argmax(z[a:b]) for a,b in boxes], dtype=np.int64)
    secondary = np.full(len(boxes), -1, dtype=np.int64)
    p = pct(z)
    reason = np.full(4, 1, dtype=np.int8)
    for j, t in enumerate(c):
        if t < 0:
            continue
        if t == admitted:
            reason[j] = 5
            continue
        k = np.searchsorted(boxes[:, 0], t, side="right")-1
        if k < 0 or t >= boxes[k, 1]:
            reason[j] = 2
            continue
        i, h = sorted((int(primary[k]), int(t)))
        if secondary[k] >= 0 or h-i < 2:
            reason[j] = 3
        elif z[t] < z[max(boxes[k,0],t-1):min(boxes[k,1],t+2)].max():
            reason[j] = 6
        elif valley and min(p[i], p[h]) - p[i+1:h].min() < .10:
            reason[j] = 4
        else:
            secondary[k] = t
            reason[j] = 0
    require(len(primary) + (secondary >= 0).sum() <= len(before)+4, "marker budget")
    return dict(mask=mask, boxes=boxes, primary=primary, secondary=secondary,
                reason=reason, admitted=admitted)


def output(width, sealed, recut, base, must, seats):
    """Join the blinded rank pass to host-generated masks, never to metric summaries.
    recut is a callable of the score only. Always re-smooth the actual emitted array.
    """
    require(set(sealed) == {"res", "short", "point", "q", "freq", "lock"}, "rank keys")
    r = rank(width, **sealed)
    required = vec(must, len(r["score"]), True)
    require(np.all(r["fixed"][required]), "historical lock missing")
    a = decide(r["score"], base, recut(r["score"].copy()), must, r["held"], seats,
               admit=(r["route"] == 1) & ~r["fixed"])
    return dict(width=width, score=r["score"], **a)


def nominate(e, q, point, layout=(4,8,12,0), veto=True):
    """NIGHT30 SPLIT_VETO equivalent for any matched fine-width XA pair.
    e is sealed W240 phase evidence from layers 4, 8 and 12, in that order.
    """
    u = vec(point)
    n = len(u)
    v = np.asarray(e)
    require(v.shape==(3,2,n) and v.dtype.kind=="f", "energy layout")
    require(np.all(np.isnan(v) | ((v>=0) & (v<=1))), "energy range")
    require(np.all(np.isnan(v)==np.isnan(v[:1])), "different layer support")
    require(len(layout)==4 and set(layout)<={4,8,12,0}, "proposal order")
    qmin = phases(q,n)
    avg = v.mean(axis=1)
    signal = {4:avg[0], 8:avg[1], 12:avg[2], 0:avg.mean(axis=0)}
    out=[]
    for layer in layout:
        m=signal[layer]
        pool=[]
        for l,r in runs(np.isfinite(m)):
            ends=np.r_[l,l+1+np.flatnonzero(np.diff(m[l:r])),r]
            for a,b in zip(ends[1:-2],ends[2:-1]):
                if not (m[a-1]<m[a]>m[b]):
                    continue
                ids=a+np.flatnonzero(np.isfinite(qmin[a:b]))
                if not len(ids):
                    continue
                t=int(ids[np.argmax(u[ids])])
                if (not veto or qmin[t]>=.75) and t not in out:
                    pool.append((-m[a],t))
        out.append(min(pool)[1] if pool else -1)
    return np.asarray(out, dtype=np.int64)


def stack(width, sealed, e, recut, base, must):
    """The sole pre-specified STACK policy. Other ablations use the pieces separately."""
    seats = nominate(e,sealed["q"],sealed["point"])
    return dict(seats=seats, **output(width,sealed,recut,base,must,seats))


def bridge(r, support, experts, drop=None):
    """Shadow only. Apply observed path/background/state percentiles in blind gaps.
    Same q and gates for all controls. Inputs are prealigned [3,n] from one width job.
    A gap is bounded by two high plateaus within the same supported interval.
    """
    z = vec(r["score"])
    n = len(z)
    sup = vec(support,n,True)
    arr = np.asarray(experts)
    require(arr.shape==(3,n) and arr.dtype.kind=="f" and
            np.all(np.isnan(arr) | ((arr>=0) & (arr<=1))), "expert views")
    require(drop in (None,0,1,2), "expert control")
    pr = pct(z)
    gap = np.zeros(n,bool)
    for a,b in runs(sup):
        hits = np.flatnonzero(pr[a:b]>=.90)
        if hits.size > 1:
            gap[a+hits[0]:a+hits[-1]+1]=pr[a+hits[0]:a+hits[-1]+1]<.90
    cols = [i for i in range(3) if i!=drop]
    valid = np.isfinite(arr).all(0) & vec(r["valid"],n,True)
    ids = np.flatnonzero(gap & valid & ~vec(r["fixed"],n,True))
    q = arr[cols][:,ids].mean(0)
    target = pr[ids]+.2*pr[ids]*(1-pr[ids])*(2*q-1)
    order = ids[np.lexsort((ids,-z[ids],-target))]
    alt = z.copy()
    alt[order] = np.sort(z[ids])[::-1]
    require(np.array_equal(np.sort(z),np.sort(alt)), "inventory")
    return dict(score=alt, gap=gap, changed=alt!=z)
