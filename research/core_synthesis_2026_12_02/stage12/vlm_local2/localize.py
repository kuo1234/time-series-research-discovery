"""Pure CPU rules. All intervals are zero-based and half-open."""
from statistics import NormalDist
import numpy as np


def rate(n, d):
    return n/d if d else None


def accept(version, split, arm, ids, record):
    v, s, a, rows = record
    return ((v, s, a) == (version, split, arm) and len(rows) == len(set(ids)) > 0
            and {k for k, _, _ in rows} == set(ids)
            and all(ok is True and type(n) in (float, int) and np.isfinite(n) and n > 0
                    for _, ok, n in rows))


def decode(seed, slots, answers):
    if len(answers) != 2 or any(x not in list("ABCDE") for x in answers):
        return "KEEP"
    a, b = [seed-2+s["ABCDE".index(x)] for s, x in zip(slots, answers)]
    return a if a == b else "KEEP"


def section(t):
    f = t.get("first")
    if t["sgn"] == 1 and t.get("W",60) == 60 and f in list("ABCDEFGHIJKL"):
        return 60*t["j"] + 5*"ABCDEFGHIJKL".index(f)


def readout(l, r, d, changed, cells, mode):
    if mode in ("old", "raw"):
        return l + int(np.argmax((d if mode == "old" else changed)[l:r]))
    if mode not in ("micro_first", "micro", "first"):
        raise ValueError(mode)
    for t in cells:
        a = section(t)
        if a is None or a < 0 or a+5 > len(d):
            continue
        m = t.get("micro")
        if mode != "first" and type(m) is int and a <= m < a+5:
            q = m
        elif mode != "micro":
            q = a + int(np.argmax(d[a:a+5]))
        else:
            continue
        if l <= q < r:
            return q
    return readout(l, r, d, changed, None, "old")


def inside(box, candidates):
    l, r, _ = box
    return list(dict.fromkeys(q for q in candidates if l <= q < r))


def move(box, pool, radius, nearest=False):
    p = box[2]
    valid = [m for m in pool if abs(m-p) <= radius]
    if nearest:
        valid.sort(key=lambda m: abs(m-p))
    return valid[0] if valid else p


def maxima(d, l, r):
    x = np.r_[-np.inf, d[l:r], -np.inf]
    start = np.flatnonzero(x[1:] != x[:-1])
    v = x[start+1]
    return (l+start[:-1][(v[:-1] > np.r_[-np.inf, v[:-2]]) & (v[:-1] > v[1:])]).tolist()


def add(box, pool, d):
    l, r, p = box
    rank = lambda q: (-d[q], q)
    high = sorted((q for q in maxima(d, l, r) if q != p), key=rank)
    q = [x for x in pool if x != p]
    out = dict(HEIGHT_ALL=high[:1], ADD_FREE=q[:1])
    out["SAMPLE"] = [min((x for x in range(l,r) if x != p), key=rank)] if q else []
    for name, test, cap in [("ADD1",lambda a: True,1), ("ADD2",lambda a: True,2),
                            ("ADD_NEAR4",lambda a: a <= 4,1), ("ADD_FAR",lambda a: a > 4,1),
                            ("SEPARATE5",lambda a: a >= 5,1)]:
        a, b = [[x for x in group if test(abs(x-p))] for group in (q, high)]
        n = min(cap, len(a), len(b))
        out[name], out["HEIGHT" if name == "ADD1" else name+"_H"] = a[:n], b[:n]
    out["UNION"] = list(dict.fromkeys(q+high[:3]))
    return out


def cert(T, old, proposed):
    if T < 61:
        return proposed[:], proposed[:], 0
    def span(p):
        return max(0,p-60), min(p,T-61)+1
    counts = np.zeros(T-60, np.int32)
    for p in old:
        counts[slice(*span(p))] += 1
    required = counts > 0
    parent, joint = [], []
    for p, m in zip(old, proposed):
        a, b = span(p)
        parent.append(m if b-1 <= m <= a+60 else p)
        c, e = span(m)
        counts[a:b] -= 1
        counts[c:e] += 1
        if (counts[a:b] == 0).any():
            counts[a:b] += 1
            counts[c:e] -= 1
            m = p
        joint.append(m)
    assert np.all(counts[required] > 0)
    return parent, joint, int(required.sum())


def cut(box, q, d, mode):
    l, r, p = box
    if q is None or abs(q-p) < 2:
        return []
    u, v = sorted((p,q))
    t = (u+v)//2 if mode == "MID" else u+1+int(np.argmin(d[u+1:v]))
    a, b = t, t+1
    if mode == "WIDE":
        low = min(d[u],d[v])
        if d[t] >= low:
            return []
        threshold = d[t]+.25*(low-d[t])
        while d[a-1] <= threshold:
            a -= 1
        while d[b] <= threshold:
            b += 1
        if b-a > 12:
            return []
    return [[l,a,u],[b,r,v]]


def trim(box, left, right, extra):
    l, r, p = box
    a, b = l+left, r-right
    return [a,b] if 5*(b-a) >= 4*(r-l) and all(a <= x < b for x in [p]+extra) else [l,r]


def masks(base, h):
    tau = lambda x: x.mean()+NormalDist().inv_cdf(.9)*x.std()
    prior = base > tau(base)
    equal = np.zeros(len(h), bool)
    equal[np.argsort(-h, kind="stable")[:prior.sum()]] = True
    return dict(base=prior, fixed=h > tau(base), refit=h > tau(h), equal=equal)


def kind(ev, l, r):
    width = max((b-a for a,b in ev if a < r and b > l), default=0)
    return "long" if width > 60 else "short" if width else "normal"


def pairs(ev):
    return [i for i, ((a,b),(c,d)) in enumerate(zip(ev, ev[1:])) if max(b-a,d-c) <= 60 and c-b < 240]


def hit(ev, points):
    return {i for i,(a,b) in enumerate(ev) if any(a <= p < b for p in points)}


def delta(ev, old, new):
    before, after = hit(ev, old), hit(ev, new)
    return {g+"_"+k:sum((ev[i][1]-ev[i][0] > 60) == (g == "long") for i in ids)
            for g in ("short","long") for k,ids in (("gain",after-before),("lost",before-after))}


def account(ev, old, extra):
    before = hit(ev, old)
    ids = [next(iter(hit(ev,[q])),None) for q in extra]
    new = set(ids)-before-{None}
    already = sum(x in before for x in ids)
    normal = ids.count(None)
    return dict(n_main=len(old), n_extra=len(extra), n_total=len(old)+len(extra),
                distinct_events=len(before)+len(new), extra_already=already, extra_normal=normal,
                extra_new=len(new), extra_duplicate=len(extra)-normal-already-len(new))


def split_score(ev, box, children):
    (_,a,p),(b,_,q) = children
    ids = hit(ev,[p,q])
    both = sum(i in ids and i+1 in ids for i in pairs(ev))
    valid = sum(i in ids and i+1 in ids and a <= ev[i+1][0] and b >= ev[i][1]
                and max(a,ev[i][1]) < min(b,ev[i+1][0]) for i in pairs(ev))
    removed = [max(0,min(b,r)-max(a,l)) for l,r in ev]
    return dict(pair_N=len(pairs(ev)), pair_P=0, pair_multi=both, valid_split=valid,
                wrong_split=sum(l < a and b < r for l,r in ev), removed_anomaly_points=sum(removed),
                removed_long_points=sum(n for n,(l,r) in zip(removed,ev) if r-l > 60))
