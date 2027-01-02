"""Per-file priority only. Coordinates private, [left,right), W60, no access to labels."""
import numpy as np
import hashlib
import sys
from pathlib import Path
OLD = Path(__file__).resolve().parents[1]/"night13_plan"
if hashlib.sha256((OLD/"shared12.py").read_bytes()).hexdigest() != "c6740f905e5c6bd20f574e27c6d83a965001df5116dc9c1f03d68011fbad5419":
    raise ValueError("shared12 version")
sys.path.insert(0, str(OLD))
from shared12 import strength, context
from rank15 import support, runs, lost_possible

ARMS = ("CROSS", "SAME", "RANDOM", "EARLY", "MISPAIR", "MEDIAN", "MINUS_G", "FLANK")
SEED = 15


def prepare(st, raw, n):
    expected = np.unique(np.r_[np.arange(0, n-59, 60), n-60])
    if (n < 61 or st.dtype.kind not in "iu" or not np.array_equal(st, expected)
            or raw.shape not in ((len(st), 15*896), (len(st), 15, 896))
            or raw.dtype.kind != "f" or not np.isfinite(raw).all()):
        raise ValueError("bad VP2 s60 or L4 column bank")
    v = raw.reshape(len(st), 15, 896).astype(np.float64)
    norm = np.linalg.norm(v, axis=2, keepdims=True)
    return np.divide(v, norm, out=np.zeros_like(v), where=norm > 1e-12)


def candidates(st, i, n, excluded):
    # Input starts must be signed so that separation cannot wrap.
    a = st[1:-1]
    legal = (st[:-2] == a-60) & (st[2:] == a+60) & (np.abs(a-st[i]) >= 240)
    for l, r in excluded:
        legal &= (a+120 <= l) | (a-60 >= r)
    groups = []
    rng = np.random.default_rng(SEED)
    for k in range(3):
        valid = legal & (a-60 >= n*k//3) & (a+120 <= n*(k+1)//3)
        group = []
        for idx in rng.permutation(1+np.flatnonzero(valid)):
            if all(abs(st[j]-st[idx]) >= 180 for j in group):
                group.append(int(idx))
                if len(group) == 16:
                    break
        groups.append(sorted(group))
    return groups


def flank(left, right, donor_left, donor_right, col):
    """No central image argument. Every shift compares eight pairs per side."""
    hs = np.arange(max(-7, -col), min(7, 14-col)+1)
    costs = []
    for h in hs:
        a = (7-int(h))//2
        b = a+int(h)
        def distance(query, refs):
            return 1.-np.einsum("ij,kij->k", query[a:a+8], refs[:, b:b+8])/8.
        costs.append([distance(left, donor_left), distance(right, donor_right)])
    d = np.clip(np.asarray(costs).transpose(2, 1, 0), 0., 2.)
    choice = np.argmin(d, axis=2)
    ordered = np.sort(d, axis=2)
    agree = (choice[:, 0] == choice[:, 1]) & ((ordered[:, :, 1]-ordered[:, :, 0]) > 1e-8).all(1)
    rank = sorted(range(len(hs)), key=lambda h: (abs(hs[h]), hs[h]))
    ix = np.asarray(rank)[np.argmin(d.max(1)[:, rank], axis=1)]
    best = d[np.arange(len(d)), :, ix]
    valid = agree & (best <= np.median(best, axis=0)).all(1)
    return hs[ix], best.max(1), valid, len(hs)*16*len(d)


def pick(v, groups, i, col):
    """Finish retrieval in all thirds before opening any central column."""
    plan = []
    comparisons = 0
    rng = np.random.default_rng(SEED+1)
    if min(map(len, groups)) < 4:
        return [], "too_few", 0
    for g in groups:
        js = np.array(g)
        sides = (v[i-1], v[i+1], v[js-1], v[js+1])
        if any((np.linalg.norm(z, axis=-1) < .5).any() for z in sides):
            return [], "zero_flank", comparisons
        shifts, costs, legal, count = flank(*sides, col)
        comparisons += count
        if legal.sum() < 2:
            return [], "phase_or_quality", comparisons
        first = [int(k) for k in np.argsort(costs, kind="stable") if legal[k]][:2]
        others = [k for k in range(len(g)) if k not in first]
        bad = rng.permutation(others)[:2]
        random = rng.permutation(len(g))[:2]
        for slot, k in enumerate(first):
            row = dict(j=g[k], h=int(shifts[k]), g=float(costs[k]), miss=g[int(bad[slot])])
            for key, q in (("random", int(random[slot])), ("early", slot)):
                row[key] = [g[q], int(shifts[q])]
            plan.append(row)
    return plan, "matched", comparisons


def cross_stat(d):
    return float(np.median(np.asarray(d).reshape(3, 2).min(1)))


def compare(v, i, col, plan):
    if len(plan) != 6:
        raise ValueError("need six donors")
    q = v[i, col]
    def distance(j, h):
        t = v[j, col+h]
        if np.linalg.norm(q) < .5 or np.linalg.norm(t) < .5:
            raise ArithmeticError("zero column")
        return float(np.clip(1.-q@t, 0., 2.))
    values = {k: [] for k in ARMS[:5]}
    for p in plan:
        values["CROSS"].append(distance(p["j"], p["h"]))
        values["SAME"].append(distance(p["j"], 0))
        values["RANDOM"].append(distance(*p["random"]))
        values["EARLY"].append(distance(*p["early"]))
        values["MISPAIR"].append(distance(p["miss"], p["h"]))
    scores = {k: cross_stat(d) for k, d in values.items()}
    g = np.asarray([p["g"] for p in plan])
    main = np.asarray(values["CROSS"])
    scores.update(MEDIAN=float(np.median(main)), MINUS_G=float(np.median(main-g)),
                  FLANK=float(-np.median(g)))
    return scores, values


def query(st, v, n, p, excluded):
    i = int(np.searchsorted(st+60, p, side="right"))
    col = (p-int(st[i]))//4
    if i < 1 or i+1 >= len(st) or st[i]-st[i-1] != 60 or st[i+1]-st[i] != 60:
        return dict(reason="no_two_sides")
    plan, reason, cost = pick(v, candidates(st, i, n, excluded), i, col)
    row = dict(reason=reason, view=i, col=col, flank_pairs=cost, plan=plan)
    if plan:
        try:
            scores, dist = compare(v, i, col, plan)
            row.update(scores=scores, central=dist)
        except ArithmeticError:
            row["reason"] = "zero_center"
    return row


def natural(d):
    # VP2 legacy.natural and prominence. Mark ALL eligible peaks, before per-box cap.
    edges = np.r_[0, np.flatnonzero(d[1:] != d[:-1])+1, len(d)]
    a, b = edges[:-1], edges[1:]
    v = d[a]
    ok = np.r_[True, v[1:] > v[:-1]] & np.r_[v[:-1] > v[1:], True] & (b-a < len(d))
    a, b = a[ok], b[ok]
    z = (d-d.mean())/d.std() if d.std() else np.zeros_like(d)
    keep = z[a] >= 1.
    for start, step in ((a-1, -1), (b, 1)):
        valid = (start >= 0) & (start < len(d))
        exists = valid.copy()
        floor = z[a].copy()
        for j in range(30):
            pos = start+step*j
            valid &= (pos >= 0) & (pos < len(d))
            pos = np.clip(pos, 0, len(d)-1)
            valid &= d[pos] <= d[a]
            floor = np.where(valid, np.minimum(floor, z[pos]), floor)
        keep &= ~exists | (z[a]-floor >= .25)
    return a[keep]


def rerank(rows):
    base = sorted(range(len(rows)), key=lambda k: (-rows[k]["height"], rows[k]["p"]))
    movable = [k for k in base if rows[k]["reason"] == "matched"]
    orders = dict(PEAK=base, SCORE=sorted(base, key=lambda k: -rows[k]["context"]))
    for arm in ARMS:
        queue = iter(sorted(movable, key=lambda k: -rows[k]["scores"][arm]))
        orders[arm] = [next(queue) if rows[k]["reason"] == "matched" else k for k in base]
    return orders


def veto(rows, n):
    """Separate exploratory alarm, independent of the preferred-order decision."""
    old = np.zeros(n, bool)
    for row in rows:
        old[row["a"]:row["b"]] = True
    pool = [k for k, r in enumerate(rows) if r["reason"] == "matched" and r["b"]-r["a"] <= 60]
    def repeated(k):
        z = rows[k]["central"]
        main = np.array(z["CROSS"]).reshape(3, 2).min(1)
        bad = np.array(z["MISPAIR"]).reshape(3, 2).min(1)
        return bool((main < bad).all() and cross_stat(z["CROSS"]) <= .5*cross_stat(z["MISPAIR"]))
    def legal(k):
        m = old.copy()
        m[rows[k]["a"]:rows[k]["b"]] = False
        return not lost_possible(old, m)
    pool = [k for k in pool if legal(k)]
    eligible = [k for k in pool if repeated(k)]
    if not eligible:
        return {}
    choice = min(eligible, key=lambda k: (rows[k]["scores"]["CROSS"], k))
    return dict(VETO=choice, LOW=min(pool, key=lambda k: (rows[k]["height"], k)),
                NARROW=min(pool, key=lambda k: (rows[k]["b"]-rows[k]["a"], k)))


def select(x, st=None, raw=None):
    d = x["d"]
    n = len(d)
    if n < 61:
        raise ValueError("BOX61 requires T>=61")
    _, band = support(x)
    peaks = natural(d)
    if st is not None:
        v = prepare(st, raw, n)
        st = st.astype(np.int64)
    residual = context(.5*(strength(x["fine"])+strength(x["local"])))
    rows = []
    for l, r in x["boxes"]:
        a, b = int(l), int(r)
        p = a+int(np.argmax(d[a:b]))
        start = min(max(p-30, 0), n-61)
        row = dict(a=a, b=b, p=p, start=start, height=float(d[p]), context=float(residual[p]))
        if band[p]:
            row["reason"] = "long_band"
        elif ((peaks >= start) & (peaks < start+61) & (peaks != p)).any():
            row["reason"] = "dense"
        elif st is None:
            row["reason"] = "no_embed"
        else:
            row.update(query(st, v, n, p, [(a, b)]))
        rows.append(row)
    return dict(rows=rows, orders=rerank(rows), drops=veto(rows, n),
                outside=outside(x, st, v if st is not None else None, residual, band))

def outside(x, st, v, residual, band):
    """Optional extra 1/3/5 windows, disjoint from M2 and the frozen PEAK window."""
    import shared12
    if not len(x["boxes"]):
        return {}
    base = shared12.predict({k:x[k] for k in shared12.KEYS}, x["boxes"])
    pool = base["arms"]["context"][:10]
    options = []
    for l, p in pool:
        w = dict(start=l, p=p, score=float(residual[l:l+61].max()))
        if band[p]:
            w["reason"] = "long_band"
        elif st is None:
            w["reason"] = "no_embed"
        else:
            w.update(query(st, v, len(band), p, []))
        options.append(w)
    orders = dict(CTX=list(range(len(options))))
    free = [k for k, z in enumerate(options) if z["reason"] == "matched"]
    # Only re-sort available slots. Do not change anchor, width or budget.
    for arm in ("CROSS", "SAME", "MISPAIR", "RANDOM", "SCORE"):
        def priority(k):
            return -(options[k]["score"] if arm=="SCORE" else options[k]["scores"][arm])
        movable = [k for k,z in enumerate(options) if z["reason"]!="long_band"] if arm=="SCORE" else free
        order = iter(sorted(movable, key=priority))
        orders[arm] = [next(order) if k in movable else k for k in range(len(options))]
    output = {}
    for arm, ids in orders.items():
        for count in (1, 3, 5):
            starts = [options[k]["start"] for k in ids[:count]]
            ix = np.array([i for l in starts for i in range(l, l+61)], int)
            order = ix[np.lexsort((ix, -x["ink"][ix]))]
            selected = []
            for i in order:
                if all(abs(i-j)>=3 for j in selected):
                    selected.append(int(i))
                if len(selected) == 5*len(starts):
                    break
            if len(selected) != 5*len(starts):
                raise ValueError("outside quota")
            output[f"{arm}/{count}"] = dict(starts=starts, marks=selected)
    return dict(first=base["first"]["peak"][0], options=options, output=output)
