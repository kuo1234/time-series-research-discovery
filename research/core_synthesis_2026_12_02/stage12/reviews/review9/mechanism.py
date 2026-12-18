"""Post-hoc explanations and adversarial controls. No label-based policy."""

from collections import Counter, defaultdict

import numpy as np

from audit import hot
from common import (
    R,
    ap,
    area,
    cases,
    choose,
    groups,
    index,
    intervals,
    mask,
    means,
    order,
    run,
    runs,
    union,
)
from selection import stats


def text(x):
    return " ".join(f"{y:.5f}" for y in x)


def coarse(t):
    for w in [240, 480]:
        n = t.n
        a = np.union1d(np.arange(0, n - w + 1, 120), [n - w])
        j = a if len(a) <= 1500 else a[np.linspace(0, len(a) - 1, 1500, dtype=int)]
        legal = (
            np.searchsorted(j, a - w, side="right") + len(j) - np.searchsorted(j, a + w)
        )
        assert n >= w
        kept = a[legal > 0]
        assert kept[0] == 0 and kept[-1] == n - w and np.max(np.diff(kept)) <= w
        yield (
            len(a),
            len(j),
            legal.min(),
            (legal == 0).sum(),
            (legal < 3).sum(),
            (legal > 0).sum(),
        )


def linked(rows, key):
    g = np.array([r["g"] for r in rows])
    seen = {}
    for j, r in enumerate(rows):
        prev = seen.setdefault(r[key], j)
        g[g == g[j]] = g[prev]
    return g


def detail(t, s, b, tag, d):
    v = np.r_[0, union(s, t.n).cumsum()]
    u = np.r_[0, union(b, t.n).cumsum()]
    lo, hi = t.ev.T
    x = v[hi] - v[lo]
    y = u[hi] - u[lo]
    for name, ix in [
        ("short", hi - lo <= 60),
        ("medium", (hi - lo > 60) & (hi - lo <= 240)),
        ("long", hi - lo > 240),
    ]:
        d[tag, name].update(
            events=int(ix.sum()),
            base=int(((y > 0) & ix).sum()),
            this=int(((x > 0) & ix).sum()),
            gain=int(((y == 0) & (x > 0) & ix).sum()),
            loss=int(((x == 0) & (y > 0) & ix).sum()),
            under60=int(((x < 60) & (y == 0) & (x > 0) & ix).sum()),
            pt_delta=int((x[ix] - y[ix]).sum()),
        )
        if np.any(ix):
            delta = (
                100
                * np.array(
                    [
                        ((x[ix] > 0).sum() - (y[ix] > 0).sum()),
                        (
                            (x[ix] * 2 >= (hi - lo)[ix]).sum()
                            - (y[ix] * 2 >= (hi - lo)[ix]).sum()
                        ),
                    ]
                )
                / ix.sum()
            )
            yield (tag, name, t.group, delta)


def policies(t, s1, q1, q2):
    # Control costs with a per-ID decision between whole policies, from scores only.
    a = t.ranks["B"]
    o = t.ranks["O"]

    def guard(s, r=0):
        u, n = area(s)
        return u + r * n <= t.u + r * t.r

    yield "B", t.base
    yield "R1", s1
    yield "Q1", q1
    yield "Q2", q2
    for name, s in [("R1", s1), ("Q1", q1), ("Q2", q2)]:
        yield name + ".U", s if guard(s) else t.base
        yield name + ".UR", s if guard(s) and area(s)[1] <= t.r else t.base
        yield name + ".U60", s if guard(s) and guard(s, 60) else t.base
    # Cross-check fixed B and own p99 before labels, measuring total alarm mass.
    b, o2 = (t.z[k] > np.quantile(t.z[k][: t.c], 0.99) for k in "BO")
    limit = (union(t.base, t.n) & b).sum()
    own = (union(s1[::2], t.n) & b) | (union(s1[1::2], t.n) & o2)
    yield "R1.fixedB", s1 if (union(s1, t.n) & b).sum() <= limit else t.base
    yield "R1.assigned", s1 if own.sum() <= limit else t.base
    yield "R1.assigned10", s1 if own.sum() <= 1.1 * limit else t.base
    # Allow partial diversity within both original caps, falling back to B.
    for label, other in [("B", a), ("OM", o)]:
        options = [t.s[choose(a, t.k, j, other)] for j in (16, 8, 6, 4, 3, 2)]
        for r in (0, 60, None):

            def admitted(s, r=r):
                return guard(s) and (area(s)[1] <= t.r if r is None else guard(s, r))

            yield (
                f"{label}.maxgap{r}",
                next((s for s in options if admitted(s)), t.base),
            )

    # rank aggregation at fixed K and gap
    def rank(u):
        return order(-order(u))

    b, o = t.v["B"], t.v["O"]
    rb, ro = rank(b), rank(o)
    for label, f in [
        ("rankSum", -rb - ro),
        ("rankOr", -np.minimum(rb, ro)),
        ("rankAnd", -np.maximum(rb, ro)),
        ("RRF", 1 / (rb + 3) + 1 / (ro + 3)),
    ]:
        yield label, t.s[choose(order(f), t.k)]


def main(v1, v2, v3):
    coarse_rows = []
    records = []
    g120 = []
    keys = []
    d = defaultdict(Counter)
    length = []
    meta = index(R / "BUDGET/ids.csv")
    hot_tot = defaultdict(Counter)
    for t in cases(v1, v2, v3):
        a = t.ranks["B"]
        o = t.ranks["O"]
        n = len(t.ev)
        s1 = t.s[choose(a, t.k, b=o)]
        q1 = t.s[choose(a, t.u // 240, 8)]
        q2 = t.s[choose(a, t.u // 240, 8, o)]
        for tag, s, b in [("R1", s1, t.base), ("Q1", q1, t.base), ("Q2", q2, q1)]:
            length.extend(detail(t, s, b, tag, d))
        pol = dict(policies(t, s1, q1, q2))
        h = mask(t.ev, t.base)[0]
        hb = hot(t.z["B"], t)
        values = []
        keys = list(pol)
        for s in pol.values():
            st = stats(t, s, h)
            hb0 = (union(s, t.n) & hb).sum()
            values.append(st + [hb0])
        if t.pool == "E0":
            coarse_rows.append(list(coarse(t)))
            xp = [t.z["B"], t.g, t.z["G"]]
            for m, x in zip(("B", "mean", "G"), xp, strict=True):
                hp = hot(x, t)[t.c :]
                hot_tot[m].update(
                    normal=int((~t.y[t.c :]).sum()),
                    points=int(hp.sum()),
                    segments=runs(hp),
                )
            if n:
                trial = [ap(x[t.c :], t.y[t.c :]) for x in xp]
                fm = t.s[choose(order(means(t.g, t.s)), t.k)]
                g120.append(
                    {
                        "g": t.group,
                        "family": t.family,
                        "st": t.stratum,
                        "label": meta[t.sid]["label_sha"],
                        "k": t.k,
                        "delta": [
                            trial[1] - trial[0],
                            trial[2] - trial[0],
                            100 * (mask(t.ev, fm)[0].sum() - h.sum()) / n,
                        ],
                    }
                )
        records.append(
            {
                "g": t.group,
                "family": t.family,
                "label": meta[t.sid]["label_sha"],
                "st": t.stratum,
                "k": t.k,
                "n": n,
                "values": np.array(values),
            }
        )
    c = np.array(coarse_rows)
    print("LUNA8 planned views refs min_legal no_legal <3 scored_views")
    for w, v in zip((240, 480), c.transpose(1, 0, 2), strict=True):
        print(w, *v[:, :2].sum(0), v[:, 2].min(), *v[:, 3:].sum(0))
    print(
        "Difference in views",
        np.unique(c[:, 0, 0] - c[:, 1, 0]),
        "difference in refs",
        Counter((c[:, 0, 1] - c[:, 1, 1]).tolist()),
    )
    print(
        "W480 IDs containing queries with zero legal or <3 legal",
        (c[:, 1, 3] > 0).sum(),
        (c[:, 1, 4] > 0).sum(),
    )
    print("Full test prefix-p99 normal denominator points segments")
    for m, u in hot_tot.items():
        print(m, *u.values())
    print(
        "Length | events baseline this gains losses gains touching <60 positive_pt_delta | group_delta(pp) half_delta(pp)"
    )
    for k, val in d.items():
        y = [r for r in length if r[:2] == k]
        z = groups(np.stack([r[-1] for r in y]), np.array([r[-2] for r in y]))
        print(*k, *val.values(), text(z.mean(0)))
    a = np.stack([r["values"] for r in records])
    n = np.array([r["n"] for r in records])
    valid = n > 0
    good = [r for r in records if r["n"]]
    z = 100 * (a[valid, :, 0] - a[valid, :1, 0]) / n[valid, None]
    g = np.array([r["g"] for r in good])
    print(
        "All vs B. pp | CI and simultaneous | hits U runs fixedB_hot | IDs U higher, runs higher, both caps met"
    )
    for j, (label, ci) in enumerate(zip(keys, intervals(groups(z, g)), strict=True)):
        u = a[:, j, 7] > a[:, 0, 7]
        r = a[:, j, 8] > a[:, 0, 8]
        print(
            label,
            text(ci),
            *a[:, j, [0, 7, 8, -1]].sum(0),
            u.sum(),
            r.sum(),
            (~(u | r)).sum(),
        )
    for rows, values in [
        (good, np.column_stack([z[:, 1], z[:, 2], z[:, 3] - z[:, 2]])),
        (g120, np.stack([r["delta"] for r in g120])),
    ]:
        print(
            "R1 Q1 Q2 changes in pp"
            if rows is good
            else "G120 meanAP GAP meanRecall(pp) vs B"
        )
        gr = np.array([r["g"] for r in rows])
        for fld in ("family", "label"):
            g2 = linked(rows, fld)
            u = groups(values, g2)
            print(
                "Transitive",
                fld,
                len(u),
                "delta lo hi",
                *[text(j[:3]) for j in intervals(u)],
            )
        for lab, use in [
            (
                "exclude WSD & YAHOO",
                [r["family"] not in ("WSD", "YAHOO") for r in rows],
            ),
            ("only WSD & YAHOO", [r["family"] in ("WSD", "YAHOO") for r in rows]),
            (
                "no MGAB or UCR family",
                [r["family"] not in ("MGAB", "UCR") for r in rows],
            ),
            ("K=1", [r["k"] == 1 for r in rows]),
            ("K>1", [r["k"] > 1 for r in rows]),
        ]:
            u = groups(values[use], gr[use])
            print(lab, sum(use), len(u), *[text(j[:3]) for j in intervals(u)])


if __name__ == "__main__":
    run(main, __file__)
