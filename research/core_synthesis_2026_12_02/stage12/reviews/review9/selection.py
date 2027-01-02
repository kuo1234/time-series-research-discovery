"""Sensitivity to selector, burden ruler, reading costs and grid. No labels for decisions."""

import numpy as np

from audit import cost, hot
from common import area, cases, choose, groups, intervals, mask, order, run, union


def cum(x):
    return np.r_[0.0, np.cumsum(x, dtype=float)]


def shapes(t):
    s = np.sort(t.base)
    blocks = np.split(s, 1 + np.flatnonzero(np.diff(s) > 240))
    assert len(blocks) == t.r
    rank = dict(zip(t.base, range(t.k), strict=True))
    return [b - b[0] for b in sorted(blocks, key=lambda b: min(rank[i] for i in b))]


def relocate(t, style):
    blocks = shapes(t)
    if style == "even":
        # Redistribute both seats and spare width in units of 60. Within each
        # block, distances 120..240, so both the union and NMS are feasible.
        q, r = divmod(t.k, t.r)
        widths = np.full(t.r, q - 1)
        widths[:r] += 1
        extra = (t.u - 240 * t.r - 120 * widths.sum()) // 60
        blocks = []
        for w in widths:
            inc = min(2 * w, extra)
            offsets = np.zeros(w, dtype=int) + 2
            if w:
                offsets += inc // w
                offsets[: inc % w] += 1
            blocks.append(np.r_[0, offsets.cumsum()] * 60)
            extra -= inc
        assert extra == 0
    acc = {m: cum(t.z[m]) for m in "BO"}
    busy = np.zeros(len(t.s), bool)
    chosen = []
    for j, offset in enumerate(blocks):
        span = offset[-1]
        s = t.s[: len(t.s) - span // 60]
        f = acc["O" if style == "alternate" and j % 2 else "B"]
        score = f[s + span + 240] - f[s]
        if style == "center":
            mid = s + span // 2 + 120
            score = f[mid + 30] - f[mid - 30]
        # Need only check contiguous overlap with forbidden starts.
        b = cum(busy)
        score[b[span // 60 + 1 :] - b[: len(s)] > 0] = -np.inf
        if not np.isfinite(score).any():
            return t.base
        i = score.argmax()
        chosen.extend(t.s[i] + offset)
        busy[max(i - 7, 0) : i + span // 60 + 8] = True
    s = np.array(chosen)
    assert area(s) == (t.u, t.r) and len(s) == t.k
    return s


def policies(t):
    a = t.ranks["B"]
    o = t.ranks["O"]
    yield "B", t.base
    for j, b in [("OM", o), ("self", a), ("W6", t.ranks["W"]), ("L6", t.ranks["L"])]:
        yield "alt." + j, t.s[choose(a, t.k, b=b)]
    yield "OM.first", t.s[choose(o, t.k, b=a)]
    yield "OM.alone", t.s[choose(o, t.k)]
    for i in (1, 2, 3):
        yield "shift.OM" + str(i), t.s[choose(a, t.k, b=(o + len(o) * i // 4) % len(o))]
    for style in ("mean", "even", "center", "alternate"):
        yield "block." + style, relocate(t, style)
    for gap in (240, 480, 960):
        for label, b in [("B", a), ("OM", o)] if gap == 480 else [("B", a)]:
            picked = t.s[choose(a, t.k, gap // 60, b)]
            yield f"full.{gap}.{label}", picked
            for rho in (0, 30, 60, 120, 240, None):
                k = t.r if rho is None else (t.u + rho * t.r) // (240 + rho)
                assert 0 < k <= t.k
                s = picked[:k]
                u, r = area(s)
                assert u <= t.u and (
                    r <= t.r if rho is None else u + rho * r <= t.u + rho * t.r
                )
                yield f"rho{rho}.{gap}.{label}", s
    for step, phase in ((60, 15), (60, 30), (60, 45), (15, 0), (1, 0)):
        f = cum(t.x["B"])
        s = np.arange(t.c + phase, t.n // 60 * 60 - 239, step)
        if not len(s):
            s = t.s
        b = order(f[s + 240] - f[s])
        for gap, k in [(120, t.k), (480, t.u // 240)]:
            yield f"grid{step}+{phase}.{gap}", s[choose(b, k, gap // step)]
    s = np.unique(np.r_[t.s, t.n - 240])
    f = cum(t.x["B"])
    yield "add.tail", s[choose(order(f[s + 240] - f[s]), t.k)]


def stats(t, s, b):
    seen = union(s, t.n)
    h, fp, dup = mask(t.ev, s)
    lo, hi = t.ev.T
    v = seen.cumsum()
    length = v[hi - 1] - v[lo - 1]
    center = seen[(lo + hi - 1) // 2]
    assert np.array_equal(h, length > 0)
    return [
        h.sum(),
        center.sum(),
        (length * 2 >= hi - lo).sum(),
        (length >= np.minimum(60, hi - lo)).sum(),
        (h & ~b).sum(),
        (~h & b).sum(),
        len(s),
        *area(s),
        fp,
        dup,
        length.sum(),
        (seen & ~t.y).sum(),
    ]


def burden(t, arms):
    b, o = (hot(t.x[m], t) for m in "BO")
    d = []
    for name in (
        "B",
        "alt.OM",
        "rho0.480.B",
        "rho0.480.OM",
        "full.480.B",
        "full.480.OM",
    ):
        s = arms[name]
        seen = union(s, t.n)
        hotcount, nseg = cost(
            t, s, [o if "OM" in name and j % 2 else b for j in range(len(s))]
        )
        d.append(
            [
                hotcount,
                nseg,
                (seen & b).sum(),
                (seen & o).sum(),
                (seen & b & o).sum(),
                (seen & (b | o)).sum(),
            ]
        )
    return np.array(d)


def contribution(t, arms, seat):
    for name in ("B", "alt.OM", "rho0.480.B", "rho0.480.OM"):
        h = np.zeros(len(t.ev), bool)
        for j, s in enumerate(arms[name]):
            seen = mask(t.ev, np.array([s]))[0]
            seat[(name, "first" if j == 0 else "even" if j % 2 else "odd")] += np.array(
                [1, seen.sum(), (seen & ~h).sum()], int
            )
            h |= seen


def fmt(x):
    return " ".join(f"{y:.5f}" for y in x)


def examine(rows, names):
    print(
        "Sum | hit center half min60 gained lost K union runs normal_windows repeated positive_pts normal_pts"
    )
    sums = np.stack([r["a"] for r in rows]).sum(0)
    for name, m in zip(names, sums, strict=True):
        print(name, *m)
    print("Burden | assigned runs fixedB fixedO intersection either")
    for name, m in zip(
        ("B", "alt.OM", "rho0.480.B", "rho0.480.OM", "full.480.B", "full.480.OM"),
        np.stack([r["burden"] for r in rows]).sum(0),
        strict=True,
    ):
        print(name, *m)
    rows = [r for r in rows if r["n"]]
    g = np.array([r["g"] for r in rows])
    y = np.stack([100 * r["a"][:, :4] / r["n"] for r in rows])
    pairs = [(m, "B") for m in names[1:]]
    pairs.extend([(m, m[:-2] + "B") for m in names if ".480.OM" in m])
    pairs.extend(
        [
            (m, "rho0.480.B" if m.endswith("480") else "B")
            for m in names
            if m.startswith("grid") and m.endswith("480")
        ]
    )
    delta = np.stack([y[:, names.index(m)] - y[:, names.index(b)] for m, b in pairs], 1)
    bygroup = groups(delta, g)
    ci = intervals(bygroup[:, :, 0])
    print(
        "Method vs baseline: Delta(pp) lo hi simultaneous_lo hi | delta_center half min60 | ID+ ID- grp+ grp-"
    )
    for i, (m, b) in enumerate(pairs):
        print(
            m,
            b,
            fmt([*ci[i], *bygroup[:, i, 1:].mean(0)]),
            *[
                int((z * sgn > 1e-10).sum())
                for z in (delta[:, i, 0], bygroup[:, i, 0])
                for sgn in (1, -1)
            ],
        )
    print("R1 Q1 Q2 robust strata")
    pairs2 = [("alt.OM", "B"), ("rho0.480.B", "B"), ("rho0.480.OM", "rho0.480.B")]
    x = delta[:, [pairs.index(p) for p in pairs2], 0]
    print("Unique x equal", fmt(groups(x, np.array([r["sha"] for r in rows])).mean(0)))
    print("ID equal", fmt(x.mean(0)))
    for field in ("pool", "family", "kclass", "single"):
        col = np.array([r[field] for r in rows])
        for cat in sorted(set(col)):
            ok = col == cat
            print(
                field,
                cat,
                ok.sum(),
                fmt(groups(x[ok], g[ok]).mean(0)),
                "excluded",
                fmt(groups(x[~ok], g[~ok]).mean(0)),
            )
    z = groups(x, g)
    for i in range(3):
        v = np.sort(z[:, i])
        print(
            "row",
            i,
            "largest groups, smallest groups, remove best 5",
            fmt(v[-5:]),
            fmt(v[:5]),
            fmt([v[:-5].mean()]),
        )
    print("Raw component CI marginal for R1/Q1/Q2 (center/half/min60)")
    for p in pairs2:
        print(*p, *[fmt(m[:3]) for m in intervals(bygroup[:, pairs.index(p), 1:])])


def main(v1, v2, v3):
    from collections import defaultdict

    seat = defaultdict(lambda: np.zeros(3, int))
    rows = []
    for t in cases(v1, v2, v3):
        arms = dict(policies(t))
        assert np.array_equal(arms["alt.self"], t.base)
        names = list(arms)
        b = mask(t.ev, t.base)[0]
        a = np.array([stats(t, s, b) for s in arms.values()])
        contribution(t, arms, seat)
        rows.append(
            {
                "a": a,
                "burden": burden(t, arms),
                "g": t.group,
                "family": t.family,
                "sha": t.sha,
                "pool": t.pool,
                "n": len(t.ev),
                "kclass": "K1" if t.k == 1 else "K2+" if t.k < 10 else "K10+",
                "single": "one" if len(t.ev) == 1 else "many",
            }
        )
    print("Per-seat role: seats hits new_in_order")
    for k, v in seat.items():
        print(*k, *v)
    examine(rows, names)


if __name__ == "__main__":
    run(main, __file__)
