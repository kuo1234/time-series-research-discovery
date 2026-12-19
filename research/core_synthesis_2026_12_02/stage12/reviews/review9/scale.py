"""Separate G120 evidence from the subsequent pooling and seat allocation."""

from collections import Counter, defaultdict

import numpy as np
from scipy.ndimage import uniform_filter1d

from common import ap, cases, choose, groups, intervals, mask, means, order, run


def point(t):
    c = t.c
    return {"B": t.z["B"][c:], "G": t.z["G"][c:], "mean": t.g[c:]}


def grid(t):
    a, b = t.z["B"], t.z["G"]
    u = {
        "B": t.v["B"],
        "G": t.v["G"],
        "mean": means(t.g, t.s),
        "max": means(np.maximum(a, b), t.s),
        "min": means(np.minimum(a, b), t.s),
    }
    for w in (0.1, 0.25, 0.75):
        u[f"G{w}"] = means((1 - w) * a + w * b, t.s)
    for size in (15, 60, 120):
        for m, v in [("B", a), ("G", b), ("mean", t.g)]:
            y = v[t.c :]
            cs = np.r_[0.0, y.cumsum()]
            u[f"{m}.peak{size}"] = np.lib.stride_tricks.sliding_window_view(
                (cs[size:] - cs[:-size]) / size, 241 - size
            )[t.s - t.c].max(1)
    return u


def positions(t):
    a = t.ranks["B"]
    g = t.ranks["G"]
    ranks = {m: order(v) for m, v in grid(t).items()}
    for gap in (2, 8):
        suffix = "" if gap == 2 else ".480"
        for m, v in ranks.items():
            yield m + suffix, t.s[choose(v, t.k, gap)]
        for label, b in [("OM", t.ranks["O"]), ("G", g), ("W6", t.ranks["W"])]:
            for q in (1, 2):
                yield f"r{25 * q}.{label}" + suffix, t.s[choose(a, t.k, gap, b, q)]
        for j in (1, 2, 3):
            yield (
                f"shiftG{j}" + suffix,
                t.s[choose(a, t.k, gap, (g + len(g) * j // 4) % len(g))],
            )
        if gap == 8:
            for label, b in [
                ("B", a),
                ("G", g),
                ("mean", ranks["mean"]),
                ("OM", t.ranks["O"]),
            ]:
                picks = (
                    choose(b, t.k, 8)
                    if label in ("B", "mean")
                    else choose(a, t.k, 8, b)
                )
                yield "floor." + label, t.s[picks[: t.u // 240]]


def cascade(t, x, short, bag):
    # Rank of highest scoring point inside event / earliest-ranked touching window.
    orderx = np.sort(x)
    ev = t.ev[short]
    y = np.array([x[a - t.c : b - t.c].max() for a, b in ev])
    ranks = 1 + len(x) - np.searchsorted(orderx, y, side="right")
    val = means(x, t.s - t.c)
    winorder = order(val)
    first = np.empty(len(val), int)
    first[winorder] = np.arange(len(winorder))
    ix = choose(winorder, t.k)
    seen = mask(t.ev, t.s[ix])[0][short]
    lo = np.searchsorted(t.s, ev[:, 0] - 240, side="right")
    hi = np.searchsorted(t.s, ev[:, 1])
    mark = first[ix[-1]]
    fields = Counter()
    flags = []
    for j, (a, b) in enumerate(zip(lo, hi, strict=True)):
        if a == b:
            status = "tail"
        else:
            best = first[a:b].min()
            status = "hit" if seen[j] else ("budget" if best > mark else "NMS")
            if seen[j] and best not in first[ix]:
                fields["rescued_after_block"] += 1
        fields[status] += 1
        if ranks[j] <= len(x) * 0.01:
            fields["top1%"] += 1
        if ranks[j] <= len(x) * 0.01 and not seen[j]:
            fields["high_missed"] += 1
        flags.append((ranks[j] <= len(x) * 0.01, seen[j]))
    bag.update(fields)
    return np.asarray(flags, dtype=float).mean(0)


def table(rows, where, methods, base, metric):
    vals = np.stack([r[metric] for r in rows])[where]
    gr = np.array([r["g"] for r in rows])[where]
    v = groups(vals, gr)
    delta = v - v[:, [methods.index(base)]]
    return v.mean(0), intervals(delta)


def text(x):
    return " ".join(f"{y:.5f}" for y in x)


def evaluate(v1, v2, v3):
    records = []
    cascade_stats = defaultdict(Counter)
    split_stats = defaultdict(Counter)
    for t in cases(v1, v2, v3):
        if t.pool != "E0":
            continue
        n = len(t.ev)
        short = np.diff(t.ev).ravel() <= 60
        fixed = dict(positions(t))
        methods = list(fixed)
        b = mask(t.ev, t.base)[0]
        hit = []
        cost = []
        for name, s in fixed.items():
            h, fp, dup = mask(t.ev, s)
            hit.append(
                [
                    h.sum(),
                    h[short].sum(),
                    (h & ~b).sum(),
                    (~h & b).sum(),
                    (h & ~b & short).sum(),
                    (~h & b & short).sum(),
                ]
            )
            cost.append([fp, dup])
            if name in ("G", "mean", "max", "r50.G", "r50.G.480", "B.480"):
                a = short
                for tag, o in [
                    ("all", np.ones(n, bool)),
                    ("short", a),
                    ("medium", (np.diff(t.ev).ravel() <= 120) & ~a),
                    ("long", np.diff(t.ev).ravel() > 120),
                ]:
                    split_stats[name, tag].update(
                        events=int(o.sum()),
                        hits=int((o & h).sum()),
                        gains=int((o & h & ~b).sum()),
                        losses=int((o & b & ~h).sum()),
                    )
        count = np.array(hit)
        r = {
            "g": t.group,
            "family": t.family,
            "sha": t.sha,
            "pool": t.pool,
            "host": t.host,
            "st": t.stratum,
            "k": t.k,
            "n": n,
            "short": short.sum(),
            "counts": count,
            "cost": np.array(cost),
            "added": t.gviews,
            "orig": (t.n - 240) // 60 + 1,
            "length": t.n,
            "recall": 100 * count[:, 0] / max(n, 1),
            "rec_short": 100 * count[:, 1] / max(1, short.sum()),
        }
        if not n:
            empty = r
            continue
        p = point(t)
        p["max"] = np.maximum(p["B"], p["G"])
        p["min"] = np.minimum(p["B"], p["G"])
        for m in ("B", "G", "mean"):
            for size in (15, 60):
                p[m + ".smooth" + str(size)] = uniform_filter1d(
                    p[m], size, mode="nearest"
                )
        for w in (0.1, 0.25, 0.75):
            p["G" + str(w)] = (1 - w) * p["B"] + w * p["G"]
        target = t.y[t.c :]
        for j in range(1, 4):
            p[f"shift{j}"] = (p["B"] + np.roll(p["G"], len(target) * j // 4)) / 2
        valid = np.ones(len(target), bool)
        for a, b1 in t.ev[~short]:
            valid[a - t.c : b1 - t.c] = False
        apnames = list(p)
        r["AP"] = np.array([ap(x, target) for x in p.values()])
        r["sAP"] = np.full(len(p), np.nan)
        if short.any():
            r["sAP"] = (
                r["AP"].copy()
                if valid.all()
                else np.array([ap(x[valid], target[valid]) for x in p.values()])
            )
            r["cascade"] = np.array(
                [cascade(t, p[m], short, cascade_stats[m]) for m in ["B", "G", "mean"]]
            )
        records.append(r)
    allrows = records + [empty]
    counts = np.stack([r["counts"] for r in allrows]).sum(0)
    cost = np.stack([r["cost"] for r in allrows]).sum(0)
    print(
        "G120 E0. views B0 grid / G120 additional",
        sum(r["orig"] for r in allrows),
        sum(r["added"] for r in allrows),
    )
    full = np.ones(len(records), bool)
    short = np.array([r["short"] for r in records]) > 0
    print(
        "Short event rows, groups",
        short.sum(),
        len({r["g"] for r in records if r["short"]}),
    )
    for names, measures in [
        (methods, ["recall", "rec_short"]),
        (apnames, ["AP", "sAP"]),
    ]:
        results = [
            table(records, where, names, "B", metric)
            for where, metric in zip((full, short), measures, strict=True)
        ]
        print(
            "Method |",
            *measures,
            "each: absolute, delta vs B0, paired 95% lo/hi, simultaneous lo/hi",
        )
        for i, name in enumerate(names):
            print(name, *[text([a[i], *d[i]]) for a, d in results])
        if names == methods:
            print(
                "Counts: hits short_hits gained lost short_gained short_lost normal_windows repeated"
            )
            for i, name in enumerate(names):
                print(name, *counts[i], *cost[i])
    print("G120/mean event differences by length")
    for key, st in split_stats.items():
        print(*key, *st.values())
    print(
        "Short event rows. Top 1% point, missed despite top, hit, NMS, budget, tail, blocked best still hit. Group fraction top and hit."
    )
    tt = [r for r in records if r["short"]]
    fr = groups(
        np.stack([r["cascade"] for r in tt]), np.array([r["g"] for r in tt])
    ).mean(0)
    for i, (name, st) in enumerate(cascade_stats.items()):
        print(
            name,
            *[
                st[k]
                for k in (
                    "top1%",
                    "high_missed",
                    "hit",
                    "NMS",
                    "budget",
                    "tail",
                    "rescued_after_block",
                )
            ],
            text(fr[i]),
        )
    for label in ("lab", "lab2", "UCR", "TSB-SINGLE", "TSB-MULTI", "K1", "K2+"):
        where = np.array(
            [
                label in (r["host"], r["st"], "K1" if r["k"] == 1 else "K2+")
                for r in records
            ]
        )
        print(
            label,
            "N",
            where.sum(),
            "mean-B recall/AP",
            *[
                round(
                    float(
                        table(records, where, names, "B", metric)[1][
                            names.index("mean"), 0
                        ]
                    ),
                    6,
                )
                for names, metric in [(methods, "recall"), (apnames, "AP")]
            ],
        )
    print("Paired contrasts vs corresponding control, pp")
    gr = np.array([r["g"] for r in records])
    a = np.stack([r["recall"] for r in records])
    pairs = [
        ("mean.480", "B.480"),
        ("max.480", "B.480"),
        ("r50.G.480", "B.480"),
        ("r50.G.480", "r50.OM.480"),
        ("floor.G", "floor.B"),
        ("floor.mean", "floor.B"),
    ]
    x = np.stack([a[:, methods.index(m)] - a[:, methods.index(b)] for m, b in pairs], 1)
    for pair, d in zip(pairs, intervals(groups(x, gr)), strict=True):
        print(*pair, text(d))
    for label, subset in [("AP", records), ("sAP", tt)]:
        a = np.stack([r[label] for r in subset])
        gr = np.array([r["g"] for r in subset])
        pairs = [
            ("mean", "B"),
            ("mean.smooth15", "B.smooth15"),
            ("mean.smooth15", "mean"),
            ("G.smooth15", "B.smooth15"),
            ("mean", "G"),
        ]
        dx = np.stack(
            [a[:, apnames.index(m)] - a[:, apnames.index(b)] for m, b in pairs], 1
        )
        grouped = groups(dx, gr)
        print(label, "paired controls, positive and negative group counts")
        for pair, d, val in zip(pairs, intervals(grouped), grouped.T, strict=True):
            print(*pair, text(d), (val > 1e-10).sum(), (val < -1e-10).sum())
        print(
            "SHA",
            text(groups(dx, np.array([r["sha"] for r in subset])).mean(0)),
            "ID",
            text(dx.mean(0)),
        )
        print(
            "Drop most improved 5 groups in each",
            text(np.sort(grouped, axis=0)[:-5].mean(0)),
        )
        fam = np.array([r["family"] for r in subset])
        for name in sorted(set(fam)):
            ok = fam == name
            print(
                "family",
                name,
                ok.sum(),
                text(groups(dx[ok], gr[ok]).mean(0)[:2]),
                "excluded",
                text(groups(dx[~ok], gr[~ok]).mean(0)[:2]),
            )


if __name__ == "__main__":
    run(evaluate, __file__)
