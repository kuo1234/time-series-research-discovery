"""Reconstruct prior claims and all primary comparisons from released scores."""

import json
import random
from collections import Counter, defaultdict

import numpy as np

from common import (
    ROOT,
    SEED,
    R,
    ap,
    area,
    boot,
    cases,
    choose,
    index,
    js,
    mask,
    means,
    order,
    read,
    run,
    runs,
    sha,
    union,
    win,
)


def check_files(v1, v2, v3):
    for d in (v1, v2, v3):
        rows = (d / "SHA256SUMS").read_text().splitlines()
        for r in rows:
            digest, f = r.split(None, 1)
            assert sha(d / f) == digest, f
        print("SHA OK", len(rows))
    for file in (
        "index.csv",
        "arms.csv",
        "series.csv",
        "folds.csv",
        "tables.md",
        "parity.csv",
        "l2.csv",
        "SHA256SUMS",
    ):
        assert sha(v2 / file) == sha(R / "R01" / file), file
    for file, h in js(v3 / "code.json").items():
        assert any(
            (p / file).exists() and sha(p / file) == h
            for p in (
                R / "R2",
                ROOT / "S12_X/SHORT",
                ROOT / "S12_X/A",
                ROOT / "S12_FUSE/V",
                ROOT.parent / "stage4/harness",
            )
        ), file
    assert sha(v3 / "evaluation_metadata.csv") == sha(
        ROOT / "S12_FUSE/V/evaluation_metadata.csv"
    )
    assert sha(v3 / "identity.py") == sha(R / "R2/identity.py")
    print("v2 vs snapshot, G120 code fingerprints OK")


def payload(t):
    b = t.x["B"].astype(float)
    p = t.z
    scores = {
        "B0": b,
        "B0_max": b,
        "W6": p["W"],
        "B0+W6_mean": (p["B"] + p["W"]) / 2,
        "B0+W6_max": np.maximum(p["B"], p["W"]),
        "B0+L6B0_mean": (p["B"] + p["L"]) / 2,
        "B0+L12OM_mean": (p["B"] + p["O"]) / 2,
    }
    return scores


def hot(x, t):
    return (~t.y) & (x > np.quantile(x[: t.c][np.isfinite(x[: t.c])], 0.99))


def cost(t, s, u):
    x = np.zeros(t.n, bool)
    for i, a in zip(s, u, strict=True):
        x[i : i + 240] |= a[i : i + 240]
    return int(x.sum()), runs(x)


def k1(t, row):
    b = t.x["B"]
    l = t.x["L"]
    pos = l[t.c : t.s[-1] + 240].argmax() + t.c
    pct = (l[: t.c] <= l[pos]).mean()
    margin = np.ptp(np.quantile(b[: t.c], [0.25, 0.75])) * 0.25
    h = np.flatnonzero((t.s <= pos) & (t.s + 240 > pos))
    i = h[t.v["B"][h].argmax()]
    a = t.ranks["B"]
    if pct >= 0.99 and t.v["B"][a[0]] - t.v["B"][i] <= margin:
        a = np.r_[i, a[a != i]]
    s = t.s[choose(a, t.k)]
    assert s.tolist() == json.loads(
        row["rule_starts"]
    ) and t.base.tolist() == json.loads(row["base_starts"])
    hits = mask(t.ev, s)[0]
    old = mask(t.ev, t.base)[0]
    assert row["rule"] == str(hits.sum()) and row["base"] == str(old.sum())
    return hits, old


def check7(t, ref, prior, err):
    scores = payload(t)
    v = {}
    for m, x in scores.items():
        vals = win(x, t.s).max(1) if m == "B0_max" else means(x, t.s)
        v[m] = vals
        key = t.sid, m
        a = ref[key]
        s = t.s[choose(order(vals), t.k)]
        hits, fp, _ = mask(t.ev, s)
        assert (
            s.tolist() == json.loads(a["starts"])
            and len(hits) == int(a["events"])
            and t.k == int(a["K"])
        )
        assert hits.sum() == int(a["event_hits"]) and fp == int(
            a["fully_normal_windows"]
        )
        alarm = hot(x, t)[t.c :]
        assert alarm.sum() == int(a["p99_false_points"]) and runs(alarm) == int(
            a["p99_false_segments"]
        )
        if len(hits):
            err.append(abs(ap(x[t.c :], t.y[t.c :]) - float(a["AUC-PR"])))
            assert np.isfinite(float(a["VUS-PR"]))
        if t.pool == "E1" and m in ("B0", "B0_max", "W6"):
            old = prior[t.sid, m.replace("_", "")]
            assert s.tolist() == list(
                map(int, old["selected"].split())
            ) and hits.sum() == int(old["hits"])
    scores.update(L6B0=t.z["L"], L12OM=t.z["O"])
    v.update(L6B0=t.v["L"], L12OM=t.v["O"])
    return scores, v


def check12(t, scores, v, armrows, arms):
    hotmap = {m: hot(x, t) for m, x in scores.items()}
    left = np.searchsorted(t.ev[:, 1], t.s, side="right")
    overlaps = np.searchsorted(t.ev[:, 0], t.s + 240) - left
    orders = [
        {m: np.lexsort((*keys, -x)) for m, x in v.items()}
        for keys in [(t.s,), (-t.s,), (t.s, overlaps)]
    ]
    gains = []
    for a in arms:
        q = int(a[0])
        branch = a.split(":")[1]
        row = armrows[t.sid, a]
        ix = [choose(r["B0"], t.k, b=r[branch], q=q) for r in orders]
        values = [int(mask(t.ev, t.s[idx])[0].sum()) for idx in ix]
        assert values + [min(values)] == [
            int(row[k]) for k in ("early", "late", "adverse", "minimum")
        ]
        s = t.s[ix[0]]
        assert s.tolist() == json.loads(row["starts"]) and int(row["normal"]) == int(
            (overlaps[ix[0]] == 0).sum()
        )
        u = [
            hotmap[branch if j * q // 4 > (j - 1) * q // 4 else "B0"]
            for j in range(1, t.k + 1)
        ]
        assert cost(t, s, u) == (int(row["points"]), int(row["segments"]))
        gains.append(values[0])
    return np.array(gains)


def cap_and_run(t, branch):
    # Rebuild BUDGET cap480 and run policies without using their saved positions.
    base = (t.base - t.c) // 60
    if branch == "cap":
        seen = np.zeros(len(t.s) + 3, bool)
        candidates = np.arange(len(t.s))
        distance = np.full(len(t.s), len(t.s) + 8)
        out = []
        for j in range(t.k):
            remaining = t.u // 60 - int(seen.sum()) - 2 * (t.k - j - 1)
            available = (
                4 - np.lib.stride_tricks.sliding_window_view(seen, 4).sum(1)
                <= remaining
            )
            rank = t.ranks["BO"[j % 2]]
            ok = rank[available[rank] & (distance[rank] >= 2)]
            if not len(ok):
                return t.base, 1
            far = ok[distance[ok] >= 8]
            pick = far[0] if len(far) else ok[0]
            seen[pick : pick + 4] = True
            distance = np.minimum(distance, abs(candidates - pick))
            out.append(pick)
        return t.s[out], 0
    ss = np.sort(base)
    blocks = np.split(ss, np.flatnonzero(np.diff(ss) > 4) + 1)
    priority = np.zeros(len(t.s), int)
    priority[base] = np.arange(t.k)
    free = np.ones(len(t.s), bool)
    out = []
    for j, block in enumerate(sorted(blocks, key=lambda b: priority[b].min())):
        offset = block - block[priority[block].argmin()]
        rank = t.ranks[branch if j % 2 else "B"]
        cand = rank[(rank + offset[0] >= 0) & (rank + offset[-1] < len(free))]
        for mid in cand:
            q = mid + offset
            if free[q].all():
                free[max(0, q[0] - 7) : q[-1] + 8] = False
                out.extend(q)
                break
        else:
            return t.base, 1
    return t.s[out], 0


def check_budget(t, rows, v):
    old = mask(t.ev, t.base)[0]
    b = t.ranks["B"]
    alarm = {
        m: hot(x, t)
        for m, x in [
            ("B0", t.x["B"]),
            ("W6", t.x["W"]),
            ("OM", t.x["O"]),
            ("B0_max", t.x["B"]),
            ("B0+W6_mean", (t.z["B"] + t.z["W"]) / 2),
        ]
    }
    probes = {"B0": t.base}
    for gap in (240, 480, 960):
        for suffix, branch in (
            [("", "B"), (".OM", "O"), (".W6", "W")] if gap == 480 else [("", "B")]
        ):
            name = f"gap{gap}" + suffix
            full = t.s[choose(b, t.k, gap // 60, t.ranks[branch])]
            probes[name] = full
            probes["floor." + name] = full[: t.u // 240]
    for name, m in [("r50.OM", "O"), ("r50.W6", "W")]:
        probes[name] = t.s[choose(b, t.k, b=t.ranks[m])]
    for name in ("W6", "B0_max", "B0+W6_mean"):
        probes[name] = t.s[choose(order(v[name]), t.k)]
    for name, branch in [("cap480.OM", "cap"), ("run.B0", "B"), ("run.OM", "O")]:
        probes[name], fallback = cap_and_run(t, branch)
        assert int(rows[name]["fallback"]) == fallback
    assert len(probes) == len(rows) == 19
    for name, r in rows.items():
        s = np.array(r["starts"].split(), int)
        if name in probes:
            assert np.array_equal(s, probes[name]), name
        used = union(s, t.n)
        h, fp, duplicate = mask(t.ev, s)
        u, rn = area(s)
        above, seg = cost(t, s, [alarm[a] for a in r["branches"].split()])
        assert [
            len(s),
            u,
            rn,
            fp,
            int((used & ~t.y).sum()),
            above,
            seg,
            h.sum(),
            duplicate,
        ] == [
            int(r[m])
            for m in [
                "seats",
                "union",
                "runs",
                "normal_windows",
                "normal_points",
                "p99",
                "p99_runs",
                "hits",
                "repeat_credits",
            ]
        ]
        assert list(np.flatnonzero(h)) == list(map(int, r["events_hit"].split()))
    f, o = [mask(t.ev, probes["floor.gap480" + suffix])[0] for suffix in ("", ".OM")]
    return [int(f.sum()) - int(old.sum()), int(o.sum()) - int(f.sum())]


def evaluate(v1, v2, v3):
    check_files(v1, v2, v3)
    ref = {(r["id"], r["system"]): r for r in read(v2 / "series.csv")}
    prior = {(r["id"], r["system"]): r for r in read(ROOT / "S12_X/P0/out/arms.csv")}
    armrows = {(r["id"], r["arm"]): r for r in read(v2 / "arms.csv")}
    k1rows = index(R / "K1/folds.csv")
    budget = defaultdict(dict)
    for r in read(R / "BUDGET/decisions.csv"):
        if r["mode"] == "early":
            budget[r["id"]][r["arm"]] = r
    arms = [f"{q}/4:{m}" for q in range(3) for m in ("W6", "L6B0", "L12OM", "B0_max")]
    assert len(ref) == 3913 and len(armrows) == 6708 and len(k1rows) == 559
    un = []
    err = []
    zstat = Counter()
    excluded = []
    total = Counter()
    for t in cases(v1, v2, v3, verify=True):
        n = len(t.ev)
        scores, v = check7(t, ref, prior, err)
        h = check12(t, scores, v, armrows, arms)
        q = check_budget(t, budget[t.sid], v)
        new, base = k1(t, k1rows[t.sid])
        assert base.sum() == h[0]
        total.update(ids=1, candidates=len(t.s), K=t.k, events=n)
        g = 0
        if t.pool == "E0":
            zstat[t.host, t.z_match] += 1
            if not t.z_match:
                print("Host-dependent z fingerprint:", t.sid)
            sm = t.s[choose(order(means(t.g, t.s)), t.k)]
            gh = mask(t.ev, sm)[0]
            assert (
                int(gh.sum()) == t.fine["main"]
                and int(base.sum()) == t.fine["base"]
                and n == t.fine["events"]
                and t.fine["group"] == t.group
            )
            g = int(gh.sum()) - int(base.sum())
        if not n:
            excluded.append(t.group)
            continue
        un.append(
            (
                t.group,
                t.pool,
                t.stratum,
                t.k,
                (h - h[0]) * 100 / n,
                100 * g / n,
                100 * (int(new.sum()) - int(base.sum())) / n,
                np.array(q) * 100 / n,
            )
        )
    assert max(err) < 1e-10 and len(err) == 3906
    print(
        "R0",
        dict(total),
        "AP rows",
        len(err),
        f"max error {max(err):.2g}",
        "P0 E1 match 327/327",
    )
    print(
        "R1 early starts, burden, three tie counts + minimum",
        len(armrows),
        "K1",
        len(k1rows),
        "BUDGET early counts",
        19 * len(budget),
        "including 19 independently ranked per ID",
    )
    print("G120 primary 450 mean arrays incl hashes, z on current BLAS", dict(zstat))
    gr, pool, st, k, x, g, rule, q = map(np.array, zip(*un, strict=True))

    def grouped(vals, where):
        return np.stack(
            [vals[where & (gr == i)].mean(0) for i in sorted(set(gr[where]))]
        )

    source = np.unique(gr)
    folds = read(v2 / "folds.csv")
    assert {r["group"] for r in folds} == set(gr) | set(excluded) and len(folds) == 226
    summaries = grouped(x, k > 0)
    margins = []
    pred = np.zeros(len(x))
    for r in folds:
        train = summaries[source != r["group"]].mean(0)
        j = train.argmax()
        assert arms[j] == r["arm"] == "2/4:L12OM"
        margins.append(train[j] - np.delete(train, j).max())
        test = gr == r["group"]
        pred[test] = x[test, j]
    print("R1 folds", len(folds), f"2/4:L12OM, minimum margin {min(margins):.6f} pp")
    print(
        "R1 paired random.choices over ordered groups, group count, mean, lo, hi (pp)"
    )
    for name, where in [("all", k > 0), ("E0", pool == "E0"), ("E1", pool == "E1")] + [
        (s, st == s) for s in np.unique(st)
    ]:
        a = grouped(pred, where)
        rng = random.Random(SEED)
        ix = np.array([rng.choices(range(len(a)), k=len(a)) for _ in range(10000)])
        lo, hi = np.quantile(a[ix].mean(1), [0.025, 0.975])
        print(name, len(a), f"{a.mean():.6f} {lo:.6f} {hi:.6f}")
        if name == "all":
            assert (
                1.5873 < a.mean() < 2.1748
                and 0.2544 < lo < 0.7756
                and 3.047 < hi < 3.6723
            )
    for name, arr, where in [
        ("K1", rule, k == 1),
        ("K1-E0", rule, (k == 1) & (pool == "E0")),
        ("Q1", q[:, 0], k > 0),
        ("Q2", q[:, 1], k > 0),
        ("G120", g, pool == "E0"),
    ]:
        a = grouped(arr, where)
        print(name, f"group mean {a.mean():.6f}")
        if name == "G120":
            out = [a.mean(), *np.quantile(boot(a), [0.025, 0.975])]
            assert np.allclose(
                out, list(js(v3 / "primary.json")["pp"].values()), rtol=0, atol=1e-10
            )
            print("G120 95%", " ".join(f"{t:.6f}" for t in out[1:]))


if __name__ == "__main__":
    run(evaluate, __file__)
