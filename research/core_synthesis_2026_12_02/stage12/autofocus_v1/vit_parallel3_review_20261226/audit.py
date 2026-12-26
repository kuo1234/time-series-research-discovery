"""Independent VP3 audit. Only data read from the pinned archive. No project imports."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

SHA = "3294bfd7d984c999aa57acb8d845e21915664ab7accca6a8ec7356a3a9a13f7e"
N = 10_000
if not __debug__:
    raise RuntimeError("Assertions required")


def load(name, **kwargs):
    member = name + ".csv"
    if member not in z.namelist():
        member += ".gz"
    with z.open(member) as f:
        return pd.read_csv(
            f, compression="gzip" if member.endswith("gz") else None, float_precision="round_trip", **kwargs
        )


def emit(name, data):
    pd.DataFrame(data).to_csv(dest / (name + ".csv"), index=False, float_format="%.11g")


def init():
    global ro, panels, rank, alarm, loc, ex, hits, sizes, hand
    with args.zip.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SHA
    assert Path(str(args.zip) + ".sha256").read_text().split()[0] == SHA
    manifest = dict(line.split()[::-1] for line in z.read("manifest.sha256").decode().splitlines())
    assert set(manifest) | {"manifest.sha256"} == set(z.namelist()) and len(z.namelist()) == 158
    for name, hashval in manifest.items():
        with z.open(name) as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == hashval
    freeze = json.loads(z.read("freeze.json"))
    assert manifest.items() >= freeze["files"].items()
    assert not freeze["train"] and not freeze["raw_detector"]
    ro = (
        load("roster")
        .set_index("key", verify_integrity=True)
        .join(load("stats/counts").drop(columns="split").set_index("key"), validate="1:1")
    )
    assert len(ro) == 3590 and ro.N.notna().all()
    old, new, clean = ro.scope.eq("old"), ro.scope.eq("extra"), ro.overlap.eq(0)
    panels = dict(
        U350=old,
        U279=old & clean,
        Minus3=old & ~ro.source.isin(["YAHOO", "WSD", "Exathlon"]),
        Other327=old & ~ro.source.isin(["Stock", "TAO", "TODS"]),
        New472=new,
        New248=new & clean,
        REST150=old & clean & (ro["T"] > 20000),
        Old129=old & clean & (ro["T"] <= 20000),
        NoYahoo=old & ro.source.ne("YAHOO"),
        Tuning48=ro.scope.eq("tune"),
    )
    for s in ["DEV3", "CHECK3", "SHIFT3"]:
        panels[s] = ro.split.eq(s)
    for s in ["4800_0", "4800_1", "30000_0"]:
        panels["STRESS3_" + s] = ro.variant.str.endswith("_" + s, na=False)
    panels = {p: ro.index[m] for p, m in panels.items()}
    rank = load("rank/rank")
    assert not rank.duplicated(["key", "arm", "smooth"]).any()
    assert rank.groupby("key").w.nunique().eq(1).all()
    good = rank.status == "OK"
    assert good.sum() == 227928 and rank.loc[good, "check"].max() <= 1e-9
    assert np.isfinite(rank.loc[good, "AP":"check"].values).all()
    assert np.allclose(rank.loc[good, "AP"], rank.loc[good, "AUC-PR"], rtol=0, atol=1e-12)
    assert rank.loc[~good, "VUS-PR"].isna().all()
    # Repeated digests must give identical native results, including both equal spans.
    assert len(rank[good].drop_duplicates(["key", "digest", *rank.loc[:, "AP":"check"].columns])) == (
        len(rank[good].drop_duplicates(["key", "digest"]))
    )
    b = rank[(rank["T"] // 100 <= 240) & (rank.smooth != "NONE")]
    assert b.groupby(["key", "arm"]).digest.nunique().eq(1).all()
    rank["VUS"] = rank["VUS-PR"].fillna(rank.fast250)  # PERM diagnostic only
    alarm = load("alarm/alarms", dtype={"alpha": str})
    loc = load("local/windows")
    assert (loc.K == loc[["short", "long", "normal", "repeat"]].sum(axis=1)).all()
    assert not loc.duplicated(["key", "curve", "sm", "budget", "arm"]).any()
    assert (loc.groupby(["key", "curve", "sm", "budget"])[["K", "width"]].nunique() == 1).all().all()
    loc["route"] = loc.curve + ":" + loc.arm
    ex = load("rank/exchange")
    hand = load("handoff/availability")
    events = load("alarm/events")
    sizes = {(v.key, v.eid): v.size_bin for v in events.itertuples()}
    hits = loc.set_index(["key", "curve", "sm", "budget", "arm"]).hit_ids.fillna("")
    print("native rows", rank.status.value_counts().to_dict(), "max check", rank.check.max(), flush=True)


def draw(idx):
    q = ro.loc[idx]
    syn = q.split.iloc[0] != "REAL"
    ids = q.block if syn else pd.Series(pd.factorize(q.source, sort=True)[0], index=idx)
    s = q.source.groupby(ids).agg(["first", "nunique", "size"])
    assert s["nunique"].eq(1).all()
    g = s["first"].to_numpy()
    labels = sorted(set(g))
    rng = np.random.Generator(np.random.PCG64(4218402))
    n = len(g)
    counts = np.zeros((N, n), np.int32)
    for pool in [np.where(g == u)[0] for u in labels] if syn else [np.arange(n)]:
        ix = rng.integers(0, len(pool), size=(N, len(pool))) + np.arange(N)[:, None] * len(pool)
        counts[:, pool] = np.bincount(ix.ravel(), minlength=ix.size).reshape(ix.shape)
    mat = np.vstack([np.ones(n), counts, np.not_equal.outer(labels, g)])
    return mat, ids, g, labels


def div(x, y):
    with np.errstate(divide="ignore", invalid="ignore"):
        return x / y


def ci(x):
    return np.quantile(x[1 : N + 1], [0.025, 0.975]) if np.isfinite(x).all() else [np.nan] * 2


def matrix(idx):
    m, ids, groups, labels = draw(idx)

    def sums(t):
        if isinstance(t, pd.Series):
            return m @ t.loc[idx].groupby(ids).sum().to_numpy(dtype=float)
        return m @ t.reindex(idx).groupby(ids).sum().to_numpy(dtype=float)

    return m, ids, groups, labels, sums


def alarm_scores(data, idx, mat, ids, g, labels):
    # Re-select alpha within each source in each replicate, including leave-one-out.
    cols = "TP FP FN TP11 FP11 FN11 wrong all_missed fragments".split()
    data = data[data.alpha.isin(["0.1", "0.01", "0.001"])]
    t = data.pivot(index="key", columns=["arm", "alpha"], values=cols).loc[idx]
    assert t.notna().all().all()
    names = sorted(data.arm.unique())
    cube = (
        t.groupby(ids)
        .sum()
        .reindex(columns=pd.MultiIndex.from_product([cols, names, ["0.1", "0.01", "0.001"]]))
        .values.reshape(len(g), len(cols), len(names), 3)
    )
    result = {}
    for start, typ in [(0, "author"), (3, "11")]:
        fixed = np.zeros((len(mat), len(names)))
        best = fixed.copy()

        def f(a):
            num = 2 * a[:, 0]
            return num / np.maximum(1, num + a[:, 1] + a[:, 2])

        if len(g) == len(labels):
            v = f(cube[:, start : start + 3])
            w = mat / mat.sum(axis=1, keepdims=True)
            fixed = w @ v[:, :, 0]
            best = w @ v.max(axis=2)
        else:
            active = np.zeros((len(mat), 1))
            for u in labels:
                mask = g == u
                weights = mat[:, mask]
                allcounts = weights @ cube[mask, start : start + 3].reshape(mask.sum(), -1)
                v = f(allcounts.reshape(len(mat), 3, len(names), 3))
                active += weights.sum(axis=1, keepdims=True) > 0
                fixed += v[:, :, 0]
                best += v.max(axis=2)
            fixed /= active
            best /= active
        result[typ + "_fixed"] = fixed
        result[typ + "_max"] = best
    for name, j, den in [
        ("empty_per_10k", 1, "T"),
        ("normal_rate", 6, "normal"),
        ("FN", 2, None),
        ("missed_files", 7, None),
        ("fragments", 8, None),
    ]:
        x = mat @ cube[:, j, :, 0]
        if den:
            x = x / (mat @ ro.loc[idx, den].groupby(ids).sum().values)[:, None]
            if den == "T":
                x *= 10000
        result[name] = x
    return {(metric, a): v[:, i] for metric, v in result.items() for i, a in enumerate(names)}


def rebuild():
    order = load("stats/bootstrap_order")
    raw = io.BytesIO(gzip.decompress(z.read("stats/weights.bin.gz")))
    paired = load("stats/paired")
    keys = ["panel", "family", "mode", "arm", "ref", "metric"]
    assert not paired.duplicated(keys).any() and len(paired) == 25971
    leave = load("stats/leave_one").pivot(index=keys, columns="dropped", values="delta")
    assert len(leave) == len(paired)
    rows = []
    for p, idx in panels.items():
        q = ro.loc[idx]
        m, ids, g, labels, sums = matrix(idx)
        k = order[order.panel == p]
        assert list(k.source) == list(g) and np.array_equal(k.files, ids.value_counts().sort_index())
        counts = m[1 : N + 1]
        assert hashlib.sha256(counts.astype("<i4").tobytes()).hexdigest() == k.draw_sha256.unique().item()
        assert counts.astype("u1").tobytes() == raw.read(counts.size)
        r = rank[rank.key.isin(idx)]
        a = alarm[alarm.key.isin(idx)]
        location_block = loc[loc.key.isin(idx)]
        maxerr = 0.0
        n = bad = 0
        for (fam, mode), spec in paired[paired.panel == p].groupby(["family", "mode"]):
            scores = {}
            if fam == "rank":
                for metric in spec.metric.unique():
                    wide = (
                        r[r.smooth == mode]
                        .pivot(index="key", columns="arm", values=metric)
                        .loc[idx]
                        .dropna(axis=1, how="all")
                    )
                    assert wide.notna().eq(wide.M2.notna(), axis=0).values.all()
                    y = sums(wide) / sums(wide.M2.notna())[:, None]
                    scores.update({(metric, arm): v for arm, v in zip(wide, y.T)})
            elif fam == "alarm":
                scores = alarm_scores(a[a.sm == mode], idx, m, ids, g, labels)
            else:
                sm, bd = mode.split("_")
                t = location_block[(location_block.sm == sm) & (location_block.budget == bd)]
                for metric in spec.metric.unique():
                    want = spec[spec.metric == metric]
                    routes = (
                        set(want.arm) | set(want.ref)
                        if fam == "local"
                        else {"M2:A", "M2:L1_SAFE", "R1:A", "R1:L1_SAFE"}
                    )
                    frame = t[t.route.isin(routes)]
                    wide = frame.pivot(index="key", columns="route", values=metric).loc[idx]
                    denom = {"pair": "pairs", "normal": "K", "repeat": "K", "window11": "N"}.get(
                        metric, metric
                    )
                    d = (
                        sums(frame.pivot(index="key", columns="route", values="K")[wide.columns])
                        if denom == "K"
                        else sums(q[denom])[:, None]
                    )
                    scores.update({(metric, arm): v for arm, v in zip(wide, div(sums(wide), d).T)})
                    if fam == "E":
                        for arm in ["M2", "R1"]:
                            scores[metric, arm + ":SAFE-A"] = (
                                scores[metric, arm + ":L1_SAFE"] - scores[metric, arm + ":A"]
                            )
            # Published rows specify contrast IDs only. Inputs come from file-level tables.
            lv = leave.reindex(index=pd.MultiIndex.from_frame(spec[keys]), columns=labels).values
            observed = spec[
                ["estimate", "reference", "delta", "lower", "upper", "leave_min", "leave_max"]
            ].values
            for j, c in enumerate(spec.itertuples()):
                u, v = scores[c.metric, c.arm], scores[c.metric, c.ref]
                d = u - v
                drops = d[N + 1 :]
                valid = np.isfinite(d[1 : N + 1]).sum()
                ok = len(labels) >= 2 and np.isfinite(d).all()
                lo, hi = ci(d) if ok else (np.nan, np.nan)
                worst = [min(drops), max(drops)] if ok else [np.nan] * 2
                expected = np.array([u[0], v[0], d[0], lo, hi, *worst])
                diff = np.r_[observed[j] - expected, lv[j] - drops]
                assert np.array_equal(np.isnan(observed[j]), np.isnan(expected)), c
                assert np.array_equal(np.isnan(lv[j]), np.isnan(drops)), c
                maxerr = max(maxerr, np.nanmax(np.abs(diff), initial=0.0))
                assert maxerr < 1e-9 and valid == c.valid, (c, expected, maxerr)
                sign = (
                    -1
                    if c.metric
                    in ("normal", "repeat", "empty_per_10k", "normal_rate", "FN", "missed_files", "fragments")
                    else 1
                )
                assert c.direction == sign
                stable = str(int(min(expected[2:] * sign) > 0)) if ok else "INSUFFICIENT"
                assert c.stable == stable, (c, stable)
                bad += not ok
                n += 1
        rows.append(
            dict(
                panel=p,
                files=len(idx),
                groups=len(labels),
                units=len(g),
                contrasts=n,
                drops=n * len(labels),
                insufficient=bad,
                max_abs_error=maxerr,
            )
        )
        print(rows[-1], flush=True)
    assert not raw.read() and sum(v["contrasts"] for v in rows) == len(paired)
    assert sum(v["drops"] for v in rows) == 320624
    emit("replay", rows)


def rank_review():
    raw = rank[rank.smooth == "NONE"]
    vs = raw.pivot(index="key", columns="arm", values="VUS-PR")
    seg = ex[ex.arm.isin(["M2", "W2_L4"])].pivot(index="key", columns=["arm", "budget"], values="segments")
    gate = seg.W2_L4 <= seg.M2
    for sm, r in rank.groupby("smooth"):
        dig = r.pivot(index="key", columns="arm", values="digest")
        assert dig.HARD.equals(dig.W2_L4.where(gate[1], dig.M2))
    risk = load("rank/risk")
    stats, changes, sources, guards, cases, ablations = [], [], [], [], [], []
    for p, idx in panels.items():
        q = ro.loc[idx]
        mat, ids, g, labels, sums = matrix(idx)
        valid = vs.loc[idx, "M2"].notna()
        den = sums(valid)
        rawgain = vs.loc[idx, "W2_L4"] - vs.loc[idx, "M2"]
        v = vs.loc[idx]
        ga = gate.loc[idx]
        for j in range(6):
            selected = ga[j]
            delta = rawgain.where(selected, 0)
            dist = sums(delta) / den
            changes.append(
                dict(
                    panel=p,
                    level=j,
                    use_W=int(selected.sum()),
                    valid_use=int((selected & valid).sum()),
                    flips=int((selected != ga[1]).sum()),
                    delta=dist[0],
                    lower=ci(dist)[0],
                    upper=ci(dist)[1],
                    leave_min=dist[N + 1 :].min(),
                    rejected_net=rawgain[~selected].sum(),
                )
            )
        for arm in ("R1", "HARD", "W2_L4", "UP4", "GEOM", "MASS", "NO12", "SHIFT"):
            d = v[arm] - v.M2
            total = d.sum()
            by = d.groupby(q.source).agg(["mean", "count", "sum"])
            pos = by["sum"].clip(lower=0).sum()
            for src, b in by.iterrows():
                mask = q.source.eq(src)
                x = d[mask]
                sources.append(
                    dict(
                        panel=p,
                        arm=arm,
                        source=src,
                        n=b["count"],
                        W_selected=(ga[1] & mask & valid).sum(),
                        wins=(x > 1e-12).sum(),
                        losses=(x < -1e-12).sum(),
                        avg=b["mean"],
                        net=b["sum"],
                        net_share=b["sum"] / total if abs(total) > 1e-12 else np.nan,
                        positive_share=max(0, b["sum"]) / pos if pos else np.nan,
                        rejected_W=rawgain[mask & ~ga[1]].sum(),
                    )
                )
            dist = sums(d) / den
            rec = dict(
                panel=p,
                arm=arm,
                mean=v[arm].mean(),
                delta=dist[0],
                lower=ci(dist)[0],
                upper=ci(dist)[1],
                leave_min=dist[N + 1 :].min(),
                equal_sources=by["mean"].mean(),
                positive=(by["sum"] > 1e-12).sum(),
                negative=(by["sum"] < -1e-12).sum(),
                wins=(d > 1e-12).sum(),
                losses=(d < -1e-12).sum(),
            )
            if q.split.iloc[0] == "REAL":
                equal = (mat @ by["mean"].values) / mat.sum(axis=1)
                rec["equal_lo"], rec["equal_hi"] = ci(equal)
                rec["drop2_min"] = min(
                    (total - by["sum"][[a, b]].sum()) / (valid.sum() - by["count"][[a, b]].sum())
                    for a, b in combinations(labels, 2)
                )
                # Exploratory sensitivity to finite source composition. No arm re-selection.
                if p in ("U350", "U279"):
                    jack = dist[N + 1 :]
                    se = np.std(jack) * np.sqrt(len(jack) - 1)
                    from scipy.stats import t

                    rec["jack_lo"] = dist[0] - se * t.ppf(0.975, len(jack) - 1)
                    rec["jack_hi"] = dist[0] + se * t.ppf(0.975, len(jack) - 1)
            stats.append(rec)
        for leg, base in [
            ("R1", "UP4"),
            ("R1", "MASS"),
            ("R1", "W2_L4"),
            ("GEOM", "UP4"),
            ("NO12", "UP4"),
            ("HARD", "W2_L4"),
            ("FIX4", "UP4"),
            ("PATCH4", "FIX4"),
            ("PATCH4", "L12"),
            ("CONTEXT", "UP4"),
            ("CONTEXT", "CTX_MASS"),
            ("CONTEXT", "CTX_SHIFT"),
            ("COND", "COND_SHUFFLE"),
            ("COND", "UP4"),
        ]:
            gain = v[leg] - v[base]
            dist = sums(gain) / den
            ablations.append(
                dict(
                    panel=p,
                    arm=leg,
                    base=base,
                    delta=dist[0],
                    lo=ci(dist)[0],
                    hi=ci(dist)[1],
                    worst=dist[N + 1 :].min(),
                    wins=(gain > 1e-12).sum(),
                    losses=(gain < -1e-12).sum(),
                )
            )
        rs = risk[risk.key.isin(idx)]
        for j, rj in rs.groupby("level"):
            guards.append(
                dict(
                    panel=p,
                    level=j,
                    removed=1 - rj.valid.sum() / rj.total.sum(),
                    no_update_change=(rj.valid == rj.total).sum(),
                    **rj[
                        [
                            "k",
                            "before",
                            "after",
                            "isolated",
                            "cut",
                            "singleton_cut",
                            "singleton_lost",
                            "long_retained",
                            "long_base",
                        ]
                    ]
                    .sum()
                    .to_dict(),
                )
            )
    for p, idx in [
        ("U350", panels["U350"]),
        ("OPPORTUNITY", ro.index[(ro.scope == "old") & (ro.source == "OPPORTUNITY")]),
        (
            "UCR_long",
            ro.index[(ro.scope == "extra") & (ro.source == "UCR") & (ro["T"] > 24000) & (ro.long > 0)],
        ),
        ("Exathlon", ro.index[(ro.scope == "old") & (ro.source == "Exathlon")]),
    ]:
        for (arm, j), t in ex[
            ex.key.isin(idx) & ex.arm.isin(["R1", "UP4", "MASS", "W2_L4", "HARD", "GEOM", "NO12", "M2"])
        ].groupby(["arm", "budget"]):
            rec = dict(
                group=p,
                files=len(idx),
                arm=arm,
                budget=j,
                **t[
                    [
                        "cap",
                        "swap",
                        "in_true",
                        "out_true",
                        "segments",
                        "lost_short",
                        "new_short",
                        "lost_long",
                        "new_long",
                        "lost_one",
                        "new_one",
                        "splits",
                    ]
                ]
                .sum()
                .to_dict(),
            )
            for col in ["gain_bins", "loss_bins"]:
                bins = np.zeros(42, dtype=int)
                for s in t[col].dropna():
                    for entry in s.split(";"):
                        b, n = map(int, entry.split(":"))
                        bins[b] += n
                assert bins.sum() == rec["swap"]
                rec[col + "_inner"] = bins[6:12].sum()
                rec[col + "_far"] = bins[30:36].sum()
                rec[col + "_far_isolated"] = bins[31:36:2].sum()
                rec[col + "_far_both"] = bins[34:36].sum()
            cases.append(rec)
    for name, values in [
        ("native", stats),
        ("sources", sources),
        ("hard_budget", changes),
        ("r1_risk", guards),
        ("exchanges", cases),
        ("mechanism", ablations),
    ]:
        emit(name, values)


CORE = ["U350", "U279", "Minus3", "Other327", "Old129", "REST150", "New472", "New248", "CHECK3", "SHIFT3"]


def events(s):
    return set(s.split(";")) if s else set()


def count_events(k, es):
    bins = Counter(sizes[k, e] for e in es)
    return np.array([len(es) - bins[3], bins[0], bins[3]])


def flow_review():
    recut = load("alarm/recut_events", keep_default_na=False).set_index(["key", "curve", "sm"])
    sets = {}
    for key, rec in recut.iterrows():
        c, pr = events(rec.C_eids), events(rec.P_eids)
        assert pr <= c
        sets[key] = (c, pr)
    main = loc[loc.budget.eq("K") & loc.sm.eq("Bi")]
    details, bysrc, decomp, random = [], [], [], []
    for p in CORE:
        idx = panels[p]
        q = ro.loc[idx]
        data = main[main.key.isin(idx)]
        mat, ids, g, labels, sums = matrix(idx)
        for arm, base in [
            ("L1_SAFE", "A"),
            ("L1_THIN", "A"),
            ("L1_ONE", "A"),
            ("L1_NO_D", "A"),
            ("L1_NO_Q", "A"),
            ("C", "A"),
            ("B_SAFE", "B"),
            ("B_LAST", "B"),
            ("D", "B"),
            ("L2_GUARD_LOCK2", "D"),
            ("L2_GUARD_LOCK2", "A"),
            ("GUARD_SAFE", "L2_GUARD_RAW"),
        ]:
            flow = Counter()
            for k in idx:
                x, y = [events(hits.at[(k, "M2", "Bi", "K", a)]) for a in [arm, base]]
                for tag, subset in [("lost", y - x), ("new", x - y)]:
                    flow.update(
                        dict(zip([tag + "_short", tag + "_one", tag + "_long"], count_events(k, subset)))
                    )
            details.append(dict(panel=p, arm=arm, ref=base, **flow))
        for prefix, control in [("RAND", "A"), ("L1_RAND", "L1_SAFE"), ("L2_RAND", "L2_GUARD_LOCK2")]:
            tr = data[data.curve.eq("M2")]
            for metric in ("short", "long", "normal", "one"):
                u = tr.pivot(index="key", columns="arm", values=metric)
                c = u[control].sum()
                v = u.filter(regex="^" + prefix + "[0-9]+$").sum()
                assert len(v) == 20
                random.append(
                    dict(
                        panel=p,
                        control=control,
                        metric=metric,
                        value=c,
                        mean=v.mean(),
                        low=v.min(),
                        high=v.max(),
                        at_least=(v >= c).sum(),
                    )
                )
        for sm in ("Bi", "CAP240"):
            for curve, arm in [("W2_L4", "D"), ("W2_L4", "B"), ("R1", "L1_SAFE"), ("R1", "A")]:
                rows = []
                for k in idx:
                    old, now = [events(hits.at[k, u, sm, "K", arm]) for u in ["M2", curve]]
                    c0, p0 = sets[k, "M2", sm]
                    c1, p1 = sets[k, curve, sm]
                    assert p0 <= old <= c0 and p1 <= now <= c1
                    cols = {}
                    for name, subset in [
                        ("new", now - old),
                        ("lost", old - now),
                        ("keep", old & now),
                        ("new_coverage", (now - old) - c0),
                        ("lost_coverage", (old - now) - c1),
                        ("new_primary", (now - old) & p1),
                        ("lost_primary", (old - now) & p0),
                        ("old_P", p0),
                        ("new_P", p1),
                        ("old_C", c0),
                        ("new_C", c1),
                    ]:
                        cols.update(
                            dict(
                                zip(
                                    [name + "_" + x for x in ["short", "one", "long"]],
                                    count_events(k, subset),
                                )
                            )
                        )
                    rows.append(cols)
                t = pd.DataFrame(rows, index=idx)
                terms = loc[loc.key.isin(idx) & loc.arm.eq(arm) & loc.sm.eq(sm) & loc.budget.eq("K")]
                vv = terms.set_index(["key", "curve"])
                x, y = (vv.xs(u, level="curve").loc[idx] for u in [curve, "M2"])
                for col in ["K", "width", "short", "one", "long", "pair", "normal", "repeat", "window11"]:
                    t[col] = x[col] - y[col]
                assert (t.short == t.new_short - t.lost_short).all()
                assert (t.long == t.new_long - t.lost_long).all()
                keys = dict(panel=p, sm=sm, curve=curve, arm=arm)
                rec = dict(**keys, **t.sum().to_dict())
                for col in ["short", "one", "long", "normal", "repeat", "pair"]:
                    if col in ["normal", "repeat"]:
                        d = div(sums(x[col]), sums(x.K)) - div(sums(y[col]), sums(y.K))
                    else:
                        d = div(sums(t[col]), sums(q["pairs" if col == "pair" else col]))
                    rec[col + "_delta"], rec[col + "_lo"], rec[col + "_hi"], rec[col + "_worst"] = (
                        d[0],
                        *ci(d),
                        min(d[N + 1 :]) if np.isfinite(d).all() else np.nan,
                    )
                decomp.append(rec)
                if sm == "Bi" and arm == "D":
                    for field, labels0 in [("source", q.source), ("K_delta", np.sign(t.K))]:
                        for label, u in t.groupby(labels0):
                            bysrc.append(
                                dict(panel=p, group=field, value=label, n=len(u), **u.sum().to_dict())
                            )
    for name, rows in [
        ("retention", details),
        ("recut", decomp),
        ("recut_split", bysrc),
        ("controls", random),
    ]:
        emit(name, rows)


def read_slots():
    # Filtering at stream level bounds memory. All slot identities checked by submitted verifier.
    stream = gzip.GzipFile(fileobj=z.open("local/slots.csv.gz"))
    rows = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8"))
    cols = [
        "key",
        "curve",
        "arm",
        "box",
        "order",
        "K",
        "before",
        "after",
        "shift",
        "width_bin",
        "in_window",
        "visible",
        "ready",
        "simulated",
    ]
    t = pd.DataFrame(
        (
            [r[c] for c in cols]
            for r in rows
            if r["sm"] == "Bi"
            and r["budget"] == "K"
            and r["arm"] in ("D", "C", "L1_SAFE", "B_SAFE", "GUARD_SAFE")
        ),
        columns=cols,
    )
    for col in ["order", "K", "shift", "width_bin", "in_window"]:
        t[col] = t[col].astype(int)
    return t


def thin(k, slots, limit, policy):
    """Fixed locations. Keep primaries, uniformly subsample tied slots in the cutoff tier.
    Return exact expectation and marginal extrema over tie-breaking, not deployable oracles.
    """
    tiers = defaultdict(list)
    for order, e in slots:
        tiers[order if policy == "prefix" else int(order > 0)].append(e)
    kept = []
    for j in sorted(tiers):
        if len(kept) + len(tiers[j]) <= limit:
            kept.extend(tiers[j])
        else:
            break
    pool = [] if len(kept) == len(slots) else tiers[j]
    n, b = len(pool), limit - len(kept)
    assert 0 <= b <= n and len(kept) >= len(tiers[0])
    fresh = Counter(e for e in pool if e != "NORMAL" and e not in kept)
    out = {}
    for kind, include in [("short", lambda x: x < 3), ("one", lambda x: x == 0), ("long", lambda x: x == 3)]:
        fixed = sum(e != "NORMAL" and include(sizes[k, e]) for e in set(kept))
        freq = sorted(t for e, t in fresh.items() if include(sizes[k, e]))
        # To minimize distinct hits, use free slots first then largest multiplicities.
        need = b - (n - sum(freq))
        worst = 0
        for f in reversed(freq):
            if need <= 0:
                break
            worst += 1
            need -= f
        out[kind + "_min"] = fixed + worst
        out[kind + "_max"] = fixed + min(b, len(freq))
        out[kind] = fixed + sum(1 - math.comb(n - f, b) / math.comb(n, b) for f in freq)
        assert out[kind + "_min"] - 1e-9 <= out[kind] <= out[kind + "_max"] + 1e-9
    out["normal"] = kept.count("NORMAL") + (pool.count("NORMAL") * b / n if n else 0)
    out["repeat"] = limit - out["normal"] - out["long"] - out["short"]
    return out


def quotas(t, arm):
    store = {
        (k, c): list(zip(u.order, u.after if arm == "D" else u.before))
        for (k, c), u in t[t.arm.eq("D") & t.curve.isin(["M2", "W2_L4"])].groupby(["key", "curve"])
    }
    quotas, split = [], []
    for policy in ["prefix", "extras"]:
        rows = {}
        for k in ro.index:
            a, b = [store.get((k, c), []) for c in ["M2", "W2_L4"]]
            cap = min(len(a), len(b))
            n0, n1 = (sum(j == 0 for j, e in v) for v in [a, b])
            r = dict(feasible=int(max(n0, n1) <= cap), M2=len(a), W=len(b), P0=n0, P1=n1)
            if r["feasible"]:
                r["cap"] = cap
                for c, slots in [("old", a), ("new", b)]:
                    r.update({c + "_" + name: x for name, x in thin(k, slots, cap, policy).items()})
            rows[k] = r
        table = pd.DataFrame.from_dict(rows, orient="index")
        for p in CORE:
            idx = panels[p]
            a = table.loc[idx]
            b = a[a.feasible.eq(1)]
            rec = dict(
                panel=p,
                policy=policy,
                files=len(idx),
                infeasible=len(a) - len(b),
                old_all=a.M2.sum(),
                new_all=a.W.sum(),
                old_parents=a.P0.sum(),
                new_parents=a.P1.sum(),
                **b.sum().drop("feasible").to_dict(),
            )
            # Conditional on the feasible subset. Do not silently replace missing cases with ties.
            if len(b) == len(idx):
                *_, sums = matrix(idx)
                for kind in ["short", "one", "long", "normal", "repeat"]:
                    den = b.cap if kind in ["normal", "repeat"] else ro.loc[idx, kind]
                    d = div(sums(b["new_" + kind] - b["old_" + kind]), sums(den))
                    rec[kind + "_lo"], rec[kind + "_hi"] = ci(d)
                    rec[kind + "_worst"] = min(d[N + 1 :]) if np.isfinite(d).all() else np.nan
            quotas.append(rec)
            if policy == "prefix":
                for src, u in b.groupby(ro.source):
                    split.append(dict(panel=p, source=src, n=len(u), **u.sum().to_dict()))
    emit("quota_" + arm, quotas)
    emit("quota_source_" + arm, split)


def moves(t):
    m = t[t.curve == "M2"]
    for arm, raw in [("L1_SAFE", "A"), ("B_SAFE", "B"), ("GUARD_SAFE", "L2_GUARD_RAW")]:
        a = m[m.arm == arm]
        for (k,), r in a.groupby(["key"]):
            assert set(r.before) - {"NORMAL"} == events(hits.at[k, "M2", "Bi", "K", raw])
            assert set(r.after) - {"NORMAL"} == events(hits.at[k, "M2", "Bi", "K", arm])
        hh = hand[hand.arm == arm].set_index("key")
        assert hh.H0_views.max() <= 64
        assert (hh.safe_short >= hh.H1_short).all() and (hh.long_kept == hh.H1_long).all()
        assert (hh.safe_short + hh.long_kept <= hh.max11).all()
        for k, r in a.groupby("key"):
            sim = set(r.simulated) - {"NORMAL"}
            h = hh.loc[k]
            assert (len(r), r.visible.astype(int).sum(), r.ready.astype(int).sum()) == (
                h.K,
                h.visible,
                h.ready,
            )
            assert np.array_equal(count_events(k, sim), [h.H2_short, h.H2_one, h.H2_long])
            assert count_events(k, set(r.before) - {"NORMAL"} - sim)[2] == h.lost_long
    choices = load("local/choices")
    choices = choices[(choices.sm == "Bi") & (choices.budget == "K")]
    loss = load("local/loss_bins")
    loss = loss[(loss.sm == "Bi") & (loss.budget == "K") & (loss.curve == "M2") & (loss.arm == "L1_SAFE")]
    a = m[m.arm == "L1_SAFE"]
    lost = loss.merge(a, on=["key", "curve", "arm", "box", "order", "shift", "width_bin"], validate="1:1")
    assert (lost.eid == lost.before).all()
    emit(
        "lost",
        lost.join(ro[["variant", "source", "block"]], on="key")[
            [
                "split",
                "variant",
                "source",
                "block",
                "order",
                "K",
                "shift",
                "width_bin",
                "left_bin",
                "right_bin",
                "seed_in_window",
                "in_window",
                "ready",
            ]
        ].sort_values(["split", "block"]),
    )
    a = a.set_index(["key", "box", "order"])
    c = m[m.arm == "C"].set_index(["key", "box", "order"]).loc[a.index]
    assert a.before.equals(c.before) and (a["shift"].eq(0) | a["shift"].eq(c["shift"])).all()
    info = a.reset_index()
    info["attempt"] = c["shift"].ne(0).values
    info["moved"] = info["shift"].ne(0)
    info["sim_change"] = info.before != info.simulated
    info["event_change"] = info.before != info.after
    info["is_last"] = info.order == info.K - 1
    info["L2"] = info["shift"].abs() == 2
    info["pre_long"] = [e != "NORMAL" and sizes[k, e] == 3 for k, e in zip(info.key, info.before)]
    info["exit_long"] = info.pre_long & info.event_change
    rows, abl, ctrl = [], [], []
    for p in CORE:
        idx = panels[p]
        sub = info[info.key.isin(idx)]
        for width, u in sub.groupby("width_bin"):
            rows.append(
                dict(
                    panel=p,
                    width_bin=width,
                    slots=len(u),
                    **u[["attempt", "moved", "event_change", "sim_change", "pre_long", "exit_long", "L2"]]
                    .sum()
                    .to_dict(),
                )
            )
        opts = (
            choices[choices.key.isin(idx)]
            .groupby("mode")[["comparisons", "alternative", "replacements", "misses"]]
            .sum()
        )
        for mode in ("GUARD", "NO_D", "NO12", "MIX", "REVERSE", "RAND"):
            u = opts.loc[opts.index.str.startswith(mode)]
            ctrl.append(dict(panel=p, mode=mode, reps=len(u), **u.mean().to_dict()))
        # Post-hoc exclusions for diagnosis, never used as confirmation.
        for label, inc in [
            ("all", sub.order > 0),
            ("last", sub.is_last),
            ("first", sub.order == 1),
            ("thin", sub.width_bin == 0),
            ("under240", sub.width_bin < 2),
            ("skip_bin2", sub.width_bin != 2),
        ]:
            trial = sub.assign(x=sub.after.where(inc, sub.before))
            row = Counter()
            for k, u in trial.groupby("key"):
                old = set(u.before) - {"NORMAL"}
                now = set(u.x) - {"NORMAL"}
                short, one, long = count_events(k, now)
                row.update(
                    dict(
                        moved=(inc.loc[u.index] & u.moved).sum(),
                        short=short,
                        one=one,
                        long=long,
                        lost=count_events(k, old - now)[2],
                        normal=u.x.eq("NORMAL").sum(),
                    )
                )
            abl.append(dict(panel=p, rule=label, **row))
    emit("moves", rows)
    emit("posthoc", abl)
    emit("l2_choices", ctrl)


def verify_gates():
    checked = {}
    paired = load("stats/paired").set_index(["panel", "family", "mode", "arm", "ref", "metric"])
    for panel in ("U350", "U279", "Minus3", "New248", "CHECK3", "SHIFT3"):

        def gate(test, key, ok):
            checked[panel, test, key] = int(ok)

        def ranks(mode="NONE", metric="VUS"):
            return paired.loc[(panel, "rank", mode, "R1", "M2", metric)]

        if panel == "U350":
            gate("primary", "stable_vs_M2", ranks().stable == "1")
        if panel == "U279":
            gate("transfer", "lower_positive", ranks().lower > 0)
        if panel in ("Minus3", "New248"):
            gate("transfer", "positive", ranks().delta > 0)
            continue
        idx = panels[panel]
        if panel in ("CHECK3", "SHIFT3"):
            gate("transfer", "stable_vs_M2", ranks().stable == "1")
        else:
            for mode, metric in [("NONE", "full"), ("NONE", "AP"), ("Bi", "VUS"), ("CAP240", "VUS")]:
                gate("transfer", mode + metric, ranks(mode, metric).delta >= 0)
            for arm, t in hand[hand.key.isin(idx)].groupby("arm"):
                gate("H", arm + "_room", t.max11.sum() > (t.H1_short + t.H1_long).sum())
            a = alarm[alarm.key.isin(idx) & alarm.arm.isin(["R1", "M2", "N0"])]
            by = a.groupby(["sm", "alpha", "arm"])[["Cs", "Cl", "Ps", "Pl"]].sum()
            for sm in ("Bi", "CAP240"):
                for ref in ("M2", "N0"):
                    for metric, x in (by.loc[sm, "K_" + ref, "R1"] - by.loc[sm, "0.1", ref]).items():
                        gate("alarm", sm + "_equal_" + ref + metric, x >= 0)
                    for metric in [
                        "author_max",
                        "author_fixed",
                        "11_fixed",
                        "11_max",
                        "empty_per_10k",
                        "normal_rate",
                        "FN",
                        "missed_files",
                    ]:
                        v = paired.loc[panel, "alarm", sm, "R1", ref, metric]
                        gate(
                            "alarm",
                            sm + ref + metric,
                            v.stable == "1"
                            if metric in ("author_max", "empty_per_10k", "normal_rate")
                            else v.delta * v.direction >= 0,
                        )
        m = loc[loc.key.isin(idx) & loc.curve.eq("M2")]
        t = (
            m[m.sm.eq("Bi") & m.budget.eq("K")]
            .groupby("arm")[["one", "pair", "window11", "normal", "long", "short"]]
            .sum()
        )
        for name in ["one", "pair", "window11", "normal"]:
            gate(
                "L1", name, (t.loc["L1_SAFE", name] - t.loc["A", name]) * (-1 if name == "normal" else 1) >= 0
            )
        lost = sum(
            count_events(
                k, events(hits.at[k, "M2", "Bi", "K", "A"]) - events(hits.at[k, "M2", "Bi", "K", "L1_SAFE"])
            )[2]
            for k in idx
        )
        gate("L1", "lost_long_zero", lost == 0)
        for mode in ["Bi_K", "Bi_K2", "CAP240_K", "CAP240_K2"]:
            v = paired.loc[panel, "local", mode, "M2:L1_SAFE", "M2:A", "short"]
            if mode == "Bi_K":
                gate("L1", "short_stable", v.stable == "1")
            else:
                gate("L1", mode + "_short", v.delta >= 0)
        for ref in ["C", "D"]:
            d = t.loc["L2_GUARD_LOCK2"] - t.loc[ref]
            gate("L2", "vs_" + ref + "_normal", d.normal < 0 if ref == "D" else d.normal <= 0)
            gate("L2", "vs_" + ref + "_short", d.short >= 0 if ref == "D" else d.short > 0)
        for name in ["long", "one", "pair"]:
            gate("L2", "vs_D_" + name, t.loc["L2_GUARD_LOCK2", name] >= t.loc["D", name])
    assert checked == load("stats/gates").set_index(["panel", "test", "condition"]).passed.to_dict()
    exported = paired.reset_index()
    exported = exported[
        (exported.arm.isin(["HARD", "W2_L4", "R1", "N0"]))
        & exported.panel.isin(CORE)
        & (exported.ref == "M2")
        & exported.family.eq("alarm")
    ]
    emit("alarms", exported)
    print("gates", len(checked), flush=True)


def check_grid():
    grid = load("alarm/grid")
    mats = np.array(
        [np.fromstring(x.replace(";", ","), dtype=int, sep=",") for x in grid.iloc[:, -1]]
    ).reshape(-1, 61, 3)
    ag = alarm.set_index(["key", "arm", "sm", "alpha"])[["FP", "wrong", "Cs"]]
    for j, alpha in enumerate(["0.1", "0.01", "0.001"]):
        keys = grid[["key", "arm", "sm"]].assign(alpha=alpha)
        assert np.array_equal(ag.reindex(pd.MultiIndex.from_frame(keys)), mats[:, j * 20, :])
    matched = load("alarm/matched_risk").set_index(["panel", "arm", "sm", "risk", "j_ref"])
    n = 0
    for p, idx in panels.items():
        groups = grid[grid.key.isin(idx)].groupby(["arm", "sm"]).groups
        for (a, sm), ix in groups.items():
            values = mats[ix].sum(axis=0)
            base = mats[groups["M2", sm]].sum(axis=0)
            for c in [0, 1]:
                for j in [0, 20, 40]:
                    n += 1
                    r = matched.loc[p, a, sm, c, j + 20]
                    cap = base[j, c]
                    assert r.limit == cap and r.base_short == base[j, 2]
                    ok = [(v[2], -v[c], step + 20) for step, v in enumerate(values) if v[c] <= cap]
                    if not ok:
                        assert r.status == "unreachable"
                    else:
                        sh, neg, num = max(ok)
                        assert (sh, -neg, num, cap + neg) == (r.short, r.value, r.j, r.gap)
                        assert r.status == ("matched" if 20 * (cap + neg) <= cap else "within_cap_only")
    print("risk grids", n, flush=True)
    assert n == len(matched)


def old_replay(path):
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == json.loads(z.read("freeze.json"))["vp2_sha256"]
    with ZipFile(path) as old:
        with old.open("rank/rank.csv.gz") as fh:
            prior = pd.read_csv(fh, compression="gzip", float_precision="round_trip")

    # Compare unordered joint vectors without linking or publishing private identifiers.
    def vectors(r):
        df = r[(r.split == "REAL") & r.smooth.ne("F") & r.arm.isin(["M2", "N0", "W2_L4", "UP4"])]
        v = df.pivot(index="key", columns=["arm", "smooth"], values=["T", "w", "VUS-PR", "AP", "full"])
        return v.sort_index(axis=1).sort_values(list(v.sort_index(axis=1).columns)).to_numpy()

    prev = vectors(prior.replace({"arm": {"W2_UP4": "UP4"}}))
    cur = vectors(rank)
    print("VP2 to VP3, joint file vectors", cur.shape, "max error", np.nanmax(abs(prev - cur)), flush=True)
    assert prev.shape == cur.shape == (870, 60) and np.allclose(prev, cur, rtol=0, atol=1e-9, equal_nan=True)


def inventory():
    registry = load("arm_registry")
    local = load("stats/local")
    observed = local.set_index(["panel", "curve", "sm", "budget", "arm"]).sort_index()
    assert len(observed) == 4656
    expected = {(v.mode, v.arm) for v in registry[registry.type.eq("local")].itertuples()}
    groups = ["curve", "sm", "budget", "arm"]
    assert len(expected) == 291 and loc.groupby(groups).size().eq(len(ro)).all()
    assert set(("/".join(k[:-1]), k[-1]) for k in loc.groupby(groups).groups) == expected
    arms = registry[registry.type.eq("rank")]
    assert len(arms) == 55
    for split, q in ro.groupby("split"):
        subset = rank[rank.split.eq(split)]
        required = set(arms[arms.scope.str.split("|", regex=False).apply(lambda s: split in s)].arm)
        for k, t in subset.groupby("key"):
            needed = required | ({"N0"} if q.at[k, "scope"] == "old" else set())
            assert set(t.arm) == needed and len(t) == sum(1 if a.startswith("PERM") else 3 for a in needed)
    summary = load("stats/sensitivity").set_index(["panel", "arm"])
    for p, idx in panels.items():
        sub = loc[loc.key.isin(idx)].groupby(groups)[observed.columns].sum().sort_index()
        pd.testing.assert_frame_equal(sub, observed.loc[p], check_dtype=False)
        v = rank[rank.key.isin(idx)].groupby(["arm", "smooth"])[["AP", "VUS", "full"]].mean()
        for sm in ("NONE", "Bi", "CAP240"):
            a = v.xs(sm, level="smooth")
            for col in ["AP", "VUS", "full"] if sm == "NONE" else ["VUS"]:
                reported = summary.loc[p].loc[a.index, sm if col == "VUS" else col]
                assert np.allclose(a[col], reported, rtol=0, atol=1e-9, equal_nan=True)
    print(
        "55 ranking IDs, 291 localization routes,",
        len(local),
        "local totals,",
        len(summary),
        "rank rows",
        flush=True,
    )


def probes():
    tests, swaps = [], []
    r = rank[rank.smooth == "NONE"].pivot(index="key", columns="arm", values="VUS-PR")
    e = ex[(ex.budget == 1) & (ex.arm.isin(["M2", "W2_L4"]))].pivot(
        index="key", columns="arm", values="segments"
    )
    for p in CORE:
        idx = panels[p]
        q = ro.loc[idx]
        if q.split.iloc[0] == "REAL":
            gain = r.loc[idx, "W2_L4"] - r.loc[idx, "M2"]
            passed = (e.W2_L4 <= e.M2).loc[idx]
            for grouped in [False, True]:
                rng = np.random.default_rng(1280421)
                sim = np.zeros(N)
                for _, u in q.groupby("source" if grouped else "split", sort=True):
                    k = int(passed.loc[u.index].sum())
                    scores = gain.loc[u.index].to_numpy()
                    if k:
                        vals = rng.permuted(np.tile(scores, (N, 1)), axis=1)
                        sim += vals[:, :k].sum(axis=1)
                sim /= len(idx)
                obs = gain[passed].sum() / len(idx)
                swaps.append(
                    dict(
                        panel=p,
                        within_source=grouped,
                        kept=passed.sum(),
                        hard=obs,
                        mean=sim.mean(),
                        sd=sim.std(),
                        lo=np.quantile(sim, 0.025),
                        hi=np.quantile(sim, 0.975),
                        at_least=(sim >= obs - 1e-14).sum(),
                    )
                )
        *_, sums = matrix(idx)
        sub = loc[loc.key.isin(idx) & loc.curve.eq("M2") & loc.sm.eq("Bi") & loc.budget.eq("K")]
        for cand, ref in [
            ("B_LAST", "B"),
            ("B_LAST", "A"),
            ("B_SAFE", "B"),
            ("L2_MIX_LOCK2", "D"),
            ("L2_NO12_LOCK2", "D"),
            ("FIX4_LOCK2", "D"),
            ("L4_12_LOCK2", "D"),
            ("L2_GUARD_LOCK2", "D"),
            ("D", "A"),
            ("D", "B"),
            ("B", "A"),
        ]:
            a, b = [sub[sub.arm == name].set_index("key").loc[idx] for name in [cand, ref]]
            assert (a.K == b.K).all()
            delta = div(sums(a.short - b.short), sums(q.short))
            rec = dict(
                panel=p,
                arm=cand,
                ref=ref,
                short_delta=delta[0],
                lo=ci(delta)[0],
                hi=ci(delta)[1],
                worst=delta[N + 1 :].min() if np.isfinite(delta).all() else np.nan,
                **(
                    a[["short", "one", "long", "pair", "normal", "repeat"]].sum()
                    - b[["short", "one", "long", "pair", "normal", "repeat"]].sum()
                ).to_dict(),
            )
            diff = [
                count_events(k, events(v) - events(u))
                for k, u, v in zip(idx, a.hit_ids.fillna(""), b.hit_ids.fillna(""))
            ]
            rec.update(dict(zip(["short_lost", "one_lost", "long_lost"], np.sum(diff, axis=0))))
            tests.append(rec)
    emit("hard_random", swaps)
    emit("alternatives", tests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("output", type=Path, help="new directory")
    parser.add_argument("--vp2", type=Path, help="optional pinned parallel-2 results ZIP")
    args = parser.parse_args()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.zip) as z:
        init()
        if args.vp2:
            old_replay(args.vp2)
        inventory()
        rebuild()
        verify_gates()
        check_grid()
        rank_review()
        flow_review()
        probes()
        t = read_slots()
        moves(t)
        for name in ("B", "D"):
            quotas(t, name)
    print("PASS")
