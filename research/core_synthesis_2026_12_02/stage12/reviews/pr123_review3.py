"""Read-only artifact review, PR #123 45ec3ab. Python >=3.11, numpy, pandas.
Usage: python pr123_review3.py /path/to/stage12 [s12_period_point_scores.tar.zst]
Optional release replay requires zstd. No model, label store or project imports.
"""

import gzip, hashlib, io, json, subprocess, sys, tarfile
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd

root = Path(sys.argv[1])
X = root / "S12_X"
E = root / "S12_FUSE/E"
L = root / "S12_FUSE/L"
period = pd.read_csv(root / "S12_PERIOD/series.csv", float_precision="round_trip").set_index("id")
pilot = pd.read_csv(X / "A/series.csv", float_precision="round_trip").set_index("id")
pilot["num"] = [i.split("::")[1][:3] for i in pilot.index]
pilot = pilot[pilot.num != "134"]
excl = set(period.loc[pilot.index, "group_id"])
ed = pd.read_csv(E / "events.csv", dtype={"id": str}, float_precision="round_trip")
ls = pd.read_csv(
    L / "series.csv",
    dtype={"hits": str, "second": str},
    keep_default_na=False,
    float_precision="round_trip",
)
assert len(excl) == 9 and len(ls) == 4472 and len(ed) == 478


def ranks(m, first=0, k=None):
    blocked = np.zeros(len(m), bool)
    chosen = []
    for i in np.argsort(-m, kind="stable"):
        if blocked[i]:
            continue
        chosen.append(i * 60 + first)
        blocked[max(0, i - 1) : i + 2] = True
        if k and len(chosen) == k:
            break
    return np.asarray(chosen)


def pool(y):
    return np.lib.stride_tricks.sliding_window_view(y, 240)[::60].mean(axis=1)


def picks(y):
    m = pool(y)
    return ranks(m, k=(len(m) + 99) // 100)


def overlap(st, events):
    ev = np.array(events, dtype=int).reshape(-1, 2)
    return (st[:, None] < ev[:, 1]) & (st[:, None] + 240 > ev[:, 0])


def bs(d):
    d = np.array(d)
    g = np.random.default_rng(202712161000)
    trials = d[g.integers(len(d), size=(10000, len(d)))].mean(axis=1)
    return np.array([np.mean(d), *np.percentile(trials, [2.5, 97.5])])


def rob(x):
    a, b, c = np.nanquantile(x, [0.25, 0.5, 0.75])
    assert c > a
    return (x - b) / (c - a)


def ap(x, y):
    # Group ties before integrating step precision at each recall increase.
    ix = np.argsort(-x)
    ends = np.flatnonzero(np.r_[x[ix][1:] != x[ix][:-1], True])
    tps = np.cumsum(y[ix])[ends]
    return (np.diff(np.r_[0, tps]) * tps / (ends + 1)).sum() / tps[-1]


def cycles(sid, raw):
    """Separate the submitted computation from two constant-scale diagnostics."""
    num = pilot.at[sid, "num"]
    cut = int(pilot.at[sid, "train_end"])
    a, b, c = np.quantile(raw[:cut], [0.25, 0.5, 0.75])
    base = (raw - b) / (c - a)
    rows = ed.loc[ed.id == num].set_index(["region", "system"])
    with np.load(X / f"C/v2/artifacts/{num}.npz") as arc:
        for tag in ("a0", "sh"):
            edge = arc["e_" + tag]
            vals = arc["C1s_" + tag]
            for mode in ("C", "C_partial"):
                row = rows.loc[mode, "mean+" + tag]
                lo, hi = row.lo, row.hi
                assert np.array_equal(raw[lo:hi], arc["B0"])
                s = np.full(len(raw), np.nan)
                s[edge[0] : edge[-1]] = np.repeat(vals, np.diff(edge))
                if mode == "C":
                    s[edge[edge <= cut][-1] : cut] = np.nan
                pre = s[:cut][np.isfinite(s[:cut])]
                if len(pre):
                    low, med, high = np.quantile(pre, [0.25, 0.5, 0.75])
                    scale = high - low or pre.std() or 1.0
                    sec = (s - med) / scale
                else:
                    sec = s * np.nan
                first = cut + 60 * ((lo - cut + 59) // 60)
                for op, combine in [("mean", lambda x, y: (x + y) / 2), ("max", np.maximum)]:
                    rec = rows.loc[mode, op + "+" + tag]

                    def measure(other):
                        fused = np.where(np.isfinite(other), combine(base, other), base)
                        cs = np.r_[0.0, np.cumsum(fused[lo:hi])]
                        grid = np.arange(first, hi - 239, 60) - lo
                        means = (cs[grid + 240] - cs[grid]) / 240
                        starts = ranks(means, first, k=rec.K)
                        if other is sec:
                            alt = first + picks(fused[first:hi])
                            if set(alt) != set(starts):
                                print(
                                    "pool roundoff",
                                    num,
                                    mode,
                                    op,
                                    tag,
                                    "hits",
                                    int(overlap(starts, [(row.a, row.b)]).any()),
                                    int(overlap(alt, [(row.a, row.b)]).any()),
                                )
                        fp = int(
                            (
                                (fused[lo:hi] > np.quantile(fused[:cut], 0.99)) & (arc["y"][lo:hi] == 0)
                            ).sum()
                        )
                        hit = int(overlap(starts, [(row.a, row.b)]).any())
                        return " ".join(map(str, starts)), hit, fp

                    old = measure(sec)
                    assert old == (rec.selected, rec.hit, rec.fp), (
                        num,
                        mode,
                        tag,
                        op,
                        old,
                        rec.selected,
                    )
                    if len(pre) and np.ptp(pre) == 0:
                        print(
                            "constant",
                            num,
                            mode,
                            tag,
                            op,
                            "n,sd",
                            len(pre),
                            pre.std(),
                            "published/unit-scale/B0 (start,hit,fp)",
                            old,
                            measure(s - med),
                            measure(s * np.nan),
                        )


def replay(archive):
    with open(archive, "rb") as inp:
        assert (
            hashlib.file_digest(inp, "sha256").hexdigest()
            == "497a577105b91cb3eaceb43eba05e2f354629e118b930553fac8cdb07af7cca8"
        )
    lookup = {hashlib.sha256(s.encode()).hexdigest()[:24]: s for s in period.index}
    alerts = {
        sid: (ev, al["mean"])
        for sid, ev, al in map(json.loads, (X / "pooling/alerts.jsonl").read_text().splitlines())
    }
    assert len(lookup) == len(alerts) == 559
    data = {s: {} for s in period.index}
    with subprocess.Popen(["zstd", "-dc", archive], stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for m in tar:
                p = Path(m.name)
                if p.suffix != ".npy":
                    continue
                sid = lookup[p.parent.name]
                x = np.load(io.BytesIO(tar.extractfile(m).read()), allow_pickle=False)
                if p.stem == "FIX240":
                    if sid in pilot.index:
                        cycles(sid, x.astype(float))
                    x = x[period.at[sid, "train_end"] :]
                    assert picks(x.astype(float)).tolist() == alerts[sid][1]
                data[sid][p.stem] = x
        proc.stdout.read()
    assert proc.returncode == 0 and sum(map(len, data.values())) == 2322
    print("C selections & p99 88/88, full length B0 559/559")
    rows = ls.set_index(["id", "system"])
    tail = Counter()

    aps = []
    for sid, r in period.iterrows():
        ev = alerts[sid][0]
        anom = np.zeros(int(r.test_points), bool)
        stop = len(anom) - int(r["T"]) % 60
        for u, v in ev:
            anom[u:v] = True
            for scope in ["all"] + (["main"] if r.group_id not in excl else []):
                tail[scope, "cross"] += int(v > stop)
                tail[scope, "unreachable"] += int(u >= stop // 60 * 60)
        d = data.pop(sid)
        z = {k: rob(x.astype(float)) for k, x in d.items() if len(x)}

        def bits(mat):
            return "".join(map(str, mat.any(axis=0).astype(int)))

        def verify(name, x, other=""):
            row = rows.loc[sid, name]
            st = picks(x[:stop])
            mat = overlap(st, ev)
            fp = (x > np.quantile(x, 0.99)) & ~anom
            got = (
                bits(mat),
                other,
                len(st),
                int((~mat.any(axis=1)).sum()),
                int(fp.sum()),
                int((fp & ~np.r_[False, fp[:-1]]).sum()),
            )
            assert got == (row.hits, row.second, row.k, row.false_windows, row.fp, row.runs), (
                sid,
                name,
                got,
                row.hits,
            )
            assert (
                row.normal == int((~anom).sum())
                and row.group == r.group_id
                and row.E == int(r.group_id in excl)
            )
            if ev:
                aps.append((abs(ap(x, anom) - float(row["AUC-PR"])), sid, name))

        for base in ("FIX240", "FIX240-PREF"):
            x = z.get(base, z["FIX240"])
            verify(base, x)
            for arm in ("PER1", "PERk") if base == "FIX240" else ("PERk-PREF",):
                missing = (
                    "absent"
                    if arm not in d
                    else "empty"
                    if arm not in z
                    else "base_empty"
                    if base not in z
                    else "ok"
                )
                assert all(
                    rows.loc[(sid, arm + "/" + op), "missing"] == missing for op in ("mean", "max")
                )
                other = np.where(np.isfinite(z[arm]), z[arm], x) if arm in z and base in z else x
                mark = bits(overlap(picks(other[:stop]), ev))
                verify(arm + "/mean", (x + other) / 2, mark)
                verify(arm + "/max", np.maximum(x, other), mark)
    print(
        "L verified 4472 rows",
        tail,
        "AP n/mismatch >1e-9/max",
        len(aps),
        sum(d[0] > 1e-9 for d in aps),
        max(aps),
    )


if len(sys.argv) > 2:
    replay(sys.argv[2])


def analyse_l():
    sets = json.loads((L / "bootstrap.json").read_text())
    events = {
        sid: ev for sid, ev, _ in map(json.loads, (X / "pooling/alerts.jsonl").read_text().splitlines())
    }
    for key, target in sets.items():
        scope, name = key.split("/", 1)
        df = ls[(ls.E == 0) | (scope == "all")]
        f = df[(df.system == name) & (df.hits != "")].set_index("id")
        b = df[df.system == ("FIX240-PREF" if "PREF" in name else "FIX240")].set_index("id").loc[f.index]
        assert (f.k == b.k).all()
        n = f.hits.str.len()
        delta = (f.hits.str.count("1") - b.hits.str.count("1")) / n
        g = delta.groupby(f.group).mean()
        assert np.allclose(bs(g), target, rtol=0, atol=1e-12)
        tally = Counter(
            x + z + y
            for i, xs in b.hits.items()
            for x, z, y in zip(xs, f.at[i, "second"], f.at[i, "hits"], strict=True)
        )
        print(
            key,
            "B0-second-fused",
            dict(sorted(tally.items())),
            "group +/-/0",
            sum(g > 0),
            sum(g < 0),
            sum(g == 0),
        )
        if name != "PERk/mean":
            continue
        if scope == "all":
            yahoo = period.loc[pilot[pilot.num.isin(["797", "806"])].index, "group_id"]
            print("all minus two groups pp", bs(g.drop(yahoo)) * 100)
            continue
        for metric in ("AUC-PR", "VUS-PR"):
            md = f[metric].astype(float) - b[metric].astype(float)
            print(metric, "macro diff", bs(md.groupby(f.group).mean()), "mean by series", md.mean())
        losses = pd.Series(
            {i: sum(x + y == "10" for x, y in zip(b.at[i, "hits"], f.at[i, "hits"])) for i in f.index}
        )
        print("largest gain counts")
        counts = pd.Series(
            {i: sum(x + y == "01" for x, y in zip(b.at[i, "hits"], f.at[i, "hits"])) for i in f.index}
        )
        print(counts.groupby(f.group).sum().nlargest(4).to_dict())
        imax = counts.idxmax()
        print("largest net detail", imax, counts[imax], losses[imax], n[imax])
        fd = df[df.system == name].set_index("id")
        print("same width all rows", sum(period.loc[fd.index, "PERk"] == 240))
        reach = pd.Series(
            {
                i: sum(a < ((int(r.test_points) - int(r["T"]) % 60) // 60) * 60 for a, v in events[i])
                for i, r in period.loc[f.index].iterrows()
            }
        )
        print(
            "unreachable, series affected, series lost",
            sum(n - reach),
            sum(reach < n),
            sum(reach == 0),
            "reachable-only pp",
            100 * bs((delta * n / reach).groupby(f.group).mean().dropna()),
        )
        for kind, ix in [
            ("single", n == 1),
            ("multi", n > 1),
            ("ok", f.missing == "ok"),
            ("same-width", period.loc[f.index, "PERk"] == 240),
            ("changed-width", (period.loc[f.index, "PERk"] != 240) & (f.missing == "ok")),
        ]:
            print(
                kind,
                sum(ix),
                sum(counts[ix]),
                sum(counts[ix]) - round((delta[ix] * n[ix]).sum()),
                "macro pp",
                100 * delta[ix].groupby(f.group[ix]).mean().mean(),
            )
    print("CIs verified", len(sets))


def analyse_e():
    base = ed[ed.system == "B0"].set_index(["id", "region"])
    for r in ed.itertuples():
        st = np.fromstring(r.selected, sep=" ", dtype=int)
        assert r.N == max(0, (r.hi - 240 - r.cut) // 60 - (r.lo - r.cut + 59) // 60 + 1)
        assert len(st) == r.K == (r.N + 99) // 100 and (np.diff(sorted(st)) >= 120).all()
        assert (st >= r.lo).all() and (st + 240 <= r.hi).all() and ((st - r.cut) % 60 == 0).all()
        ov = overlap(st, [(r.a, r.b)])
        assert int(ov.any()) == r.hit and r.K - ov.sum() == r.normal_windows
        bh = base.at[(r.id, r.region), "hit"]
        assert r.status == [["仍漏", "補回"], ["流失", "保留"]][bh][r.hit]
        if not pd.isna(r.source):
            solo = ed[(ed.id == r.id) & (ed.region == r.region) & (ed.system == r.system.split("+")[1])]
            assert r.source == ["融合才中", "第二支單用已中"][int(solo.hit.iloc[0])]
    print("E selections, status and source", len(ed))
    for suffix in ("", "_partial"):
        ledger = pd.read_csv(E / f"ledger189{suffix}.csv", float_precision="round_trip")
        for (scope, name), block in ledger.groupby(["region", "system"]):
            rec = ed[(ed.id == "189") & (ed.region == scope) & (ed.system == name)].iloc[0]
            d = block.sort_values("start")
            assert len(d) == rec.N and np.all(np.diff(d.start) == 60)
            assert np.all(np.argsort(np.argsort(-d["mean"].to_numpy(), kind="stable")) + 1 == d.pre)
            chosen = ranks(d["mean"].to_numpy(), int(d.start.min()))
            post = {s: k + 1 for k, s in enumerate(chosen)}
            assert all(post.get(i, 0) == v for i, v in zip(d.start, d.post.fillna(0)))
            assert " ".join(map(str, chosen[: rec.K])) == rec.selected
            for i, j in zip(d.start, d.suppressed_by.fillna(-1)):
                if i not in post:
                    assert j == min((p for p in [i - 60, i + 60] if p in post), key=post.get)
            assert np.all(overlap(d.start.to_numpy(), [(rec.a, rec.b)]).ravel() == d.event)
        print("ledger", suffix, len(ledger))
        if not suffix:
            p = ledger[ledger.region == "main"].pivot(index="start", columns="system", values="mean")
            # Affine identity for removing IND and PERM, sensitivity only on #189.
            m = (4 * (p["F-IND"] + p["F-PERM"]) - 5 * p["F"]) / 3
            starts = ranks(m.to_numpy(), int(m.index.min()))
            v = overlap(starts, [(158250, 158251)]).ravel()
            print(
                "#189 paired removal reconstructed",
                np.flatnonzero(v)[0] + 1,
                starts[v][0],
                m[starts[v][0]],
                m[starts[24]],
            )
    main = ed[(ed.id != "134") & (ed.region == "main")].set_index(["id", "system"])
    b = main.xs("B0", level=1)
    for name in ["W6", "mean+W6", "max+W6", "mean+FIX", "F", "F-IND", "F-PERM"]:
        t = main.xs(name, level=1)
        assert t.K.sum() == 81
        print(
            name,
            "hits",
            list(t.index[t.hit == 1]),
            "delay within rescued",
            t.loc[(t.hit == 1) & (b.hit == 0), "delay"].to_dict(),
            "#189 post,margin",
            t.at["189", "post"],
            t.at["189", "best_mean"] - t.at["189", "kth"],
        )
        if name == "mean+W6":
            print("W6 missed", t.loc[["048", "797"], ["post", "K"]])
            for field in ("AP", "VUS"):
                d = t[field] - b[field]
                print(
                    name,
                    field,
                    d.mean(),
                    d.idxmax(),
                    d.max(),
                    d.sum(),
                    d.max() / d.sum(),
                    d.drop(d.idxmax()).mean(),
                )
        if name == "mean+FIX":
            for field in ["fp", "segments"]:
                d = t[field] - b[field]
                print(field, d.loc[["081", "189"]].sum(), d.sum())
    a = pd.read_csv(X / "A/a_events.csv")
    a = a[(a.arm == "A0") & a.id.isin(pilot.index)]
    for how in ["hit", "max_hit", "top_hit"]:
        print("A0", how, list(pilot.loc[a[a[how] == 1].id, "num"]))
    for r in a[(a.hit == 0) & (a.max_hit == 1)].itertuples():
        num = pilot.at[r.id, "num"]
        print(
            "A0 controls",
            num,
            "max/top relative, mean+W6 absolute start",
            r.max_selected,
            r.top_selected,
            main.loc[(num, "mean+W6"), "selected"],
        )
        assert (
            int(r.max_selected) + int(pilot.at[r.id, "train_end"])
            == int(r.top_selected) + int(pilot.at[r.id, "train_end"])
            == int(main.loc[(num, "mean+W6"), "selected"])
        )
    ind = main.xs("IND", level=1)
    perm = main.xs("PERM", level=1)
    for length in (1, 240):

        def coverage(q):
            return {
                (i, v)
                for i, st in q.selected.items()
                for t in map(int, st.split())
                for v in range(t, t + length)
            }

        x, y = coverage(ind), coverage(perm)
        print("IND/PERM Jaccard", length, len(x & y), len(x | y), len(x & y) / len(x | y))


analyse_l()
analyse_e()


def audit_b():
    folder = X / "B"
    data = pd.concat(
        [
            pd.read_csv(folder / f, dtype={"selected": str}, float_precision="round_trip")
            for f in ["b_events.csv", "fusion.csv"]
        ]
    )
    old = data.set_index(["id", "rep", "arm"])
    seq = pd.read_csv(X / "A/series.csv").set_index("id")
    index = json.loads((folder / "windows/index.json").read_text())
    seen = set()
    corr = {}
    shared = {
        ("W240", "B0"): "B0",
        ("C15", "B0"): "U",
        ("C15", "OM-IND"): "IND",
        ("C15", "OM-PERM"): "PERM",
        ("C15", "OM-FIX"): "FIX",
        ("W240-L6", "OM-PERM"): "W6",
        ("C15-L6", "OM-PERM"): "C6",
        ("C15", "A0+OM-FIX/mean"): "mean+FIX",
        ("C15", "A0+OM-FIX/max"): "max+FIX",
    }
    tab = ed[ed.region == "main"].set_index(["id", "system"])
    paired = 0
    for key, m in index.items():
        raw = gzip.decompress((folder / "windows" / (key + ".gz")).read_bytes())
        assert hashlib.sha256(raw).hexdigest() == m["sha256"]
        block = np.frombuffer(raw, dtype="<f8").reshape(len(m["arms"]), m["n"])
        num, rep = key.split("_", 1)
        sid = m["id"]
        a, b = seq.loc[sid, ["start", "end"]].astype(int) - m["cut"]
        for arm, score in zip(m["arms"], block):
            row = old.loc[sid, rep, arm]
            seen.add((sid, rep, arm))
            k = (len(score) + 99) // 100
            st = ranks(score)
            ov = (st < b) & (st + 240 > a)
            h = np.flatnonzero(ov)
            ath = int(h[0] + 1) if len(h) else -1
            assert ",".join(map(str, st[:k])) == row.selected
            assert (k, ath, int(ov[:k].any()), int((~ov[:k]).sum())) == (
                row.budget,
                row.ath,
                row.hit,
                row.false_alarms_in_budget,
            )
            if (rep, arm) in shared:
                e = tab.loc[num, shared[(rep, arm)]]
                assert (
                    " ".join(map(str, st[:k] + m["cut"])) == e.selected
                    and e.fp == row.t99_fp_points
                    and abs(e.VUS - row.VUS) < 1e-10
                )
                paired += 1
        if rep == "C15" and num != "134":
            x, y = [block[m["arms"].index(s)] for s in ("OM-IND", "OM-PERM")]
            corr[num] = np.corrcoef(x, y)[0, 1]
    assert len(seen) == len(old) == 2532
    print(
        "B files,rows,shared E rows",
        len(index),
        len(old),
        paired,
        "IND/PERM min median max #189",
        min(corr.values()),
        np.median(list(corr.values())),
        max(corr.values()),
        corr["189"],
    )
    a = pd.read_csv(X / "A/a_events.csv", dtype={"selected": str}, float_precision="round_trip")
    srel = a[a.arm == "W240_Srel"]
    assert len(srel) == 12
    for r in srel.itertuples():
        num = r.id.split("::")[1][:3]
        e = tab.loc[num, "Srel"]
        assert (
            " ".join(str(int(i) + e.cut) for i in r.selected.split(",")) == e.selected
            and e.fp == r.t99_fp_points
            and abs(e.VUS - r.VUS) < 1e-10
        )
    print("Srel crosschecks", len(srel))
    own = pd.read_csv(folder / "sensitivity.csv", dtype={"selected": str}, float_precision="round_trip")
    assert len(own) == 216
    for r in own.itertuples():
        num = r.id.split("::")[1][:3]
        assert r.shared == index[num + "_" + r.rep]["m0"]
        if r.arm == "SOFT0":
            ref = old.loc[r.id, r.rep, "B0"]
            assert (
                r.selected == ref.selected and r.hit == ref.hit and r.t99_fp_points == ref.t99_fp_points
            )
    for rep in ["W240", "W240-L12h", "W240-L6"]:
        for arm in ["B0", "OM-PERM"]:
            d = data[(data.rep == rep) & (data.arm == arm) & data.id.isin(pilot.index)]
            print(
                rep,
                arm,
                "hit",
                list(pilot.loc[d[d.hit == 1].id, "num"]),
                "AP VUS normal fp",
                d.AUC.mean(),
                d.VUS.mean(),
                d.t99_fp_points.sum(),
            )


def audit_fixture():
    path = X / "fixture/v3"
    pairs = pd.read_csv(path / "pairs.csv")
    look = pairs.set_index(["id", "policy", "arm"])
    total = 0
    for manifest in sorted((path / "scores").glob("*.json")):
        md = json.loads(manifest.read_text())
        cfg = manifest.stem
        p = md["p"]
        with open(manifest.with_suffix(".npz"), "rb") as h:
            assert hashlib.file_digest(h, "sha256").hexdigest() == md["sha"]
        with np.load(manifest.with_suffix(".npz")) as z:
            raw = {k: v[p:-p].astype(float) for k, v in z.items()}
        cases = md["cases"]
        ids = [u for u, c in cases.items() if c["role"] == "C"]
        assert len(ids) == 16
        scaled = {}
        for key in ["B0", "L6_perm", "L12_perm", "L6_fixed", "L12_fixed"]:
            q, med, t = np.percentile(np.concatenate([raw[u + "|" + key] for u in ids]), [25, 50, 75])
            scaled[key] = {
                u: (raw[u + "|" + key] - med) / (t - q) for u, c in cases.items() if c["role"] != "R"
            }
        for arm in pairs.arm.unique():
            scores = scaled["B0"]
            if arm != "B0":
                op, b = arm.split("_", 1)
                fn = {"avg": lambda x, y: (x + y) / 2, "max": np.maximum, "solo": lambda x, y: y}[op]
                scores = {u: fn(s, scaled[b][u]) for u, s in scores.items()}
            cal = np.stack([scores[u] for u in ids])
            cap = cal.size // 100
            limit = 8 * cal.size // 10000
            order = np.argsort(-cal.ravel(), kind="stable")[: cap + 1]
            values = cal.ravel()[order]
            # Count new episodes independently from the sorted positions in each prefix.
            encoded = (order // cal.shape[1]) * (cal.shape[1] + 20) + order % cal.shape[1]
            cut = values[-1]
            for n in np.flatnonzero(values[1:] != values[:-1]) + 1:
                if 1 + np.count_nonzero(np.diff(np.sort(encoded[:n])) > 9) > limit:
                    cut = values[n - 1]
                    break
            for u, c in cases.items():
                if c["kind"] != "swap":
                    continue
                _, a, b, _ = c["span"]

                def decision(v, policy):
                    y = scores[v]
                    if policy == "top1":
                        st = int(np.argmax(pool(y))) * 60 + p
                        return st < b and st + 240 > a, st
                    if policy == "equal":
                        w = len(y) // 100
                        st = int(np.clip(y.argmax() - w // 2, 0, len(y) - w)) + p
                        return st < b and st + w > a, st
                    alarm = np.flatnonzero(y > (cut if policy == "joint" else values[-1])) + p
                    return bool(((alarm >= a) & (alarm < b)).any()), int(alarm[0]) if len(alarm) else -1

                for how in ["top1", "equal", "joint", "p99"]:
                    row = look.loc[cfg + "_" + u, how, arm]
                    hit, start = decision(u, how)
                    jit = decision(c["base"], how)[0]
                    rot = decision(u.replace("_swap", "_rot"), how)[0]
                    assert (a, b, hit, jit, rot, hit and not (jit or rot)) == (
                        row.start,
                        row.end,
                        row.hit,
                        row.jitter,
                        row.rotation,
                        row.clean,
                    )
                    assert start == (-1 if pd.isna(row.selected_start) else row.selected_start)
                    total += 1
    assert total == len(look) == 3744
    print("fixture rows", total)
    for arm in ("avg_L6_perm", "avg_L12_perm", "avg_L6_fixed", "avg_L12_fixed"):
        d = pairs[(pairs.policy == "top1") & (pairs.arm == arm)]
        saved = d[d.vs_B0 == "saved"]
        print(
            arm,
            "hit/clean, saved/clean/rot/jit/solo",
            d.hit.sum(),
            d.clean.sum(),
            len(saved),
            saved.clean.sum(),
            saved.rotation.sum(),
            saved.jitter.sum(),
            saved.solo_hit.sum(),
        )
        if arm == "avg_L6_perm":
            print(pd.crosstab(d.id.str.slice(0, 10), d.vs_B0))
            print("clean saved per cell", saved.groupby(saved.id.str.slice(0, 10)).clean.sum().to_dict())


audit_b()
audit_fixture()
