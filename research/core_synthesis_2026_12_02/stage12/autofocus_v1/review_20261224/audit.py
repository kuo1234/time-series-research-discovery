"""PR 128. Run with a directory containing the five public ZIPs (recursive).
No archive code is run. Requires pandas and numpy. Run with assertions on.
"""
import hashlib
import io
import json
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

SHA = {
    34: "b8c386ff29377f2cf2cae7a64c18c7c9d684504548806264e4debd8a897166cf",
    35: "ba81c8f7e0eb7a1cbfb134294879c61e78de6d07f2cd04f478d6082be38cf421",
    36: "d5f305abeb117a67909d2a78bbe395a2c55216d192be7dc86bcfa6f7786bd3ca",
    37: "7db31de0331487a115a484966ee2b5f29a97079db85566bfdb6fe36a39e3a68b",
    38: "bce7090cbfb8f9268c476c66b87c3fceae29b4795dbfbe91ac0d5bbd6d196371",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(n, root, chain):
    path, = root.rglob(f"m3_{n}.zip")
    assert digest(path.read_bytes()) == SHA[n]
    with zipfile.ZipFile(path) as z:
        for row in z.read("SHA256SUMS").decode().splitlines():
            h, member = row.split(maxsplit=1)
            assert digest(z.read(member)) == h
        ds = {s[:-4]: pd.read_csv(io.BytesIO(z.read(s))) for s in z.namelist() if s.endswith(".csv")}
        js = {s[:-5]: json.loads(z.read(s)) for s in z.namelist() if s.endswith(".json")}
        hashes = {s: digest(z.read(s)) for s in z.namelist()}
        for name, lock in js.items():
            if name.endswith("_lock"):
                assert lock["plan"] == hashes["PLAN.md"]
                for file, h in lock["code"].items():
                    assert h == hashes["code/" + file]
    pre, sc = js["pred"], js["scores"]
    chain[n] = hashes["pred.json"]
    assert pre["lock"] == hashes["pred_lock.json"] and sc["pred"] == chain[n]
    assert sc["lock"] == hashes["score2_lock.json" if n in (36, 38) else "score_lock.json"]
    assert pre["time"] < sc["time"] and len(pre["files"]) == 870
    assert set(ds["files"].key) == set(pre["files"])
    if n > 34:
        assert pre["parent"] == chain[37 if n == 38 else 34]
        if n == 36:
            assert pre["prior"] == chain[35]
        dec = js["decision"]
        assert dec["scores"] == hashes["scores.json"] and dec["lock"] == hashes["report2_lock.json" if n == 36 else "report_lock.json"]
        assert sc["table"] == hashes["files.csv"]
        ds["checks"] = dec["checks"]
        assert dec["passed"] == all(dec["checks"].values())
    for name, h in js.get("decision", sc)["tables"].items():
        assert hashes[name] == h
    return ds


def panels(t):
    ix = t.key.str[1:].astype(int)
    a, b = t[ix <= 350], t[ix.between(351, 822)]
    return dict(U350=a, New472=b, New248=b[b.overlap == 0],
                Other327=a[~a.source.isin(["Stock", "TAO", "TODS"])],
                U279=a[a.overlap == 0], Tuning48=t[ix > 822], Full822=t[ix <= 822],
                Full527=t[(ix <= 822) & (t.overlap == 0)], All870=t)


def interval(t, n, published):
    a = t.pivot(index=["source", "key"], columns="arm", values="metric")
    delta = a.MAIN - a.BASE
    groups = delta.groupby(level=0)
    total, size = groups.sum().values, groups.size().values
    k = len(size)
    rng = random.Random({35: 35035, 36: 35036, 37: 37037, 38: 38038}[n])
    ix = np.fromiter((rng.randrange(k) for _ in range(k*10000)), int).reshape(10000, k)
    lo, hi = np.quantile(total[ix].sum(1)/size[ix].sum(1), [.025, .975])
    values = [k, delta.mean(), lo, hi, (delta > 0).sum(), (delta < 0).sum()]
    assert np.allclose(values, published[["sources", "delta", "lo", "hi", "wins", "losses"]].values.astype(float),
                       rtol=0, atol=1e-10)
    leave = (total.sum() - total)/(len(delta) - size)
    print("source CI & wins/losses", np.round(values, 6), "LOSO", round(min(leave), 5), round(max(leave), 5))
    if n == 38:
        print("equal source mean", round(groups.mean().mean(), 5), groups.size().to_dict())
    return lo


def check_sections(n, ds):
    t = ds["files"]
    assert not t.duplicated(["key", "arm"] + (["stratum"] if n == 38 else [])).any()
    assert len(t) == 870 * {35: 11, 36: 11, 37: 12, 38: 30}[n]
    if n < 38:
        assert (t.groupby("key")[["top16", "sent", "q1"]].nunique() == 1).all().all()
        assert (t.q1 == 2*t.sent).all() and (t.sent <= 64).all()
    checks = {}
    for panel, u in panels(t).items():
        for st in (["ALL", "ISO", "NOTRIPLE"] if n == 38 else [""]):
            v = u[u.stratum == st].copy() if st else u.copy()
            v["metric"] = v.credit2 / (2*v.pairs.replace(0, np.nan)) if st else v.S1
            v["ratio"] = v.metric if st else v.S1/v.smiss.replace(0, np.nan)
            g = v.groupby("arm")
            a = g.sum(numeric_only=True)
            a["macro"] = g.ratio.mean().fillna(-1)
            r = ds["panels"]
            r = r[r.panel == panel]
            r = (r[r.stratum == st] if st else r).set_index("arm").sort_index()
            cols = a.columns.intersection(r.columns)
            assert np.allclose(a[cols], r[cols], atol=1e-10, rtol=0), (panel, st)
            m, b = a.loc["MAIN"], a.loc["BASE"]
            key = panel + "_" + (st + "_" if st else "")
            if panel in ["New248", "Other327"] and st in ("", "ALL"):
                checks[key + ("base" if st else "S1")] = m.macro > b.macro >= 0 if st else m.S1 > b.S1
            if panel not in ["U350", "New472"] or st == "NOTRIPLE":
                continue
            print(n, panel, st, "BASE MAIN", *(a.at[x, "macro" if st else "S1"] for x in ["BASE", "MAIN"]))
            ci = ds["bootstrap"]
            ci = ci[ci.panel == panel]
            if st:
                ci = ci[ci.stratum == st]
                assert ((v.mixed == 1) == v.metric.notna()).all()
                v = v[v.mixed == 1]
            lower = interval(v, n, ci.iloc[0])
            if st:
                tests = dict(files=m.mixed >= 10, sources=v.source.nunique() >= 2, chance=m.macro > .5,
                             base=m.macro > b.macro >= 0, shift=m.macro > a.at["SHIFT", "macro"] >= 0,
                             random=m.macro > a.at["RANDOM", "macro"] >= 0,
                             moreEmpty=m.flagEmpty > b.flagEmpty, fewerU=m.flagU < b.flagU)
                for col in ["lostS", "lostL", "lossS1", "lossL1"]:
                    tests[col] = m.flag > 0 and m[col] <= b[col]
                print("pooled", (a.credit2/(2*a.pairs)).loc[["BASE", "MAIN"]].round(4).to_dict())
            else:
                tests = {k: m[k] > b[k] for k in ["S", "S1", "macro"]}
                tests.update(random=m.S1 > a.loc[a.index.str.startswith("RAND"), "S1"].mean(), L1=m.L1 >= b.L1)
                if n != 36:
                    tests["shift"] = m.S1 > a.at["SHIFT", "S1"]
                if n in (35, 36):
                    tests.update(S2=m.S2 > b.S2, L=m.L >= b.L, empty=m["empty"] <= b["empty"])
                    for k in ["inS", "inL", "full"]:
                        tests[k] = m[k] >= b[k] if n == 35 else m[k] == b[k]
                    if n == 35:
                        tests["rank"] = m.S1 > a.at["QUOTA", "S1"]
                    else:
                        tests.update(native=m.nativeLost == 0, points=m.pointLost == 0)
                if n == 37:
                    tests.update(S2=m.S2 >= b.S2, Lloss=m.Lloss == 0, L2=m.L2 >= b.L2,
                                 empty=m["empty"] < b["empty"], pairs=m.pairs < b.pairs, Lfiles=m.L1lose == 0,
                                 parents=m.nativeLost == 0 and all(m[k] == b[k] for k in ["detailS", "detailL", "inS", "inL", "full"]))
                print("delta", (m-b)[["K", "empty", "full", "inS", "inL", "S", "L", "S1", "L1"]].to_dict())
            tests["lower"] = lower > 0
            checks.update({key + k: bool(value) for k, value in tests.items()})
    assert checks == ds["checks"], set(checks.items()) ^ set(ds["checks"].items())
    print(n, "confirmed", sum(checks.values()), "/", len(checks))


def extra(all_data):
    ds = all_data[34]
    for name, df, ref in (("files", ds["files"], "panels"), ("ceiling", ds["ceiling"], "bounds")):
        for panel, v in panels(df).items():
            r = ds[ref].set_index("panel")
            if panel not in r.index:
                continue
            sums = v.sum(numeric_only=True)
            assert (r.loc[panel, sums.index] == sums).all()
            if name == "ceiling" and panel in ("U350", "New472", "U279", "New248"):
                print(panel, sums[["actual","smissed","sobserved","sbestK","sbest16","soneobs","soneK","sone16"]].to_dict())
                by = v.groupby("source").sum(numeric_only=True)
                by["gap"] = by.soneK - by.soneobs
                print("leading sources", {k: by[k].nlargest(3).to_dict() for k in ["smissed", "sbest16", "gap"]})
    for n in [35, 36, 37]:
        t = all_data[n]["files"]
        b = t[t.arm == "BASE"].set_index("key")
        f = ds["files"].set_index("key")
        for a, k in zip(["S", "S1", "L", "L1", "K", "sent", "q1"], ["sadd", "sadd1", "ladd", "ladd1", "ext_ok", "sent", "q1"]):
            assert (b[a].sort_index() == f[k].sort_index()).all()
    t = all_data[38]["files"]
    v = t[t.stratum == "ALL"]
    x = v[v.arm == "BASE"].set_index("key")
    y = v[v.arm == "MAIN"].set_index("key").loc[x.index]
    h = ds["ceiling"].set_index("key").loc[x.index]
    assert (x.K == h.actual).all() and (x.S1 == h.soneobs).all()
    change = h.soneK - h.soneobs
    for label, ids in {
        "all": x.flag == 1, "empty+nonempty": (x["empty"] > 0) & (x["empty"] < x.K),
        "U+empty": x.mixed == 1,
        "headroom": (x.flag == 1) & (x["empty"] > 0) & (change > 0),
    }.items():
        print(label, int(ids.sum()), "potential", change[ids].sum(), "lost and gained empty flags",
              ((x.flagEmpty > y.flagEmpty) & ids).sum(), ((x.flagEmpty < y.flagEmpty) & ids).sum())
        for a in [x, y]:
            print(a.loc[ids, ["flagEmpty", "flagU", "lostS", "lossS1", "lostL", "lossL1"]].sum().to_list())
    print("37", all_data[37]["headroom"].groupby("group").gap.agg(["size", "sum"]))
    print("38", v.groupby("arm")[["flagEmpty", "flagU", "lostS", "lossS1", "lostL", "lossL1"]].sum())


    # One substitution, K >= 2, lowest M2 donor. With abstention the
    # maximum gain is 0/1 per file, by the augmenting-path argument in README.
    eligible = x.flag.eq(1)
    upper = eligible & change.gt(0) & x.lossS1.eq(0)
    for label, block in panels(x.reset_index()).items():
        k = block.key
        print("one swap", label, "all-K gap / improving files / empty donor / at risk",
              change.loc[k].sum(), upper.loc[k].sum(), (upper & x.flagEmpty.eq(1)).loc[k].sum(),
              x.lossS1.loc[k].sum(), x.loc[k][upper.loc[k]].source.value_counts().to_dict())
    for arm in ["BASE", "MAIN", "BLEND"]:
        q = v[v.arm == arm].set_index("key").loc[x.index]
        print(arm, "one swap", (eligible & change.gt(0) & q.lossS1.eq(0)).sum())
    print("M3-36 lost W60, peak, detail",
          all_data[36]["files"].query('arm == "MAIN"')[["lostS60", "lostL60", "peakLost", "detailLost"]].sum().to_list())


def verify_bound():
    # Exhaust all graphs of 4 cells x 3 events. Cell zero is the fixed
    # donor. Symmetry lets the first K cells stand for the old set.
    from itertools import product

    for masks in product(range(8), repeat=4):
        def rank(cells):
            used = {0}
            for i in cells:
                used |= {u | b for u in used for b in (1, 2, 4) if masks[i] & b and not u & b}
            return max(u.bit_count() for u in used)
        pool = rank(range(4))
        for k in (2, 3, 4):
            retained = list(range(1, k))
            old = rank(range(k))
            expected = int(min(k, pool) > old and rank(retained) == old)
            after = max([old] + [rank(retained + [i]) for i in range(k, 4)])
            assert after - old == expected
    print("one swap brute force: 12288 cases OK")


def history(root):
    candidates = list(root.rglob("m2_n0_cpu_v1.zip"))
    if not candidates:
        return
    path, = candidates
    assert digest(path.read_bytes()) == "35b5600118e16d45c065edee7ad1db31c488f40b22e8bac0fb86a2488c2fae7d"
    with zipfile.ZipFile(path) as z:
        data = pd.read_csv(z.open("direct_per_file.csv"))
    for t in [data, data[data.overlap == 0]]:
        a = t.pivot(index="key", columns=["method", "smooth"], values="vus")
        for s in ["NONE", "Bi", "CAP240"]:
            x, y = a["M2", s], a["N0", s]
            print(len(a), s, x.mean(), y.mean(), (x > y).sum(), (x < y).sum())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    verify_bound()
    chain = {}
    all_data = {n: load(n, Path(sys.argv[1]), chain) for n in SHA}
    for n in range(35, 39):
        check_sections(n, all_data[n])
    extra(all_data)
    history(Path(sys.argv[1]))
