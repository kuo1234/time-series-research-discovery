"""Check the archived ViT review inputs and reconcile reported tables. No scoring.

python3 -B verify.py /dir/with/records/and/dev2 /dir/with/dev1 evidence
"""
import csv
import hashlib
import io
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

if not __debug__:
    raise SystemExit("Run without -O to keep verification enabled.")
root, other, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
INDEX = "fd72cc14231cb3a51ce848926a09ea23284a8e629f12f75c2c1cf572beea63ae"
SEAL = "c309fbe4ae51ba69e85821fef769dc676f5cb549631e9b5cddb251f742ad730e"


def digest(stream):
    h = hashlib.sha256()
    for b in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(b)
    return h.hexdigest()


def save(name, columns, rows):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns.split())
        for row in rows:
            w.writerow([round(x, 8) if isinstance(x, float) else x for x in row])


def table(z, path):
    return list(csv.DictReader(io.StringIO(z.read(path).decode("utf-8-sig"))))


def keyed(rows, key="file"):
    d = {r[key]: r for r in rows}
    assert len(d) == len(rows)
    return d


def manifest(data):
    lines = [s.split(maxsplit=1) for s in data.decode().splitlines()]
    d = {path: sha for sha, path in lines}
    assert len(d) == len(lines)
    return d


def inputs():
    p = root / "vit_review_records.zip"
    with p.open("rb") as f:
        assert digest(f) == INDEX
    with ZipFile(p) as z:
        index = z.read("development.tsv").decode().splitlines()
        assert "7939914567" in z.read("comments.md").decode()
    paths, checks = {}, []
    for line in index:
        name, size, status, sha, _ = line.split("\t")
        path = next(d / name for d in [root, other] if (d / name).is_file())
        assert path.stat().st_size == int(size) and status == "uploaded"
        with path.open("rb") as f:
            assert "sha256:" + digest(f) == sha, name
        paths[path.stem] = path
        with ZipFile(path) as z:
            names = set(z.namelist())
            assert len(names) == len(z.namelist())
            sums = [k for k in names if k.endswith("SHA256SUMS")]
            count = 0
            if sums:
                k, = sums
                prefix = k[:-len("SHA256SUMS")]
                hashes = manifest(z.read(k))
                assert names == {prefix + s for s in hashes} | {k}, name
                for s, h in hashes.items():
                    with z.open(prefix + s) as f:
                        assert digest(f) == h, (name, s)
                count = len(hashes)
            checks.append([name, size, sha, count])
    assert len(paths) == len(checks) == 30
    save("packages", "zip bytes digest inner_sha256_entries", checks)
    return paths


def verify_seal(main, extra):
    data = main.read("run350/SEAL.sha256")
    assert hashlib.sha256(data).hexdigest() == SEAL
    items = manifest(data)
    assert len(items) == 16
    for name, sha in items.items():
        key = "run350/" + name
        src, = [z for z in [main, extra] if key in z.namelist()]
        assert hashlib.sha256(src.read(key)).hexdigest() == sha
    eva = keyed(table(main, "run350/roster.csv"))
    short = keyed(table(main, "run350/short.csv"))
    assert len(eva) == 350 and sum(r["overlap"] == "0" for r in eva.values()) == 279
    assert len(set(r["ds"] for r in eva.values())) == 23
    assert set(short) == {f for f in eva if int(eva[f]["T"]) < 2000}
    assert len(short) == 41 and sum(r["ds"] == "YAHOO" for r in short.values()) == 30
    assert sum(r["ds"] == "YAHOO" for r in eva.values()) == 30
    assert all(r["overlap"] == "1" for r in eva.values() if r["ds"] == "YAHOO")
    lengths = [int(r["T"]) for r in eva.values()]
    assert sum(t >= 2640 for t in lengths) == 301
    assert sum(windows(t, 240, 60) + windows(t, 60, 60)
               + (windows(t, 480, 120) if t >= 2640 else 0) for t in lengths) == 754509
    dev = keyed(table(main, "run350/dev2.csv"))
    assert len(dev) == 108
    assert [f.split("_id_")[0] for f in sorted(dev)[:3]] == ["003_NAB", "004_NAB", "007_NAB"]
    return dev


def windows(t, w, step):
    return 1 + (t - w + step - 1) // step


archives = inputs()
with ZipFile(archives["autofocus_dev2_c309fbe4"]) as base, \
        ZipFile(archives["autofocus_dev2_seal_supplement"]) as supplement:
    dev = verify_seal(base, supplement)
    final = keyed(table(base, "run350/finaldev.csv"), "")
    overlap = {r["file"] for r in table(base, "dev2_audit.csv")
               if r["file"] in dev and dev[r["file"]]["part"] == "tun"
               and float(r["share_eva"]) >= .05}
    assert len(overlap) == 3
print("Archive and seal checks passed.")

def source(f):
    return f.split("_")[1]


def totals(rows, fields):
    return [sum(int(r[k]) for r in rows) for k in fields.split()]


def arms(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"]].append(row)
    return {a: keyed(rr) for a, rr in groups.items()}


def npz(z, path):
    return np.load(io.BytesIO(z.read(path + ".npz")), allow_pickle=False)


def budgets():
    specs = [("01_batch", ""), ("02_depth", "depth/"), ("02_split", "split/")]
    specs += [(f"0{i}_curves", "curves/") for i in range(3, 9)]
    summary, coords, prev, ranks = [], {}, {}, {}
    for key, sub in specs:
        idx = key[:2]
        with ZipFile(archives["samebudget" + key]) as z:
            meta = keyed(table(z, sub + "meta.csv"))
            assert dev.keys() == meta.keys()
            assert totals(meta.values(), "images") == [50507]
            for f, row in meta.items():
                t, n = int(row["T"]), int(row["images"])
                assert t == int(dev[f]["T"]) and n == windows(t, 240, 60)
                assert ranks.setdefault(f, row["w"]) == row["w"]
                if key == "02_depth":
                    continue
                with npz(z, "same" + idx + "/" + f) as a:
                    assert int(a["T"]) == t
                    if key == "02_split":
                        counts = [len(a[w + "_st"]) for w in ("240", "120")]
                        assert counts == [int(row["240_images"]), int(row["120_images"])]
                        assert sum(counts) == n
                    else:
                        prefix = "240_" if idx == "03" else ""
                        st, ref = a[prefix + "st"], a[prefix + "ref"]
                        assert len(st) == n and st[0] == 0 and st[-1] == t - 240
                        prev_st, prev_ref = coords.setdefault(f, (st, ref))
                        assert np.array_equal(prev_st, st) and np.array_equal(prev_ref, ref)
                    if idx == "06":
                        prev[f] = [hashlib.sha256(a[k].tobytes()).digest()
                                   for k in ("B0", "local", "perm")]
                    if idx == "07":
                        assert prev[f] == [hashlib.sha256(a[k].tobytes()).digest()
                                           for k in ("B0", "local0", "perm0")]
            results = arms(table(z, sub + "results.csv"))
            assert all(d.keys() == dev.keys() for d in results.values())
            for r in table(z, sub + "paired.csv"):
                a, b = results[r["arm"]], results[r["ref"]]
                d = {f: 100 * (float(a[f]["vus"]) - float(b[f]["vus"])) for f in dev}
                eq = mean(mean(x for f, x in d.items() if source(f) == s)
                          for s in set(map(source, dev)))
                non_y = mean(x for f, x in d.items() if source(f) != "YAHOO")
                for value, name in [(eq, "equal_ds"), (non_y, "nonY"), (mean(d.values()), "delta")]:
                    assert abs(value - float(r[name])) < 1e-7, (key, r, name, value)
                summary.append([key, r["arm"], r["ref"], mean(float(s["vus"]) for s in a.values()),
                                mean(d.values()), float(r["lo"]), float(r["hi"]), eq, non_y,
                                mean(x for f, x in d.items() if source(f) != "UCR"),
                                mean(x for f, x in d.items() if f not in overlap),
                                mean(float(s["AP"]) for s in a.values()),
                                *totals(a.values(), "alarms FPpoints short long"),
                                *totals(b.values(), "alarms FPpoints short long")])
        print("Validated", key)
    names = "test arm ref vus delta_pp lo_pp hi_pp source_equal_pp nonY_pp nonUCR_pp drop3_pp AP"
    save("budgets", names + " runs fp_points short long ref_runs ref_fp_points ref_short ref_long", summary)


def target():
    with ZipFile(archives["complement02_dense_fixed"]) as z, \
            ZipFile(archives["complement02_target64"]) as q:
        dense = arms(table(z, "dense/results.csv"))
        b, m = dense["B0"], dense["M2"]
        events = table(q, "target/events.csv")
        cost = keyed(table(q, "target/cost.csv"))
        assert b.keys() == m.keys() == cost.keys() == dev.keys()
        parts = {g: keyed([r for r in events if r["method"] == "target" and r["group"] == g])
                 for g in ["one", "2-60", "long"]}
        data = {}
        for f, row in b.items():
            c, t = cost[f], int(row["T"])
            assert t == int(dev[f]["T"]) == int(m[f]["T"])
            for arm in ["B0", "M2"]:
                assert abs(float(dense[arm][f]["vus"]) - float(final[f][arm])) < 1e-9
            with npz(z, "fixed/" + f) as a, npz(q, "target/" + f) as p:
                rr = a["B0_0.01_runs"]
                orig, pred = p["original"], p["pred"]
                assert len(rr) == int(c["alarms"]) == len(pred) == int(row["alarms"])
                assert np.array_equal(orig, a["B0_0.01_original"])
                assert ((rr[:, 0] <= pred) & (pred < rr[:, 1])).all()
                assert ((rr[:, 0] <= orig) & (orig < rr[:, 1])).all()
                assert sum(rr[:, 1] - rr[:, 0]) == (t + 99) // 100
                tiles = np.minimum(np.arange(windows(t, 30, 30)) * 30, t - 30)
                refs = tiles[np.linspace(0, len(tiles)-1, min(64, len(tiles)), dtype=int)]
                mask = np.zeros(t, dtype=bool)
                for start, stop in rr:
                    mask[start:stop] = True
                cs = np.r_[0, mask.cumsum()]
                sel = tiles[cs[tiles+30] > cs[tiles]]
                assert np.array_equal(refs, p["ref"]) and np.array_equal(sel, p["st"])
                assert len(tiles) == int(c["full"]) == int(p["total"])
                assert len(sel) == int(c["queries"]) and len(refs) == int(c["refs"])
                assert len(np.union1d(refs, sel)) == int(c["encoded"]) == int(p["encoded"])
                moves = int(np.count_nonzero(pred != orig))
                both = len(np.intersect1d(sel, refs))
            n, old, new, gained, lost = totals([parts[g][f] for g in ("one", "2-60")],
                                               "n orig hits gained lost")
            assert n == int(row["n_short"]) == int(m[f]["n_short"])
            assert int(parts["one"][f]["n"]) == int(row["n_one"]) == int(m[f]["n_one"])
            assert int(parts["one"][f]["orig"]) == int(row["precise_one"])
            assert int(parts["long"][f]["n"]) == int(row["n_long"]) == int(m[f]["n_long"])
            assert int(parts["long"][f]["orig"]) == int(row["precise_long"])
            assert old == int(row["precise_short"]) and new == old + gained - lost
            assert new <= min(int(row["cover_short"]), len(rr))
            # Within each file and each disjoint width bin, unequal counts
            # force at least |difference| events to be exclusive to one arm.
            delta1 = int(parts["one"][f]["hits"]) - int(m[f]["precise_one"])
            delta2 = new - int(m[f]["precise_short"]) - delta1
            data[f] = dict(moves=moves, shared=both, hits=new, gains=gained, losses=lost,
                           target_min=max(delta1, 0) + max(delta2, 0),
                           m2_min=max(-delta1, 0) + max(-delta2, 0),
                           up=int(new > old), down=int(new < old), single=parts["one"][f]["hits"],
                           long=parts["long"][f]["hits"], cap=min(int(row["cover_short"]), len(rr)))
        groups = {
            "all": set(dev), "tuning": {f for f in dev if dev[f]["part"] == "tun"},
            "drop3": set(dev) - overlap,
            "nonY": {f for f in dev if source(f) != "YAHOO"},
            "nonY_WSD": {f for f in dev if source(f) not in ("YAHOO", "WSD")},
            "sparse": {f for f in dev if int(cost[f]["encoded"]) < int(cost[f]["full"])},
            "n_short>=100": {f for f in dev if int(b[f]["n_short"]) >= 100},
            "T<=60000": {f for f in dev if int(b[f]["T"]) <= 60000},
        }
        for name, k in [("extra", "tuning"), ("full", "sparse"), ("n_short<100", "n_short>=100")]:
            groups[name] = set(dev) - groups[k]
        groups.update({s: {f for f in dev if source(f) == s} for s in sorted(set(map(source, dev)))})
        assert groups["YAHOO"] <= groups["full"]
        assert groups["full"] == {f for f in dev if int(dev[f]["T"]) < 2000}
        rows = []
        fields = "alarms fp_points cover_short precise_short precise_one precise_long"
        for group, fs in groups.items():
            def agg(d, cols):
                return totals([d[f] for f in fs], cols)
            rows.append([group, len(fs), *agg(b, "n_one n_short n_long"), *agg(b, fields),
                         *agg(m, fields), *agg(data, "cap hits gains losses up down single long moves shared target_min m2_min"),
                         *agg(cost, "queries refs encoded full"),
                         *[mean(float(final[f][k]) for f in fs) for k in ["B0", "M2", "M2=eq", "LEN"]]])
        names = "subset files one short long " + " ".join(k + s for k in ("B0_", "M2_") for s in fields.split())
        save("localization", names + " B0_bound hits gains losses up down hit_one hit_long moved shared target_only_min M2_only_min"
             " queries refs encoded full B0 M2 M2_equal LEN", rows)


def controls():
    records = []
    for suffix in ["dense_fixed", "target64", "target16", "fixed60", "factor", "nested",
                   "visual", "phase", "fixed_depth"]:
        name = ("samebudget02_" if suffix == "fixed_depth" else "complement02_") + suffix
        with ZipFile(archives[name]) as z:
            path, = [k for k in z.namelist() if k.endswith("/events.csv")]
            data = table(z, path)
        groups = defaultdict(list)
        for r in data:
            if r["group"] in ("one", "2-60"):
                key = (r.get("base", "B0"), r.get("pct", "0.01"), r.get("arm", r.get("method")))
                groups[key].append(r)
        for (base_arm, pct, arm), rr in groups.items():
            n = len(set(r["file"] for r in rr))
            assert len(rr) == len({(r["file"], r["group"]) for r in rr}) == 2*n
            assert all(int(r["hits"]) - int(r["orig"]) == int(r["gained"]) - int(r["lost"]) for r in rr)
            records.append([suffix, base_arm, pct, arm, n, *totals(rr, "orig hits gained lost"),
                            *totals([r for r in rr if source(r["file"]) != "YAHOO"], "orig hits")])
    save("fixed", "test base pct arm n_files orig hits gains losses nonY_orig nonY_hits", records)

    rows = []
    for tag in ("sparse", "uniform"):
        with ZipFile(archives["complement02_" + tag]) as z:
            data = arms(table(z, tag + "/results.csv"))
        for key, rr in data.items():
            assert rr.keys() == dev.keys()
            rows.append([tag, key, mean(float(r["vus"]) for r in rr.values()),
                         *totals(rr.values(), "alarms fp_points precise_short precise_long")])
    with ZipFile(archives["phase60_batch"]) as z, ZipFile(archives["phase60_focus_check"]) as q:
        vals = keyed(table(z, "scores.csv"))
        diag = arms(table(z, "diagnostic.csv"))
        swap = keyed(table(q, "focus_check.csv"))
        assert vals.keys() == swap.keys() == dev.keys()
        for arm, rr in diag.items():
            assert rr.keys() == dev.keys()
            rows.append(["phase60", arm, mean(float(s[arm]) for s in vals.values()),
                         *totals(rr.values(), "alarms FPpoints short long")])
        for x, y in [("orig", "m2_p0"), ("both", "m2_mean")]:
            assert all(abs(float(swap[f][x]) - float(vals[f][y])) < 1e-9 for f in dev)
        for key in ["orig", "curve_only", "weights_only", "both"]:
            rows.append(["focus", key, mean(float(r[key]) for r in swap.values()), "", "", "", ""])
    save("zoom", "test arm vus alarms fp_points short long", rows)


budgets()
target()
controls()
print("Tables and coordinates reconciled.")
