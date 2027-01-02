"""Reconcile the archived TSB-AD-U tables and bundles. No models or scoring.

Usage: python3 -B verify.py DIR_WITH_FOUR_PARTS DEV_V1_ZIP CLIP_ZIP OUTPUT_DIR
"""
import csv
import gzip
import hashlib
import io
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

if not __debug__:
    raise SystemExit("Run without -O so all checks are enabled.")
root, dev, clip, out = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
SEAL = "c309fbe4ae51ba69e85821fef769dc676f5cb549631e9b5cddb251f742ad730e"
PARTS = "1ebfcc1d2681fbd4c992e878c539a6520f62de3943d73caed8ab7e16416b9910"
V1 = "b5736f43c64ab9a3968f7adfe46a711a5fdc3e883e580b998f455be4faaf4b51"
MAIN = ["AF", "B0", "TTA", "AF_equal", "LEN"]


def sha(file):
    with file.open("rb") as stream:
        h = hashlib.sha256()
        for b in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(b)
        return h.hexdigest()


def manifest(blob):
    lines = [x.split(maxsplit=1) for x in blob.decode().splitlines()]
    hashes = {p: h for h, p in lines}
    assert len(hashes) == len(lines)
    return hashes


def read(blob):
    if blob.startswith(b"\x1f\x8b"):
        blob = gzip.decompress(blob)
    reader = csv.DictReader(io.StringIO(blob.decode("utf-8-sig")))
    assert len(set(reader.fieldnames)) == len(reader.fieldnames), reader.fieldnames
    return list(reader)


def index(rows, field):
    d = {a[field]: a for a in rows}
    assert len(d) == len(rows)
    return d


def save(name, header, rows):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        for row in rows:
            assert len(row) == len(header.split())
            writer.writerow([round(x, 9) if isinstance(x, float) else x for x in row])

def check_archive():
    sha_file = root / "eva350_SHA256SUMS"
    assert sha(sha_file) == PARTS
    archives = manifest(sha_file.read_bytes())
    assert len(archives) == 4
    hashes, layout, data = {}, {}, {}
    for name, digest in sorted(archives.items()):
        path = root / name
        assert sha(path) == digest
        with ZipFile(path) as z:
            m = "SHA256SUMS_" + path.stem[-2:]
            entries = manifest(z.read(m))
            assert set(entries) | {m} == set(z.namelist())
            assert len(z.namelist()) == len(entries) + 1
            assert not (hashes.keys() & entries.keys())
            hashes.update(entries)
            for file in entries:
                if file.startswith(("maps/", "tta/", "curves/")):
                    layout[file] = path
                else:
                    data[file] = z.read(file)
                    assert hashlib.sha256(data[file]).hexdigest() == hashes[file], file
        print("Verified ZIP digest", name)
    assert hashes["SEAL.sha256"] == SEAL
    seal = manifest(data["SEAL.sha256"])
    assert len(seal) == 16 and all(hashes[p] == h for p, h in seal.items())
    curves = {"curves/" + p: h for p, h in manifest(data["curves.sha256"]).items()}
    maps = manifest(data["maps.sha256"])
    assert len(curves) == 350 and len(maps) == 1392
    assert {p: hashes[p] for p in layout} == curves | maps
    log = data["run.log"].decode().splitlines()
    assert all(k + ": OK" in log[:16] for k in seal)
    mark = log.index("curves 350 " + hashes["curves.sha256"])
    assert log[mark + 1].startswith("files 350 max difference ")
    assert float(log[mark + 1].split()[-1]) <= 1e-9 and log[-1] == "DONE"
    logged = json.loads("\n".join(log[mark + 2:-1]))
    assert logged == {k: v for k, v in json.loads(data["result.json"]).items() if k != "by_dataset"}
    return data, hashes, layout


def check_bundles():
    coords, times = {}, defaultdict(list)
    for f, r in roster.items():
        t = int(r["T"])
        n = 0
        for w, step in [(240, 60), (60, 60), (480, 120), (30, 30), (240, 0)]:
            if (w == 480 and t < 2640) or (w == 30 and t >= 2000):
                continue
            folder = "maps" if step else "tta"
            st = (np.unique(np.r_[np.arange(0, t-w+1, step), t-w]) if step
                  else np.linspace(0, t-w, n, dtype=np.int64))
            if step and w != 30:
                n += len(st)
            assert st[0] == 0 and st[-1] == t-w and 0 < np.diff(st).min() <= np.diff(st).max() <= w
            coords[f"{folder}/{w}/{f}.npz"] = (t, w, step, st)
    expected = set(coords) | {"curves/" + f + ".npz" for f in roster}
    assert layout.keys() == expected
    seen = set()
    for line in data["run.log"].decode().splitlines():
        if " enc " not in line:
            continue
        w, f, t, n, _, enc, _, match = line.split()
        path = f"maps/{w}/{f}.npz"
        if path in seen:
            path = f"tta/{w}/{f}.npz"
        assert path not in seen and int(n) == len(coords[path][3]) and int(t) == coords[path][0]
        seen.add(path)
        times[path.rsplit("/", 1)[0]].append((int(n), float(enc), float(match)))
    assert seen == coords.keys()
    budget = [[key, len(rows), *[sum(q) for q in zip(*rows)]] for key, rows in sorted(times.items())]
    assert sum(x[2] for x in budget if x[0] not in ("maps/30", "tta/240")) == 754509
    assert sum(x[2] for x in budget if x[0] == "tta/240") == 754509
    keys = {"x30", "k1", "k3", "k10", "x30_r375", "k3_r375", "raw_r375", "rawk3_r375"}
    focus = index(read(data["focus.csv"]), "")
    assert focus.keys() == roster.keys()
    for part in sorted(set(layout.values())):
        with ZipFile(part) as z:
            for path in z.namelist():
                if path not in layout:
                    continue
                buf = z.read(path)
                assert hashlib.sha256(buf).hexdigest() == hashes[path], path
                with np.load(io.BytesIO(buf), allow_pickle=False) as a:
                    if path in coords:
                        t, w, step, starts = coords[path]
                        assert (int(a["T"]), int(a["w"]), int(a["step"])) == (t, w, step)
                        assert np.array_equal(a["st"], starts), path
                        assert set(a.files) == keys | {"T", "w", "st", "step"}
                        for name in keys:
                            v = a[name]
                            assert v.shape == (len(starts), 225) and np.isfinite(v).all()
                        continue
                    f = path.split("/")[-1][:-4]
                    t = int(roster[f]["T"])
                    scales = ([480] if t >= 2640 else []) + [240, 60]
                    views = scales + ([30] if t < 2000 else [])
                    arms = {f"W{w}_{stat}" for w in views for stat in ("x30", "k3")}
                    arms.update({"AF_r375", "AF_raw_r375", "B0_r375", "B0_raw_r375", *MAIN})
                    assert set(a.files) == arms | {"weights", "focus"}
                    for name in arms:
                        v = a[name]
                        assert v.shape == (t,) and np.isfinite(v).all()
                        assert v.dtype == (np.float64 if name in MAIN else np.float32)
                    assert np.array_equal(a["B0"].astype("f4"), a["W240_x30"])
                    if t >= 2000:
                        assert np.array_equal(a["LEN"], a["B0"])
                    else:
                        assert np.array_equal(a["LEN"].astype("f4"), a["W30_x30"])
                    fs = np.array([float(focus[f][f"W{w}_x30"]) for w in scales])
                    assert np.allclose(a["focus"], fs, rtol=0, atol=1e-12)
                    weights = fs ** 3
                    weights = weights / weights.sum() if weights.sum() else np.full(len(fs), 1/len(fs))
                    assert np.allclose(a["weights"], weights, rtol=0, atol=1e-12)
        print("Verified internal hashes and arrays", part.name)
    save("budget", "path files images log_enc_s log_match_s", budget)


data, hashes, layout = check_archive()
roster = index(read(data["roster.csv"]), "file")
assert len(roster) == 350 and len(index(roster.values(), "key")) == 350
assert Counter(r["overlap"] for r in roster.values()) == {"0": 279, "1": 71}
assert len({r["ds"] for r in roster.values()}) == 23
check_bundles()

def get_scores():
    official = index(read(data["scores_official.csv"]), "")
    fast = index(read(data["scores.csv"]), "file")
    windows = index(read(data["windows.csv"]), "file")
    assert roster.keys() == official.keys() == fast.keys() == windows.keys()
    worst = 0
    scores = {}
    for f, r in roster.items():
        t = int(r["T"])
        values = {}
        for k, v in fast[f].items():
            if k == "file":
                continue
            missing = (k.startswith("W30_") and t >= 2000) or (k.startswith("W480_") and t < 2640)
            assert bool(v) != missing
            if v:
                values[k] = float(v)
                assert math.isfinite(values[k])
        for k in MAIN:
            v = float(official[f][k])
            assert math.isfinite(v)
            worst = max(worst, abs(v - values[k]))
            values[k] = v
        assert abs(values["B0"] - values["W240_x30"]) < 1e-9
        assert abs(values["LEN"] - values["W30_x30" if t < 2000 else "B0"]) < 1e-9
        scores[f] = values
    assert worst <= 1e-9
    print("1,750 cells, max abs", worst)
    return scores, {f: int(windows[f]["w"]) for f in roster}


def add_history():
    assert sha(dev) == V1
    assert sha(clip) == "847af470bd15603a42bc8f587c27878a69827c02a8d255115afb2bd14505968e"
    folder = "autofocus_dev_v1/b0_rescore_v1/"
    with ZipFile(clip) as z:
        labels = index(read(z.read("u/roster.csv")), "key")
        receipts = index([r for r in read(z.read("receipts.csv")) if r["stage"] == "U"
                          and r["method"] == "N0" and r["direction"] == "F" and r["alpha"] == "0.1"], "key")
        events = defaultdict(list)
        for r in read(z.read("u/events.csv.gz")):
            if r["method"] == "N0" and r["direction"] == "F" and r["alpha"] == "0.1":
                events[r["key"]].append(int(r["width"]))
    assert labels.keys() == receipts.keys() == events.keys() == {r["key"] for r in roster.values()}
    raw = {}
    with ZipFile(dev) as z:
        for r in read(z.read(folder + "s4.csv")):
            if r["eva_member"] == "True":
                f = r["id"].split("::")[1] + ".csv"
                assert raw.setdefault(f, r["raw_sha256"]) == r["raw_sha256"]
                assert (r["T"], r["family"]) == (roster[f]["T"], roster[f]["ds"])
        assert raw.keys() == roster.keys()
        rows = read(z.read(folder + "tables/vus_per_file.csv.gz"))
        for f, meta in roster.items():
            key = meta["key"]
            info = labels[key]
            assert receipts[key]["input_sha256"] == raw[f]
            assert (info["T"], info["dataset"], info["frozen71"]) == (meta["T"], meta["ds"], meta["overlap"])
            assert int(info["w"]) == win[f] and int(info["n_positive"]) == sum(events[key])
            for a, k in (("N0", "N0"), ("B0", "B0_old")):
                records = read(z.read(folder + f"scores/{key}__{a}__none.csv.gz"))
                row, = [r for r in records if r["metric"] == "VUS-PR" and r["mode"] == "rank"]
                old, = [r for r in rows if r["key"] == key and r["arm"] == a and r["direction"] == "none"]
                assert row["status"] == old["status"] == "OK" and int(row["w"]) == win[f]
                assert (row["key"], row["arm"], row["direction"]) == (key, a, "none")
                assert (old["group"], old["overlap"]) == (meta["ds"], meta["overlap"])
                scores[f][k] = float(row["value"])
                assert abs(scores[f][k] - float(old["value"])) < 1e-12
            assert abs(scores[f]["B0_old"] - float(meta["B0_sealed"])) < 1e-12
    groups = defaultdict(list)
    for f, h in raw.items():
        groups[h].append(f)
    assert len(groups) == 335
    repeated = []
    for fs in groups.values():
        if len(fs) < 2:
            continue
        assert len({hashes["curves/" + f + ".npz"] for f in fs}) == 1
        for f in sorted(fs):
            key = roster[f]["key"]
            repeated.append([min(roster[q]["key"] for q in fs), key, roster[f]["ds"], len(fs),
                             win[f], sum(events[key]), scores[f]["AF"], scores[f]["B0"], scores[f]["N0"]])
    save("repeated", "first_key key source copies w historic_positive M2 B0 N0", repeated)
    print("350 matched historical keys and windows. NEK widths", events["u0158"], events["u0160"])
    return raw


scores, win = get_scores()
raw = add_history()

def subsets():
    def length(f):
        return int(roster[f]["T"])
    files = sorted(roster)
    return {
        "U350": files,
        "U279": [f for f in files if roster[f]["overlap"] == "0"],
        "nonYAHOO": [f for f in files if roster[f]["ds"] != "YAHOO"],
        "T<2000": [f for f in files if length(f) < 2000],
        "T>=2000": [f for f in files if length(f) >= 2000],
        "2000-16000": [f for f in files if 2000 <= length(f) <= 16000],
        "16000-90000": [f for f in files if 16000 < length(f) <= 90000],
        ">90000": [f for f in files if length(f) > 90000],
    }


def paired(fs, a, b):
    by_ds = defaultdict(list)
    by_raw = defaultdict(list)
    diff = []
    for f in fs:
        d = scores[f][a] - scores[f][b]
        diff.append(d)
        by_ds[roster[f]["ds"]].append(d)
        by_raw[raw[f]].append(d)
    dropped = [(100 * (sum(diff) - sum(ds)) / (len(fs) - len(ds)), name)
               for name, ds in by_ds.items() if len(ds) < len(fs)]
    loo, removed = min(dropped) if dropped else ("", "")
    wins = sum(x > .005 for x in diff)
    losses = sum(x < -.005 for x in diff)
    return [mean(scores[f][a] for f in fs), mean(scores[f][b] for f in fs),
            100 * mean(diff), wins, len(fs) - wins - losses, losses,
            100 * mean(mean(x) for x in by_ds.values()), sum(sum(x) > 0 for x in by_ds.values()),
            len(by_ds), loo, removed, 100 * mean(mean(x) for x in by_raw.values()), len(by_raw)]


def reconcile():
    result = json.loads(data["result.json"])
    assert result["missing"] == 0 and result["name"] == "M2"
    for arm, value in result["mean"].items():
        assert abs(mean(s[arm] for s in scores.values() if arm in s) - value) < 5.01e-7
    scopes = subsets()
    rows = []
    for label, pools in result["pairs"].items():
        a, b = label.split("-")
        assert pools.keys() == scopes.keys()
        for g, fs in scopes.items():
            q = pools[g]
            vals = paired(fs, a, b)
            assert q["n"] == len(fs) and (q["win"], q["loss"]) == (vals[3], vals[5])
            for k, i in [("diff", 2), ("dataset_equal", 6), ("loo_min", 9)]:
                assert abs(q[k] - vals[i]) < 1e-9, (label, g, k)
            assert q["lo"] <= q["hi"] and math.isfinite(q["lo"]) and math.isfinite(q["hi"])
            stable = vals[2] > 0 and q["lo"] > 0 and vals[9] > 0
            assert stable == q["stable"]
            rows.append([g, len(fs), a, b, *vals, q["lo"], q["hi"], stable])
    header = ("scope files left right mean_left mean_right delta_pp wins near losses source_equal_pp "
              "sources_up sources min_drop_pp dropped raw_equal_pp raw_groups")
    save("sealed", header + " lab_lo_pp lab_hi_pp stable", rows)
    primary = result["pairs"]["AF-B0"]
    assert all(primary[g]["stable"] for g in ("U350", "U279"))
    assert primary["U350"]["diff"] >= 2.5 and result["verdict"] == "PASS"
    assert all(result["pairs"]["AF-" + k]["U350"]["diff"] > 0 for k in ["TTA", "AF_equal", "LEN"])
    rows = []
    extra = [("AF", "N0"), ("B0", "N0"), ("B0_old", "N0"), ("AF", "B0_old"),
             ("B0", "B0_old"), ("AF_equal", "B0"), ("AF_equal", "TTA")]
    for g, fs in scopes.items():
        for a, b in extra:
            rows.append([g, len(fs), a, b, *paired(fs, a, b)])
    save("joined", header, rows)

    arms = ["AF", "B0", "TTA", "AF_equal", "LEN", "B0_old", "N0", "swap_mean", "rand_mean"]
    rows = []
    for name in sorted(result["by_dataset"]):
        fs = [f for f in roster if roster[f]["ds"] == name]
        summary = result["by_dataset"][name]
        assert len(fs) == summary["n"]
        means = {k: mean(scores[f][k] for f in fs) for k in arms}
        assert all(abs(100 * means[k] - summary[k]) <= .00500001 for k in MAIN)
        rows.append([name, len(fs), *means.values(), *[100 * (means["AF"] - means[k]) for k in arms[1:]]])
    assert len(rows) == 23
    save("sources", "source n " + " ".join(arms) + " " + " ".join("vs_" + k + "_pp" for k in arms[1:]), rows)
    save("keys", "key source T w overlap " + " ".join(arms),
         [[r["key"], r["ds"], r["T"], win[f], r["overlap"], *[scores[f][k] for k in arms]]
          for f, r in sorted(roster.items(), key=lambda kv: kv[1]["key"])])
    print("Reconciled both scopes, all subgroup tables and the frozen decision.")


reconcile()

def focus_summary():
    focus = index(read(data["focus.csv"]), "")
    cases, stats = [], []
    regions = {"T<2000": [], "2000<=T<2640": [], "T>=2640": [], "U350": []}
    for f, meta in sorted(roster.items()):
        t, row = int(meta["T"]), scores[f]
        views = ["W240", "W60"] + (["W480"] if t >= 2640 else [])
        single = {k: row[k + "_x30"] for k in views}
        level = {k: float(focus[f][k + "_x30"]) for k in views}
        winners = [k for k in views if level[k] == max(level.values())]
        top = winners[0] if len(winners) == 1 else "tie"
        best, worst = max(single.values()), min(single.values())
        good = int(best - single[top] <= .005) if top != "tie" else 0
        above, below = int(row["AF"] > best + .005), int(row["AF"] < worst - .005)
        region = "T<2000" if t < 2000 else "2000<=T<2640" if t < 2640 else "T>=2640"
        for group in ("U350", region):
            regions[group].append((f, top, good, above, below))
        cases.append([meta["key"], t, top, *level.values(), *([] if t >= 2640 else [""]),
                      *single.values(), *([] if t >= 2640 else [""]), row["AF_equal"], row["AF"]])
    for name, rows in regions.items():
        fs, tops, good, above, below = zip(*rows)
        stats.append([name, len(fs), *[tops.count(x) for x in ("W240", "W60", "W480", "tie")],
                      sum(good), sum(above), sum(below),
                      *[paired(fs, a, b)[2] for a, b in [("AF", "B0"), ("AF_equal", "B0"),
                                                        ("AF", "AF_equal"), ("AF", "TTA")]]])
    save("focus", "scope n F240 F60 F480 ties top_near_best above_all below_all "
         "M2_vs_B0_pp equal_vs_B0_pp M2_vs_equal_pp M2_vs_TTA_pp", stats)
    save("views", "key T largest_F F240 F60 F480 W240 W60 W480 equal M2", cases)


focus_summary()
