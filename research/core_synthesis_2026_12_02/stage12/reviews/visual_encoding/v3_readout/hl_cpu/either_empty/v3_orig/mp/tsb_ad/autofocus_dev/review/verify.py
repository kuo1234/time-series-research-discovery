"""Audit three published ZIPs with Python 3.10+. No inference or metric evaluation."""
import argparse
import ast
import csv
import gzip
import hashlib
import io
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

V1 = "autofocus_dev_v1"
V2 = "autofocus_dev2_c309fbe4"
FILES = {
    V1: "b5736f43c64ab9a3968f7adfe46a711a5fdc3e883e580b998f455be4faaf4b51",
    V1 + "_curves": "17a221478a24d9b0b4608d28f837af9d12acece15350cc3836cdaf306a234fc7",
    V2: "9741f672194eb63c1ae31fbf1a02f682a09e6412e5f93c217e775a06e8566b19",
}
SEAL = "c309fbe4ae51ba69e85821fef769dc676f5cb549631e9b5cddb251f742ad730e"
T1, T2 = "b0_rescore_v1", "smooth_cap_v1"
B, S = (f"{V1}/{x}/tables/" for x in (T1, T2))
avg = statistics.mean


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(stream):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def manifest(z, prefix, name):
    raw = z.read(prefix + name)
    if name == "SEAL.sha256":
        check(hashlib.sha256(raw).hexdigest() == SEAL, "PR seal")
    rows = re.findall(r"^([a-f0-9]{64})  (.+)$", raw.decode(), re.M)
    paths = {prefix + p for _, p in rows}
    check(len(paths) == len(rows) > 0, "manifest paths")
    if name == "SHA256SUMS":
        check(paths == set(z.namelist()) - {prefix + name}, name)
    issues = {}
    for want, p in rows:
        if prefix + p not in z.NameToInfo:
            issues[p] = "absent"
        else:
            with z.open(prefix + p) as f:
                if digest(f) != want:
                    issues[p] = "digest differs"
    if name == "SHA256SUMS":
        check(not issues, issues)
    print(prefix + name, len(rows) - len(issues), "/", len(rows),
          [(Path(k).name, v) for k, v in issues.items()])
    return issues


def table(z, name):
    buf = z.read(name)
    if name.endswith(".gz"):
        buf = gzip.decompress(buf)
    return list(csv.DictReader(io.StringIO(buf.decode("utf-8-sig"))))


def index(rows, key):
    out = {r[key]: r for r in rows}
    check(len(rows) == len(out), "duplicate " + key)
    return out


def save(dest, name, rows):
    with (dest / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def curves(z, data, roster):
    # The 350 x 2 hashes are in V1. Inspect NPY headers only, never load objects.
    expected = set()
    arms = {T1: ["N0__none", "N2__none", "FIXED__Bi", "FIXED_P__Bi",
                 "RAW_x30__none", "RAW_x30__Bi", "B0__none", "B0__F", "B0__Bi"],
            T2: [f"{a}__{s}" for a in ("N0", "B0") for s in ("CAP240", "CAP60", "FIX240")]}
    for test, tags in arms.items():
        seals = json.loads(data.read(f"{V1}/{test}/SEAL_pred.json"))["files"]
        check(seals.keys() == roster.keys(), "prediction roster")
        names = {f"H__{a}.npy" for a in tags}
        names.update(f"S__{a}__{p}.npy" for a in tags for p in ("0.1", "0.01", "0.001"))
        for k, want in seals.items():
            path = f"{V1}_curves/{test}/{k}.npz"
            expected.add(path)
            buf = z.read(path)
            check(hashlib.sha256(buf).hexdigest() == want, path)
            with ZipFile(io.BytesIO(buf)) as npz:
                check(set(npz.namelist()) == names and len(names) == len(npz.namelist()), path)
                for name in names:
                    with npz.open(name) as f:
                        check(f.read(8) == b"\x93NUMPY\x01\x00", name)
                        n = int.from_bytes(f.read(2), "little")
                        header = ast.literal_eval(f.read(n).decode("ascii"))
                    dims = header["shape"]
                    if name.startswith("H"):
                        check(dims == (int(roster[k]["T"]),) and header["descr"] == "<f8", path)
                    else:
                        check(len(dims) == 2 and dims[1] == 3 and header["descr"] == "<i8", path)
                    check(npz.getinfo(name).file_size == 10 + n + 8 * math.prod(dims), path)
        print(test, len(seals), "sealed NPZs,", len(names), "arrays each")
    check(set(z.namelist()) == expected, "unexpected NPZ")


def official_history(z, d, out):
    roster = index(table(d, "run350/roster.csv"), "key")
    files = index(list(roster.values()), "file")
    check(set(roster) == {f"u{i:04d}" for i in range(1, 351)}, "U350")
    check(Counter(r["overlap"] for r in roster.values()) == {"0": 279, "1": 71}, "U279")
    short = {f for f, r in files.items() if int(r["T"]) < 2000}
    check(set(index(table(d, "run350/short.csv"), "file")) == short, "short LEN files")
    check({r["file"]: r["T"] for r in table(d, "run350/eva.csv")} ==
          {k: r["T"] for k, r in files.items()}, "Eva roster")
    lengths = [int(r["T"]) for r in files.values()]
    views = sum(1 + (t-w+h-1)//h for t in lengths for w, h in
                [(240, 60), (60, 60), (480, 120)] if w != 480 or t >= 2640)
    check(views == 754509, "expected TTA budget")
    print("Eva short", Counter(files[f]["ds"] for f in short), "U279 short",
          Counter(files[f]["ds"] for f in short if files[f]["overlap"] == "0"),
          "non-aligned tails", sum(t % 60 != 0 for t in lengths), "views", views)

    old = index(table(z, f"{V1}/{T1}/side/lb2.csv"), "file")
    source = {r["id"].split("::")[1] + ".csv": r["raw_sha256"]
              for r in table(z, f"{V1}/{T1}/s4.csv") if r["eva_member"] == "True"}
    check(files.keys() == source.keys() == old.keys(), "S4 file IDs")
    print("distinct S4 raw digests", len(set(source.values())),
          "old/new B0 |diff| > 1e-9, > 1e-3",
          [sum(abs(float(r["diff"])) > tol for r in old.values()) for tol in (1e-9, 1e-3)])
    t1 = table(z, B + "vus_per_file.csv.gz")
    t2 = index(table(z, S + "vus_per_file.csv"), "key")
    lookup = {(r["key"], r["arm"], r["direction"]): float(r["value"]) for r in t1}
    check(len(lookup) == len(t1) == 4550 and set(t2) == set(roster), "VUS keys")
    for r in t1:
        meta = roster[r["key"]]
        check(r["metric"] == "VUS-PR" and r["status"] == "OK" and
              r["group"] == meta["ds"] and r["overlap"] == meta["overlap"] and
              math.isfinite(float(r["value"])), r["key"])
    for k, meta in roster.items():
        r = t2[k]
        check((r["T"], r["group"], r["overlap"]) == (meta["T"], meta["ds"], meta["overlap"]), k)
        base = float(r["B0_NONE"])
        check(abs(base - float(meta["B0_sealed"])) < 1e-12 and
              abs(base - float(old[meta["file"]]["new"])) < 1e-12, k)
        for a in ("N0", "B0"):
            for direction, sm in [("Bi", "REL"), ("none", "NONE")]:
                check(abs(lookup[k, a, direction] - float(r[a+"_"+sm])) < 1e-12, k)
    pairs = [r for r in table(z, B + "paired.csv")
             if r["left"].startswith("B0 ") or (r["left"], r["right"]) in
             [("FIXED Bi", "N0 Bi"), ("FIXED_P Bi", "FIXED Bi"), ("RAW_x30 Bi", "FIXED_P Bi")]]
    save(out, "paired", pairs)
    save(out, "means", [r for r in table(z, B + "means.csv") if
                        r["metric"] in ("VUS-PR", "author_F1max", "match_F1max")])
    risk = table(z, B + "risk.csv")
    save(out, "risk", [r for r in risk if r["dataset"] == "ALL" and r["rule"] in ("0.1", "matched")])
    save(out, "risk_sources", [r for r in risk if r["dataset"] != "ALL" and r["scope"] == "U350"
                               and r["rule"] == "0.1" and r["direction"] in ("Bi", "none")
                               and r["arm"] in ("N0", "B0")])
    save(out, "by_source", [r for r in table(z, B + "by_dataset.csv") if
                            r["left"] == "B0 Bi" and r["right"] == "N0 Bi" and
                            (r["metric"] == "author_F1max" or r["weight"] == "equal_file")])
    means = {(r["scope"], r["arm"], r["smooth"]): r for r in table(z, S + "means.csv")}
    scores = {(r["scope"], r["arm"], r["smooth"], r["merged"], r["metric"]): r["value"]
              for r in table(z, S + "f1.csv")}
    rows = []
    for r in table(z, S + "risk.csv"):
        if r["alpha"] != "0.1":
            continue
        k = (r["scope"], r["arm"], r["smooth"], r["merged"])
        rows.append(dict(**means[k[:3]], merged=k[3], author_F1max=scores[k+("author_F1max",)],
                         match_F1max=scores[k+("match_F1max",)],
                         **{j: r[j] for j in ("FP", "FN", "outside", "covered", "peak", "alerts")}))
    save(out, "smooth", rows)
    save(out, "smooth_pairs", [r for r in table(z, S + "paired.csv") if r["left"].startswith("CAP240")])
    rows = table(z, S + "coverage.csv")
    for r in rows:
        r["above_shift"] = f"{int(r['covered']) - float(r['chance']):.3f}"
    save(out, "coverage", rows)
    return roster


def development(z, d, roster, out):
    for src, dst in [("dev2.csv", "dev2.csv"), ("out/finaldev.csv", "finaldev.csv"),
                     ("code2/readout.py", "code/readout.py")]:
        check(d.read(src) == d.read("run350/" + dst), src)
    old = index(table(z, V1 + "/dev/dev.csv"), "file")
    meta = index(table(d, "dev2.csv"), "file")
    scores = index(table(d, "out/finaldev.csv"), "")
    check(meta.keys() == scores.keys() and len(meta) == 108, "Dev V2")
    check(not (set(meta) & {r["file"] for r in roster.values()}), "Eva file name")
    ds = {f: f.split("_")[1] for f in meta}
    T = {f: int(r["T"]) for f, r in meta.items()}
    tun = [f for f in meta if meta[f]["part"] == "tun"]
    ext = [f for f in meta if meta[f]["part"] == "ext"]
    audit = table(d, "dev2_audit.csv")
    check(set(ext) == {r["file"] for r in audit if r["ds"] != "tun" and r["ok"] == "True"}, "ext")
    shared = {r["file"] for r in audit if r["ds"] == "tun" and float(r["share_eva"]) >= .05}
    check(len(tun) == 48 and len(ext) == 60 and len(shared) == 3, "part sizes")
    check(len(set(meta) - set(old)) == len(set(old) - set(meta)) == 10 and
          all("_UCR_" in f for f in set(meta) ^ set(old)), "roster replacement")
    print("Dev V1 <=16000", Counter(f.split("_")[1] for f in old if int(old[f]["T"]) <= 16000))
    expected = {f"out/ag/{w}/{f}.npz" for f in meta for w in (30, 60, 240, 480)
                if (w != 480 or T[f] >= 2640) and (w != 30 or T[f] < 2000)}
    actual = {k for k in d.namelist() if k.startswith("out/ag/") and k.endswith(".npz")}
    check(expected <= actual, "incomplete development maps")
    print("required maps", len(expected), "other maps", sorted(actual-expected))
    precision = [r for r in table(d, "out/precision63.csv") if r["k"] == "x30"]
    check(len(index(precision, "file")) == 63, "precision rows")
    for r in precision:
        for k, method in [("gpuM", "M2"), ("gpu", "B0")]:
            check(abs(float(r[k])-float(scores[r["file"]][method])) < 1e-12, "GPU link")
    err = [abs(float(r["cpuM"])-float(r["gpuM"])) for r in precision]
    print("precision63", *(avg(float(r[k]) for r in precision) for k in ("cpuM", "gpuM")),
          "MAE", avg(err), "max", max(err))
    for f in meta:
        if T[f] >= 2000:
            check(scores[f]["LEN"] == scores[f]["B0"], "LEN on long file")
    groups = {
        "Dev108": list(meta), "Tuning": tun,
        "Tuning_minus3_posthoc": [f for f in tun if f not in shared],
        "veto": [f for f in ext if ds[f] in {"UCR", "WSD"}],
        "nonYAHOO": [f for f in meta if ds[f] != "YAHOO"],
        "short": [f for f in meta if T[f] < 2000],
        "short_nonYAHOO": [f for f in meta if T[f] < 2000 and ds[f] != "YAHOO"],
        "ge2k": [f for f in meta if T[f] >= 2000],
        "2k_to16k": [f for f in meta if 2000 <= T[f] <= 16000],
        "gt16k_to90k": [f for f in meta if 16000 < T[f] <= 90000],
        "gt90k": [f for f in meta if T[f] > 90000],
    }
    groups.update({g: [f for f in meta if ds[f] == g] for g in sorted(set(ds.values()))})
    candidates = ["DEPTH", "SCHED", "SCHED+D", "M2", "M2+D"]
    rows = []
    for group, keys in groups.items():
        cells = defaultdict(list)
        for k in keys:
            cells[ds[k]].append(k)
        for arm in ["B0", *candidates, "M2=eq", "LEN"]:
            vals = {k: float(scores[k][arm]) for k in keys}
            check(all(0 <= v <= 1 for v in vals.values()), arm)
            diffs = {k: vals[k] - float(scores[k]["B0"]) for k in keys}
            rows.append(dict(group=group, n=len(keys), datasets=len(cells), arm=arm,
                             file_mean=f"{avg(vals.values()):.7f}",
                             vs_B0_pp=f"{100*avg(diffs.values()):.5f}",
                             vs_B0_ds_pp=f"{100*avg(avg(diffs[k] for k in c) for c in cells.values()):.5f}"))
    save(out, "dev", rows)
    comp = []
    for group, keys in groups.items():
        for a, b in [("M2", "B0"), ("M2", "M2=eq"), ("M2", "LEN"), ("co:JOINT", "co:ADD")]:
            delta = [float(scores[k][a])-float(scores[k][b]) for k in keys if scores[k][a] and scores[k][b]]
            if not delta:
                continue
            w, l = sum(x > .005 for x in delta), sum(x < -.005 for x in delta)
            comp.append(dict(group=group, left=a, right=b, n=len(delta),
                             delta_pp=f"{100*avg(delta):.5f}", win=w, within_half_pp=len(delta)-w-l, loss=l))
    save(out, "dev_pairs", comp)
    focus = index(table(d, "out/finaldev_focus.csv"), "")
    check(focus.keys() == meta.keys(), "focus files")
    rows = []
    for group in ("Dev108", "YAHOO", "short_nonYAHOO", "ge2k"):
        counts = Counter()
        for f in groups[group]:
            vals = {w: float(focus[f][w + ":x30"]) for w in ("60", "240", "480")
                    if w != "480" or T[f] >= 2640}
            winners = [w for w, v in vals.items() if v == max(vals.values())]
            counts[winners[0] if len(winners) == 1 else "tie"] += 1
        rows.append({"group": group, "n": len(groups[group]),
                     **{w: counts[w] for w in ("60", "240", "480", "tie")}})
    save(out, "focus_max", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = {name: args.archives / (name + ".zip") for name in FILES}
    for name, path in paths.items():
        with path.open("rb") as stream:
            check(digest(stream) == FILES[name], path)
        print(name, path.stat().st_size, "bytes OK")
    with ZipFile(paths[V1]) as z, ZipFile(paths[V2]) as d, ZipFile(paths[V1+"_curves"]) as c:
        for archive in (z, d, c):
            check(len(archive.namelist()) == len(set(archive.namelist())), "duplicate ZIP entry")
        manifest(z, V1 + "/", "SHA256SUMS")
        manifest(d, "", "SHA256SUMS")
        for test in (T1, T2):
            manifest(z, f"{V1}/{test}/", "RULES_SEALED.txt")
        manifest(d, "run350/", "SEAL.sha256")
        roster = official_history(z, d, args.out)
        development(z, d, roster, args.out)
        curves(c, z, roster)


if __name__ == "__main__":
    main()
