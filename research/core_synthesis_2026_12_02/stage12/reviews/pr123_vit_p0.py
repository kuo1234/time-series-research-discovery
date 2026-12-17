"""Read-only visual P0 review. Rebuild from archived metric tables and Part E means.

Run with Python 3.10+ (standard library). No fitting, point labels or model access.
This describes exposed examples only. It does not pick arms or change Part V.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import struct
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

S12 = Path(__file__).resolve().parents[1]
OLD = S12.parents[1] / "independent_review_2026_11_14/eread/results/dev"
E = S12 / "S12_FUSE/E"
B = S12 / "S12_X/B"
ONLINE = S12 / "S12_PREFIX/online/cohort.csv"
IDS = "001 048 081 189 234 387 419 496 780 797 806".split()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def check(ok, context):
    if not ok:
        raise ValueError(context)


def historical():
    """Compare only visual arms at fixed OEWK, TOP25, MEAN. Never pool protocols."""
    arms = {f"{d}|OEWK|{scale}|TOP25|MEAN": f"{d}_{scale}"
            for d in ("B3", "B6RAW", "B6", "B9", "PENULT", "FINAL") for scale in ("P", "LMP")}
    arms["DUAL_MAX"] = "dual"
    table = defaultdict(dict)
    for suffix in ("", "_DUAL"):
        path = OLD / f"eread_per_series_arm_DEV{suffix}.csv"
        for r in rows(path):
            if r["arm"] not in arms or r["labeled"] != "True":
                continue
            key = (r["benchmark"], r["series"])
            arm = arms[r["arm"]]
            pair = tuple(float(r[m]) for m in ("VUS", "AP"))
            check(all(map(math.isfinite, pair)), key)
            if arm in table[key]:
                check(suffix and table[key][arm] == pair, (key, arm))
            table[key][arm] = pair
    benches = sorted({b for b, _ in table})
    check(len(benches) == 11 and len(table) == 245, "E-READ roster")
    check(all(set(v) == set(arms.values()) for v in table.values()), "unpaired rows")
    print("E-READ DEV | differences vs FINAL_LMP | series within benchmark, benchmarks equal")
    print("metric subset n B6_LMP FINAL_P B6_P dual interaction depth_win_LMP depth_win_P signs_flip")
    target = ["A3", "A4"]
    for j, metric in enumerate(("VUS", "AP")):
        out = {}
        for key, v in table.items():
            x = {k: y[j] - v["FINAL_LMP"][j] for k, y in v.items()}
            depth_l, depth_p = x["B6_LMP"], x["B6_P"] - x["FINAL_P"]
            out[key] = [depth_l, x["FINAL_P"], x["B6_P"], x["dual"], depth_p - depth_l,
                        depth_l > 0, depth_p > 0, depth_l * depth_p < 0]
        for name, names in [("ALL11", benches), ("TARGET", target),
                            ("GUARD", [b for b in benches if b not in target])] + [
                                (b, [b]) for b in benches]:
            data = {b: [z for k, z in out.items() if k[0] == b] for b in names}
            vals = [mean(mean(z[i] for z in zz) for zz in data.values()) for i in range(5)]
            counts = [sum(z[i] for zz in data.values() for z in zz) for i in range(5, 8)]
            print(metric, name, sum(map(len, data.values())),
                  *(f"{v:+.5f}" for v in vals), *counts)


    print("\nOEWK fixed | paired depth vs FINAL within the same scale | E-READ DEV")
    print("metric subset scale B3 B6RAW B6 B9 PENULT B6_minus_B6RAW")
    for j, metric in enumerate(("VUS", "AP")):
        for name, names in [("ALL11", benches), ("TARGET", target),
                            ("GUARD", [b for b in benches if b not in target])]:
            for scale in ("LMP", "P"):
                def delta(layer):
                    return mean(mean(v[f"{layer}_{scale}"][j] - v[f"FINAL_{scale}"][j]
                                     for (b, _), v in table.items() if b == grp) for grp in names)
                ds = [delta(d) for d in ("B3", "B6RAW", "B6", "B9", "PENULT")]
                print(metric, name, scale, *(f"{d:+.5f}" for d in ds + [ds[2]-ds[1]]))


def rank(values, row):
    """Absolute starts, tie by earliest, NMS <120, no replacement at fixed K."""
    cut, a, b, k = (int(row[key]) for key in ("cut", "a", "b", "K"))
    starts = list(range(cut, int(row["hi"]) - 239, 60))
    check(len(starts) == len(values) == int(row["N"]), "grid")
    check((len(starts)+99)//100 == k and all(map(math.isfinite, values)), "budget/finite")
    order = sorted(range(len(starts)), key=lambda i: -values[i])
    selected, blocked = [], set()
    for i in order:
        if i not in blocked:
            selected.append(i)
            blocked.update([i-1, i, i+1])
    overlaps = {i for i, s in enumerate(starts) if s < b and s+240 > a}
    first = next((i for i in selected if i in overlaps), None)
    pos = selected.index(first)+1 if first is not None else -1
    return [starts[i] for i in selected[:k]], pos, first, selected[k-1]


def inspect_e():
    manifest = json.loads((E / "archive.json").read_text())
    data = (E / "means.f64.gz").read_bytes()
    check(sha(data) == manifest["means_sha256"], "Part E means")
    raw = gzip.decompress(data)
    records = {}
    for m in manifest["records"]:
        if (m["region"] != "main" or m["id"] not in IDS
                or m["system"] not in ("B0", "W6", "mean+W6")):
            continue
        key = m["id"], m["system"]
        n, off = m["n"], m["offset"]
        payload = raw[off:off+8*n]
        check(sha(payload) == m["sha256"] and key not in records, key)
        records[key] = struct.unpack(f"<{n}d", payload)
    check(len(records) == len(IDS)*3, "Part E vectors")
    events = {}
    for r in rows(E / "events.csv"):
        key = r["id"], r["system"]
        if r["region"] != "main" or key not in records:
            continue
        chosen, post, _, _ = rank(records[key], r)
        check(key not in events and chosen == list(map(int, r["selected"].split())), key)
        check(post == int(r["post"] or -1) and int(r["hit"]) == (0 < post <= len(chosen)), key)
        events[key] = r
    check(set(events) == set(records), "incomplete E")
    pref = {(r["id"], r["branch"]): r for r in rows(E / "prefix.csv")
            if r["region"] == "main" and (r["id"], r["branch"]) in records}
    print("\nPart E | 11 selected events | fusion first post-NMS event minus Kth window, z units")
    print("id K post_B0 post_W6 post_mean event_start kth_start delta_B0 delta_W6 delta_mean")
    errors = []
    for sid in IDS:
        z = {}
        for arm in ("B0", "W6"):
            p = pref[sid, arm]
            check(p["reason"] == "iqr" and int(p["test_missing"]) == 0, (sid, arm))
            z[arm] = [(x-float(p["median"]))/float(p["scale"]) for x in records[sid, arm]]
        actual = records[sid, "mean+W6"]
        rebuilt = [(x+y)/2 for x, y in zip(z["B0"], z["W6"])]
        errors.append(max(abs(x-y) for x, y in zip(actual, rebuilt)))
        r = events[sid, "mean+W6"]
        selection, post, first, kth = rank(actual, r)
        check(rank(rebuilt, r) == (selection, post, first, kth), sid)
        check(first is not None, sid)
        print(sid, r["K"], events[sid, "B0"]["post"], events[sid, "W6"]["post"], post,
              int(r["cut"])+60*first, selection[-1],
              *(f"{x[first]-x[kth]:+.6f}" for x in (z["B0"], z["W6"], actual)))
    check(max(errors) < 1e-8, "score reconstruction")
    print("max absolute error of archived vs independently combined means", f"{max(errors):.3g}")
    return events


def factorial(events):
    cohort = {r["id"]: r for r in rows(ONLINE)}
    check(len(cohort) == 109 and {r["E"] for r in cohort.values()} == {"1"}, "E1")
    names = {r["id"].split("::")[1][:3]: r["id"] for r in rows(S12 / "S12_X/A/series.csv")
             if r["id"] in cohort and r["id"].split("::")[1][:3] in IDS}
    check(len(names) == 11 and len(set(cohort[s]["group"] for s in names.values())) == 9,
          "Part E identity")
    arms = {("W240", "B0"): "B0", ("W240-L12h", "B0"): "12h-U",
            ("W240-L6", "B0"): "6-U", ("W240-L12h", "OM-PERM"): "12h-P",
            ("W240-L6", "OM-PERM"): "6-P", ("W240-L12h", "OM-IND"): "12h-I",
            ("W240-L6", "OM-IND"): "6-I", ("W240", "OM-PERM"): "12-P"}
    tab = defaultdict(dict)
    index = json.loads((B / "windows/index.json").read_text())
    for r in rows(B / "b_events.csv"):
        key = r["rep"], r["arm"]
        sid = r["id"].split("::")[1][:3]
        if key not in arms or sid not in IDS:
            continue
        arm = arms[key]
        check(r["id"] == names[sid] and sid not in tab[arm], (sid, arm))
        rec = events[sid, "B0"]
        check((r["W"], r["S"], r["budget"], r["n_cand"]) ==
              ("240", "60", rec["K"], rec["N"]), (sid, arm))
        name = sid+"_"+r["rep"]
        idx = index[name]
        check(all(idx[k] == index[sid+"_W240"][k] for k in
                  ("id", "cut", "n", "starts_sha", "refs_sha")), name)
        block = gzip.decompress((B / "windows" / (name+".gz")).read_bytes())
        check(sha(block) == idx["sha256"], name)
        n = idx["n"]
        v = struct.unpack_from(f"<{n}d", block, 8*n*idx["arms"].index(r["arm"]))
        chosen, post, _, _ = rank(v, rec)
        check([int(t)+idx["cut"] for t in r["selected"].split(",")] == chosen, name)
        check(int(r["ath"]) == post and int(r["hit"]) == (0 < post <= len(chosen)), name)
        if arm in ("B0", "6-P"):
            other = events[sid, "B0" if arm == "B0" else "W6"]
            check(chosen == list(map(int, other["selected"].split())), name)
        tab[arm][sid] = r
    check(set(tab) == set(arms.values()) and all(sorted(d) == IDS for d in tab.values()), "pairs")
    print("\nPart B | U=unrestricted, P=OM-PERM, I=OM-IND | unweighted series means")
    print("arm K AP VUS hits rescued_vs_B0 lost_vs_B0")
    hits = {arm: {s for s, r in d.items() if r["hit"] == "1"} for arm, d in tab.items()}
    for arm in arms.values():
        data = tab[arm].values()
        h = hits[arm]
        print(arm, sum(int(r["budget"]) for r in data),
              *(f"{mean(float(r[k]) for r in data):.5f}" for k in ("AUC", "VUS")),
              len(h), ",".join(sorted(h-hits["B0"])) or "-", ",".join(sorted(hits["B0"]-h)) or "-")
    print("id K first post-NMS rank", *arms.values())
    for sid in IDS:
        print(sid, events[sid, "B0"]["K"], *(tab[a][sid]["ath"] for a in arms.values()))
    print("6-P only vs both controls", sorted(hits["6-P"]-hits["6-U"]-hits["12h-P"]))
    print("6-U and 12h-P agreement on rescues", sorted((hits["6-U"] & hits["12h-P"])-hits["B0"]))
    print("B0 max hits", sorted(s for s, r in tab["B0"].items() if r["max_hit"] == "1"))
    print("E1 selected 11 | gains in group-balanced recall vs B0 | leave-one-group-out range (pp)")
    groups = {sid: cohort[names[sid]]["group"] for sid in IDS}
    for arm in ("6-U", "12h-P", "6-P", "mean+W6"):
        found = (hits[arm] if arm in hits else
                 {s for s in IDS if events[s, arm]["hit"] == "1"})
        delta = {g: mean(int(s in found)-int(s in hits["B0"]) for s in IDS if groups[s] == g)
                 for g in sorted(set(groups.values()))}
        loo = [mean(x for k, x in delta.items() if k != g) for g in delta]
        print(arm, *(f"{100*d:+.3f}" for d in (mean(delta.values()), min(loo), max(loo))))
    print("E1 sizes | 9 layers, one readout, FP32, no headers or compression")
    lengths = [int(r["T"]) for r in cohort.values()]
    windows = sum(t//60-3 for t in lengths)
    queries = sum(max(0, (int(r["T"])//60*60-int(r["train_end"])-240)//60+1) for r in cohort.values())
    print("points, aligned encoder windows, evaluation windows", sum(lengths), windows, queries)
    print("bytes: full token, full point, evaluation mean",
          *(n*9*4 for n in (windows*225*896, sum(lengths), queries)))


def prefix_layout():
    """Metadata-only capacity check for research f3eb360f. No online scores."""
    data = list(rows(ONLINE))
    capacities = defaultdict(int)
    for row in data:
        n = max(0, (min(int(row["train_end"]), int(row["T"]))-240)//60 + 1)
        row["available"] = n
        capacities[row["group"]] = max(capacities[row["group"]], n)
    print("\nOnline E1 | max source capacities", sorted(capacities.values()))
    print("K self_short self_short_with_test_and_sufficient_outside_group")
    for k in (3, 16, 64, 256):
        short = [r for r in data if r["available"] < k]
        possible = [r for r in short if
                    60*((int(r["train_end"])+59)//60)+240 <= int(r["T"])
                    and any(c >= k for g, c in capacities.items() if g != r["group"])]
        print(k, len(short), len(possible))


def print_index():
    """Hashed keys for the offline grid only. Preserve the original roster order."""
    data = list(rows(ONLINE))
    check(len(data) == len({r["id"] for r in data}) == 109 and
          {r["E"] for r in data} == {"1"} and len({r["group"] for r in data}) == 9, "roster")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["series_sha256", "group", "T", "train_end", "n_encode", "n_eval", "K", "right"])
    for r in data:
        t, cut = int(r["T"]), int(r["train_end"])
        end = t//60*60
        n = max(0, (end-cut-240)//60+1)
        out.writerow([sha(r["id"].encode()), r["group"], t, cut, max(0, t//60-3), n,
                      (n+99)//100, end])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", action="store_true", help="emit only the E1 offline index CSV")
    if parser.parse_args().index:
        print_index()
        sys.exit(0)
    historical()
    factorial(inspect_e())
    prefix_layout()
    print("\nSHA256")
    for p in [OLD / f"eread_per_series_arm_DEV{s}.csv" for s in ("", "_DUAL")] + [
            ONLINE, S12/"S12_X/A/series.csv", E/"archive.json", E/"means.f64.gz", E/"events.csv", E/"prefix.csv",
            B/"b_events.csv", B/"windows/index.json"]:
        print(sha(p.read_bytes()), p.relative_to(S12.parents[2]))
