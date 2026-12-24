"""Audit the six published archives with Python 3.10+. No model or lab code imports."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

HASHES = {
    "multipeak_cpu": "fd6087f28c33c2bdc74fb113db4a5f08e4ec12cb317198b98d8f08a4f34ca61a",
    "outside_cpu": "946c5d3c49a7ba4fc3129474980c6bdaeae81521fa383be8d680df5e44bdb8a7",
    "patchref": "c09297328a3aaf00dd7209e527bd2131031f86c7065c6cf471d880a9b0da9a9f",
    "rrm": "636963c42397b3a43f2130b9513416d7dbf4d23520d36358af2e94b88b70dac2",
    "route": "5b0d39f55081441313d90c5f7dbf737bf7dc37c1cd8290dac71be8c0376050f6",
    "vec": "1045a8cfd78e71c80942d9a3e639df0f976b2875b4b32678effa7dad506c5673",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def archive(root, name):
    path = root / f"m2_{name}_v1.zip"
    assert sha(path.read_bytes()) == HASHES[name], path
    z = zipfile.ZipFile(path)
    lines = z.read("SHA256SUMS").decode().splitlines()
    manifest = {s[66:].removeprefix("./"): s[:64] for s in lines}
    assert len(lines) == len(manifest) == len(z.namelist()) - 1
    assert set(z.namelist()) == set(manifest) | {"SHA256SUMS"}
    for f, digest in manifest.items():
        assert sha(z.read(f)) == digest, (path, f)
    impl = json.loads(z.read("implementation.json"))
    code = {k[5:]: v for k, v in manifest.items() if k.startswith("code/")}
    assert code == impl["code"], name
    assert sha(json.dumps(code, sort_keys=True).encode()) == impl["implementation"]
    print(name, len(lines), impl["implementation"][:8])
    return z


def rows(z, name):
    f = name + ".csv"
    if f not in z.namelist():
        f += ".gz"
    with z.open(f) as raw:
        stream = gzip.GzipFile(fileobj=raw) if f.endswith(".gz") else raw
        with io.TextIOWrapper(stream, encoding="utf-8", newline="") as text:
            yield from csv.DictReader(text)


def fields(r, names):
    return tuple(r[k] for k in names.split())


def index(records, names):
    result = {}
    for r in records:
        i = fields(r, names)
        assert i not in result, i
        result[i] = r
    return result


def save(folder, name, records):
    if folder:
        with (folder / name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(records)


def total(rs, key):
    return sum(int(r[key]) for r in rs)


def close(a, b):
    assert isclose(float(a), float(b), abs_tol=1e-11, rel_tol=1e-11), (a, b)


def examine_base(z, roster, previous, out):
    grid = "key method smooth alpha"
    rec = index(rows(z, "receipts"), grid + " stage")
    parents = {i[:-1]: r for i, r in rec.items() if i[-1] == "P0"}
    assert len(rec) == 50400 and len(parents) == 5600
    for i, p in parents.items():
        for stage in ("P1", "P2"):
            keys = "mask_sha bounds_sha points alerts"
            assert fields(rec[i + (stage,)], keys) == fields(p, keys)
        for stage in ("GT", "MID", "P3"):
            assert rec[i + (stage,)]["peak_sha"] == rec[i + ("G",)]["peak_sha"]
    if previous:
        with previous.open(newline="") as f:
            prior = index((r for r in csv.DictReader(f) if r["merged"] == "0"
                           and fields(r, grid) in parents), grid)
        assert prior.keys() == parents.keys()
        for i, p in parents.items():
            keys = "raw_sha H_sha mask_sha bounds_sha peak_sha"
            assert fields(p, keys) == fields(prior[i], keys), i
        print("prior P0 receipts", len(prior))

    counts = defaultdict(Counter)
    seen = set()
    for r in rows(z, "alarms"):
        i = fields(r, grid + " stage")
        assert i not in seen
        seen.add(i)
        assert fields(r, "points alerts F") == fields(rec[i], "points alerts F")
        for col, parts in (("TP", "covered repeated"), ("F", "peak O D"),
                           ("events", "covered FN"), ("outside", "outside_FP outside_hit")):
            assert int(r[col]) == sum(map(int, fields(r, parts))), (i, col)
        meta = roster[r["key"]]
        for scope in (["U350"] if meta["overlap"] == "1" else ["U350", "U279"]):
            key = (scope, meta["source"]) + fields(r, "method smooth stage alpha")
            counts[key].update({c: int(r[c]) for c in "TP FP FN tp11 fp11 fn11".split()})
    assert seen == rec.keys()
    del rec
    macro = defaultdict(list)
    f1 = index(rows(z, "f1_by_source"), "scope source method smooth stage alpha type")
    for (scope, src, method, sm, stage, alpha, kind), r in f1.items():
        if src == "ALL":
            continue
        def score(a):
            c = counts[scope, src, method, sm, stage, a]
            names = "TP FP FN" if kind == "author" else "tp11 fp11 fn11"
            tp, fp, fn = map(int, fields(c, names))
            return 2 * tp / max(1, 2 * tp + fp + fn)
        best = max(("0.1", "0.01", "0.001"), key=score) if alpha == "max" else alpha
        if alpha == "max":
            assert best == r["selected"]
        value = score(best)
        close(value, r["F1"])
        macro[scope, method, sm, stage, alpha, kind].append(value)
    for (scope, method, sm, stage, a, kind), scores in macro.items():
        assert len(scores) == {"U350": 23, "U279": 21}[scope]
        close(mean(scores), f1[scope, "ALL", method, sm, stage, a, kind]["F1"])
    pairs = []
    for r in rows(z, "direct_pairs"):
        if r["metric"] not in ("author_F1", "match_F1") or r["subset"] != "full":
            continue
        if r["left_arm"] not in ("M2-P0", "M2-P3") or r["right_arm"] not in ("M2-P0", "N0-P0", "N0-P3"):
            continue
        if r["smooth"] not in ("Bi", "CAP240") or r["alpha"] not in ("0.1", "max"):
            continue
        for arm in ("left", "right"):
            method, stage = r[arm + "_arm"].split("-")
            close(r[arm], mean(macro[r["scope"], method, r["smooth"], stage,
                                     r["alpha"], r["metric"].split("_")[0]]))
        close(r["delta"], 100 * (float(r["left"]) - float(r["right"])))
        pairs.append(r)
    assert len(pairs) == 64
    save(out, "f1.csv", pairs)
    print("alarms, F1 rows, paired contrasts", len(seen), len(f1), len(pairs))
    return parents


def detail(m, o, roster, out):
    def selected(r):
        return (fields(r, "smooth alpha") == ("Bi", "0.1") and
                r.get("method", "M2") == "M2" and roster[r["key"]]["overlap"] == "0")

    events = index((r for r in rows(m, "events") if selected(r)), "key event_id")
    later = index((r for r in rows(o, "events") if selected(r)), "key event_id")
    assert len(events) == 16202 and events.keys() == later.keys()
    sources = defaultdict(Counter)
    losses = Counter()
    missing = Counter()
    for i, e in events.items():
        x = later[i]
        assert fields(e, "width P0_C D_equal") == fields(x, "width H D")
        if e["width"] == "long":
            continue
        c = sources[roster[i[0]]["source"]]
        c["short"] += 1
        c["one"] += int(e["width"] == "one")
        for col in "P0_C P0_P P1_P P2_P P3_C P3_P".split():
            c[col] += int(e[col])
        c["W60_gain"] += int(int(x["W60"]) > int(x["H"]))
        c["W60_loss"] += int(int(x["W60"]) < int(x["H"]))
        if e["P0_C"] == "0":
            c["outside"] += 1
            missing[x["category"]] += 1
        else:
            losses[e["cause"]] += 1
    assert missing == dict(D=814, scale=1748, halo4=1184, halo16=1682, none=6303)
    assert losses == dict(P0=242, P2=91, height=5, prom=83, quota=63, high_nonpeak=1107, none=260)
    dense = {}
    difference = Counter()
    for r in rows(m, "dense_pairs"):
        if r["method"] != "M2":
            continue
        pair = fields(r, "key left_event_id right_event_id")
        if r["P3_sep"] != r["MID_sep"]:
            difference[pair + fields(r, "P3_sep MID_sep")] += 1
        if selected(r):
            assert pair not in dense
            dense[pair] = r
    assert difference == {("u0154", "3", "4", "1", "0"): 4}
    for alpha in ("0.1", "K"):
        old = [r for r in rows(m, "single_trace") if fields(r, "method smooth alpha overlap P_transition")
               == ("M2", "Bi", alpha, "0", "loss")]
        assert len(old) == 10 and total(old, "P0_C") == 6 and total(old, "P1_P") == 0
        for col in ("P2_P", "P3_P"):
            assert [fields(r, "key event_id") for r in old if r[col] == "1"] == [("u0163", "86")]
    assert len(dense) == 13009
    for (k, i, j), r in dense.items():
        a, b = events[k, i], events[k, j]
        assert int(i) + 1 == int(j) and "long" not in (a["width"], b["width"])
        c = sources[roster[k]["source"]]
        c["pairs"] += 1
        for stage in ("P0", "P1", "P2", "GT", "P3", "MID"):
            both = a[stage + "_P"] == b[stage + "_P"] == "1"
            shared = (set(a[stage + "_ids"].split(";")) & set(b[stage + "_ids"].split(";"))) - {""}
            assert int(r[stage + "_both"]) == both
            assert int(r[stage + "_shared"]) == bool(shared)
            # Gap coordinates are private. Test necessary conditions, not sufficiency.
            assert not int(r[stage + "_sep"]) or (both and not shared)
        assert int(r["rescued"]) == (int(r["GT_shared"]) and int(r["P3_sep"]))
        for col in "P1_both P2_both GT_sep P3_sep MID_sep rescued lost".split():
            c[col] += int(r[col])
        c["P3_only_vs_MID"] += int(r["P3_sep"] > r["MID_sep"])
        c["MID_only_vs_P3"] += int(r["MID_sep"] > r["P3_sep"])
    cols = ("short one P0_C outside P0_P P1_P P2_P P3_C P3_P W60_gain W60_loss pairs "
            "P1_both P2_both GT_sep P3_sep MID_sep rescued lost P3_only_vs_MID MID_only_vs_P3").split()
    sources["ALL"] = sum(sources.values(), Counter())
    save(out, "short.csv", [dict(source=s, **{col: c[col] for col in cols})
                            for s, c in sorted(sources.items())])
    print("U279 Bi .1", dict(sources["ALL"]))


def trace(o, p, rrm, route, v, parents, roster):
    rec = index(rows(o, "receipts"), "key smooth alpha arm")
    h = {i[:-1]: r for i, r in rec.items() if i[-1] == "H"}
    assert len(h) == 1400
    for (k, sm, a, arm), r in rec.items():
        ref = parents[k, "M2", sm, a]
        if arm != "Dq":
            assert r["points"] == ref["points"]
        if arm == "H":
            assert fields(r, "raw_sha H_sha mask_sha") == fields(ref, "raw_sha H_sha mask_sha")
    def base(k, arm):
        return rec[k, "Bi", "0.1", arm]
    pool = index(rows(p, "receipts"), "key arm n")
    for (k, arm, n), x in pool.items():
        assert x["point_budget"] == base(k, "H")["points"]
        if n == "4":
            assert x["digest"] == base(k, "H" if arm == "Bi" else arm)["mask_sha"]
    ref = index((r for r in rows(p, "reference_risk") if r["arm"] == "BASE"), "key")
    assert len(ref) == 23
    reference = index((r for r in rows(p, "reference") if r["width"] == "short"), "key arm rep")
    block = [reference[k, "BLOCK", "0"] for (k,) in ref]
    assert [total(block, c) for c in ("N", "C", "gain_vs_base", "loss_vs_base")] == [12935, 5021, 3301, 743]
    flow = index(rows(rrm, "flow"), "key route arm")
    for (k,) in ref:
        assert reference[k, "BASE", "0"]["C"] == flow[k, "W60", "BASE"]["C"]
    for stage, effect, retained in (("W60", 746, 1197), ("D", 205, 90),
                                    ("smooth60", 118, 34), ("Bi", 4, 3)):
        high = [flow[k, stage, "HIGH"] for (k,) in ref]
        assert total(high, "gain") - total(high, "loss") == effect
        assert total(high, "incremental") == retained
    for x in rows(rrm, "flow_receipts"):
        k = x["key"]
        assert x["B"] == base(k, "H")["points"] and (k,) in ref
        if x["arm"] == "BASE" and x["route"] != "smooth60":
            arm = "H" if x["route"] == "Bi" else x["route"]
            assert x["mask_sha"] == base(k, arm)["mask_sha"]
            if arm == "W60":
                assert fields(x, "mask_sha score_sha") == fields(ref[k,], "mask_sha score_sha")
    keys = {k for k, r in roster.items() if r["overlap"] == "0" and int(r["T"]) <= 20000}
    assert len(keys) == 129
    t = index(rows(route, "receipts"), "key arm rep")
    assert len(t) == 3999
    for (k, arm, rep), x in t.items():
        assert k in keys and x["points"] == base(k, "H")["points"]
        if arm == "H":
            assert x["mask_sha"] == base(k, "H")["mask_sha"]
        if not arm.startswith("POINT_"):
            assert x["segments"] == t[k, "H", "0"]["segments"]
    events = index(rows(route, "events"), "key arm rep")
    assert events.keys() == t.keys()
    for (k,) in ref:
        assert fields(flow[k, "Bi", "BASE"], "C FP normal_pts") == fields(
            events[k, "H", "0"], "short FP normal")
    transfer = [events[k, "ROUTE", "0"] for k in keys if (k,) not in ref]
    assert [total(transfer, c) for c in ("N_short", "N_one", "gain_short", "loss_short",
                                         "short_d", "short_f")] == [193, 3, 0, 0, 118, 60]
    assert sum(int(x["N_short"]) > 0 for x in transfer) == 60
    replay = index(rows(route, "replay"), "key")
    for x in rows(v, "replay"):
        k = x["key"]
        assert fields(x, "base_sha high_sha") == fields(replay[k,], "base_sha high_sha")
    print("01 receipts, 02 pool, 03 files, 04 receipts", len(rec), len(pool), len(ref), len(t))
    return keys, ref, base


def examine_vec(v, route, keys, ref, base, roster, out):
    idx = "key arm rep"
    vrec = index(rows(v, "receipts"), idx)
    score = index(rows(v, "scores"), idx)
    bank = index(rows(v, "bank"), "key arm")
    influence = index(rows(v, "influence"), "key")
    vus = index(rows(route, "vus"), "key")
    route_h = index((r for r in rows(route, "events") if r["arm"] == "H"), "key")
    assert len(score) == 8385 and score.keys() == vrec.keys()
    assert len(keys) == len(influence) == len(vus) == len(route_h)
    for i, x in score.items():
        assert fields(x, "eligible changed") == fields(vrec[i], "eligible changed")
    official = index(rows(v, "official"), "key arm")
    assert len(official) == 387
    for (k, arm), row in official.items():
        close(score[k, arm, "0"]["vus"], row["official"])
    table = []
    for k in sorted(keys):
        before, after = (score[k, a, "0"] for a in ("M2", "VEC"))
        m, v1 = (vrec[k, a, "0"] for a in ("M2", "VEC"))
        inf = influence[k,]
        group = "RRM23" if (k,) in ref else "Transfer106"
        assert group == after["group"] == route_h[k,]["group"]
        assert m["score_sha"] == base(k, "H")["raw_sha"]
        assert m["top_sha"] == base(k, "D")["mask_sha"]
        assert vrec[k, "W60", "0"]["top_sha"] == base(k, "W60")["mask_sha"]
        assert before["points"] == after["points"] == base(k, "H")["points"]
        assert (m["top_sha"] != v1["top_sha"]) == (int(after["swap"]) > 0)
        assert (m["score_sha"] != v1["score_sha"]) == (int(after["changed"]) > 0)
        assert after["gain"] == after["loss"] == "0"
        close(vus[k,]["d"], before["vus"])
        close(float(after["vus"]) - float(before["vus"]), inf["delta"])
        same, equal = 0, 0
        for j in range(1, 9):
            p = (k, "PERM", str(j))
            same += bank[k, "PERM" + str(j)]["same_as_adapt"] == "True"
            equal += vrec[p]["score_sha"] == v1["score_sha"]
        if k in ("u0222", "u0229"):
            assert inf["AP_M2"] == inf["AP_VEC"] and inf["rank_M2"] == inf["rank_VEC"]
            for (file, arm, _), r in score.items():
                if file == k and arm in ("ROT", "PERM", "LOCAL", "SINGLE", "NO_MASK", "NO_COARSE"):
                    close(r["vus"], after["vus"])
        table.append(dict(key=k, group=group, source=after["source"], changed=int(after["changed"]),
                          swap=int(after["swap"]), same_mask=same, same_score=equal,
                          vus_pp=100 * float(inf["delta"]),
                          ap_pp=100 * (float(inf["AP_VEC"]) - float(inf["AP_M2"])),
                          fp_delta=int(after["FP"]) - int(before["FP"])))
    save(out, "vec.csv", table)
    assert roster["u0222"]["label_sha256"] == roster["u0229"]["label_sha256"]
    assert roster["u0222"]["input_sha256"] != roster["u0229"]["input_sha256"]
    assert [x["key"] for x in table if x["swap"]] == ["u0018"]
    assert roster["u0158"]["input_sha256"] == roster["u0160"]["input_sha256"]
    assert roster["u0158"]["label_sha256"] != roster["u0160"]["label_sha256"]
    assert sum(x["changed"] > 0 for x in table) == 44
    assert total(table, "swap") == 12 and total(table, "fp_delta") == 2
    t = [x for x in table if x["group"] == "Transfer106"]
    changed = [x for x in t if x["changed"]]
    assert len(changed) == 40 and total(changed, "same_mask") == total(changed, "same_score") == 172
    assert len({roster[x["key"]]["input_sha256"] for x in t}) == 105
    assert all(x["same_mask"] == x["same_score"] for x in changed)
    print("Transfer106, changed, unchanged PERM masks", len(t), len(changed), total(changed, "same_mask"))
    for name, sample in [("all", t), ("without WSD", [x for x in t if x["source"] != "WSD"]),
                         ("without two", sorted(t, key=lambda x: x["vus_pp"])[:-2])]:
        print(name, len(sample), "mean VUS / AP pp", *(round(mean(x[c] for x in sample), 6)
                                                       for c in ("vus_pp", "ap_pp")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory with the six unmodified ZIPs")
    parser.add_argument("--prior", type=Path, help="optional previous CPU v1 receipts.csv")
    parser.add_argument("--out", type=Path, help="optional fresh directory for three evidence CSVs")
    args = parser.parse_args()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
    m, o, p, rrm, route, v = [archive(args.folder, name) for name in HASHES]
    assert m.read("spec/protocol.json") == (Path(__file__).resolve().parents[1] / "protocol.json").read_bytes()
    roster = {k: r for (k,), r in index(rows(m, "roster"), "key").items()}
    assert len(roster) == 350
    parents = examine_base(m, roster, args.prior, args.out)
    detail(m, o, roster, args.out)
    keys, ref, base = trace(o, p, rrm, route, v, parents, roster)
    examine_vec(v, route, keys, ref, base, roster, args.out)
    print("PASS")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all audit assertions remain active.")
    main()
