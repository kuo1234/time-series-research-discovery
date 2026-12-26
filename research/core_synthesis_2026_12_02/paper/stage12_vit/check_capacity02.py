"""Reconcile the public CAPACITY02 and WHITE01 releases. Python >= 3.10, stdlib.
No program is loaded from a ZIP. No file or event identifiers are printed.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import runpy
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
# Reuse the paper's pre-CAPACITY02 E6 reader and enclosure calculation.
E6 = runpy.run_path(str(HERE / "check_capacity.py"))
CAP = "capacity_e6_cpu_v1.zip"
WHITE = "white01_dev_v1.zip"
PINS = {
    CAP: "417bc2b83ee6485930f9327b24eb4d85f81dc4949f1d93deabbfb88b26c3c457",
    WHITE: "ec6b27b7a308201aad0f0698cc7c854e2c937bf0f81da45696b0e06c98f21538",
    "capacity01_results.zip": "213aa8c004f06214b552e7f8ac6c064f254f20066d07043971ea609a072a41b5",
    "readout01_results.zip": "72b5cebc7028705849e62111ccbf552e8d00b164d768c8074a6edf9ccd3a776a",
}
SCENARIOS = {
    "Ukeep_plus_A": "optimum", "C_ALL": "optimum", "AC_ALL": "optimum",
    "Ukeep_plus_B": "optimum", "D_ALL": "optimum target", "BD_ALL": "optimum",
    "D_NORMAL_ONLY": "optimum minimum_moves",
}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def archive(root, name):
    raw = (root / name).read_bytes()
    check(sha(raw) == PINS[name], name)
    if name in (CAP, WHITE):
        side = (root / (name + ".sha256")).read_text(encoding="utf8").split()
        check(side == [PINS[name], name], "sidecar")
    with ZipFile(io.BytesIO(raw)) as z:
        data = {n: z.read(n) for n in z.namelist()}
        check(len(data) == len(z.infolist()), "duplicate member")
    if name in (CAP, WHITE):
        lines = data.pop("SHA256SUMS").decode().splitlines()
        check(sorted(lines) == sorted(sha(b) + "  " + n for n, b in data.items()), "manifest")
    return data


def table(data, name, fields):
    rows = csv.DictReader(io.StringIO(data[name + ".csv"].decode()))
    out = {}
    for r in rows:
        k = tuple(r[col] for col in ("panel " + fields).split())
        check(k not in out and None not in r and None not in r.values(), name)
        out[k] = r
    return out


def expect(row, **values):
    for k, v in values.items():
        check(str(row[k]) == str(v), "unexpected " + k)


def e6_data(path, manifest):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    check(h.hexdigest() == manifest["E6_zip"] == E6["SHA256"], "E6 digest")
    with ZipFile(path) as z:
        reg = {r["record"]: r["sha256"] for r in E6["rows"](z, "receipts/registry.csv")}
        for f, k in zip(("freeze", "REAL_pred", "REAL_opened", "REAL_event"),
                        ("freeze", "pred", "open", "events")):
            check(reg[f + ".json"] == manifest["E6_" + k], "E6 registry")
        check(sha(z.read("receipts/REAL_event.json")) == manifest["E6_events"], "events")
        data = E6["load"](z)
        prior = (HERE / "CAPACITY_AUDIT.md").read_text(encoding="utf8")
        check(E6["report"](*data) in prior, "E6 prior tables A-H")
        roster, panels, events, files = data[:4]
        keys = panels["U350"]
        slots = defaultdict(list)
        reach, close = defaultdict(set), defaultdict(set)
        for r in E6["rows"](z, "local/slots.csv.gz", keys, arm={"DONLY_LOCK2", "L4_LOCK2"}):
            slots[r["key"], E6["CODES"][r["arm"]]].append(r)
        for r in E6["rows"](z, "local/near.csv.gz", keys, arm={"DONLY_RAW", "L4_RAW"}):
            k = r["key"], E6["CODES"][r["arm"]]
            if r["reachable11"] == "1":
                reach[k].add(r["eid"])
            if r["near2"] == "1":
                close[k].add(r["eid"])
    return roster, panels, events, files, slots, reach, close


def evidence(keys, data, raw, lock):
    """Construct a rollback witness solely from the two published points per slot."""
    roster, _, events, _, slots, reach, close = data
    result = Counter()
    defects, lost_files, gained_files = set(), set(), Counter()
    source = defaultdict(Counter)
    for k in keys:
        ev, rows = events[k], slots[k, lock]
        short = {i for i, r in ev.items() if r["length_bin"] != "long"}
        before = {r["before"] for r in rows} - {"NORMAL"}
        after = {r["after"] for r in rows} - {"NORMAL"}
        union, missing = before | after, before - after
        check(missing <= short, "RAW long loss")
        if raw == "B":
            check(before - short == after - short, "L4 long identity")
        roll = [r for r in rows if r["before"] in missing and r["after"] == "NORMAL"]
        check(all(r["seed_order"] != "0" and 1 <= abs(int(r["displacement"])) <= 2
                  for r in roll), "rollback geometry")
        restored = {r["before"] for r in roll}
        check(len(roll) == len(restored), "duplicate rollback")
        replay = {r["before"] if r["after"] == "NORMAL" and r["before"] in missing
                  else r["after"] for r in rows} - {"NORMAL"}
        check(replay == after | restored, "event identity")
        m = reach[k, raw]  # One maximum all-length assignment, not the set of all edges.
        check(len(m) >= len(after) and len(m - short) == len(after - short),
              "per-file protected all-length upper bound")
        if len(union) > len(m):
            defects.add(k)
        if missing:
            lost_files.add(k)
        if raw == "B":
            check(replay == union and m - short == after - short, "BD witness")
            gain = len(m) - len(after)
            check(gain >= len(missing), "per-file ceiling")
            if gain:
                gained_files[k] = gain
            # Any previously unseen hit must be covered and within 2 of a RAW seed.
            superset = short & close[k, raw] & E6["marked"](ev, "C")
            check((m | union) & short <= superset, "near2 enclosure")
            result["forced_lower"] += max(0, gain - len(superset - union))
        delta = len(after & short) - len(before & short)
        source[roster[k]["source"]].update(loss=len(missing), net=delta)
        result.update(lost=len(missing), reverted=len(restored), new=len((after-before) & short),
                      union=len(union & short), long_union=len(union-short), moves=sum(
                          r["displacement"] != "0" for r in rows), deficit=max(0, len(union)-len(m)),
                      reach_missing=len(after-m), reach_new=len((m-after) & short),
                      reach_long=len(m-short), bad_files=int(bool(missing)))
        result.update(ev[i]["length_bin"] for i in restored)
        if raw == "B":
            for r in rows:
                if r["displacement"] != "0":
                    u, v = r["before"], r["after"]
                    label = ("NN" if v == "NORMAL" else "NE") if u == "NORMAL" else (
                        "EN" if v == "NORMAL" else "same" if u == v else "different")
                    result[label] += 1
    result["loss_groups"] = sum(x["loss"] > 0 for x in source.values())
    check(all(x["net"] >= 0 for x in source.values()), "source net loss")
    return result, defects, lost_files, gained_files


def certificates(p, n, x, facts, limits, certs, solutions):
    for sc, variants in SCENARIOS.items():
        a, b = "AC" if sc in ("Ukeep_plus_A", "C_ALL", "AC_ALL") else "BD"
        t = facts[a]
        for v in variants.split():
            key = (p, sc, v)
            c = certs[key]
            fail = int(sc == "AC_ALL")
            expect(c, expected_files=n, exact=n-fail, required_feasible=n-fail,
                   bounded=0, missing=0, invalid=0, infeasible=fail, replay_checked=n-fail,
                   flow_cut_mismatch=0, replay_failed=0, protection_failed=0,
                   hall_checked=fail, hall_failed=0, deficiency=fail)
            rows = [solutions[key + (base,)] for base in ("RAW", "LOCK2", "UNION")]
            if fail:
                expect(c, lower="NA", upper="NA", attainable="NO", optimal="NA",
                       reason="Hall_deficit")
                check(t["deficit"] == 1 and all(set(list(r.values())[4:]) == {"NA"}
                                               for r in rows), "AC infeasible totals")
                continue
            best = limits["Ukeep_" + a]
            expect(c, lower=best, upper=best, attainable="YES", optimal="YES", reason="tight_cut")
            held = t["union"] if sc == "BD_ALL" else x[b+"short"]
            long = x[a+"long"] if sc.startswith("Ukeep_plus") else t["long_union"]
            added = best - x[b+"short"]
            recovered = t["lost"] if a == "B" else t["lost"]-1
            for r, base in zip(rows, (a, b, None)):
                expect(r, total_slots=x["slots"], after_short=best, after_long=long,
                       required_short=held, required_long=long, missing_required_short=0,
                       missing_required_long=0, net_vs_lock=added, recovered_raw=recovered,
                       novel_vs_union=added-recovered)
                for length, union in (("short", t["union"]), ("long", t["long_union"])):
                    before = x[base+length] if base else union
                    kept = before - int(length == "short" and a == "A" and base != b)
                    if length == "long":
                        kept = min(before, long)
                    expect(r, **{"before_"+length: before, "kept_"+length: kept,
                                 "lost_"+length: before-kept,
                                 "new_"+length: int(r["after_"+length])-kept})
                check(sum(int(r[i]) for i in ("after_short", "after_long", "normal_peaks",
                                              "duplicate_peaks")) == x["slots"], "slot sum")
                check(int(r["moved_slots"]) >= added, "one new event per moved slot")
                if v == "minimum_moves":
                    expect(r, moved_slots=added, normal_peaks=x["Dnormal"]-added,
                           duplicate_peaks=x["Drepeat"], lost_short=0, lost_long=0)
            if (sc == "D_NORMAL_ONLY" and v == "optimum") or v == "target":
                expect(rows[1], moved_slots=18, normal_peaks=x["Dnormal"]-18,
                       duplicate_peaks=x["Drepeat"]+2)
            for col in ("normal_peaks", "duplicate_peaks", "moved_slots"):
                check(len({r[col] for r in rows}) == 1, "inconsistent baselines")


def reconcile(cap, parent, readout, data):
    old = json.loads(parent["aggregate.json"])["panels"]
    pp = json.loads(readout["summary.json"])
    tables = {name: table(cap, name, fields) for name, fields in {
        "capacity": "endpoint", "hist": "", "edges": "graph", "actual": "arm",
        "retention": "family solution", "gaps": "family", "readout_loo": "contrast",
        "certificates": "scenario solution", "capacity_retention": "scenario solution baseline",
        "checks": "check", "inventory": "input_kind"}.items()}
    tests = json.loads(cap["tests.json"])
    expect(tests, minimum_moves_union_missing=0, subset_symmetric_difference=0, source_residual=0)
    for tab, count in zip(tables.values(), (18, 2, 6, 8, 12, 4, 4, 18, 54, 28, 22)):
        check(len(tab) == count, "table size")
    for r in tables["checks"].values():
        expect(r, passed=r["checked"], failed=0, skipped=0)
    for r in tables["inventory"].values():
        expect(r, verified=r["expected"], missing=0, mismatch=0, not_checked=0)
    lines, signatures = [], []
    for index, p in enumerate(("U350", "U279")):
        keys, n = data[1][p], len(data[1][p])
        groups = len({data[0][k]["source"] for k in keys})
        x = Counter()
        for k in keys:
            x.update(data[3][k])
        for col in ("both_keep", "both_clip"):
            r = tables["readout_loo"][p, col]
            low, ref = float(r["local_min_pp"]), pp[p]["pp"][col][3]
            expect(r, files=n, sources=groups, folds_checked=groups, folds_expected=groups,
                   receipt_status="VERIFIED", reason="two_estimators", display_pp=f"{ref:+.3f}")
            check(abs(low-ref) == float(r["abs_error_pp"]) < 1e-11 and
                  float(r["summary_pp"]) == ref and f"{low:+.3f}" == r["display_pp"], "LOO")
        for name, amount in {"event_keys": x["N"], "slot_keys": 4*x["slots"],
                             "near_keys": 4*x["N"], "sources": groups, "E6_join": n}.items():
            expect(tables["inventory"][p, name], expected=amount)
        expect(tables["hist"][p,], untouched=x["missing_events"],
               **{"K"+str(i): x["k"+str(i)] for i in range(1, 5)})
        for graph, field in (("BOX", "m"), ("SLOT_A", "Areach"), ("SLOT_B", "Breach")):
            r = tables["edges"][p, graph]
            expect(r, files=n, events=x["N"], slots=x["slots"], boxes=x["boxes"],
                   all_match=x[field], only_path1=0, only_path2=0, length_mismatch=0)
            if graph == "BOX":
                expect(r, edges=x["edges"], witnessed_edges=x["observed"], zero_degree_right=x["fn"],
                       unwitnessed_edges=x["edges"]-x["observed"], zero_degree_left=old[p]["fp"])
        limits = {}
        for end, bound, label in [
                ("U1", "one", "U1"), ("UK", "free", "UK"), ("Ulock", "lock", "Ulock"),
                ("Umove_A", "Alegal", "DONLY_move"), ("Umove_B", "Blegal", "L4_move"),
                ("Ukeep_A", "Asafe", "DONLY_keep"), ("Ukeep_B", "Bsafe", "L4_keep"),
                ("Ukeep_plus_A", "Asafe", "DONLY_keep"), ("Ukeep_plus_B", "Bsafe", "L4_keep")]:
            total = limits[end] = old[p][label]
            check(x[bound+"lo"] <= total <= x[bound+"hi"], "prior bounds")
            expect(tables["capacity"][p, end], expected_files=n, exact_files=n, bounded_files=0,
                   missing_files=0, infeasible_files=0, invalid_files=0, short_total=x["short"],
                   short_solved=x["short"], exact_sum_solved=total, exact_total=total,
                   lower=total, upper=total, max_gap=0, flow_cut_mismatch=0,
                   replay_failed=0, missing_required=0)
        facts = {}
        for a, b, family in (("A", "C", "DONLY"), ("B", "D", "L4")):
            t, defects, lost, gains = evidence(keys, data, a, b)
            facts[a] = t
            check(t["loss_groups"] == tests["groups_with_raw_short_loss_"+family][index],
                  "source loss groups")
            for arm in (a, b):
                expect(tables["actual"][p, arm], files=n, primary=x["shortP"], coverage=x["shortC"],
                       short_total=x["short"], long_total=x["long"], short_hits=x[arm+"short"],
                       long_hits=x[arm+"long"], normal_peaks=x[arm+"normal"], total_slots=x["slots"],
                       duplicate_peaks=x[arm+"repeat"], moved_slots=0 if arm == a else t["moves"],
                       empty_boxes=old[p]["fp"])
            for variant in ("actual", "keep", "plus"):
                r = tables["retention"][p, family, variant]
                start = x[(a if variant == "actual" else b)+"short"]
                end = x[b+"short"] if variant == "actual" else limits["Ukeep_"+a]
                loss = {"actual": t["lost"], "plus": 0, "keep": 3 if a == "A" else 4}[variant]
                expect(r, base_short=start, kept_short=start-loss, lost_short=loss,
                       new_short=end-start+loss, short_hits=end, old_long=x[a+"long"],
                       kept_long=x[a+"long"], lost_long=0, new_long=int(variant=="actual" and a=="A"),
                       feasible_files=n, replay_failures=0)
            seq = [x["short"], x["shortC"], limits["UK"], limits["Ulock"],
                   limits["Umove_"+a], limits["Ukeep_"+a], x[b+"short"]]
            diff = [u-v for u, v in zip(seq, seq[1:])]
            expect(tables["gaps"][p, family], missed=sum(diff), residual=0, protection_failed=0,
                   UK_minus_U1=limits["UK"]-limits["U1"], actual_minus_U1=seq[-1]-limits["U1"],
                   **dict(zip("outside quota lock domains protection selection".split(), diff)))
            check(t["union"] == x[b+"short"]+t["lost"] and
                  t["new"]-t["lost"] == x[b+"short"]-x[a+"short"] and
                  x[a+"reach"]-x[b+"long"] == limits["Ukeep_"+a], "union and ceiling")
            if a == "A":
                check(len(defects) == 1 and t["reverted"] == 5 and t["lost"] == 6, "AC deficit")
                signatures.append(defects)
            else:
                check(not defects and len(lost) == t["reverted"] == 4 and
                      (t["one"], t["2_5"]) == (1, 3), "BD reversions")
                check(Counter(gains.values()) == {1: 8, 2: 4} and t["forced_lower"] == 1
                      and t["reach_new"] == 20 and t["reach_missing"] == 4, "L4 gain profile")
                signatures.append((lost, gains))
            lines.append(f"{p} {family} | reverted {t['reverted']}/{t['lost']} | "
                         f"deficit {t['deficit']} | gain profile {dict(sorted(Counter(gains.values()).items()))}")
        certificates(p, n, x, facts, limits, tables["certificates"], tables["capacity_retention"])
        d = facts["B"]
        check(sum(d[k] for k in ("NN", "NE", "EN", "same", "different")) == d["moves"]
              and d["NE"]-d["EN"] == x["Bnormal"]-x["Dnormal"], "slot transitions")
        lines.append(f"{p} B→D | moved NN NE EN same different: " +
                     " ".join(str(d[col]) for col in "NN NE EN same different".split()))
    check(signatures[:2] == signatures[2:], "nested file sets")
    return lines


def white_tables(data):
    w, a = (json.loads(data[f + ".json"]) for f in ("summary", "audit"))
    check(sha(data["summary.json"]) == a["result"] and a["checks"] == 18 and
          0 <= a["max_delta_error"] < 1e-15 and w["exact"] == a["total"] == 320 and
          w["images"] == 49440 and w["no_class"] == 48 and w["valid"] == a["valid"] == 272
          and w["max_error"] == w["metric_error"] == 0 and not w["replay_only"], "WHITE receipt")
    names = "W0 W1 W1c W2 W3 W4 W5".split()
    means, comp = w["means"], w["comparisons"]
    check(set(means) == set(names) and len(comp) == 9, "WHITE arms")
    display = [s.split("|") for s in data["README.md"].decode().splitlines() if s.startswith("|W")]
    for arm, row in zip(names, display, strict=True):
        check(len(means[arm]) == 2 and all(0 <= y <= 1 for y in means[arm]), "WHITE means")
        check(arm == row[1].split()[0] and row[2:4] == [f"{y:.6f}" for y in means[arm]], "README")
    out = ["<!-- WHITE01-BEGIN -->", "|比較|VUS-PR 差|95% 區間|逐刪|AP 差|95% 區間|逐刪|",
           "|---|---:|---|---|---:|---|---|"]
    for key in [a + "-W0" for a in names[1:]] + ["W1c-W1", "W3-W2", "W3-W4"]:
        x, y = key.split("-")
        row = [key.replace("-", "−")]
        for j, metric in enumerate(("VUS", "AP")):
            c = comp[key][metric]
            val, omit = c["delta"], c["omit"]
            lo, hi = c["ci95"]
            check(abs(means[x][j]-means[y][j]-val) < 1e-12 and -1 <= lo <= val <= hi <= 1
                  and len(omit) == 4 and all(-1 <= q <= 1 for q in omit), "WHITE delta")
            check(abs(math.fsum(omit)/4-val) < 1e-12, "WHITE omitted average")
            if y != "W0":
                left, right = (comp[arm+"-W0"][metric]["omit"] for arm in (x, y))
                check(all(abs(u-v-q) < 1e-12 for u, v, q in zip(left, right, omit)), "omit algebra")
            if key == "W3-W4":
                check(max(hi, *omit) < 0, "W3-W4 direction")
            row.extend((f"{val:+.6f}", f"[{lo:+.6f}, {hi:+.6f}]",
                        "".join("+" if q > 0 else "−" if q < 0 else "0" for q in omit)))
        out.append("|" + "|".join(row) + "|")
    return "\n".join(out + ["<!-- WHITE01-END -->"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "controls", "e6"):
        cli.add_argument("--"+name, type=Path, required=True)
    cli.add_argument("--check", action="store_true", help="require the review's WHITE table")
    args = cli.parse_args()
    cap, white = (archive(args.release, name) for name in (CAP, WHITE))
    parent, readout = (archive(args.controls, name) for name in
                       ("capacity01_results.zip", "readout01_results.zip"))
    manifest = json.loads(cap["manifest.json"])
    expect(manifest, capacity01_zip=PINS["capacity01_results.zip"],
           readout_zip=PINS["readout01_results.zip"], readout_summary=sha(readout["summary.json"]),
           mapping="E6_JOINED", run="vp2-f9c49c6e556e", status="PASS",
           parent="12a9a3d6187bbf328722472140374dacb7dc0895")
    expect(json.loads(cap["config.json"]), alpha=0.1, arm="M2", budget="K", max_short=60,
           smooth="Bi", split="REAL", tolerance=0)
    output = white_tables(white)
    if args.check:
        check(output in (HERE / "CAPACITY02_REVIEW.md").read_text(encoding="utf8"), "WHITE table")
    else:
        print(output)
    lines = reconcile(cap, parent, readout, e6_data(args.e6, manifest))
    if args.check:
        review = (HERE / "CAPACITY02_REVIEW.md").read_text(encoding="utf8")
        check("\n".join(lines) in review, "rollback and slot transitions")
    print("\n".join(lines))
    print("PASS: sealed public records and conditional bounds. No private points or bootstrap replay.")


if __name__ == "__main__":
    main()
