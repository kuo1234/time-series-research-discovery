"""Read the pinned VLM v1 public ZIP, check accounting and export review tables.

Python 3.10+, standard library only. Never executes any code from the ZIP.
Uses published decisions, event flags and intervals. No model, threshold,
metric evaluation, method selection or resampling.
"""
import argparse
import csv
import gzip
import io
import json
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from zipfile import ZipFile

ZIP = "7a3f844361f12adac282427476742086945b7cf6b5314e081b74b05fd804394e"
LOCK = "61e76350be9c2cd7e9361e68e7c3c5021d6a5a04eb3c4faed1180cab80d4b078"
PLAN = Path(__file__).resolve().parents[1]
CONT = ("N0", "R", "R_down", "R_up", "R_vit", "R_perm")
MARK = ("P", "P_same", "P_count", "P_all")
DIRECTIONS = ("Bi", "F")
ALPHAS = ("0.1", "0.01", "0.001")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def integer(n):
    value = float(n)
    check(value.is_integer(), n)
    return int(value)


def digest(x):
    return sha256(x).hexdigest()


def restore(x):
    return x.replace(b"~V1~s", b"/").replace(b"~V1~d", b".")


def index(rows, fields):
    out = {}
    for r in rows:
        k = tuple(r[c] for c in fields.split())
        check(k not in out, ("duplicate", fields, k))
        out[k] = r
    return out


def grouped(rows, groups, measures):
    totals = defaultdict(Counter)
    for r in rows:
        key = tuple(r[c] for c in groups.split())
        totals[key].update({c: integer(r[c]) for c in measures.split()})
    return [dict(zip(groups.split(), k), **t) for k, t in sorted(totals.items())]


def review(z, dest):
    def read(path, stage="confirm"):
        with z.open(path) as raw:
            stream = gzip.GzipFile(fileobj=raw) if path.endswith(".gz") else raw
            with io.TextIOWrapper(stream, encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    if stage is None or r.get("stage", r.get("split")) == stage:
                        yield r

    def save(name, records, cols=None):
        data = list(records)
        check(data, name)
        fields = cols.split() if cols else list(data[0])
        with (dest / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fields, lineterminator="\n")
            w.writeheader()
            w.writerows({k: r[k] for k in fields} for r in data)

    sums = [s.split("  ", 1) for s in z.read("SHA256SUMS").decode().splitlines()]
    names = z.namelist()
    check(len(names) == len(set(names)) == 82 and
          sorted(names) == sorted(["SHA256SUMS"] + [n for _, n in sums]), "members")
    actual = {n: digest(z.read(n)) for n in names}
    for h, n in sums:
        check(actual[n] == h, n)
    checks = json.loads(z.read("checks.json"))
    check(checks["members"] == {n: actual[n] for n in names if n not in ("SHA256SUMS", "checks.json")}, "checks")
    frozen = restore(z.read("freeze.json"))
    decision = json.loads(z.read("decision.json"))
    rel = decision["release"]
    check(digest(frozen) == LOCK == rel["freeze_sha256"], "freeze")
    fz = json.loads(frozen)
    for path, info in fz["plan"].items():
        check(info["sha256"] == digest((PLAN / Path(path).name).read_bytes()), path)
    check(z.read("protocol.json") == (PLAN / "protocol.json").read_bytes(), "protocol")
    manifest = index(read("code/MANIFEST.txt", None), "file")
    locked = set()
    for section in ("code", "tests", "other_code_files", "prompts", "docs"):
        for raw, info in fz[section].items():
            path = raw.removeprefix("$VWORK/").replace("code/prompts/", "prompts/")
            if path == "code/BRIEF.md":  # Unpublished internal brief.
                continue
            locked.add((path,))
            row = manifest[path,]
            orig = restore(z.read(path))
            check(actual[path] == row["published_sha256"] and digest(orig) == row["original_sha256"], path)
            n = info["bytes"]
            check(digest(orig[:n]) == info["sha256"] == row["frozen_sha256"], path)
            check(len(orig) == n or path == "code/PACKAGING.md", path)
    check(locked == manifest.keys(), "source coverage")
    stamps = checks["stages"]["confirm"]
    check(fz["freeze_utc"] < stamps["generator_utc"] < stamps["n0_utc"] < stamps["queue_utc"]
          < stamps["prediction_utc"] < stamps["first_truth_read_utc"] < stamps["series_truth_read_utc"]
          < stamps["done_utc"] < rel["utc"], "reported chronology")
    receipts = index(read("receipts.csv"), "kind item")
    check(rel["confirm_agg_sha256"] == receipts["evaluation", "agg.json"]["sha256"] and
          rel["seal_confirm_sha256"] == receipts["seal", "pred"]["sha256"], "receipts")
    check(decision["U"] is None and not any(rel[t + "_released"] for t in "RPV")
          and not any(n.startswith("u/") for n in names), "no U release")
    print("ZIP and 81 digests, six plan files, lock, published sources/prompts and release verified.")

    roster = index(read("roster.csv"), "key")
    keys = {k for k, in roster}
    layout = index(roster.values(), "source base variant")
    check(layout.keys() == set(product(map(str, range(4)), map(str, range(16)), [f"T{i}" for i in range(8)])),
          "confirmation layout")
    tasks = list(read("actions.csv.gz", None))
    check(Counter(r["stage"] for r in tasks) == {"dev": 1610, "confirm": 6076} and
          all(r["attempts"] == "1" and r["technical_failure"] == "0" for r in tasks), "calls")
    actions = index((r for r in tasks if r["stage"] == "confirm"), "task variant question_id")
    props = list(read("proposals.csv.gz"))
    sent = index((r for r in props if r["sent"] == "1"), "task proposal_id")
    check(sent.keys() == {(t, i) for t, v, i in actions if v == "main" and t in ("R", "P")}, "sent")
    sent_n, added, effects = Counter(), Counter(), Counter()
    for (t, i), p in sent.items():
        a = actions[t, "main", i]
        k = p["key"]
        check(a["key"] == k and k in keys, i)
        sent_n[k, t] += 1
        if t == "R":
            token = (a["b1"], a["b2"], a["extra"])
            sign = {("match", "match", "no"): -1, ("mismatch", "mismatch", "yes"): 1}.get(token, 0)
            check(sign == integer(a["e"]) and p["n_primary"] == "2", i)
            effects[k, sign] += 1
        else:
            check(p["n_cands"] == a["choices"], i)
            ids = {f"b{j+1}" for j in range(integer(a["choices"]))}
            act = int(a["choice"] in ids and a["recovery"] == "yes")
            check(act == integer(a["added"]) == integer(a["added_P_same"]) and
                  integer(a["added_P_all"]) == 1, i)
            for m in MARK:
                added[k, m] += integer(a["added" if m == "P" else "added_" + m])
    for k in keys:
        check(sent_n[k, "R"] == integer(roster[k,]["R_sent"]) == 8 and
              sent_n[k, "P"] == integer(roster[k,]["P_sent"]) <= 4, k)
    fixed = index(read("synth/counterfactual.csv"), "task qid")
    check(len(fixed) == 384 and len({r["pair_id"] for r in fixed.values()}) == 192, "fixed pairs")
    for (t, i), r in fixed.items():
        a = actions["F" + t, "main", i]
        if t == "R":
            check(integer(r["q_equal"]) == 1 and integer(a["e"]) == integer(r["e"]), i)
        else:
            check(a["choice"] == r["choice"] and a["recovery"] == r["recovery"], i)
    print("7,686 requests, 5,564 primary confirmation proposals and 384 fixed questions reconciled.")

    risk = list(read("risk.csv"))
    files = index((r for r in risk if r["level"] == "file"), "key method direction alpha")
    check(files.keys() == set(product(keys, CONT, DIRECTIONS, ALPHAS)), "risk keys")
    all_rows = index((r for r in risk if r["level"] == "ALL"), "method direction alpha")
    cols = "alerts events TP FP FN outside tp11 covered exact missed_all one_C one_E two60_C two60_E long_C long_E short_C short_E all_C all_E"
    for subtotal in grouped(files.values(), "method direction alpha", cols):
        r = all_rows[subtotal["method"], subtotal["direction"], subtotal["alpha"]]
        check(all(integer(r[c]) == subtotal[c] for c in cols.split()), "file totals")
    save("operating", (r for r in all_rows.values() if r["direction"] == "Bi"),
         "method direction alpha " + cols + " repeated merged_alarms shared_events pure_normal_alerted")
    vus = index((r for r in read("series.csv.gz") if r["metric"] == "VUS-PR" and r["subset"] == "all"),
                "key method direction")
    check(vus.keys() == set(product(keys, CONT, DIRECTIONS)), "rank grid")
    for (k, m, d), r in vus.items():
        normal = roster[k,]["variant"] == "T0"
        check(r["status"] == ("NO_POSITIVE" if normal else "OK") and
              r["w"] == vus[k, "N0", "Bi"]["w"], (k, m, d))
    mk = index((r for r in read("matched_k.csv") if r["method"] == "R" and r["direction"] == "Bi"), "key side")
    check(mk.keys() == set(product(keys, ("method", "ref"))), "matched K")
    for (k, side), r in mk.items():
        n = [integer(files[k, m, "Bi", "0.1"]["alerts"]) for m in ("R", "N0")]
        check(integer(r["K"]) == min(n) == integer(r["alerts"]) and
              integer(r["n_orig"]) == n[side == "ref"], k)
    matched = index(grouped(mk.values(), "side", "K dropped " + cols), "side")
    save("matched", matched.values())
    pairs = list(read("paired.csv"))
    main = index((r for r in pairs if (r["method"], r["ref_method"], r["direction"]) == ("R", "N0", "Bi")
                  and r["mode"] != "oracle"), "metric")
    for (name,), r in main.items():
        if name.startswith("matchedK_"):
            for side, field in (("method", "left_value"), ("ref", "right_value")):
                check(matched[side,][name.removeprefix("matchedK_")] == integer(r[field]), name)
    for name, count in (("VUS-PR", 448), ("author_F1max", 512)):
        r = main[name,]
        check(integer(r["n_common"]) == count and integer(r["draws_valid"]) == 10000
              and r["complete"] == "True", name)
    metrics = set(("VUS-PR AUC-PR author_F1max author_F1 match_F1max match_F1 alerts FP FPR outside FN "
                   "missed_all one_C one_E two60_C two60_E long_C long_E short_C short_E all_E "
                   "matchedK_FP matchedK_FN matchedK_outside matchedK_short_C matchedK_short_E").split())
    save("paired", (r for r in pairs if r["method"] == "P" or r["metric"] in metrics))
    save("families", (r for r in read("drop_one.csv") if r["method"] == "R" and r["ref_method"] == "N0"
                      and r["direction"] == "Bi" and r["metric"] in metrics))
    save("scores", (r for r in read("metrics.csv") if r["direction"] == "Bi" and r["method"] in ("R", "N0")
                    and r["metric"] in ("author_F1", "author_F1max", "match_F1max", "VUS-PR")))
    print("18,432 file settings, VUS-PR denominators, operating totals and equal-K tables checked.")

    def bi(r):
        return r["direction"] == "Bi" and r["alpha"] == "0.1"

    def risk0(k, m):
        return files[k, m, "Bi", "0.1"]

    drift = index((r for r in read("rank_effects.csv") if bi(r)), "key method")
    for k in keys:
        r = drift[k, "R"]
        check(effects[k, 1] == integer(r["tiles_up"]) and effects[k, -1] == integer(r["tiles_down"]), k)
        check(integer(r["alerts_new"]) == integer(risk0(k, "R")["alerts"]), k)
    save("threshold", grouped(drift.values(), "method", "tiles_up tiles_down oldq_FP oldq_FN oldq_outside "
                              "oldq_short_E flips_on_inside flips_off_inside flips_on_outside flips_off_outside "
                              "flips_on_unqueued flips_off_unqueued new_covered_up_tile_direct new_covered_no_up_tile"))
    changed = [dict(r, threshold_lower=int(float(r["thr_drift"]) < 0),
                    threshold_higher=int(float(r["thr_drift"]) > 0)) for r in drift.values() if r["method"] == "R"]
    save("threshold_by_variant", grouped(changed, "variant", "threshold_lower threshold_higher tiles_up tiles_down "
         "oldq_FP oldq_outside oldq_FN oldq_short_E flips_on_inside flips_off_inside flips_on_unqueued "
         "flips_off_unqueued new_covered_events new_covered_up_tile_direct new_covered_no_up_tile"))
    strata = list(read("synth/strata.csv", None))
    save("fixed", (r for r in strata if r["stage"] == "confirm" and r["table"] == "fixed_summary"),
         "task quantity n n_units delta lo hi drop_min draws_valid")
    save("variants", grouped((r for r in files.values() if bi(r) and r["method"] in ("R", "N0")),
                             "variant method", cols))
    save("veto", grouped(read("veto.csv"), "set", "deleted deleted_FP deleted_true FP outside FN lost_last_cover "
                         "lost_exact one_lost_cover two60_lost_cover long_lost_cover one_lost_exact "
                         "two60_lost_exact long_lost_exact"))
    veto = index(read("veto.csv"), "key set")
    peaks = index(read("peaks.csv"), "key method")
    ceilings = index(read("ceiling.csv"), "key bin")
    for k in keys:
        ref = risk0(k, "N0")
        check(veto[k, "ctrl"]["deleted"] == veto[k, "protected"]["deleted"], k)
        check(added[k, "P"] == added[k, "P_count"] == added[k, "P_same"], k)
        for m in MARK:
            r = peaks[k, m]
            check(integer(r["anchors"]) == integer(ref["alerts"]) and integer(r["anchor_exact_lost"]) == 0, k)
            check(added[k, m] == integer(r["added"]) ==
                  sum(integer(r[c]) for c in ("wasted", "duplicate", "new_distinct_events")), (k, m))
            for width in ("one", "two60", "short"):
                cap = ceilings[k, width]
                check(integer(cap["original"]) == integer(ref[width + "_E"]) <= integer(r[width + "_E"])
                      <= integer(cap["after_budget"]) <= integer(cap["all_candidates"])
                      <= integer(cap["any_position"]) <= integer(cap["covered"]) == integer(ref[width + "_C"]),
                      (k, width))
    save("marks", grouped(peaks.values(), "variant method", "added wasted duplicate new_distinct_short "
                          "new_distinct_events one_E two60_E short_E long_E anchor_exact_lost"))
    save("ceilings", grouped(ceilings.values(), "variant bin",
                             "N original P_new after_budget all_candidates any_position covered"))

    events = index((r for r in read("events.csv.gz") if bi(r) and r["method"] in ("N0", "R", "R_up", "R_down")),
                   "key event_id method")
    losses, counts, overlap = [], defaultdict(Counter), Counter()
    for k in sorted(keys):
        for j in range(integer(risk0(k, "N0")["events"])):
            n, r, up, down = (events[k, str(j), m] for m in ("N0", "R", "R_up", "R_down"))
            check(len({e["width"] for e in (n, r, up, down)}) == 1, k)
            width = integer(n["width"])
            b = "one" if width == 1 else "two60" if width <= 60 else "long"
            check(n["width_bin"] == b, k)
            for flag, label in (("covered", "cover_transition"), ("exact", "exact_transition")):
                val = integer(r[flag])
                check(r[label] == ("neither", "new", "lost", "both")[2 * integer(n[flag]) + val], k)
                counts[k][flag] += val
            if r["exact_transition"] == "lost":
                t = drift[k, "R"]
                losses.append(dict(unit=r["unit"], variant=r["variant"], event_id=j, width=width,
                                   reason=r["lost_reason"], distance=r["peak_distance"],
                                   up_overlap=r["up_tile_intersects"], down_overlap=r["down_tile_intersects"],
                                   up_only_exact=up["exact"], down_only_exact=down["exact"],
                                   tiles_up=t["tiles_up"], tiles_down=t["tiles_down"], drift=t["thr_drift"],
                                   new_unqueued_points=t["flips_on_unqueued"], oldq_short=t["oldq_short_E"],
                                   N0_short=risk0(k, "N0")["short_E"], R_short=risk0(k, "R")["short_E"]))
            for v in ("ctrl", "protected", "unprotected"):
                for field in ("last_cover", "exact"):
                    counts[k][v, field] += integer(n[f"V_{v}_{field}_lost"])
            for m in MARK:
                hit = integer(n[m + "_exact"])
                check(integer(n["exact"]) <= hit <= integer(n["covered"]), (k, m))
                counts[k][m, b] += hit
            if width <= 60 and n["exact"] == "0":
                overlap[b, integer(n["P_exact"]), integer(n["P_same_exact"])] += 1
        for flag in ("exact", "covered"):
            check(counts[k][flag] == integer(risk0(k, "R")[flag]), k)
        for v in ("ctrl", "protected", "unprotected"):
            for field in ("last_cover", "exact"):
                check(counts[k][v, field] == integer(veto[k, v]["lost_" + field]), k)
        for m in MARK:
            for b in ("one", "two60", "long"):
                check(counts[k][m, b] == integer(peaks[k, m][b + "_E"]), (k, m, b))
    check(len(events) == 4 * 1344, "event identities")
    save("lost", losses)
    save("overlap", (dict(width=b, P=p, P_same=s, events=overlap[b, p, s])
                     for b, p, s in product(("one", "two60"), (0, 1), (0, 1))))

    # gen_synth.T4_GAPS and veval.changes: pair 0 = cycle 9, pair 1 = cycle 15.
    # nf.runs orders truth by time, so T4 event IDs (0,1) and (2,3) form the two pairs.
    # Do not use the fixed-question gap schedule. Do not equate extra_exact with both peaks hit.
    layers = []
    hist = Counter()
    for r in strata:
        if r["table"] != "P_layer_by_pair" or r["key"] not in keys:
            continue
        k, pair = r["key"], integer(r["pair"])
        parity = integer(roster[k,]["base"]) % 2
        gap = ((1, 4), (12, 32))[parity][pair]
        check(r["variant"] == roster[k,]["variant"], k)
        layers.append(dict(r, gap=gap, pairs=1))
        if r["variant"] == "T5":
            check(integer(events[k, str(pair), "N0"]["width"]) == gap + 10, k)
            continue
        check(r["variant"] == "T4", k)
        for method in ("N0", "R") + MARK:
            src = "R" if method == "R" else "N0"
            col = "exact" if method in ("N0", "R") else method + "_exact"
            pair_rows = [events[k, str(2 * pair + j), src] for j in (0, 1)]
            check(all(e["width"] == "5" for e in pair_rows), k)
            hits = sum(integer(e[col]) for e in pair_rows)
            hist[gap, method, hits] += 1
    check(len(index(layers, "key pair")) == 256, "T4/T5 pairs")
    save("funnel", grouped(layers, "variant gap", "pairs both_alarmed same_segment in_candidates sent chosen "
                           "extra_exact duplicate_same_event"))
    hist_rows = []
    for gap, method in product((1, 4, 12, 32), ("N0", "R") + MARK):
        miss, one, both = (hist[gap, method, i] for i in range(3))
        check(miss + one + both == 32, (gap, method))
        hist_rows.append(dict(gap=gap, method=method, none_hit=miss, one_hit=one, both_hit=both))
    save("double_hits", hist_rows)
    for m in ("N0", "R") + MARK:
        events_hit = sum(row["one_hit"] + 2 * row["both_hit"] for row in hist_rows if row["method"] == m)
        src = (r for r in (files.values() if m == "R" else peaks.values()) if r["variant"] == "T4"
               and r["method"] == m and (m != "R" or bi(r)))
        check(events_hit == sum(integer(r["short_E"]) for r in src), m)
    failed = {}
    for task in ("P", "R"):
        info = decision["confirm"][task]
        failed[task] = {n for n, c in info["conditions"].items() if not c["ok"]}
        check(failed[task] == set(info["failed"]) and info["status"] == rel[task + "_status"], task)
    check(failed["R"] == {"two60_exact_not_down"} and integer(main["two60_E",]["delta_count"]) == -2, "R stop")
    check(failed["P"] == {"new_short_P>P_same", "wasted_P<=P_same"}, "P stop")
    for metric in ("wasted", "new_distinct_short"):
        for ctrl in MARK[1:]:
            row, = (r for r in pairs if r["method"] == "P" and r["ref_method"] == ctrl and r["metric"] == metric)
            for arm, side in (("P", "left_value"), (ctrl, "right_value")):
                check(sum(integer(peaks[k, arm][metric]) for k in keys) == integer(row[side]), (metric, arm))
    print("1,344 event IDs, V losses, retained anchors, ceilings and 128 T4 pairs reconciled.")
    print("Lab gates:", {t: summary["status"] for t, summary in decision["confirm"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("dest", type=Path, help="new output directory")
    args = p.parse_args()
    check(digest(args.archive.read_bytes()) == ZIP, "unexpected release")
    args.dest.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.archive) as archive:
        review(archive, args.dest)
