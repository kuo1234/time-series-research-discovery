"""Standard-library checks on anonymised NIGHT16.1 tables, independent of the scoring host."""
import csv
from collections import defaultdict
from itertools import product
from math import fsum, isclose, isfinite

PANELS = dict(U350=350, U279=279, OTHER71=71, OMIT30=320, CLEAN16=16)
SOURCES = 23
DRAWS = 10000
BASELINE = dict(total=18160361, events=16308, boxes=1902, hit_boxes=942, points=1908840,
                normal=1488905, empty=960, truth_single=11536, truth_short=13640, truth_long=2668,
                single=1312, short=1907, long=1101, d0_centers=5551, d0_single=72,
                d0_short=449, d0_long=619)
ARMS = ("M2", "J14", "R_FLOOR", "R15", "R_IN", "R_OUT", "R_TAPER", "R_ALL",
         "L8", "L30", "L60", "R16", "R_NOF", "R_SHIFT", "R_PICK", "R_PICK16", "R_SAFE16")
MODES = ("Bi", "CAP240")
REFS = ("M2", "J14", "R_FLOOR")
PRIMARY = ("R16", "R_SAFE16")
ALPHAS = ("0.1", "0.01", "0.001")
BUDGETS = ("0.1", "points", "boxes_points")
POLICIES = (*ALPHAS, "points", "boxes_points", "fixed_cut", "fixed_boxes")
INDEX = ("panel", "mode", "policy", "arm", "reference")
F1 = dict(author=("edges", "empty", "missed"), one=("tp11", "fp11", "fn11"),
          point=("tp_points", "normal", "fn_points"))


def check(value, message):
    if not value:
        raise ValueError("NIGHT16.1 alarm: "+message)


def eq(a, b, label):
    if a == "NA" or b == "NA":
        check(a == b, label)
    else:
        check(isclose(a, b, abs_tol=1e-11, rel_tol=1e-11), label)


def ratio(a, b):
    return a/b if b else "NA"


def score(row, metric):
    a, b, c = (row[k] for k in F1[metric])
    return 2*a/(2*a+b+c) if a else 0


def rows(root, name):
    with (root/(name+".csv")).open(encoding="utf8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        check(fields and len(fields) == len(set(fields)) and set(INDEX+("status", "n")) <= set(fields),
              name+" columns")
        for row in reader:
            check(None not in row and None not in row.values(), name+" row width")
            check(row.get("version") == "NIGHT16.1" and row.get("missing") == "0", name+" version/missing")
            for k, v in row.items():
                if k == "version":
                    continue
                if k in INDEX+("status", "reason", "subgroup", "metric", "level") or v == "NA":
                    continue
                x = float(v)
                check(isfinite(x), name+" numeric")
                row[k] = int(x) if x.is_integer() else x
            check(row["status"] == "PASS" or
                  (name == "alarm_gate" and row["status"] == "FAIL" and row["reason"]) or
                  (name == "alarm_subgroups" and row["status"] in ("NOT_RUN", "INSUFFICIENT") and row["reason"]),
                  name+" status")
            yield row


def table(root, name, expected, extra=()):
    result = {}
    for row in rows(root, name):
        key = tuple(row[k] for k in INDEX+extra)
        check(key not in result and row["n"] == PANELS[key[0]], name+" duplicate/size")
        result[key] = row
    check(set(result) == set(expected), name+" coverage")
    return result


def check_costs(t):
    for (panel, mode, policy, arm, ref), d in t.items():
        b = t[panel, mode, "0.1", "M2", ref]
        for k in ("total", "truth_points", "normal_total", "events"):
            eq(d[k], b[k], "denominator")
        for total, a, c in (("total", "truth_points", "normal_total"), ("points", "tp_points", "normal"),
                            ("truth_points", "tp_points", "fn_points"), ("boxes", "hit_boxes", "empty"),
                            ("boxes", "tp11", "fp11"), ("events", "tp11", "fn11"),
                            ("boxes", "peak_hits", "peak_normal"), ("n", "triggered", "abstained"),
                            ("edges", "hit_boxes", "extra_edges")):
            check(d[total] == d[a]+d[c] and min(d[a], d[c]) >= 0, "budget/accounting")
        eq(d["normal_per_10k"], ratio(10000*d["normal"], d["normal_total"]), "normal rate")
        eq(d["fpr"], ratio(d["normal"], d["normal_total"]), "FPR")
        eq(d["identical_rate"], d["identical"]/d["n"], "mask and peaks")
        check(0 <= d["identical"] <= d["n"]-d["changed"] and
              (arm != ref or d["identical"] == d["n"]), "readout equality")
        eq(d["empty_rate"], ratio(d["empty"], d["boxes"]), "empty rate")
        eq(d["empty_per_10k"], ratio(10000*d["empty"], d["total"]), "empty per 10k")
        if policy in ("points", "boxes_points", "fixed_boxes"):
            eq(d["points"], b["points"], "point budget")
            check(d["same_points"] == d["n"], "per-file point budget")
        if policy in ("boxes_points", "fixed_boxes"):
            eq(d["boxes"], b["boxes"], "box budget")
            check(d["same_boxes"] == d["n"], "per-file box budget")
        if policy == "fixed_boxes":
            check(d["changed"] == 0 and d["normal"] == b["normal"], "fixed boxes")
        if policy != "boxes_points":
            check(d["fallback"] == 0 and d["weight_mean"] == 1, "unexpected readout fallback")
        if panel == "CLEAN16":
            check(d["truth_points"] == d["events"] == d["hit_boxes"] == 0 and
                  d["points"] == d["normal"] and d["empty"] == d["boxes"], "clean denominator")
        else:
            for kind in F1:
                eq(d[kind+"_micro"], score(d, kind), "micro "+kind)
                check(0 <= d[kind+"_file"] <= 1, "file F1")


def paired(t):
    for (panel, mode, policy, arm, ref), d in t.items():
        b = t[panel, mode, policy, ref, ref]
        other = t[panel, mode, policy, arm, "M2"]
        check(d["single"]+d["short2"] == d["short"] and
              d["truth_long"]+d["truth_short"] == d["events"] and
              d["missed"]+d["long"]+d["short"] == d["events"] and
              d["peak_single"] <= d["within1_single"] <= d["within30_single"] and
              d["peak_single"] <= d["patch60_single"] and d["peak_single"] <= d["shift61_single"] and
              d["peak_hits"] == d["peak_short"]+d["peak_long"]+d["repeat_peaks"], "distinct events")
        for prefix in ("truth_", "d0_", "", "peak_", "gain_", "lost_", "gain_peak_", "lost_peak_"):
            eq(d[prefix+"single"]+d[prefix+"short2"], d[prefix+"short"], "short composition")
        for g in ("single", "short2", "short", "long"):
            check(0 <= d["peak_"+g] <= d[g] <= d["truth_"+g], "event bounds")
            for k in (g, "peak_"+g):
                gain, lost = d["gain_"+k], d["lost_"+k]
                check(d[k] == other[k] == b[k]+gain-lost and 0 <= lost <= b[k] and
                      0 <= gain <= d["truth_"+g]-b[k], "event gross churn")
                if arm == ref:
                    check(not (gain or lost), "self churn")
            eq(d["peak_"+g], d["d0_"+g]+d["gain_vs_d0_"+g]-d["lost_vs_d0_"+g], "D0 churn")
        eq(d["common_long"], b["long"]-d["lost_long"], "common events")
        eq(d["covered_long"], b["covered_long"]-d["drop_points_long"]+d["increase_points_long"], "long points")
        eq(d["less_long"], d["drop_le25"]+d["drop_25_50"]+d["drop_gt50"], "drop partition")
        check(d["lost_long"] <= d["less_long"] and 0 <= d["fragmented_long"] <= d["fragments_long"]
              and d["full_long"] == d["single_box_full_long"] <= d["long"] and
              0 <= d["max_drop_fraction_long"] <= 1 and d["sum_iou_long"] <= d["long"]+1e-9,
              "long geometry")
        for key, field, den in (("event_coverage", "sum_fraction_long", "truth_long"),
                                ("point_coverage", "covered_long", "long_points"),
                                ("best_iou_mean", "sum_iou_long", "truth_long"),
                                ("gap_mean", "sum_gap_long", "truth_long"),
                                ("start_mae", "start_abs_long", "long"), ("end_mae", "end_abs_long", "long")):
            eq(d[key], ratio(d[field], d[den]), key)
        if panel == "U350":
            for k in ("total", "points", "normal", "empty", "events", "boxes", "tp11", "edges",
                      "short", "single", "long", "lost_long", "lost_peak_long", "peak_single",
                      "covered_long", "sum_fraction_long", "fragments_long"):
                eq(d[k], sum(t[p, mode, policy, arm, ref][k] for p in ("U279", "OTHER71")), "split "+k)


def source_checks(root, t, real):
    groups = defaultdict(dict)
    for row in rows(root, "f1_source"):
        key = tuple(row[k] for k in INDEX)
        g = row["source_group"]
        check(key in t and key[-1] == "M2" and g not in groups[key] and row["n"] > 0, "source roster")
        for k in F1:
            eq(row[k], score(row, k), "source F1")
        groups[key][g] = row
    expected = set(product(real, MODES, POLICIES, ARMS, ("M2",)))
    check(set(groups) == expected, "source rows")
    for key, block in groups.items():
        d = t[key]
        n = d["sources"]
        check(set(block) == set(range(1, n+1)) and (key[0] != "U350" or n == SOURCES), "sources")
        for k in ("n", "events", "points", "normal", "boxes", "empty", "edges", "missed",
                  "tp11", "fp11", "fn11", "tp_points", "fn_points", "single", "short", "long",
                  "peak_single", "peak_short", "peak_long", "covered_long", "sum_fraction_long"):
            eq(fsum(v[k] for v in block.values()), d[k], "source sum "+k)
        for k in F1:
            eq(fsum(v[k] for v in block.values())/n, d[k+"_source"], "source macro")
    keys = product(real, MODES, ("retrospective",), ARMS, ("absolute",), ("author", "one"))
    for (panel, mode, _, arm, _, metric), row in table(root, "alarm_alpha_best", keys, ("metric",)).items():
        blocks = [groups[panel, mode, p, arm, "M2"] for p in ALPHAS]
        scores = [[block[i][metric] for block in blocks] for i in range(1, row["sources"]+1)]
        eq(row["best_source"], fsum(map(max, scores))/len(scores), "retrospective mean")
        for j, name in enumerate(("alpha_1", "alpha_01", "alpha_001")):
            eq(row[name], sum(s.index(max(s)) == j for s in scores), "retrospective choice")
    return groups


def diagnostics(root, t, clean, real):
    expected = product(real, MODES, ("0.1",), ARMS, REFS)
    loss = table(root, "alarm_loss", expected)
    for key, row in loss.items():
        panel, mode, policy, arm, ref = key
        d, b = t[key], t[panel, mode, policy, ref, ref]
        for prefix, field in (("contact_", "long"), ("peak_", "peak_long")):
            stages = ["raw", "smooth", "fixed_cut", "threshold", "recut"]
            if prefix == "peak_":
                stages.append("peak")
            eq(row[prefix+"old"], b[field], "stage denominator")
            eq(sum(row[prefix+s] for s in stages), d["lost_"+field], "first loss")
            check(row[prefix+"recut"] == 0, "recut contact")
        eq(row["peak_lost_no_contact"]+row["peak_lost_still_hit"], d["lost_peak_long"], "lost peaks")
        eq(row["cut_extra_points"], d["points"]-t[panel, mode, "fixed_cut", arm, ref]["points"],
           "threshold movement")
        check(row["std_down_points_up"] <= min(row["std_down"], row["points_up"]), "scale diagnosis")
        if arm == "R_SAFE16" and ref == "M2":
            check(row["possible_loss"] == d["lost_long"] == 0, "R_SAFE16 fixed guarantee")
    steps = (1, .5, .25, .125, .0625, 0)
    keys = [(p, m, policy, a, "M2", w) for p, m, a, w in product(PANELS, MODES, ARMS, steps)
            for policy in (("boxes_points", "0.1") if a == "R_SAFE16" else ("boxes_points",))]
    weights = table(root, "alarm_weights", keys, ("weight",))
    records = defaultdict(list)
    for row in rows(root, "alarm_readout"):
        k = tuple(row[j] for j in INDEX)
        check(row["n"] == 1 and k[2] == "boxes_points" and k+(row["weight"],) in weights and
              row["identical"] in (0, 1) and row["changed"] in (0, 1) and
              row["identical"] + row["changed"] <= 1, "file readout")
        records[k].append(row)
    for k in set(key[:-1] for key in keys):
        block = [weights[k+(w,)] for w in steps]
        d = clean[k] if k[0] == "CLEAN16" else t[k]
        remaining = d["n"]
        for row in block:
            check(row["try"] == remaining and 0 <= row["take"] <= remaining, "weight ladder")
            remaining -= row["take"]
            if k[2] == "0.1":
                check(row["level"] == "raw" and row["bi"]+row["cap"]-row["both"] == remaining,
                      "raw safety rejections")
                other = weights[k[:1]+("Bi",)+k[2:]+(row["weight"],)]
                check(all(row[j] == other[j] for j in ("take", "bi", "cap", "both", "no_increment")),
                      "two smoothers one curve")
        check(not remaining, "incomplete weights")
        if k[2] == "boxes_points":
            for field in ("n", "identical", "changed"):
                eq(sum(r[field] for r in records[k]), d[field], "file "+field)
            for step in block:
                eq(sum(r["weight"] == step["weight"] for r in records[k]), step["take"], "file weights")
            eq(d["weight_mean"], sum(r["take"]*r["weight"] for r in block)/d["n"], "readout mean")
            eq(d["full_fallback"], block[-1]["take"], "readout full")
            eq(d["fallback"], d["n"]-block[0]["take"], "readout partial")


def gate_checks(root, t, clean):
    keys = product(("U350",), MODES, BUDGETS, ARMS, ("M2",))
    for key, row in table(root, "alarm_gate", keys).items():
        d, b = t[key], t[key[:3]+("M2", "M2")]
        x, y = (clean["CLEAN16", key[1], key[2], a, "M2"] for a in (key[3], "M2"))
        tests = dict(zero_contact=not d["lost_long"], zero_peak=not d["lost_peak_long"],
                     event_ok=d["sum_fraction_long"] >= b["sum_fraction_long"],
                     point_cover_ok=d["covered_long"] >= b["covered_long"],
                     fragments_ok=d["fragments_long"] <= b["fragments_long"])
        check(row["long_pass"] == all(tests.values()), "retention gate")
        tests.update(normal_down=d["normal"] < b["normal"], empty_down=d["empty"] < b["empty"],
                     author_up=d["author_source"] > b["author_source"], one_up=d["one_source"] > b["one_source"],
                     point_file_ok=d["point_file"] >= b["point_file"], point_micro_ok=d["point_micro"] >= b["point_micro"],
                     short_ok=not d["lost_short"], short_peak_ok=not d["lost_peak_short"],
                     single_added=d["peak_single"] > b["peak_single"],
                     clean_ok=all(x[k] <= y[k] for k in ("normal", "empty", "triggered")))
        check(all(row[k] == x for k, x in tests.items()) and
              row["alarm_pass"] == all(tests.values()) == (row["status"] == "PASS") and
              row["reason"] == ";".join(k for k, value in tests.items() if not value), "combined alarm gate")
    keys = product(("U350",), MODES, POLICIES, ("R15",), ("R_IN+R_OUT-J14",))
    for key, row in table(root, "alarm_interaction", keys).items():
        for field in row.keys()-set(INDEX)-{"n", "status", "version", "missing"}:
            a, b, c, e = [t[key[:3]+(arm, "M2")][field] for arm in ("R15", "R_IN", "R_OUT", "J14")]
            eq(row[field], "NA" if "NA" in (a, b, c, e) else fsum([a, -b, -c, e]), "interaction")


def fraction(d, metric):
    if metric in ("author_source", "one_source"):
        return d[metric.split("_")[0]], 1
    if metric == "point_micro":
        return 2*d["tp_points"], 2*d["tp_points"]+d["normal"]+d["fn_points"]
    fields = dict(normal_rate=("normal", "normal_total"), empty_rate=("empty", "boxes"),
                  event_coverage=("sum_fraction_long", "truth_long"),
                  point_coverage=("covered_long", "long_points"))
    x, y = fields.get(metric, (metric, "n"))
    return d[x], d[y]


def intervals(root, blocks):
    metrics = ("points normal empty boxes single short long peak_single peak_short peak_long "
               "fragments_long point_f1 author_source one_source point_micro normal_rate empty_rate "
               "event_coverage point_coverage").split()
    expected = [("U350", m, p, a, r, f)
                for m, p, a, f in product(MODES, BUDGETS, REFS+PRIMARY, metrics)
                for r in (("absolute", *REFS) if a in PRIMARY else ("absolute",))]
    ci = table(root, "alarm_ci", expected, ("metric",))
    comparisons = {k for k in ci if k[4] != "absolute"}
    leave = defaultdict(dict)
    tails = defaultdict(dict)
    for name, field, dest in (("alarm_leave", "source_group", leave), ("alarm_tail", "rank", tails)):
        for row in rows(root, name):
            k = tuple(row[j] for j in INDEX+("metric",))
            check(k in comparisons and row[field] not in dest[k], "sensitivity index")
            dest[k][row[field]] = row
    for k, d in ci.items():
        check(d["sources"] == SOURCES and d["draws"] == DRAWS and 0 <= d["valid_draws"] <= DRAWS,
              "cluster draws")
        eq(d["invalid_draws"], DRAWS-d["valid_draws"], "invalid replicates")
        if d["valid_draws"]:
            check(d["low"] <= d["high"], "CI order")
        metric, arm, ref = k[-1], k[3], k[4]
        ids = range(1, SOURCES+1)
        def values(a):
            group = blocks[k[:3]+(a, "M2")]
            return [fraction(group[i], metric) for i in ids]
        x = values(arm)
        y = values(ref) if k in comparisons else [(0, 1)]*SOURCES
        def delta(selected):
            def avg(v):
                return ratio(fsum(v[i-1][0] for i in selected), fsum(v[i-1][1] for i in selected))
            a, b = avg(x), avg(y)
            return a-b if "NA" not in (a, b) else "NA"
        eq(d["mean"], delta(ids), "CI estimate")
        valid = [s for s in (delta([i]) for i in ids) if s != "NA"]
        eq(len(valid), d["valid_sources"], "CI source denominator")
        eq(d["source_equal"], ratio(fsum(valid), len(valid)), "CI source equal")
        without = [delta(set(ids)-{i}) for i in ids]
        valid_loo = [v for v in without if v != "NA"]
        eq(d["loo_min"], min(valid_loo, default="NA"), "leave minimum")
        eq(d["loo_max"], max(valid_loo, default="NA"), "leave maximum")
        if k not in comparisons:
            continue
        if metric in metrics[:11]:
            # Compare integer counts directly; multiplying a difference of rounded
            # file means by n can amplify cancellation even when all counts agree.
            check(d["total_delta"] == sum(a[0]-b[0] for a, b in zip(x, y)), "paired totals")
            check(d["total_low"] <= d["total_high"], "total interval")
        check(d["win"]+d["loss"]+d["tie"] == d["valid_files"] <= d["n"] and
              d["source_win"]+d["source_loss"]+d["source_tie"] == d["valid_sources"], "win/loss/tie")
        check(set(leave[k]) == set(ids), "leave count")
        eq(sum(v["n"] for v in leave[k].values()), d["n"], "leave sample")
        for i in ids:
            eq(leave[k][i]["source_delta"], delta([i]), "source delta")
            eq(leave[k][i]["without_delta"], without[i-1], "leave delta")
        if d["mean"] != "NA":
            eq(fsum(v["contribution"] for v in leave[k].values()), d["mean"], "source contribution")
        trimmed = {i for i in ids if leave[k][i]["removed"]}
        check(len(trimmed) == d["trim_n"] <= 2, "trim count")
        eq(d["trim"], delta(set(ids)-trimmed), "trimmed statistic")
        check(set(tails[k]) == set(range(1, 1+min(10, d["valid_files"]))), "tail count")
        vals = [d["direction"]*tails[k][i]["delta"] for i in sorted(tails[k])]
        check(sorted(vals) == vals, "worst ordering")
    keys = [k for k in comparisons if k[-1] in ("author_source", "one_source")
            and k[4] == "M2" and k[2] in ("0.1", "points")]
    tests = table(root, "alarm_holm", keys, ("metric",))
    prev = 0
    for i, r in enumerate(sorted(tests.values(), key=lambda v: v["p"])):
        check(r["family_size"] == len(keys) == 16 and r["draws"] == DRAWS and 0 < r["p"] <= 1, "Holm family")
        eq(r["delta"], ci[tuple(r[j] for j in INDEX+("metric",))]["mean"], "Holm delta")
        prev = min(1, max(prev, r["p"]*(len(keys)-i)))
        eq(prev, r["holm"], "Holm adjusted")


def subgroups(root, t):
    splits = [("short", "mixed", "long1_5", "long6"), ("zero", "below_1pct", "at_least_1pct"),
              ("substitute", "two_scales"), ("duplicate_scale", "distinct_scale"),
              ("near", "no_near"), ("high_g", "low_g"), ("sparse", "other_signal"),
              ("T_lt_24100", "T_24100_99999", "T_ge_100000")]
    cells = defaultdict(dict)
    for row in rows(root, "alarm_subgroups"):
        k = tuple(row[j] for j in INDEX)
        label = row["subgroup"]
        check(0 <= row["sources"] <= min(row["n"], SOURCES) and
              (row["sources"] == 1) == (row["status"] == "INSUFFICIENT"), "subgroup sources")
        check(label not in cells[k] and (row["n"] == 0) == (row["status"] == "NOT_RUN") and
              row["denominator"] == PANELS["U350"], "subgroup roster")
        cells[k][label] = row
    check(set(cells) == set(product(("U350",), MODES, BUDGETS, PRIMARY, REFS)), "subgroups")
    for k, rows_by_group in cells.items():
        check(set(rows_by_group) == set(sum(splits, ())), "subgroup labels")
        d, b = t[k], t[k[:3]+(k[4], k[4])]
        for labels in splits:
            block = [rows_by_group[g] for g in labels if rows_by_group[g]["n"]]
            eq(sum(v["n"] for v in block), d["n"], "partition")
            for name in ("points", "normal", "boxes", "empty", "short", "long", "peak_single",
                         "peak_long", "fragments_long", "covered_long", "point_f1"):
                target = ((d["point_file"]-b["point_file"])*d["n"] if name == "point_f1" else d[name]-b[name])
                eq(fsum(v["delta_"+name] for v in block), target, "group total")
                eq(fsum(v["contribution_"+name] for v in block), target/d["n"], "group contribution")
            for name in ("lost_long", "lost_peak_long", "lost_short", "lost_peak_short"):
                eq(sum(v[name] for v in block), d[name], "group losses")


def verify(root):
    """Raise ValueError on broken denominators, pairings, weights, or decisions."""
    from pathlib import Path
    root = Path(root)
    real = tuple(p for p in PANELS if p != "CLEAN16")
    keys = set(product(real, MODES, POLICIES, ARMS, REFS))
    t = table(root, "alarm", keys)
    for name in ("protection", "long_tail"):
        for key, row in table(root, name, keys).items():
            check(all(row[k] == t[key][k] for k in t[key].keys() & row.keys()), "cross-table mismatch")
            t[key].update(row)
    for field, target in BASELINE.items():
        eq(t["U350", "Bi", "0.1", "M2", "M2"][field], target, "baseline "+field)
    clean = table(root, "clean", product(("CLEAN16",), MODES, POLICIES, ARMS, REFS))
    check_costs(t)
    check_costs(clean)
    paired(t)
    blocks = source_checks(root, t, real)
    diagnostics(root, t, clean, real)
    gate_checks(root, t, clean)
    intervals(root, blocks)
    subgroups(root, t)
    cost, = rows(root, "alarm_cost")
    n = PANELS["U350"]+PANELS["CLEAN16"]
    check(cost["n"] == cost["baseline_replays"] == n and cost["windows_checked"] == PANELS["U350"]
          and cost["workers"] == 1 and cost["new_forwards"] == 0 and cost["readouts"] == n*34
          and cost["prototype_readouts"] == 34 and cost["issue_evaluations"] == n*170
          and cost["diagnostic_evaluations"] == n*68 and 4*n <= cost["safe_audit_readouts"] <= 12*n
          and min(cost["elapsed_s"], cost["cpu_s"], cost["peak_mib"]) > 0, "cost")
    eq(cost["input_points"], sum(tab[p, "Bi", "0.1", "M2", "M2"]["total"]
                                 for tab, p in ((t, "U350"), (clean, "CLEAN16"))), "input points")
    return True
