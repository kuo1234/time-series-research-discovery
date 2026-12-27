"""Standalone public checks for NIGHT14 alarm tables. Standard library only."""
from collections import Counter, defaultdict
import csv
import gzip
import math
from pathlib import Path
import sys

SOURCES = 23
DRAWS = 10000
HISTORY = dict(total=18160361, boxes=1902, points=1908840, normal=1488905, empty=960,
               events=16308, truth_single=11536, truth_short=13640, truth_long=2668,
               single=1312, short=1907, long=1101, d0_centers=5551,
               d0_single=72, d0_short=449, d0_long=619)
MODES = ("Bi", "CAP240")
ALPHA = ("a0.1", "a0.01", "a0.001")
POLICIES = (*ALPHA, "points", "boxes_points")
FAMILIES = (("C_LONG", "C_JOINT", "P0", "strong"), ("P1_CORE", "J14", "J14", "mix"))
VETOS = ("P0_WIDTH", "P0_HEIGHT", "P0_VETO")
ARMS = ("M2 W2 R7 PERM LOCAL CAP240 C_LONG C_SHORT C_JOINT P1_CORE P1_ALL P1_CAP "
        "P1_RANDOM P1_TAPER J_STRONG J_WEAK J14 J_SHIFT P0_KEEP P0_ROLL J14_KEEP J14_ROLL").split()
EXTRA = ("P1_FILE_S", "P1_BAND_CAP", "LOCAL_STRONG", "LOCAL_MIX")
GAPS = ("1", "2-5", "6-60", "gt60", "none")
SIZES = ("single", "short2", "long")
PANELS = dict(U350=350, U279=279, OTHER71=71, OMIT30=320, CLEAN16=16)


def references(arm):
    yield "M2"
    if arm in ("C_LONG", "C_SHORT"):
        yield "PERM"
    elif arm == "C_JOINT" or arm.startswith("P0_"):
        yield "C_LONG"
    elif arm.startswith("J"):
        yield "P1_CORE"
    elif arm not in ("M2", "LOCAL"):
        yield "LOCAL"
    if arm in ("P1_CORE", "J14"):
        yield "W2"
        yield "R7"
        yield "P1_RANDOM" if arm == "P1_CORE" else "LOCAL"
    if arm.endswith(("_KEEP", "_ROLL")):
        yield "C_JOINT" if arm.startswith("P0") else "J14"
    if arm.endswith("_KEEP"):
        yield arm.replace("_KEEP", "_ROLL")
    if arm in EXTRA[:2]:
        yield "P1_CORE"
        yield "P1_CAP"
    elif arm in EXTRA[2:]:
        yield "J_STRONG" if arm == "LOCAL_STRONG" else "J14"


def reference_key(mode, policy, arm, ref):
    if ref == "M2_Bi":
        return "Bi", "a0.1", "M2", "M2"
    if policy not in POLICIES and ref not in VETOS:
        policy = "a0.1"
    return mode, policy, ref, "M2"


def keys(extra=False):
    for mode in MODES:
        for policy in POLICIES:
            for arm in (*ARMS, *(EXTRA if extra else ())):
                for ref in references(arm):
                    yield mode, policy, arm, ref
        for parent, child, name, _ in FAMILIES:
            for arm in (child, name+"_KEEP", name+"_ROLL"):
                for policy in ("parent_cut", "parent_mask"):
                    yield mode, policy, arm, parent
                yield mode, "m2_mask", arm, "M2"
                if mode == "CAP240":
                    yield mode, "original_mask", arm, "M2_Bi"
        for arm in VETOS:
            yield mode, "veto", arm, "M2"
        for ref in VETOS[:2]:
            yield mode, "veto", "P0_VETO", ref


def check(ok, what):
    if not ok:
        raise ValueError("alarm verification failed: "+what)


def same(x, y):
    return x == y or (x != "NA" and y != "NA" and math.isclose(float(x), float(y), abs_tol=1e-10, rel_tol=1e-10))


def ratio(x, y):
    return x/y if y else "NA"


def f1(x, y, z):
    return 2*x/max(1, 2*x+y+z)


def read(root, table):
    path = root/(table+".csv.gz")
    if not path.exists():
        path = root/(table+".csv")
    op = gzip.open if path.suffix == ".gz" else open
    check(path.is_file() and not path.is_symlink(), table)
    with op(path, "rt", encoding="utf8", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        required = {"panel", "arm", "reference", "mode", "policy", "n", "status", "domain"}
        private = {"key", "case", "file", "event", "event_id", "id", "path", "start", "end", "position", "p"}
        check(required <= set(names) and len(names) == len(set(names)) and not private.intersection(names), table)
        for row in reader:
            check(None not in row and row["domain"] == "alarm" and row["panel"] in PANELS, table)
            if table != "f1_source":
                check(int(row["n"]) == PANELS[row["panel"]], table+" denominator")
            yield row


def ident(r):
    return r["panel"], r["mode"], r["policy"], r["arm"], r["reference"]


def check_alarm(row):
    i = lambda k:int(row[k])
    n = i("n")
    check(i("events") == i("truth_short")+i("truth_long") == i("short")+i("long")+i("missed")
          and i("total") == i("truth_points")+i("normal_total")
          and i("truth_points") == i("tp_points")+i("fn_points")
          and i("points") == i("tp_points")+i("normal")
          and i("boxes") == i("empty")+i("hit_boxes") == i("peak_hits")+i("peak_normal")
          and i("boxes") == i("tp11")+i("fp11") and i("events") == i("tp11")+i("fn11")
          and i("triggered")+i("abstained") == n and i("external") == n
          and i("repeat_peaks") == i("peak_hits")-i("peak_short")-i("peak_long")
          and i("fallback") == i("partial_fallback")+i("full_fallback") <= n, "alarm counts")
    for prefix in ("truth_", "", "peak_", "d0_", "gain_", "lost_", "gain_peak_", "lost_peak_"):
        check(i(prefix+"short") == i(prefix+"single")+i(prefix+"short2"), "short partition")
    for name in SIZES:
        check(0 <= i("peak_"+name) <= i(name) <= i("truth_"+name), "event hits")
    check(same(row["point_micro"], f1(i("tp_points"), i("normal"), i("fn_points"))) and
          same(row["false_per_10k"], ratio(10000*i("normal"), i("normal_total"))) and
          same(row["empty_rate"], ratio(i("empty"), i("boxes"))), "point and false rates")
    policy = row["policy"]
    if policy in ("points", "boxes_points", "parent_mask", "m2_mask", "original_mask"):
        check(i("same_points") == n, "equal points")
        if policy != "points":
            check(i("same_boxes") == n, "equal boxes")
    if policy.endswith("_mask"):
        check(i("changed") == 0, "frozen geometry")
    if policy != "boxes_points":
        check(i("fallback") == 0, "unexpected fallback")
    check(row["status"] == ("normal_only" if row["panel"] == "CLEAN16" else "ok"), "alarm status")


def sources(root, alarms, expected):
    sums, scores = defaultdict(Counter), {}
    oracle = {}
    seen = set()
    aliases = {f"S{i+1:02}" for i in range(SOURCES)}
    for r in read(root, "f1_source"):
        k, alias = ident(r), r["source"]
        check(k in expected and alias in aliases and (k, alias) not in seen and int(r["n"]) > 0, "source roster")
        seen.add((k, alias))
        agg = sums[k]
        for name in ("n", "events", "truth_points", "points", "boxes", "edges", "empty", "missed",
                     "tp11", "fp11", "fn11", "tp_points", "normal", "fn_points"):
            agg[name] += int(r[name])
        for name, fields in (("author_f1", ("edges", "empty", "missed")), ("one_f1", ("tp11", "fp11", "fn11")),
                             ("point_micro", ("tp_points", "normal", "fn_points"))):
            args = [int(r[f]) for f in fields]
            check(same(r[name], f1(*args)) and int(r[name+"_zero_den"]) == int(not sum(args)), "source F1")
            agg[name+"_zero_den"] += int(not sum(args))
        agg["author_f1"] += float(r["author_f1"])
        agg["one_f1"] += float(r["one_f1"])
        agg["point_f1"] += float(r["point_f1"])*int(r["n"])
        agg["point_equal_source"] += float(r["point_f1"])
        if r["arm"] not in VETOS:
            lab = r["mode"], r["arm"], alias
            if r["policy"] in ALPHA and r["reference"] == "M2":
                scores[lab, r["policy"]] = float(r["author_f1"])
            best = r["oracle_policy"], float(r["author_oracle"])
            check(oracle.setdefault(lab, best) == best, "oracle changed")
            agg["author_oracle"] += best[1]
    check(len(seen) == SOURCES*len(expected), "missing sources")
    for lab, (policy, value) in oracle.items():
        best = max(ALPHA, key=lambda p:scores[lab, p])
        check(policy == best and same(value, scores[lab, best]), "three-alpha oracle")
    for k, agg in sums.items():
        for field, total in agg.items():
            den = SOURCES if field in ("one_f1", "author_f1", "author_oracle", "point_equal_source") else (
                agg["n"] if field == "point_f1" else 1)
            check(same(alarms[k][field], total/den), "source reconstruction "+field)


def events(root, alarms, real):
    seen = set()
    for r in read(root, "events_paired"):
        key, size, kind = ident(r), r["size"], r["kind"]
        d0 = kind == "peak_vs_D0"
        check(size in (*SIZES, "short") and kind in ("coverage", "peak", "peak_vs_D0")
              and (key, size, kind) not in seen, "event key")
        seen.add((key, size, kind))
        if d0:
            check(key[-1] == "D0", "D0 reference")
            arm = key[3]
            parent = "P1_CORE" if arm.startswith("J14") else "C_LONG"
            key = (*key[:4], parent if r["policy"] in ("parent_cut", "parent_mask") else "M2")
        check(key in real, "event panel")
        row = alarms[key]
        old = alarms[(key[0], *reference_key(*key[1:]))]
        field = ("peak_" if kind != "coverage" else "")+size
        gross = ("vs_d0_"+size) if d0 else field
        hit, prior, gain, lost, kept = [int(r[f]) for f in ("hit", "old", "gain", "lost", "kept")]
        check(hit == kept+gain == int(row[field]) and prior == kept+lost == int(old["d0_"+size if d0 else field])
              and int(r["net"]) == gain-lost and int(r["events"]) == int(row["truth_"+size])
              and gain == int(row["gain_"+gross]) and lost == int(row["lost_"+gross])
              and 0 <= int(r["max_lost"]) <= int(r["worst10_lost"]) <= lost
              and min(kept, gain, lost) >= 0, "gross event counts")
    d0 = sum(k[-1] == "M2" or k[2] in ("parent_cut", "parent_mask") for k in real)
    check(len(seen) == 8*len(real)+4*d0, "missing events")
    seen.clear()
    for r in read(root, "long_tail"):
        k = ident(r)
        check(k in real and k not in seen, "long event panel")
        seen.add(k)
        a, b = alarms[k], alarms[(k[0], *reference_key(*k[1:]))]
        check(int(r["covered_long"])-int(r["old_covered_long"]) ==
              int(r["increase_points_long"])-int(r["drop_points_long"]) and
              int(r["less_long"]) == sum(int(r[f]) for f in ("drop_le25", "drop_25_50", "drop_gt50")) and
              int(r["common_long"]) == int(r["old_long"])-int(r["lost_long"]) and
              int(r["long"]) == int(r["common_long"])+int(a["gain_long"]), "long paired counts")
        for prefix, row in (("", a), ("old_", b)):
            check(same(r[prefix+"long_weighted"], ratio(int(row["covered_long"]), int(row["long_points"])))
                  and same(r[prefix+"long_fraction"], ratio(float(row["sum_fraction_long"]), int(row["truth_long"])))
                  and same(r[prefix+"long_iou"], ratio(float(row["sum_iou_long"]), int(row["truth_long"]))),
                  "long rates")
            for field in ("start", "end", "best_start", "best_end"):
                metric = field+"_abs_long"
                c = prefix+"common_"+metric
                check(same(r[prefix+"mean_"+metric], ratio(int(row[metric]), int(row["long"])))
                      and same(r["mean_"+c], ratio(int(r[c]), int(r["common_long"]))), "long boundaries")
    check(seen == real, "missing long tails")


def diagnostics(root, alarms, expected):
    seen = set()
    groups = defaultdict(Counter)
    for r in read(root, "event_gaps"):
        k, size, gap = ident(r), r["size"], r["gap"]
        check(k in expected and size in SIZES and gap in GAPS and (k, size, gap) not in seen, "gap strata")
        seen.add((k, size, gap))
        v = groups[k, size]
        v["truth_"] += int(r["events"])
        for p in ("", "peak_"):
            check(int(r[p+"old"]) == int(r[p+"kept"])+int(r[p+"lost"]), "gap retention")
            v["gain_"+p] += int(r[p+"gain"])
            v["lost_"+p] += int(r[p+"lost"])
            v[p] += int(r[p+"kept"])+int(r[p+"gain"])
    check(len(seen) == len(expected)*len(SIZES)*len(GAPS), "missing gap strata")
    for (k, size), counts in groups.items():
        check(all(int(alarms[k][prefix+size]) == n for prefix, n in counts.items()), "gap reconstruction")
    flows, margins = {}, defaultdict(Counter)
    for r in read(root, "flow_before_after"):
        k, group = ident(r), r["group"]
        check(k[0] == "U350" and (k, group) not in flows, "flow key")
        flows[k, group] = r
        i = lambda field:int(r[field])
        check(i("events") == i("issued")+i("unissued"), "candidate partition")
        check(i("issued") == i("rank_better")+i("rank_worse")+i("rank_tied"), "issued ranks")
        if "gate_rejected" in r or HISTORY:
            check(i("unissued") == i("gate_rejected")+i("spacing_rejected")+i("quota_rejected"),
                  "pre-issuance gate partition")
        for phase in ("before", "after"):
            check(i("issued") == sum(i(phase+"_"+s) for s in ("competition", "excluded", "success"))
                  and i(phase+"_success") == i(phase+"_issued_peak")
                  and i(phase+"_both_cuts")+i(phase+"_own_only") == i(phase+"_own_cut"), "first failure")
        for stage in ("hit", "exact", "own_cut", "parent_cut", "in_box", "issued_peak"):
            check(i("after_"+stage) == i("both_"+stage)+i("gain_"+stage)
                  and i("before_"+stage) == i("both_"+stage)+i("lost_"+stage), "flow intersections")
        if k[2] in POLICIES and group in SIZES:
            check(i("after_exact") == int(alarms[k]["peak_"+group]) and
                  i("after_hit") == int(alarms[k][group]), "flow marginal")
    for k, group in flows:
        if group == "single":
            for field in flows[k, group].keys()-{"mode", "policy", "arm", "reference", "group", "n", "panel", "domain", "status"}:
                check(sum(int(flows[k, g][field]) for g in ("outside_single", "inside_miss_single", "d0_single"))
                      == int(flows[k, group][field]), "singleton state reconstruction")
    check(len(flows) == 2*5*(8+9)*6, "missing flow comparisons")
    for row in read(root, "peak_margins"):
        k, group = ident(row), row["group"]
        check((k, "single") in flows and group in (*SIZES, "normal"), "margin key")
        margins[k, group][row["metric"]] += int(row["candidates"])
    check(bool(margins), "no peak margin bins")
    for (k, g), totals in margins.items():
        check(len(totals) == 8 and len(set(totals.values())) == 1, "margin bins")
        if g == "single":
            check(totals["read_rank"] == int(flows[k, g]["issued"]), "margin singleton denominator")


def costs(root, alarms):
    seen = set()
    for r in read(root, "clean"):
        k = ident(r)
        check(k[0] == "CLEAN16" and k not in seen and k in alarms, "clean key")
        seen.add(k)
        check(r["points"] == r["normal"] == alarms[k]["normal"] and r["empty"] == r["boxes"]
              and int(r["triggered"])+int(r["abstained"]) == int(r["n"])
              and int(r["original_peaks"])+int(r["added_peaks"])-int(r["removed_peaks"]) == int(r["boxes"])
              and same(r["false_per_10k"], ratio(10000*int(r["normal"]), int(r["total"]))), "clean counts")
    check(seen == {k for k in alarms if k[0] == "CLEAN16"}, "missing clean rows")
    seen.clear()
    budgets = {}
    for r in read(root, "veto"):
        k = ident(r)
        check(k in alarms and k not in seen and k[2] == "veto" and k[-1] == "M2", "veto key")
        seen.add(k)
        base = alarms[(k[0], *reference_key(*k[1:]))]
        d = int(r["dropped"])
        check(d == int(base["boxes"])-int(alarms[k]["boxes"]) == int(r["removed_empty"])+int(r["touched"])
              and d == budgets.setdefault(k[:2], d) and d >= 0
              and d == int(r["drop_supported"])+int(r["drop_unsupported"])+int(r["drop_unknown"])
              and (not HISTORY or not int(r["drop_unknown"]))
              and (r["arm"] != "P0_VETO" or not int(r["drop_supported"]))
              and int(r["removed_true"])+int(r["removed_normal"]) == int(r["removed_points"])
              and r["status"] == ("ok" if d else "inactive"), "matched veto budget")
        loss = 0
        for size in SIZES:
            loss += int(r["lost_"+size])
            for p in ("", "peak_"):
                field = "lost_"+p+size
                check(int(alarms[k]["gain_"+p+size]) == 0 and r[field] == alarms[k][field], "veto loss")
        check(same(r["lost_per_drop"], ratio(loss, d)), "veto rate")
    check(len(seen) == len(PANELS)*len(MODES)*len(VETOS), "missing veto rows")


def inference(root, alarms, expected):
    means = set(("single short2 short long peak_single peak_short2 peak_short peak_long normal empty "
                 "boxes points peak_normal less_long fragments_long drop_points_long triggered full_long "
                 "repeat_peaks merged_boxes split_events").split())
    gross = {p+q+g for p in ("gain_", "lost_") for q in ("", "peak_") for g in (*SIZES, "short")}
    ratios = set(("point_f1 false_per_10k empty_per_10k empty_rate box_precision long_fraction "
                  "long_weighted long_iou author_f1 one_f1 point_micro").split())
    ratios.update(p+g+"_rate" for p in ("", "peak_") for g in SIZES)
    seen = set()
    for ci, leave, tail in zip(*(read(root, f) for f in ("source_ci", "leave_out", "tail")), strict=True):
        k, m = ident(ci), ci["metric"]
        check(k in expected and m in means|gross|ratios and (k, m) not in seen, "paired metric")
        seen.add((k, m))
        for tab in (ci, leave, tail):
            check(ident(tab) == k and tab["metric"] == m and int(tab["draws"]) == DRAWS and int(tab["seed"]) == 14
                  and int(tab["sources"]) == SOURCES and tab["delta"] == ci["delta"], "paired inference")
        value, base = alarms[k][m], alarms[(k[0], *reference_key(*k[1:]))][m]
        if m not in ratios:
            value = float(value)/int(ci["n"])
            base = 0 if m in gross or m in ("less_long", "drop_points_long") else float(base)/int(ci["n"])
        check(same(ci["value"], value) and same(ci["baseline"], base), "paired estimates "+m)
        if value != "NA" and base != "NA":
            check(same(ci["delta"], float(value)-float(base)), "paired difference")
        check(sum(int(ci[f]) for f in ("positive", "negative", "ties", "undefined")) == SOURCES,
              "source signs")
        check(sum(int(ci["file_"+f]) for f in ("positive", "negative", "ties", "undefined")) == int(ci["n"]),
              "file signs")
        worst = [tail[f"worst_file_{j:02}"] for j in range(1, 11)]
        harms = [int(ci["benefit_sign"])*float(x) for x in worst if x != "NA"]
        check(harms == sorted(harms), "worst ten order")
        for count, lo, hi in (("valid_draws", "lo", "hi"), ("abs_valid", "abs_lo", "abs_hi")):
            check(0 <= int(ci[count]) <= DRAWS and (int(ci[count]) == 0 or float(ci[lo]) <= float(ci[hi])), "CI")
        loo = [leave[f"omit_S{j+1:02}"] for j in range(SOURCES)]
        valid = [float(x) for x in loo if x != "NA"]
        check(len(valid) == int(leave["loo_valid"]) and sum(v > 0 for v in valid) == int(leave["loo_positive"])
              and sum(v < 0 for v in valid) == int(leave["loo_negative"])
              and (not valid or (same(min(valid), leave["loo_min"]) and same(max(valid), leave["loo_max"])))
              and 0 <= int(leave["dropped_sources"]) <= 2 and 0 <= int(tail["worst_count"]) <= 10, "deletions")
    check(len(seen) == len(expected)*len(means|gross|ratios), "missing paired estimates")


def verify(directory):
    root = Path(directory)
    alarms = {}
    for row in read(root, "alarm"):
        k = ident(row)
        check(k not in alarms, "duplicate alarm row")
        check_alarm(row)
        alarms[k] = row
    extra = any(k[3] in EXTRA for k in alarms)
    required = {(panel, *key) for panel in PANELS for key in keys(extra)}
    check(alarms.keys() == required, "incomplete arm or panel grid")
    base = alarms["U350", "Bi", "a0.1", "M2", "M2"]
    check(all(int(base[k]) == n for k, n in HISTORY.items()), "historic M2 and D0")
    for key in keys(extra):
        for field in ("n", "total", "events", "boxes", "points", "normal", "empty", "single", "short2", "long"):
            check(sum(int(alarms[(panel, *key)][field]) for panel in ("U279", "OTHER71")) ==
                  int(alarms[("U350", *key)][field]), "overlapping panels")
    expected = {k for k in alarms if k[0] == "U350"}
    sources(root, alarms, expected)
    events(root, alarms, {k for k in alarms if k[0] != "CLEAN16"})
    diagnostics(root, alarms, expected)
    costs(root, alarms)
    inference(root, alarms, expected)
    return True


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("alarm_pub"))
    print("ALARM VERIFIED")
