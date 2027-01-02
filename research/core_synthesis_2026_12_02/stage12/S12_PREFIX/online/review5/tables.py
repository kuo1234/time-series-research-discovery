#!/usr/bin/env python3
"""Rebuild the Review 5/6 online tables from CSV only (Python standard library).

Inputs (committed):
  data/results.csv      per series x arm   (online_report.RESULT_FIELDS)
  data/events.csv       per series x scored arm x test event
  data/test_events.csv  per series x test event (arm independent)
  ../cohort.csv                     frozen E1 cohort (id, group)
  ../../series.csv                  S12-PREFIX retro metrics; ONLY E1 ids are read
  ../../../reviews/pr123_review6_aliases.csv  E1 id -> input SHA-256
Usage: python3 tables.py          print markdown
       python3 tables.py --check  compare with tables.md (never writes; exit 1 on diff)
"""

import argparse
import csv
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
COHORT = HERE.parent / "cohort.csv"
PREFIX_SERIES = HERE.parents[1] / "series.csv"
ALIASES = HERE.parents[2] / "reviews" / "pr123_review6_aliases.csv"
SEED, DRAWS = 20261217, 10_000
WINDOW, STRIDE = 240, 60
MAIN_ARMS = ["F1_ALL", "ppp_ALL", "F1_Cself_Rself_K1500", "fff_OFFLINE"]
FACTORIAL = [
    f"F1_C{c}_R{r}_K{k}" for k in (3, 16, 64, 256, 1500)
    for c in ("self", "cross") for r in ("self", "cross")
]
OUTCOMES = ("in_event", "late", "miss")


def read(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def num(value):
    return None if value in ("", None, "None") else float(value)


def fmt(value, digits=4):
    if value is None:
        return "—"
    return str(value) if isinstance(value, int) else f"{value:.{digits}f}"


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def group_equal(per_series, groups):
    by_group = {}
    for sid, value in per_series.items():
        by_group.setdefault(groups[sid], []).append(value)
    means = [sum(v) / len(v) for v in by_group.values()]
    return sum(means) / len(means) if means else None


def normalise(results):
    """K=1,500 cross arms are self-only by design (ONLINE_PLAN §4/§7, config K).

    v3 records were written before the Review 6 relabel and say
    'balanced_donor_capacity_unavailable'; that is not a capacity verdict.
    """
    relabelled = 0
    for row in results:
        if (row["arm"].endswith("_K1500") and "cross" in (row["C"], row["R"])
                and row["status"] != "scored"):
            if row["status"] != "not_run_by_design":
                relabelled += 1
            row["status"] = "not_run_by_design"
            row["reason"] = "K=1500 self-only by design (not evaluated; not a capacity verdict)"
    return relabelled


def reachable(event, train_end, length):
    """Exists a grid window s>=train_end, s+240<=T, emitted inside [a, b)."""
    a, b = event
    first = -(-train_end // STRIDE) * STRIDE
    last = length - WINDOW
    s = max(first, -(-(a - WINDOW + 1) // STRIDE) * STRIDE)
    return s <= last and s + WINDOW - 1 < b


def completeness(results, events, cohort_ids, test_events):
    issues = []
    arms = sorted({r["arm"] for r in results})
    for arm in arms:
        ids = [r["id"] for r in results if r["arm"] == arm and r["source"] == "E1"]
        if len(ids) != len(set(ids)) or set(ids) != cohort_ids:
            issues.append(f"{arm}: {len(set(ids))} distinct E1 ids (expected 109)")
    per_key = {}
    for e in events:
        per_key.setdefault((e["id"], e["arm"]), []).append(e)
    n_events = {}
    for e in test_events:
        if e["event_start"] != "":
            n_events[e["id"]] = n_events.get(e["id"], 0) + 1
    for r in results:
        rows = per_key.get((r["id"], r["arm"]), [])
        n = int(r["test_event_count"])
        if n != n_events.get(r["id"], 0):
            issues.append(f"{r['id']} {r['arm']}: test_event_count differs from test_events.csv")
        if r["status"] == "scored":
            counts = [sum(e["status"] == o for e in rows) for o in OUTCOMES]
            declared = [int(r[f"online_{o}"]) for o in OUTCOMES]
            if len(rows) != n or sum(counts) != n or counts != declared:
                issues.append(f"{r['id']} {r['arm']}: event rows {counts} vs declared {declared}/{n}")
        else:
            if rows:
                issues.append(f"{r['id']} {r['arm']}: unscored arm has event rows")
            if not r["reason"]:
                issues.append(f"{r['id']} {r['arm']}: unscored arm without reason")
    return issues


def arm_funnel(results, events, arm, source, groups, test_events):
    rows = {r["id"]: r for r in results if r["arm"] == arm and r["source"] == source}
    ev = {(e["id"], int(e["event_start"])): e for e in events if e["arm"] == arm}
    out = {o: 0 for o in OUTCOMES}
    out.update(events=0, reachable=0, calibratable=0, feasible=0, unscored=0,
               reach_in=0, single=0, single_reachable=0, single_in=0, single_late=0)
    delays, after, per_series = [], [], {}
    for te in test_events:
        if te["source"] != source or te["event_start"] == "" or te["id"] not in rows:
            continue
        sid, a, b = te["id"], int(te["event_start"]), int(te["event_stop"])
        row = rows[sid]
        reach = reachable((a, b), int(te["train_end"]), int(te["T"]))
        out["events"] += 1
        out["reachable"] += reach
        single = b - a == 1
        out["single"] += single
        out["single_reachable"] += single and reach
        calibrated = row["calibration_n"] not in ("", None)
        out["calibratable"] += reach and calibrated
        e = ev.get((sid, a))
        status = e["status"] if e else "miss"
        if e is None:
            out["unscored"] += 1
        else:
            out["feasible"] += int(e["in_event_feasible_scoreable"]) > 0
        out[status] += 1
        out["reach_in"] += reach and status == "in_event"
        out["single_in"] += single and status == "in_event"
        out["single_late"] += single and status == "late"
        if status == "in_event":
            delays.append(int(e["delay"]))
        if status == "late":
            after.append(int(e["after_end"]))
        hit, total = per_series.get(sid, (0, 0))
        per_series[sid] = (hit + (status == "in_event"), total + 1)
    scored = [r for r in rows.values() if r["status"] == "scored"]
    normal_alerts = sum(int(r["online_alerts_normal"] or 0) for r in scored)
    normal_windows = sum(int(r["online_normal_windows"] or 0) for r in scored)
    out.update(
        series=len(rows), scored=len(scored),
        ge=group_equal({s: h / t for s, (h, t) in per_series.items()}, groups)
        if source == "E1" else None,
        delay_median=quantile(delays, .5), delay_p90=quantile(delays, .9),
        after_median=quantile(after, .5),
        normal_alerts=normal_alerts, normal_windows=normal_windows,
        normal_per_1000=1000 * normal_alerts / normal_windows if normal_windows else None,
        normal_runs=sum(int(r["online_normal_alert_runs"] or 0) for r in scored),
        legacy_any=sum(int(r["p99_event_hits"] or 0) for r in scored),
        multi=sum(int(r["online_alerts_crediting_multiple_events"] or 0) for r in scored),
    )
    return out


def per_series_recall(results, arm):
    out = {}
    for r in results:
        if r["arm"] == arm and r["source"] == "E1" and int(r["test_event_count"]) > 0:
            hits = int(r["online_in_event"]) if r["status"] == "scored" else 0
            out[r["id"]] = hits / int(r["test_event_count"])
    return out


def paired_bootstrap(results, groups, arm_a, arm_b):
    a, b = per_series_recall(results, arm_a), per_series_recall(results, arm_b)
    if set(a) != set(b):
        raise SystemExit(f"bootstrap denominators differ: {arm_a} vs {arm_b}")
    by_group = {}
    for sid in sorted(a):
        by_group.setdefault(groups[sid], []).append(a[sid] - b[sid])
    means = [sum(v) / len(v) for _, v in sorted(by_group.items())]
    rng = random.Random(SEED)
    draws = sorted(
        sum(means[rng.randrange(len(means))] for _ in means) / len(means) for _ in range(DRAWS)
    )
    return sum(means) / len(means), quantile(draws, .025), quantile(draws, .975), len(a), len(means)


def dedup(results, events, test_events, alias, arm):
    """Events keyed by (input SHA, start, stop); outcome over all observed cut points."""
    ev = {(e["id"], int(e["event_start"])): e["status"] for e in events if e["arm"] == arm}
    keys = {}
    for te in test_events:
        if te["source"] != "E1" or te["event_start"] == "":
            continue
        key = (alias[te["id"]], int(te["event_start"]), int(te["event_stop"]))
        keys.setdefault(key, []).append(ev.get((te["id"], int(te["event_start"])), "miss"))
    return (len(keys), sum("in_event" in v for v in keys.values()),
            sum(all(s == "in_event" for s in v) for v in keys.values()),
            sum(len(v) > 1 for v in keys.values()))


def bridge(results, groups, prefix_rows, arm, prefix_key):
    rows = {
        r["id"]: r for r in results
        if r["arm"] == arm and r["source"] == "E1" and r["status"] == "scored"
        and int(r["test_event_count"]) > 0
    }
    prefix = {
        r["id"]: r for r in prefix_rows
        if r["id"] in rows and r["status"] == "ok" and r[f"{prefix_key}_recall"] != ""
    }
    common = sorted(prefix)
    missing = [s for s in common if rows[s]["stitched_max_abs_diff_vs_prefix_archive"] == ""]
    diffs = [float(rows[s]["stitched_max_abs_diff_vs_prefix_archive"])
             for s in common if s not in missing]

    def ge(fn):
        return group_equal({sid: fn(sid) for sid in common}, groups)

    n_ev = {sid: int(rows[sid]["test_event_count"]) for sid in common}
    steps = [
        ("B1 PREFIX archive, stitched points, B0 1% NMS120 (series.csv)",
         ge(lambda s: float(prefix[s][f"{prefix_key}_recall"]))),
        ("B2 same, re-stitched in this run",
         ge(lambda s: num(rows[s]["stitched_retro_b0_1pct_event_recall"]) or 0.0)),
        ("B3 window scores, start>=train_end, top-1% NMS120 (retrospective)",
         ge(lambda s: int(rows[s]["retro_nms120_top1_event_hits"]) / n_ev[s])),
        ("B4 prefix p99 threshold, any overlap (legacy v2 accounting)",
         ge(lambda s: int(rows[s]["p99_event_hits"]) / n_ev[s])),
        ("B5 prefix p99 threshold, in-event only (causal)",
         ge(lambda s: int(rows[s]["online_in_event"]) / n_ev[s])),
    ]
    consistent = not missing and diffs and max(diffs) == 0.0
    return steps, len(common), len({groups[s] for s in common}), missing, diffs, consistent


def build():
    results = read(DATA / "results.csv")
    events = read(DATA / "events.csv")
    test_events = read(DATA / "test_events.csv")
    cohort = read(COHORT)
    groups = {r["id"]: r["group"] for r in cohort}
    alias = {r["id"]: r["input_sha256"] for r in read(ALIASES)}
    if set(alias) != set(groups):
        raise SystemExit("alias table does not cover exactly the E1 cohort")
    prefix_rows = [r for r in read(PREFIX_SERIES) if r["id"] in groups]  # E1 only
    relabelled = normalise(results)
    issues = completeness(results, events, set(groups), test_events)
    out = ["# Review 5/6 online tables (rebuilt by tables.py)", ""]
    out.append("**Completeness: "
               + ("COMPLETE** — every arm has exactly the 109 E1 ids; every scored row's "
                  "event rows equal its event count and outcome totals." if not issues
                  else f"INCOMPLETE** ({len(issues)} issues): " + "; ".join(issues[:20])))
    out.append(f"K=1500 cross rows relabelled to not_run_by_design: {relabelled}.")
    out.append("")

    e1_events = [t for t in test_events if t["source"] == "E1" and t["event_start"] != ""]
    reach = {}
    for t in e1_events:
        hit = reachable((int(t["event_start"]), int(t["event_stop"])), int(t["train_end"]), int(t["T"]))
        g = groups[t["id"]]
        reach.setdefault(g, [0, 0])
        reach[g][0] += hit
        reach[g][1] += 1
    series_reach = {}
    for t in e1_events:
        hit = reachable((int(t["event_start"]), int(t["event_stop"])), int(t["train_end"]), int(t["T"]))
        h, n = series_reach.get(t["id"], (0, 0))
        series_reach[t["id"]] = (h + hit, n + 1)
    total_r = sum(v[0] for v in reach.values())
    out += ["## T0 Structural ceiling (grid only; perfect detector)", "",
            f"Reachable events: {total_r}/{len(e1_events)} "
            f"({pct(total_r / len(e1_events))}); group-equal "
            f"{pct(group_equal({s: h / n for s, (h, n) in series_reach.items()}, groups))}.",
            "By group (reachable/events): " + ", ".join(
                f"{g} {v[0]}/{v[1]}" for g, v in sorted(reach.items(), key=lambda x: (-x[1][1], x[0]))),
            ""]

    head = ("arm | scored/series | events | reachable | reachable∧calibratable | "
            "in-event feasible (scoreable) | in-event | late | miss (unscored) | "
            "in-event recall | group-equal in-event | legacy any-overlap | "
            "delay median/p90 | late after-end median | normal alerts/1000 normal windows | "
            "normal runs/series | multi-event alerts")
    out += ["## T1 Causal online outcomes, E1 (complete denominator; unscored = miss)", "",
            head, "|".join(["---"] * 17)]
    for arm in MAIN_ARMS + [a for a in FACTORIAL if a not in MAIN_ARMS]:
        rows = [r for r in results if r["arm"] == arm and r["source"] == "E1"]
        if rows and all(r["status"] == "not_run_by_design" for r in rows):
            out.append(f"{arm} | not_run_by_design (all 109) | | | | | | | | | | | | | | |")
            continue
        s = arm_funnel(results, events, arm, "E1", groups, test_events)
        out.append(
            f"{arm} | {s['scored']}/{s['series']} | {s['events']} | {s['reachable']} | "
            f"{s['calibratable']} | {s['feasible']} | {s['in_event']} | {s['late']} | "
            f"{s['miss']} ({s['unscored']}) | {pct(s['in_event'] / s['events'])} | "
            f"{pct(s['ge'])} | {s['legacy_any']} | {fmt(s['delay_median'], 1)}/"
            f"{fmt(s['delay_p90'], 1)} | {fmt(s['after_median'], 1)} | "
            f"{fmt(s['normal_per_1000'], 2)} | {fmt(s['normal_runs'] / s['scored'], 2) if s['scored'] else '—'} | "
            f"{s['multi']}"
        )

    out += ["", "## T1b Single-point events (b−a = 1), E1", "",
            "arm | single-point events | reachable | in-event | late", "---|---|---|---|---"]
    for arm in MAIN_ARMS:
        s = arm_funnel(results, events, arm, "E1", groups, test_events)
        out.append(f"{arm} | {s['single']} | {s['single_reachable']} | {s['single_in']} | {s['single_late']}")

    out += ["", "## T1e Reachability × outcome, E1 (events)", "",
            "arm | reachable: in-event / late / miss / unscored | unreachable: late / miss / unscored",
            "---|---|---"]
    for arm in MAIN_ARMS:
        status = {(e["id"], int(e["event_start"])): e["status"] for e in events if e["arm"] == arm}
        tab = {}
        for t in e1_events:
            r = reachable((int(t["event_start"]), int(t["event_stop"])), int(t["train_end"]), int(t["T"]))
            st = status.get((t["id"], int(t["event_start"])), "unscored")
            tab[(r, st)] = tab.get((r, st), 0) + 1
        out.append(
            f"{arm} | " + " / ".join(str(tab.get((True, k), 0)) for k in ("in_event", "late", "miss", "unscored"))
            + " | " + " / ".join(str(tab.get((False, k), 0)) for k in ("late", "miss", "unscored"))
        )
    out += ["", "## T1c Dedup by input SHA (reviews/pr123_review6_aliases.csv)", "",
            "arm | unique (input, event) | in-event at any observed cut | at every observed cut | "
            "keys seen at >1 cut", "---|---|---|---|---"]
    for arm in MAIN_ARMS:
        n, any_cut, all_cut, multi = dedup(results, events, test_events, alias, arm)
        out.append(f"{arm} | {n} | {any_cut} | {all_cut} | {multi}")
    out.append(f"Unique inputs in E1: {len(set(alias.values()))}.")

    cal = sorted(
        (int(r["valid_prefix_queries"] or 0), r["id"]) for r in results
        if r["arm"] == "F1_ALL" and r["source"] == "E1"
    )
    counts = [c for c, _ in cal]
    out += ["", "## T1d Calibration sample size (F1_ALL legal prefix queries)", "",
            f"series < 3: {sum(c < 3 for c in counts)}; < 100: {sum(c < 100 for c in counts)}; "
            f"median {fmt(quantile(counts, .5), 1)}; min {min(counts)}; max {max(counts)}; "
            "p99 of < 100 values is set by the top one or two (correlated) windows."]

    out += ["", "## T2 Synthetic fixture", "",
            "arm | status | in-event | late | miss | delay | normal alerts/1000",
            "---|---|---|---|---|---|---"]
    for arm in dict.fromkeys(MAIN_ARMS + FACTORIAL):
        rows = [r for r in results if r["arm"] == arm and r["source"] == "SYNTHETIC"]
        if not rows:
            continue
        s = arm_funnel(results, events, arm, "SYNTHETIC", groups, test_events)
        out.append(f"{arm} | {rows[0]['status']} | {s['in_event']} | {s['late']} | "
                   f"{s['miss']} | {fmt(s['delay_median'], 1)} | {fmt(s['normal_per_1000'], 2)}")

    out += ["", "## T3 Paired group bootstrap, group-equal in-event recall (E1, 109 series, exploratory)",
            "", "contrast | diff | 95% CI | series | groups", "---|---|---|---|---"]
    for a, b in (("F1_ALL", "ppp_ALL"), ("F1_Cself_Rself_K1500", "ppp_ALL"),
                 ("F1_ALL", "fff_OFFLINE")):
        point, lo, hi, n, g = paired_bootstrap(results, groups, a, b)
        out.append(f"{a} − {b} | {point:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {n} | {g}")

    out += ["", "## T4 Retro PREFIX → causal online bridge (E1 common subset, group-equal)", ""]
    for arm, key in (("F1_ALL", "F1"), ("ppp_ALL", "ppp"), ("fff_OFFLINE", "fff")):
        steps, n, g, missing, diffs, ok = bridge(results, groups, prefix_rows, arm, key)
        state = "complete and identical" if ok else (
            f"NOT complete: {len(missing)} missing archive diffs; "
            f"max diff {fmt(max(diffs), 6) if diffs else '—'}")
        out += [f"### {arm} ({n} series / {g} groups; archive parity: {state})", "",
                "step | recall", "---|---"]
        out += [f"{name} | {pct(value)}" for name, value in steps]
        out.append("")

    out += ["## T5 Unscored rows by arm and reason (E1 + synthetic)", "",
            "arm | status | reason | rows", "---|---|---|---"]
    tally = {}
    for r in results:
        if r["status"] != "scored":
            key = (r["arm"], r["status"], r["reason"])
            tally[key] = tally.get(key, 0) + 1
    out += [f"{a} | {s} | {reason} | {n}" for (a, s, reason), n in sorted(tally.items())]
    return "\n".join(out).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = build()
    if args.check:
        ok = text == (HERE / "tables.md").read_text()
        sys.stdout.write("TABLES_MATCH\n" if ok else "TABLES_DIFFER\n")
        raise SystemExit(0 if ok else 1)
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
