#!/usr/bin/env python3
"""Rebuild the Review 5 online tables from CSV only (Python standard library).

Inputs (all committed next to this file):
  data/results.csv  per series x arm (online_report.RESULT_FIELDS)
  data/events.csv   per series x arm x test event
  ../cohort.csv     frozen E1 cohort (id, group)
  ../../series.csv  S12-PREFIX per-series retro metrics; ONLY E1 ids are read
Usage: python3 tables.py            -> print markdown
       python3 tables.py --check    -> compare with tables.md (exit 1 on diff)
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
SEED, DRAWS = 20261217, 10_000
MAIN_ARMS = [
    "F1_ALL", "F1_Cself_Rself_K1500", "ppp_ALL", "fff_OFFLINE",
]
FACTORIAL = [
    f"F1_C{c}_R{r}_K{k}" for k in (3, 16, 64, 256, 1500)
    for c in ("self", "cross") for r in ("self", "cross")
]


def read(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def num(value):
    return None if value in ("", None, "None") else float(value)


def fmt(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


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
    """Mean within group, then equal weight across groups."""
    by_group = {}
    for sid, value in per_series.items():
        if value is not None:
            by_group.setdefault(groups[sid], []).append(value)
    means = [sum(v) / len(v) for v in by_group.values() if v]
    return (sum(means) / len(means), len(per_series), len(means)) if means else (None, 0, 0)


def arm_summary(results, events, arm, source, groups):
    rows = [r for r in results if r["arm"] == arm and r["source"] == source]
    with_events = [r for r in rows if int(r["test_event_count"]) > 0]
    scored = [r for r in rows if r["status"] == "scored"]
    ev = [e for e in events if e["arm"] == arm and e["source"] == source]
    total_events = sum(int(r["test_event_count"]) for r in with_events)
    status = {"in_event": 0, "late": 0, "miss": 0}
    for e in ev:
        status[e["status"]] += 1
    unscored_events = total_events - len(ev)
    delays = [int(e["delay"]) for e in ev if e["status"] == "in_event"]
    after = [int(e["after_end"]) for e in ev if e["status"] == "late"]
    feasible = sum(int(e["in_event_feasible_scoreable"]) > 0 for e in ev)
    normal_alerts = sum(int(r["online_alerts_normal"] or 0) for r in scored)
    normal_windows = sum(int(r["online_normal_windows"] or 0) for r in scored)
    runs = sum(int(r["online_normal_alert_runs"] or 0) for r in scored)
    multi = sum(int(r["online_alerts_crediting_multiple_events"] or 0) for r in scored)
    per_series = {}
    for r in with_events:
        n = int(r["test_event_count"])
        hits = int(r["online_in_event"]) if r["status"] == "scored" else 0
        per_series[r["id"]] = hits / n
    ge = group_equal(per_series, groups) if source == "E1" else (None, len(per_series), 0)
    return {
        "series": len(rows), "scored": len(scored), "with_events": len(with_events),
        "events": total_events, "in_event": status["in_event"], "late": status["late"],
        "miss": status["miss"], "unscored_events": unscored_events,
        "feasible": feasible,
        "recall_in_event": status["in_event"] / total_events if total_events else None,
        "recall_scored": status["in_event"] / (total_events - unscored_events)
        if total_events - unscored_events else None,
        "recall_any_overlap": (status["in_event"] + status["late"]) / total_events
        if total_events else None,
        "group_equal_in_event": ge[0], "groups": ge[2],
        "delay_median": quantile(delays, 0.5), "delay_p90": quantile(delays, 0.9),
        "late_after_end_median": quantile(after, 0.5),
        "normal_alerts": normal_alerts, "normal_windows": normal_windows,
        "normal_per_1000": 1000 * normal_alerts / normal_windows if normal_windows else None,
        "normal_runs_per_series": runs / len(scored) if scored else None,
        "multi_event_alerts": multi,
    }


def paired_bootstrap(results, groups, arm_a, arm_b):
    """Group-paired bootstrap of the group-equal in-event recall difference.

    Complete denominator: E1 series with >=1 test event; unscored arm => 0 hits.
    """
    def per_series(arm):
        out = {}
        for r in results:
            if r["arm"] == arm and r["source"] == "E1" and int(r["test_event_count"]) > 0:
                hits = int(r["online_in_event"]) if r["status"] == "scored" else 0
                out[r["id"]] = hits / int(r["test_event_count"])
        return out

    a, b = per_series(arm_a), per_series(arm_b)
    common = sorted(set(a) & set(b))
    by_group = {}
    for sid in common:
        by_group.setdefault(groups[sid], []).append(a[sid] - b[sid])
    names = sorted(by_group)
    means = [sum(by_group[g]) / len(by_group[g]) for g in names]
    point = sum(means) / len(means)
    rng = random.Random(SEED)
    draws = []
    for _ in range(DRAWS):
        pick = [means[rng.randrange(len(means))] for _ in means]
        draws.append(sum(pick) / len(pick))
    return point, quantile(draws, 0.025), quantile(draws, 0.975), len(common), len(names)


def bridge(results, groups, prefix_rows, arm, prefix_key):
    """Retro PREFIX -> causal online recall on one common E1 subset."""
    rows = {
        r["id"]: r for r in results
        if r["arm"] == arm and r["source"] == "E1" and r["status"] == "scored"
        and int(r["test_event_count"]) > 0
    }
    prefix = {
        r["id"]: r for r in prefix_rows
        if r["id"] in rows and r["status"] == "ok" and r[f"{prefix_key}_recall"] != ""
    }
    common = sorted(set(rows) & set(prefix))

    def ge(fn):
        return group_equal({sid: fn(sid) for sid in common}, groups)[0]

    n_ev = {sid: int(rows[sid]["test_event_count"]) for sid in common}
    steps = [
        ("B1 PREFIX archive, stitched points, B0 1% NMS120 (series.csv)",
         ge(lambda s: float(prefix[s][f"{prefix_key}_recall"]))),
        ("B2 same, re-stitched in this run (parity)",
         ge(lambda s: num(rows[s]["stitched_retro_b0_1pct_event_recall"]))),
        ("B3 window scores, test windows start>=train_end, top-1% NMS120",
         ge(lambda s: int(rows[s]["retro_nms120_top1_event_hits"]) / n_ev[s])),
        ("B4 prefix p99 threshold, any overlap (legacy v2 accounting)",
         ge(lambda s: int(rows[s]["p99_event_hits"]) / n_ev[s])),
        ("B5 prefix p99 threshold, in-event only (causal)",
         ge(lambda s: int(rows[s]["online_in_event"]) / n_ev[s])),
    ]
    diffs = [
        abs(float(rows[s]["stitched_max_abs_diff_vs_prefix_archive"]))
        for s in common if rows[s]["stitched_max_abs_diff_vs_prefix_archive"] != ""
    ]
    return steps, len(common), len({groups[s] for s in common}), (max(diffs) if diffs else None)


def build():
    results = read(DATA / "results.csv")
    events = read(DATA / "events.csv")
    cohort = read(COHORT)
    groups = {r["id"]: r["group"] for r in cohort}
    e1_ids = set(groups)
    prefix_rows = [r for r in read(PREFIX_SERIES) if r["id"] in e1_ids]  # E1 only
    out = ["# Review 5 online tables (rebuilt by tables.py)", ""]

    out += ["## T1 Causal online event outcomes (E1, complete denominator)", "",
            "arm | series scored/with events | events | in-event | late | miss | "
            "unscored | in-event feasible | in-event recall | in-event / scored events | any-overlap | "
            "group-equal in-event | delay median/p90 | late after-end median | "
            "normal alerts / 1000 normal windows | normal runs / series | multi-event alerts",
            "---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---"]
    for arm in MAIN_ARMS + [a for a in FACTORIAL if a != "F1_Cself_Rself_K1500"]:
        s = arm_summary(results, events, arm, "E1", groups)
        out.append(
            f"{arm} | {s['scored']}/{s['with_events']} | {s['events']} | {s['in_event']} | "
            f"{s['late']} | {s['miss']} | {s['unscored_events']} | {s['feasible']} | "
            f"{pct(s['recall_in_event'])} | {pct(s['recall_scored'])} | "
            f"{pct(s['recall_any_overlap'])} | "
            f"{pct(s['group_equal_in_event'])} ({s['groups']} groups) | "
            f"{fmt(s['delay_median'], 1)}/{fmt(s['delay_p90'], 1)} | "
            f"{fmt(s['late_after_end_median'], 1)} | {fmt(s['normal_per_1000'], 2)} | "
            f"{fmt(s['normal_runs_per_series'], 2)} | {s['multi_event_alerts']}"
        )
    out += ["", "## T2 Synthetic fixture", "",
            "arm | status | in-event | late | miss | delay | normal alerts / 1000",
            "---|---|---|---|---|---|---"]
    for arm in dict.fromkeys(MAIN_ARMS + FACTORIAL):
        rows = [r for r in results if r["arm"] == arm and r["source"] == "SYNTHETIC"]
        if not rows:
            continue
        s = arm_summary(results, events, arm, "SYNTHETIC", groups)
        out.append(
            f"{arm} | {rows[0]['status']} {rows[0]['reason'] or ''} | {s['in_event']} | "
            f"{s['late']} | {s['miss']} | {fmt(s['delay_median'], 1)} | "
            f"{fmt(s['normal_per_1000'], 2)}"
        )
    out += ["", "## T3 Paired group bootstrap, group-equal in-event recall (E1, exploratory)", "",
            "contrast | diff | 95% CI | series | groups", "---|---|---|---|---"]
    for a, b in (("F1_ALL", "ppp_ALL"), ("F1_Cself_Rself_K1500", "ppp_ALL"),
                 ("F1_ALL", "fff_OFFLINE")):
        point, lo, hi, n, g = paired_bootstrap(results, groups, a, b)
        out.append(f"{a} − {b} | {point:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {n} | {g}")

    out += ["", "## T4 Retro PREFIX → causal online bridge (E1 common subset, group-equal)", ""]
    for arm, key in (("F1_ALL", "F1"), ("ppp_ALL", "ppp"), ("fff_OFFLINE", "fff")):
        steps, n, g, maxdiff = bridge(results, groups, prefix_rows, arm, key)
        out += [f"### {arm} ({n} series / {g} groups; max |stitched − PREFIX archive| = "
                f"{fmt(maxdiff, 6) if maxdiff is not None else '—'})", "",
                "step | recall", "---|---"]
        out += [f"{name} | {pct(value)}" for name, value in steps]
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = build()
    if args.check:
        expected = (HERE / "tables.md").read_text()
        if text != expected:
            sys.stdout.write("TABLES_DIFFER\n")
            raise SystemExit(1)
        sys.stdout.write("TABLES_MATCH\n")
        return
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
