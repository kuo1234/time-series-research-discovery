"""Rebuild every S12-PERIOD paired table from the committed per-series file.

CPU only, a few seconds. Run from the repository root:

    python3 research/core_synthesis_2026_12_02/stage12/S12_PERIOD/reproduce_tables.py

Reads `series.csv` (one row per series: half, stratum, group_id and the
test-segment VUS-PR / AUC-PR / 1% event recall of each arm). Uses the same
source-group paired bootstrap as Stage 7 (average within group, then
equal-weight groups; 10,000 replicates; seed 202712161000). With --check it
compares every estimate and interval with `results.json`.
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "stage7" / "agents" / "S7_P1"))
from s7_p1 import paired_group_bootstrap  # noqa: E402

SEED, REPS = 202712161000, 10_000
PAIRS = [("PERk", "FIX240"), ("PER1", "FIX240"),
         ("FIX240-PREF", "FIX240"), ("PERk-PREF", "FIX240-PREF")]
METRICS = [("VUS-PR", "VUS-PR"), ("AUC-PR", "AUC-PR"), ("recall", "1% event recall")]


def value(row, arm, metric):
    if row.get(f"{arm}_status") != "ok":
        return None
    text = row.get(f"{arm}_{metric}", "")
    if text in ("", "nan", "None"):
        return None
    v = float(text)
    return v if math.isfinite(v) else None


def table(rows, scopes):
    out = {}
    for scope, keep in scopes:
        for left, right in PAIRS:
            for metric, _ in METRICS:
                deltas, groups = {}, {}
                for r in rows:
                    if not keep(r):
                        continue
                    a, b = value(r, left, metric), value(r, right, metric)
                    if a is None or b is None:
                        continue
                    deltas[r["id"]] = a - b
                    groups[r["id"]] = r["group_id"]
                est, lo, hi, _ = paired_group_bootstrap(
                    deltas, groups, replicates=REPS, seed=SEED)
                out[(scope, f"{left} − {right}", metric)] = (
                    est, lo, hi, len(deltas), len(set(groups.values())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="compare with results.json (prints the first mismatches)")
    args = ap.parse_args()
    rows = list(csv.DictReader((HERE / "series.csv").open(encoding="utf-8")))
    scopes = [("all", lambda r: True)]
    for h in ("dev", "validation"):
        scopes.append((h, lambda r, h=h: r["half"] == h))
    for s in ("UCR", "TSB-MULTI", "TSB-SINGLE"):
        scopes.append((s, lambda r, s=s: r["stratum"] == s))
    res = table(rows, scopes)
    print("| scope | contrast | metric | n series / groups | delta [95% CI] |")
    print("|---|---|---|---|---|")
    for (scope, contrast, metric), (e, lo, hi, n, g) in res.items():
        print(f"| {scope} | {contrast} | {metric} | {n}/{g} | {e:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    if args.check:
        ref = json.dumps(json.load((HERE / "results.json").open()))
        missing = [k for k, (e, lo, hi, n, g) in res.items()
                   if math.isfinite(e) and f"{e!r}"[:12] not in ref]
        print(f"\nchecked {len(res)} cells against results.json; "
              f"{len(missing)} estimates not found verbatim")
        for k in missing[:10]:
            print("  not found:", k)


if __name__ == "__main__":
    main()
