"""Rebuild every S12-PERIOD paired table from the committed per-series file.

CPU only, a few seconds. Run from the repository root:

    python3 research/core_synthesis_2026_12_02/stage12/S12_PERIOD/reproduce_tables.py

Reads `series.csv` (one row per series: half, stratum, group_id and the
test-segment VUS-PR / AUC-PR / 1% event recall of each arm). Uses the same
source-group paired bootstrap as Stage 7 (average within group, then
equal-weight groups; 10,000 replicates; seed 202712161000). With --check it
compares every cell key by key (estimate, CI bounds, n, groups) with
`results.json` and exits non-zero on any mismatch.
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
    for h in ("dev", "validation"):
        for s in ("UCR", "TSB-MULTI", "TSB-SINGLE"):
            scopes.append((f"{h}/{s}", lambda r, h=h, s=s: r["half"] == h and r["stratum"] == s))
    res = table(rows, scopes)
    print("| scope | contrast | metric | n series / groups | delta [95% CI] |")
    print("|---|---|---|---|---|")
    for (scope, contrast, metric), (e, lo, hi, n, g) in res.items():
        print(f"| {scope} | {contrast} | {metric} | {n}/{g} | {e:+.4f} [{lo:+.4f}, {hi:+.4f}] |")
    if args.check:
        sys.exit(check(res, json.load((HERE / "results.json").open())))


def check(res, ref, tol=1e-12):
    """Compare every cell key by key: estimate, lo, hi, n and groups.

    Returns 0 when all cells match, 1 otherwise (prints the first mismatches).
    """
    comps = ref["comparisons"]
    bad = []
    mine_keys = {(sc, c, m) for (sc, c, m) in res}
    ref_keys = {(sc, c, m) for sc, cs in comps.items() for c, ms in cs.items() for m in ms}
    for k in sorted(ref_keys - mine_keys):
        bad.append((*k, "in results.json but not recomputed"))
    for (scope, contrast, metric), (e, lo, hi, n, g) in res.items():
        cell = comps.get(scope, {}).get(contrast, {}).get(metric)
        if cell is None:
            bad.append((scope, contrast, metric, "missing in results.json"))
            continue
        if int(cell["n"]) != n or int(cell["groups"]) != g:
            bad.append((scope, contrast, metric, f"n/groups {n}/{g} vs {cell['n']}/{cell['groups']}"))
        for name, mine in (("estimate", e), ("lo", lo), ("hi", hi)):
            theirs = cell[name]
            t_fin = theirs is not None and math.isfinite(float(theirs))
            m_fin = math.isfinite(mine)
            if t_fin != m_fin:
                bad.append((scope, contrast, metric, f"{name} finite-state differs: {mine!r} vs {theirs!r}"))
            elif t_fin and abs(float(theirs) - mine) > tol:
                bad.append((scope, contrast, metric, f"{name} {mine!r} vs {theirs!r}"))
    print(f"\nchecked {len(res)} cells (estimate, CI, n, groups) against results.json; "
          f"{len(bad)} mismatches")
    for b in bad[:10]:
        print("  mismatch:", *b)
    return 1 if bad else 0


if __name__ == "__main__":
    main()
