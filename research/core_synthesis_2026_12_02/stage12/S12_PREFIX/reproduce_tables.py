"""Rebuild every S12-PREFIX table from the committed per-series file (CPU only).

Run from the repository root:

    python3 research/core_synthesis_2026_12_02/stage12/S12_PREFIX/reproduce_tables.py [--check]

Reads `series.csv` (one row per series of the 559 groups_v2 list: half, stratum,
group_id, P2 out-of-prefix-range fraction of test normal points, and the
test-segment VUS-PR / AUC-PR / 1% event recall of the 8 cells + F1, F1L, L, F2,
F2-PREF; constant-prefix flags; L trend-control burden).
Contrasts are per-series linear combinations of arm values, then the Stage 7
source-group paired bootstrap (average within group, equal-weight groups,
10,000 replicates, seed 202712162000).  With --check every estimate and CI is
compared with `results.json` (|diff| <= 1e-12).
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "stage7" / "agents" / "S7_P1"))
from s7_p1 import paired_group_bootstrap  # noqa: E402

SEED, REPS = 202712162000, 10_000
METRICS = ["VUS-PR", "AUC-PR", "recall"]
CELLS = [n+c+r for n in "fp" for c in "fp" for r in "fp"]
FIXES = ["F1", "F1L", "L", "F2", "F2-PREF"]
ARMS = CELLS + FIXES
CONTROL_COLS = ["ctrl_L_pos", "ctrl_L_mean", "ctrl_top1_F1", "ctrl_top1_F1L",
                "normal_L_pos", "normal_L_mean", "event_L_pos"]
STRATA = ["UCR", "TSB-MULTI", "TSB-SINGLE"]
P2_GROUPS = ["0%", "(0,10%]", ">10%"]
FACTOR = {"N": 0, "C": 1, "R": 2}


def cell(**lv):
    return "".join(lv[k] for k in "NCR")


def main_effect(f):
    """Pref − full for factor f, equal-weight over the other two factors' four combos."""
    w = {}
    for c in CELLS:
        w[c] = (.25 if c[FACTOR[f]] == "p" else -.25)
    return w


def interaction(fs):
    """Difference of differences (pref−full of the first factor, at pref minus at full of
    the others); averaged over any remaining factor.  NCR = NC(R=p) − NC(R=f)."""
    w = {}
    rest = [k for k in "NCR" if k not in fs]
    for c in CELLS:
        sign = 1
        for f in fs:
            sign *= 1 if c[FACTOR[f]] == "p" else -1
        w[c] = sign / (2 ** len(rest))
    return w


def step(a, b):
    return {b: 1., a: -1.}


PATHS = {
    "N→C→R": ["fff", "pff", "ppf", "ppp"],
    "C→R→N": ["fff", "fpf", "fpp", "ppp"],
    "R→N→C": ["fff", "ffp", "pfp", "ppp"],
}


def contrasts():
    out = {}
    for f in "NCR":
        out[f"main {f}"] = main_effect(f)
    for fs in ("NC", "NR", "CR", "NCR"):
        out[f"interaction {'×'.join(fs)}"] = interaction(fs)
    for name, seq in PATHS.items():
        for a, b in zip(seq, seq[1:]):
            out[f"path {name}: {a}→{b}"] = step(a, b)
    out["gap ppp − fff"] = step("fff", "ppp")
    for fix in FIXES:
        out[f"{fix} − ppp"] = step("ppp", fix)
        out[f"{fix} − fff"] = step("fff", fix)
    out["F1L − F1"] = step("F1", "F1L")
    out["F2-PREF − F2"] = step("F2", "F2-PREF")
    for a in ARMS:
        out[f"level {a}"] = {a: 1.}
    return out


def value(row, arm, metric):
    if row["status"] != "ok":
        return None
    t = row.get(f"{arm}_{metric}", "")
    if t in ("", "nan", "None"):
        return None
    v = float(t)
    return v if math.isfinite(v) else None


def estimate(rows, weights, metric):
    deltas, groups = {}, {}
    for r in rows:
        vals = [value(r, a, metric) for a in weights]
        if any(v is None for v in vals):
            continue
        deltas[r["id"]] = sum(w*v for w, v in zip(weights.values(), vals))
        groups[r["id"]] = r["group_id"]
    if not deltas:
        return dict(n=0, groups=0, estimate=None, lo=None, hi=None)
    est, lo, hi, _ = paired_group_bootstrap(deltas, groups, replicates=REPS, seed=SEED)
    return dict(n=len(deltas), groups=len(set(groups.values())), estimate=est, lo=lo, hi=hi)


def scopes(rows):
    s = {"all": rows}
    for h in ("dev", "validation"):
        s[h] = [r for r in rows if r["half"] == h]
    for st in STRATA:
        s[st] = [r for r in rows if r["stratum"] == st]
    for h in ("dev", "validation"):
        for st in STRATA:
            s[f"{h}/{st}"] = [r for r in rows if r["half"] == h and r["stratum"] == st]
    s["const_prefix"] = [r for r in rows if r.get("const_prefix") == "True"]
    return s


def column(rows, col):
    """Group-equal mean of a per-series column (bootstrap CI), e.g. trend-control burden."""
    vals, groups = {}, {}
    for r in rows:
        t = r.get(col, "")
        if r["status"] != "ok" or t in ("", "nan", "None"):
            continue
        vals[r["id"]], groups[r["id"]] = float(t), r["group_id"]
    if not vals:
        return dict(n=0, groups=0, estimate=None, lo=None, hi=None)
    est, lo, hi, _ = paired_group_bootstrap(vals, groups, replicates=REPS, seed=SEED)
    return dict(n=len(vals), groups=len(set(groups.values())), estimate=est, lo=lo, hi=hi)


def tables(rows):
    con = contrasts()
    res = {name: {c: {m: estimate(sub, w, m) for m in METRICS} for c, w in con.items()}
           for name, sub in scopes(rows).items()}
    p2 = {}
    for g in P2_GROUPS:
        sub = [r for r in rows if r["p2_group"] == g]
        p2[g] = {f"main {f}": {m: estimate(sub, main_effect(f), m) for m in METRICS}
                 for f in "NCR"}
        p2[g]["gap ppp − fff"] = {m: estimate(sub, step("fff", "ppp"), m) for m in METRICS}
    ctrl = {name: {c: column(sub, c) for c in CONTROL_COLS}
            for name, sub in (("all", rows), ("dev", [r for r in rows if r["half"] == "dev"]),
                              ("validation", [r for r in rows if r["half"] == "validation"]),
                              *((st, [r for r in rows if r["stratum"] == st]) for st in STRATA))}
    return res, p2, ctrl


def load_rows(path=HERE/"series.csv"):
    return list(csv.DictReader(path.open(encoding="utf-8")))


def fmt(m):
    if not m["n"]:
        return "—"
    return "{estimate:+.4f} [{lo:+.4f}, {hi:+.4f}]".format(**m)


def compare(a, b, path=""):
    bad = []
    if isinstance(a, dict):
        for k in a:
            bad += compare(a[k], b.get(k) if isinstance(b, dict) else None, f"{path}/{k}")
    elif isinstance(a, (int, float)) and a is not None:
        if b is None or abs(a-b) > 1e-12:
            bad.append((path, a, b))
    elif a != b:
        bad.append((path, a, b))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare with results.json")
    args = ap.parse_args()
    rows = load_rows()
    res, p2, ctrl = tables(rows)
    print("| scope | contrast | n series / groups | VUS-PR | AUC-PR | 1% event recall |")
    print("|---|---|---|---|---|---|")
    for scope, t in res.items():
        for c, ms in t.items():
            m = ms["VUS-PR"]
            print(f"| {scope} | {c} | {m['n']}/{m['groups']} | " +
                  " | ".join(fmt(ms[k]) for k in METRICS) + " |")
    for g, t in p2.items():
        for c, ms in t.items():
            m = ms["VUS-PR"]
            print(f"| P2 {g} | {c} | {m['n']}/{m['groups']} | " +
                  " | ".join(fmt(ms[k]) for k in METRICS) + " |")
    for scope, t in ctrl.items():
        for c, m in t.items():
            print(f"| control {scope} | {c} | {m['n']}/{m['groups']} | " +
                  (f"{m['estimate']:.4f} [{m['lo']:.4f}, {m['hi']:.4f}]" if m["n"] else "—") + " | | |")
    if args.check:
        ref = json.load((HERE/"results.json").open())
        audit = json.loads((HERE/'calibration.json').read_text())
        bad = [] if audit == ref['calibration'] else [('calibration', 'different', 'results.json')]
        for sid, item in audit['targets'].items():
            row = next(r for r in rows if r['id']==sid)
            for m in METRICS:
                bad += compare(item['new'][m], value(row,'F1L',m),sid+'/'+m)
        bad += compare(res, ref["comparisons"], "comparisons") + compare(p2, ref["p2_groups"], "p2") \
            + compare(ctrl, ref["controls"], "controls")
        cells = sum(len(t) * len(METRICS) for t in res.values()) + \
            sum(len(t) * len(METRICS) for t in p2.values()) + sum(len(t) for t in ctrl.values())
        print(f"\nchecked {cells} contrast×metric cells against results.json; {len(bad)} mismatches")
        for b in bad[:10]:
            print("  mismatch:", b)
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
