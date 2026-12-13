"""P4-A5 evaluation: official VUS-PR harness, group-equal, strata, bootstrap, no-OPPORTUNITY.

Only MSAD/OE-side numbers are produced here. Comparisons that involve P2 or any P4 arm
(ROUTE - MSAD-Vote, MSAD-Vote - P2, ROUTE+PT - P2+PT, ...) are left to the decision tool,
which joins the per-series files written by ``write_per_series``.
"""
from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
for name in ("S7_P2", "S7_P3", "S7_P1", "S7_A4"):
    p = str(HERE.parent / name)
    if p not in sys.path:
        sys.path.insert(0, p)
import p3_eval  # noqa: E402

SEED = 202712140105
STRATA = ("UCR", "TSB-MULTI", "TSB-SINGLE")
DROP_FAMILY = "OPPORTUNITY"
METRICS = ("VUS-PR", "AUC-PR")

# MSAD-family comparisons that do not involve P2/P4 (left - right).
PAIRS_6 = [("MSAD-Vote", "B0"), ("MSAD-Avg3", "B0"), ("MSAD-local", "B0"), ("OE", "B0"),
           ("MSAD-local", "MSAD-Vote"), ("MSAD-Avg3", "MSAD-Vote"),
           ("MSAD-Vote", "OE"), ("MSAD-local", "OE"), ("MSAD-Avg3", "OE")]
PAIRS_PT = [("MSAD+PT-Vote", "B0"), ("MSAD+PT-Avg3", "B0"), ("MSAD+PT-local", "B0"),
            ("OE+PT", "B0"), ("PT", "B0"), ("OE+PT", "OE"),
            ("MSAD+PT-Vote", "MSAD-Vote"), ("MSAD+PT-Avg3", "MSAD-Avg3"),
            ("MSAD+PT-local", "MSAD-local"),
            ("MSAD+PT-local", "MSAD+PT-Vote"), ("MSAD+PT-Vote", "OE+PT"), ("MSAD+PT-local", "OE+PT")]
PAIRS_P2PT = [("P2+PT", "B0"), ("P2+PT", "OE+PT")]
UPPER = [("oracle", "B0"), ("oracle+PT", "B0")]


def _summary(values, rows, name, seed):
    recs = {r["id"]: r for r in rows}
    out, _ = p3_eval._group_bootstrap_summary(values, recs, name=name, seed=seed)
    return out


def scopes(rows):
    yield "overall", rows
    for s in STRATA:
        yield s, [r for r in rows if r["stratum"] == s]
    yield "without_OPPORTUNITY", [r for r in rows if r["family"] != DROP_FAMILY]


def contrast(metrics, rows, left, right, metric="VUS-PR", seed=SEED):
    out = dict(left=left, right=right, metric=metric, bootstrap_seed=seed)
    for scope, sub in scopes(rows):
        if not sub:
            out[scope] = None
            continue
        delta = {r["id"]: metrics[left][r["id"]][metric] - metrics[right][r["id"]][metric] for r in sub}
        out[scope] = _summary(delta, sub, f"{left}-{right}/{scope}", seed)
    return out


def level(metrics, rows, method, metric="VUS-PR", seed=SEED):
    out = {}
    for scope, sub in scopes(rows):
        if sub:
            vals = {r["id"]: metrics[method][r["id"]][metric] for r in sub}
            s = _summary(vals, sub, f"{method}/{scope}", seed)
            out[scope] = dict(mean=s["delta"], ci95_low=s["ci95_low"], ci95_high=s["ci95_high"],
                              n_series=s["n_series"], n_groups=s["n_groups"])
    return out


def contrasts(metrics, rows, pairs, seed=SEED):
    res = {}
    for a, b in pairs:
        if a in metrics and b in metrics:
            res[f"{a}_minus_{b}"] = {m: contrast(metrics, rows, a, b, m, seed) for m in METRICS}
    return res


def oracle_metrics(singles, rows, candidates):
    """Series-level oracle: best single candidate (ties -> fixed order). Upper bound only."""
    out, pick = {}, {}
    for r in rows:
        s = r["id"]
        v = [singles[c][s]["VUS-PR"] for c in candidates]
        i = int(np.argmax(v))
        pick[s] = candidates[i]
        out[s] = {"VUS-PR": singles[candidates[i]][s]["VUS-PR"],
                  "AUC-PR": singles[candidates[i]][s]["AUC-PR"]}
    return out, pick


def write_per_series(path, rows, metrics, methods, extra=None):
    path = Path(path)
    cols = ["id", "group_id", "fold", "stratum", "family"]
    for m in methods:
        cols += [f"{m}__VUS-PR", f"{m}__AUC-PR"]
    extra = extra or {}
    ecols = sorted({k for v in extra.values() for k in v})
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols + ecols)
        for r in rows:
            s = r["id"]
            line = [s, r["group_id"], r["fold"], r["stratum"], r["family"]]
            for m in methods:
                line += [repr(float(metrics[m][s]["VUS-PR"])), repr(float(metrics[m][s]["AUC-PR"]))]
            line += [extra.get(s, {}).get(k, "") for k in ecols]
            w.writerow(line)
