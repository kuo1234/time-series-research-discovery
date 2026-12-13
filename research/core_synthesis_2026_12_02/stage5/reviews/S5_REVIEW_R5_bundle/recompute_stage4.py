#!/usr/bin/env python3
"""Reproduce the Stage 4 CSV-level calculations from the independent PR #104 review.

This reads committed per-series metric tables; it does not rerun a detector, read
sealed labels, change repository files, or assert raw-score/label-level parity.

Usage:
  python recompute_stage4.py --repo /path/to/repo --out /path/to/stage4_recomputed.csv

Required revision: 0b152cfddc3fbf884ba24d8c2f5c9cfd86290e92.
Dependencies: numpy, pandas. Group means precede paired percentile bootstrap.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


REVISION = "0b152cfddc3fbf884ba24d8c2f5c9cfd86290e92"
NBOOT = 10000


def bootstrap(values, seed):
    v = np.asarray(values, dtype=float)
    if not len(v) or not np.isfinite(v).all():
        raise ValueError("A nonempty finite vector of paired group differences is required")
    samples = np.random.default_rng(seed).choice(v, (NBOOT, len(v))).mean(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return dict(n_groups=len(v), diff=float(v.mean()), ci_lo=float(lo), ci_hi=float(hi))


def compare_saved(result, saved):
    if saved is None:
        return result
    for key in ("diff", "ci_lo", "ci_hi"):
        result["stored_" + key] = float(saved[key])
    result["max_abs_difference"] = max(
        abs(result[k] - result["stored_" + k]) for k in ("diff", "ci_lo", "ci_hi")
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("stage4_recomputed.csv"))
    a = p.parse_args()
    sha = subprocess.check_output(["git", "-C", str(a.repo), "rev-parse", "HEAD"], text=True).strip()
    if sha != REVISION:
        raise SystemExit(f"Wrong revision: {sha}; expected {REVISION}")
    root = a.repo / "research/core_synthesis_2026_12_02/stage4"
    files = {
        "e20_per_series": root / "agents/S4_MAIN/e20_all.csv",
        "e20_contrasts": root / "agents/S4_MAIN/e20_contrasts.csv",
        "confirmation_per_series": root / "results/confirm_v1/confirm_per_series_metrics.csv.gz",
        "confirmation_contrasts": root / "results/confirm_v1/confirm_contrasts.csv",
    }
    out = []

    # E20: same 289 series / 222 groups. Read stored contrasts only for parity.
    d = pd.read_csv(files["e20_per_series"])
    saved_e20 = pd.read_csv(files["e20_contrasts"])
    if len(d) != 289 or d.series.nunique() != 289 or d.group.nunique() != 222:
        raise SystemExit("Unexpected E20 cohort")
    g = d.groupby("group").mean(numeric_only=True)

    def add_e20(metric, stratum, space, contrast, v, seed, n_series):
        q = saved_e20[
            (saved_e20.metric == metric) & (saved_e20.stratum == stratum)
            & (saved_e20.space == space) & (saved_e20.contrast == contrast)
        ]
        if len(q) != 1:
            raise ValueError(f"Stored contrast is not unique: {(metric, stratum, space, contrast)}")
        s = q.iloc[0]
        r = dict(section="E20", population=stratum, metric=metric, scope="lab_whole_series",
                 contrast=f"{space}: {contrast}", status="recomputed", n_series=n_series,
                 seed=seed, n_boot=NBOOT, **bootstrap(v, seed))
        out.append(compare_saved(r, dict(diff=s["diff"], ci_lo=s.lo, ci_hi=s.hi)))

    for metric in ("VUS_PR", "AUC_PR"):
        interaction = {}
        for space in ("RAW", "PCW"):
            interaction[space] = (
                g[f"{space}_x30|{metric}"] - g[f"{space}_o30|{metric}"]
                - g[f"{space}_m3|{metric}"] + g[f"{space}_k3|{metric}"]
            )
            add_e20(metric, "ALL", space, "countXaggr I", interaction[space], 202712070200, len(d))
        add_e20(metric, "ALL", "PCW-RAW", "geomXcountXaggr",
                interaction["PCW"] - interaction["RAW"], 202712070201, len(d))
        for stratum in ("MULTI", "UCR", "NONUCR"):
            sub = d[d.stratum == stratum]
            gs = sub.groupby("group").mean(numeric_only=True)
            add_e20(metric, stratum, "PCW", "count|order  o30-k3",
                    gs[f"PCW_o30|{metric}"] - gs[f"PCW_k3|{metric}"], 202712070200, len(sub))

    # External confirmation: all 638 saved contrasts, including 8 expected NA pairs.
    contrasts = pd.read_csv(files["confirmation_contrasts"])
    long = pd.read_csv(files["confirmation_per_series"])
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    for _, row in contrasts.iterrows():
        sub = long[(long.dataset == row.dataset) & (long.metric == row.metric) & (long.scope == row.scope)]
        w = sub.pivot_table(index=["id", "dataset", "unit"], columns="method", values="value").reset_index()
        r = dict(section="CONFIRM", population=row.dataset, metric=row.metric, scope=row.scope,
                 contrast=f"{row.a} - {row.b}", seed=202712070001, n_boot=NBOOT)
        if row.a not in w or row.b not in w:
            r.update(status="expected_empty_pair", n_series=0, n_groups=0)
            if int(row.n_units) != 0:
                raise ValueError("Unexpected missing method for a reported nonempty contrast")
            out.append(r)
            continue
        paired = w[["unit", row.a, row.b]].dropna()
        grouped = paired.groupby("unit")[[row.a, row.b]].mean()
        if not len(grouped):
            r.update(status="expected_empty_pair", n_series=0, n_groups=0)
            if int(row.n_units) != 0:
                raise ValueError("Unexpected empty contrast")
            out.append(r)
            continue
        r.update(status="recomputed", n_series=len(paired),
                 **bootstrap(grouped[row.a] - grouped[row.b], 202712070001))
        if r["n_groups"] != int(row.n_units) or r["n_series"] != int(row.n_series):
            raise ValueError("Stored and recomputed cohort sizes differ")
        out.append(compare_saved(r, row))

    result = pd.DataFrame(out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(a.out, index=False, float_format="%.17g")
    summary = {
        "revision": sha,
        "level_of_reproduction": "Reaggregation of committed per-series metrics; no raw inference or label audit",
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "n_boot": NBOOT,
        "e20_series": len(d), "e20_groups": int(d.group.nunique()),
        "e20_recomputed_contrasts": int((result.section == "E20").sum()),
        "e20_max_abs_difference": float(result.loc[result.section == "E20", "max_abs_difference"].max()),
        "confirmation_saved_contrasts": len(contrasts),
        "confirmation_recomputed_contrasts": int(((result.section == "CONFIRM") & (result.status == "recomputed")).sum()),
        "confirmation_expected_empty_pairs": int(((result.section == "CONFIRM") & (result.status == "expected_empty_pair")).sum()),
        "confirmation_max_abs_difference": float(result.loc[result.section == "CONFIRM", "max_abs_difference"].max()),
        "inputs_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()},
        "output_csv_sha256": hashlib.sha256(a.out.read_bytes()).hexdigest(),
    }
    a.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
