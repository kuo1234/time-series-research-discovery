#!/usr/bin/env python3
"""Post-hoc CONF2 15x15 per-view distance-grid and 240-column score structure."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/Users/kuo/Desktop/code/tsrd-core")
sys.path.insert(0, str(ROOT / "research/core_synthesis_2026_12_02/stage3/harness"))
import s3_eval as E  # noqa: E402

BOOT_N, BOOT_SEED = 10_000, 202712050003


def family_of(base):
    for prefix in ("ARMA21_T", "DUALDRIFT", "SMOOTH_SV", "AR2", "SEAS", "RWS"):
        if base == prefix or base.startswith(prefix + "_"):
            return prefix
    return base.split("_", 1)[0]


def ci(v):
    x = np.asarray(v, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(x), size=(BOOT_N, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, .025)), float(np.quantile(means, .975))


def main():
    items, labels = E.load_cache("conf2")
    rows = []
    for (base, cond), item in items.items():
        if not cond.startswith(("S|", "WS|")) or "grid_P" not in item:
            continue
        lb = labels[(base, cond)]
        spans = []
        for cls in ("strong", "weak"):
            span = E.h.span(lb, cls)
            if span is None:
                continue
            kind = (
                "strong_long" if cls == "strong" and span[1] - span[0] >= 100
                else "strong_short" if cls == "strong"
                else "weak"
            )
            m = np.zeros(E.T, bool)
            m[span[0]:span[1]] = True
            spans.append((kind, m))
        if not spans:
            continue
        strong = E.h.span(lb, "strong")
        halo = np.zeros(E.T, bool)
        if strong:
            halo[max(0, strong[0] - 240):min(E.T, strong[1] + 240)] = True
            strong_tol = np.zeros(E.T, bool)
            strong_tol[max(0, strong[0] - 8):min(E.T, strong[1] + 8)] = True
            halo &= ~strong_tol
        weak = E.h.span(lb, "weak")
        if weak:
            halo[max(0, weak[0] - 8):min(E.T, weak[1] + 8)] = False

        grids = {
            "P": np.asarray(item["grid_P"], float),
            "L": np.asarray(item["grid_L"], float),
            "M": np.asarray(item["grid_M"], float),
        }
        grids["LMP"] = (grids["P"] + grids["L"] + grids["M"]) / 3.0
        for kind, emask in spans:
            for view, start_ in enumerate(E.STARTS):
                start = int(start_)
                for col in range(15):
                    a, b = start + 16 * col, start + 16 * (col + 1)
                    efrac = float(emask[a:b].mean())
                    hfrac = float(halo[a:b].mean())
                    for component, grid in grids.items():
                        v = grid[view, :, col]
                        top4 = np.sort(v)[-4:].mean()
                        rows.append({
                            "dataset": "CONF2",
                            "family": family_of(base),
                            "base": base,
                            "condition": cond,
                            "group": E.group_for(cond),
                            "position": E.position_for(cond),
                            "structure": kind,
                            "view": view,
                            "patch_column": col,
                            "event_fraction_in_column": efrac,
                            "event_column": bool(efrac > 0),
                            "halo_fraction_in_column": hfrac,
                            "halo_column": bool(hfrac > 0),
                            "component": component,
                            "grid_column_mean": float(v.mean()),
                            "grid_top4_row_mean": float(top4),
                            "lmp_view_score_mean": float(
                                item["lmp_views"][view, 16 * col:16 * (col + 1)].mean()
                            ),
                        })
    detail = pd.DataFrame(rows)
    detail.to_csv(HERE / "conf2_grid_view_columns.csv", index=False)

    summary = []
    metrics = ("grid_column_mean", "grid_top4_row_mean", "lmp_view_score_mean")
    pair_rows = []
    for (base, family, structure, component), sub in detail.groupby(
        ["base", "family", "structure", "component"], sort=True
    ):
        for metric in metrics:
            # Event columns are defined by nonzero label occupancy. Compare only
            # within views that contain at least one of each column class.
            diffs = []
            for (_cond, view), v in sub.groupby(["condition", "view"], sort=False):
                event_cols = v[v.event_column]
                nonevent_cols = v[~v.event_column]
                if len(event_cols) and len(nonevent_cols):
                    diffs.append(float(event_cols[metric].mean() - nonevent_cols[metric].mean()))
            if diffs:
                pair_rows.append({
                    "base": base, "family": family, "structure": structure,
                    "component": component, "metric": metric,
                    "within_view_event_column_minus_non_event": float(np.mean(diffs)),
                    "n_view_condition": len(diffs),
                    "contrast": "event_column_minus_non_event_column",
                })
            # Keep occupied fraction bins to expose event-share effects.
            occupied = sub[sub.event_column].copy()
            occupied["occupancy_bin"] = pd.cut(
                occupied.event_fraction_in_column,
                bins=[0, .10, .50, 1.000001],
                labels=["(0,.10]", "(.10,.50]", "(.50,1]"],
                include_lowest=False,
            )
            for occ, occ_rows in occupied.groupby("occupancy_bin", observed=False):
                if occ_rows.empty:
                    continue
                summary.append({
                    "base": base, "family": family, "structure": structure,
                    "component": component, "metric": metric,
                    "column_class": "event_occupied",
                    "occupancy_bin": str(occ),
                    "value": float(occ_rows[metric].mean()),
                    "n_patch_columns": int(len(occ_rows)),
                })
            non = sub[~sub.event_column]
            if len(non):
                summary.append({
                    "base": base, "family": family, "structure": structure,
                    "component": component, "metric": metric,
                    "column_class": "event_free",
                    "occupancy_bin": "zero",
                    "value": float(non[metric].mean()),
                    "n_patch_columns": int(len(non)),
                })
            halo_diffs = []
            for (_cond, view), v in sub.groupby(["condition", "view"], sort=False):
                halo_cols = v[v.halo_column]
                clean_cols = v[~v.halo_column]
                if len(halo_cols) and len(clean_cols):
                    halo_diffs.append(
                        float(halo_cols[metric].mean() - clean_cols[metric].mean())
                    )
            if halo_diffs:
                pair_rows.append({
                    "base": base, "family": family, "structure": structure,
                    "component": component, "metric": metric,
                    "within_view_event_column_minus_non_event": float(np.mean(halo_diffs)),
                    "n_view_condition": len(halo_diffs),
                    "contrast": "halo_column_minus_clean_column",
                })
            halo_occupied = sub[sub.halo_column].copy()
            halo_occupied["occupancy_bin"] = pd.cut(
                halo_occupied.halo_fraction_in_column,
                bins=[0, .10, .50, 1.000001],
                labels=["(0,.10]", "(.10,.50]", "(.50,1]"],
                include_lowest=False,
            )
            for occ, occ_rows in halo_occupied.groupby("occupancy_bin", observed=False):
                if occ_rows.empty:
                    continue
                summary.append({
                    "base": base, "family": family, "structure": structure,
                    "component": component, "metric": metric,
                    "column_class": "halo_occupied",
                    "occupancy_bin": str(occ),
                    "value": float(occ_rows[metric].mean()),
                    "n_patch_columns": int(len(occ_rows)),
                })
            halo_free = sub[~sub.halo_column]
            if len(halo_free):
                summary.append({
                    "base": base, "family": family, "structure": structure,
                    "component": component, "metric": metric,
                    "column_class": "halo_free",
                    "occupancy_bin": "zero",
                    "value": float(halo_free[metric].mean()),
                    "n_patch_columns": int(len(halo_free)),
                })

    base_values = pd.DataFrame(summary)
    agg_rows = []
    for keys, sub in base_values.groupby(
        ["family", "structure", "component", "metric", "column_class", "occupancy_bin"],
        sort=True, dropna=False,
    ):
        per_base = sub.groupby("base").value.mean()
        vals = per_base.to_numpy(float)
        lo, hi = ci(vals)
        agg_rows.append({
            **dict(zip(
                ["family", "structure", "component", "metric", "column_class", "occupancy_bin"],
                keys,
            )),
            "mean": float(vals.mean()),
            "ci95_lo": lo,
            "ci95_hi": hi,
            "n_base": len(vals),
            "n_patch_columns": int(sub.n_patch_columns.sum()),
        })
    pd.DataFrame(agg_rows).to_csv(HERE / "conf2_grid_view_column_summary.csv", index=False)

    diff = pd.DataFrame(pair_rows)
    if not diff.empty:
        sum_rows = []
        for keys, sub in diff.groupby(
            ["family", "structure", "component", "metric", "contrast"], sort=True
        ):
            vals = sub.within_view_event_column_minus_non_event.to_numpy(float)
            lo, hi = ci(vals)
            sum_rows.append({
                **dict(zip(
                    ["family", "structure", "component", "metric", "contrast"], keys
                )),
                "mean_within_view_event_minus_non_event": float(vals.mean()),
                "ci95_lo": lo,
                "ci95_hi": hi,
                "n_base": len(vals),
                "n_pos": int((vals > 1e-12).sum()),
                "n_neg": int((vals < -1e-12).sum()),
            })
        pd.DataFrame(sum_rows).to_csv(HERE / "conf2_grid_view_paired_columns.csv", index=False)

    print(json.dumps({
        "detail_rows": len(detail),
        "summary_rows": len(agg_rows),
        "paired_rows": len(pair_rows),
        "detail_sha256": hashlib.sha256(
            (HERE / "conf2_grid_view_columns.csv").read_bytes()
        ).hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    main()
