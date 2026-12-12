#!/usr/bin/env python3
"""Paired group bootstrap for the q=10 Sigma x reference 2x2 ablation."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 202712070401
B = 10_000

CELLS = {
    "PCW_fullSigma_fullRef": "PCW",
    "TPCW_trimSigma_fullRef": "T-PCW_q10",
    "PCW_fullSigma_cleanRef": "SP-REF_q10",
    "TPCW_trimSigma_cleanRef": "T-PCW+SP-REF_q10",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = pd.read_csv(args.csv)
    rng = np.random.default_rng(SEED)
    rows = []

    for stratum in ("ALL", "MULTI", "UCR", "NONUCR"):
        subset = data if stratum == "ALL" else data[data.stratum == stratum]
        for metric in ("k3|VUS_PR", "x30|VUS_PR"):
            columns = [f"{variant}|{metric}" for variant in CELLS.values()]
            groups = subset.groupby("group")[columns].mean().dropna()
            if groups.empty:
                continue
            A, B_cell, C, D = groups.to_numpy().T
            n_groups = len(groups)
            indices = rng.integers(0, n_groups, size=(B, n_groups))

            contrasts = {
                "sigma_effect_full_reference": B_cell - A,
                "sigma_effect_clean_reference": D - C,
                "reference_effect_full_sigma": C - A,
                "reference_effect_trimmed_sigma": D - B_cell,
                "sigma_main_effect": ((B_cell - A) + (D - C)) / 2,
                "reference_main_effect": ((C - A) + (D - B_cell)) / 2,
                "sigma_x_reference_interaction": (D - C) - (B_cell - A),
            }
            cell_values = {
                key: float(groups[f"{variant}|{metric}"].mean())
                for key, variant in CELLS.items()
            }
            for effect, group_deltas in contrasts.items():
                bootstrap = group_deltas[indices].mean(axis=1)
                rows.append({
                    "stratum": stratum,
                    "metric": metric,
                    "effect": effect,
                    "n_series": int(subset.dropna(subset=columns).shape[0]),
                    "n_groups": n_groups,
                    **cell_values,
                    "delta": float(group_deltas.mean()),
                    "ci_low": float(np.quantile(bootstrap, 0.025)),
                    "ci_high": float(np.quantile(bootstrap, 0.975)),
                    "bootstrap_replicates": B,
                    "seed": SEED,
                })

    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"groups paired by series group; {len(rows)} contrasts -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
