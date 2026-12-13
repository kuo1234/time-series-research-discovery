#!/usr/bin/env python3
"""Join frozen S4_LEARN DEV-B results to E13 anchors and group-bootstrap."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "e13_learn_remote.csv"
ANCHOR = HERE.parent / "S4_MAIN/e13_devb.csv"
SEED = 202712060701
BOOTSTRAPS = 10_000


def bootstrap_values(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan"), float("nan")
    draws = rng.integers(0, len(values), size=(BOOTSTRAPS, len(values)))
    means = values[draws].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def main() -> None:
    result = pd.read_csv(RESULTS)
    anchor = pd.read_csv(ANCHOR)
    anchor = anchor.rename(columns={"series": "series_anchor", "group": "group_anchor",
                                    "family": "family_anchor", "part": "part_anchor", "T": "T_anchor",
                                    **{f"{arm}|{metric}": f"anchor_{arm}|{metric}"
                                       for arm in ("X12", "PW12", "MP")
                                       for metric in ("VUS_PR", "AUC_PR", "top1")}})
    merged = result.merge(anchor, left_on="series", right_on="series_anchor",
                          suffixes=("", "_anchor"), validate="one_to_one")
    if len(merged) != 113:
        raise RuntimeError(f"expected all 113 E13 rows after join, found {len(merged)}")
    if not np.array_equal(merged["group"].astype(str).to_numpy(),
                          merged["group_anchor"].astype(str).to_numpy()):
        raise RuntimeError("E13 group ids changed between learned run and anchor")
    if not np.array_equal(merged["part"].astype(str).to_numpy(),
                          merged["part_anchor"].astype(str).to_numpy()):
        raise RuntimeError("E13 part labels changed between learned run and anchor")

    # Retain the main E13 columns explicitly as the published comparison anchor.
    merged.to_csv(HERE / "e13_learn_per_series.csv", index=False)

    parity = {}
    for arm in ("X12", "PW12"):
        for metric in ("VUS_PR", "AUC_PR", "top1"):
            computed = merged[f"{arm}|{metric}"].to_numpy(dtype=float)
            reference = merged[f"anchor_{arm}|{metric}"].to_numpy(dtype=float)
            finite = np.isfinite(computed) & np.isfinite(reference)
            delta = np.abs(computed[finite] - reference[finite])
            parity[f"{arm}|{metric}"] = {
                "n": int(finite.sum()),
                "mean_abs_difference": float(delta.mean()) if len(delta) else float("nan"),
                "max_abs_difference": float(delta.max()) if len(delta) else float("nan"),
                "within_1e-6": int(np.sum(delta <= 1e-6)),
            }
    (HERE / "anchor_parity.json").write_text(json.dumps(parity, indent=2, sort_keys=True))

    arms = {
        "X12": {m: "anchor_X12|" + m for m in ("VUS_PR", "AUC_PR", "top1")},
        "PW12": {m: "anchor_PW12|" + m for m in ("VUS_PR", "AUC_PR", "top1")},
        "MP": {m: "anchor_MP|" + m for m in ("VUS_PR", "AUC_PR", "top1")},
        "L1": {m: "L1|" + m for m in ("VUS_PR", "AUC_PR", "top1")},
        "L2_PW": {m: "L2_PW|" + m for m in ("VUS_PR", "AUC_PR", "top1")},
    }
    group_rows = []
    for (part, group), block in merged.groupby(["part", "group"], sort=True):
        item = {"part": part, "group": group, "n_series": len(block)}
        for arm, metrics in arms.items():
            for metric, col in metrics.items():
                item[f"{arm}|{metric}"] = float(block[col].mean())
        group_rows.append(item)
    group_table = pd.DataFrame(group_rows)
    group_table.to_csv(HERE / "e13_group_means.csv", index=False)

    rng = np.random.default_rng(SEED)
    summary_rows = []
    for stratum in ("ALL", "UCR", "nonUCR"):
        groups = group_table if stratum == "ALL" else group_table[group_table["part"] == stratum]
        for metric in ("VUS_PR", "AUC_PR", "top1"):
            for arm in arms:
                col = f"{arm}|{metric}"
                mean, lo, hi = bootstrap_values(groups[col].to_numpy(dtype=float), rng)
                summary_rows.append({
                    "stratum": stratum, "metric": metric, "contrast": arm,
                    "group_mean": mean, "bootstrap_95_lo": lo, "bootstrap_95_hi": hi,
                    "n_groups": int(groups["group"].nunique()), "bootstrap_reps": BOOTSTRAPS,
                    "bootstrap_seed": SEED,
                })
            for baseline_arm in ("X12", "PW12"):
                baseline_col = f"{baseline_arm}|{metric}"
                for arm in ("L1", "L2_PW"):
                    delta_col = f"{arm}|{metric}"
                    delta = groups[delta_col].to_numpy(dtype=float) - groups[baseline_col].to_numpy(dtype=float)
                    mean, lo, hi = bootstrap_values(delta, rng)
                    summary_rows.append({
                        "stratum": stratum, "metric": metric,
                        "contrast": f"{arm}-{baseline_arm}",
                        "group_mean": mean, "bootstrap_95_lo": lo, "bootstrap_95_hi": hi,
                        "n_groups": int(groups["group"].nunique()), "bootstrap_reps": BOOTSTRAPS,
                        "bootstrap_seed": SEED,
                    })
    pd.DataFrame(summary_rows).to_csv(HERE / "e13_group_bootstrap.csv", index=False)
    print(json.dumps({
        "n_series": len(merged), "n_groups": int(group_table.group.nunique()),
        "ucr_groups": int(group_table.loc[group_table.part == "UCR", "group"].nunique()),
        "nonucr_groups": int(group_table.loc[group_table.part == "nonUCR", "group"].nunique()),
        "parity": parity, "bootstrap_seed": SEED, "bootstrap_reps": BOOTSTRAPS,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
