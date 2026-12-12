#!/usr/bin/env python3
"""Exploratory paired group-bootstrap differences for selected VUS-PR contrasts."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEED = 20261206
N_BOOT = 20_000
COMPARISONS = (
    ("TSB-AD-U", "rank2_fusion", "FIXED"),
    ("TSB-AD-U", "rank2_fusion", "AP_k3_ovl"),
    ("UCR-Archive-2021", "AP_k3_ovl", "discord_multiscale"),
    ("UCR-Archive-2021", "AP_k3_ovl", "rank2_fusion"),
    ("UCR-Archive-2021", "AP_k3_ovl", "MatrixProfile"),
)


def main() -> None:
    selection = pd.read_csv(ROOT / "selected_dev_a.csv")[["id", "group_id"]]
    metrics = pd.read_csv(ROOT / "results/per_series_metrics.csv.gz")
    metrics = metrics[
        metrics.scope.eq("whole_series") & metrics.metric.eq("VUS-PR")
    ].merge(selection, on="id", how="inner", validate="many_to_one")
    rng = np.random.default_rng(SEED)
    rows = []
    for dataset, method_a, method_b in COMPARISONS:
        wide = (
            metrics[metrics.dataset.eq(dataset)]
            .pivot(index="group_id", columns="method", values="value")
            .dropna(subset=[method_a, method_b])
        )
        delta = (wide[method_a] - wide[method_b]).to_numpy(dtype=np.float64)
        draws = rng.integers(0, len(delta), size=(N_BOOT, len(delta)))
        means = delta[draws].mean(axis=1)
        low, high = np.quantile(means, [0.025, 0.975])
        rows.append({
            "dataset": dataset,
            "metric": "VUS-PR",
            "method_a": method_a,
            "method_b": method_b,
            "delta_definition": "method_a - method_b",
            "n_groups": len(delta),
            "mean_delta": float(delta.mean()),
            "paired_bootstrap_95_low": float(low),
            "paired_bootstrap_95_high": float(high),
            "group_win_fraction": float(np.mean(delta > 0)),
            "n_boot": N_BOOT,
            "seed": SEED,
            "exploratory_posthoc": True,
        })
    output = ROOT / "results/paired_vus_differences.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"wrote {len(rows)} paired contrasts to {output}")


if __name__ == "__main__":
    main()
