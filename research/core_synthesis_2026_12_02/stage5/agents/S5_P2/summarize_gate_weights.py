#!/usr/bin/env python3
"""CPU-only supplementary gate-weight summaries by preregistered event-length half."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
GATE = RESULTS / "gate_per_series.csv"
METRICS = RESULTS / "S5_P2_PER_SERIES_OOF_METRICS.csv"
OUT = RESULTS / "gate_mean_by_length_stratum.csv"
GATE_COLUMNS = [
    "gate_RAW_k3",
    "gate_RAW_x30",
    "gate_PCW_k3",
    "gate_PCW_x30",
    "gate_appearance",
]


def main():
    gate = pd.read_csv(GATE)
    metadata = pd.read_csv(METRICS)
    metadata = metadata[metadata.method.isin(["M5", "M5b"])][
        ["series", "method", "group", "stratum", "event_length_half"]
    ]
    rows = gate.merge(
        metadata,
        on=["series", "method"],
        how="left",
        validate="one_to_one",
    )
    if rows[["group", "stratum"]].isna().any().any():
        raise RuntimeError("Missing per-series metadata for gate weights")
    if len(rows) != 578:
        raise RuntimeError(f"Expected 578 gate rows (289 x M5/M5b), got {len(rows)}")
    weights = rows[GATE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(weights).all() or not np.allclose(weights.sum(axis=1), 1.0, atol=1e-5):
        raise RuntimeError("Gate weights must be finite and sum to one per series")

    subsets = [
        ("ALL", None, None),
        ("UCR", "UCR", None),
        ("MULTI", "MULTI", None),
        ("NONUCR", "NONUCR", None),
        ("UCR_SHORT", "UCR", "SHORT"),
        ("UCR_LONG", "UCR", "LONG"),
        ("MULTI_SHORT", "MULTI", "SHORT"),
        ("MULTI_LONG", "MULTI", "LONG"),
    ]
    out = []
    for method in ("M5", "M5b"):
        method_rows = rows[rows.method.eq(method)]
        for subset_name, stratum, half in subsets:
            subset = method_rows
            if stratum is not None:
                subset = subset[subset.stratum.eq(stratum)]
            if half is not None:
                subset = subset[subset.event_length_half.eq(half)]
            by_group = subset.groupby("group", sort=True)[GATE_COLUMNS].mean()
            if len(by_group) == 0:
                continue
            mean = by_group.mean(axis=0)
            out.append({
                "method": method,
                "stratum": subset_name,
                "groups": len(by_group),
                **{column: float(mean[column]) for column in GATE_COLUMNS},
            })
    result = pd.DataFrame(out)
    result.to_csv(OUT, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
