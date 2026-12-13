#!/usr/bin/env python3
"""Recompute H1 comparisons in each arm's own N0-IQR scale."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_replay import summarize


def seedavg_by_base(frame: pd.DataFrame, dimensions: list[str]) -> pd.DataFrame:
    per_seed = (frame.groupby(["model", "seed", "base", *dimensions],
                              dropna=False).value.mean().reset_index())
    return (per_seed.groupby(["model", "base", *dimensions],
                             dropna=False).value.mean().reset_index())


def paired_vs_base(base_values: pd.DataFrame, dimensions: list[str]) -> pd.DataFrame:
    baseline = base_values[base_values.model == "BASE"].drop(columns="model")
    differences = []
    for arm in sorted(set(base_values.model) - {"BASE"}):
        arm_values = base_values[base_values.model == arm].drop(columns="model")
        paired = arm_values.merge(
            baseline, on=["base", *dimensions], suffixes=("_arm", "_base"),
            validate="one_to_one")
        paired["value"] = paired.value_arm - paired.value_base
        paired["model"] = arm
        differences.append(paired[["model", "base", *dimensions, "value"]])
    return pd.concat(differences, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    r = args.results
    out = r / "stratified"
    out.mkdir(parents=True, exist_ok=True)

    dec = pd.read_csv(r / "decomposition_rows.csv")
    arm_scale = dec[dec.scale_basis == "arm_N0_IQR"]
    decomp_base = seedavg_by_base(arm_scale, ["analysis", "region", "quantity"])
    summarize(decomp_base, ["model", "analysis", "region", "quantity"]).to_csv(
        out / "decomposition_arm_N0_IQR_summary.csv", index=False)
    delta = paired_vs_base(decomp_base, ["analysis", "region", "quantity"])
    summarize(delta, ["model", "analysis", "region", "quantity"]).to_csv(
        out / "decomposition_arm_N0_IQR_delta_vs_BASE.csv", index=False)

    # The two normalizations contain the same raw component divided by different
    # N0 IQRs. Their ratio therefore recovers arm_N0_IQR / BASE_N0_IQR.
    component_index = ["model", "seed", "base", "cond", "analysis",
                       "region", "quantity"]
    scale_wide = (dec.pivot(index=component_index, columns="scale_basis",
                            values="value").reset_index())
    valid = (np.isfinite(scale_wide.base_N0_IQR) &
             np.isfinite(scale_wide.arm_N0_IQR) &
             (np.abs(scale_wide.arm_N0_IQR) > 1e-12))
    scale_wide = scale_wide[valid].copy()
    scale_wide["value"] = scale_wide.base_N0_IQR / scale_wide.arm_N0_IQR
    ratio_seed = (scale_wide.groupby(["model", "seed", "base"], dropna=False).value
                  .agg(["median", "min", "max"]).reset_index())
    assert float((ratio_seed["max"] - ratio_seed["min"]).max()) < 1e-8
    ratio_base = (ratio_seed.groupby(["model", "base"], dropna=False)["median"]
                  .mean().reset_index(name="value"))
    summarize(ratio_base, ["model"]).to_csv(
        out / "arm_N0_IQR_ratio_vs_BASE.csv", index=False)

    # LOBO tau is a tail threshold, not the N0 IQR itself; report its ratio as
    # a separate descriptive check rather than treating the two scales as equal.
    lobo = pd.read_csv(r / "LOBO_halo_exceedance_rows.csv")
    tau_seed = (lobo.groupby(["model", "seed", "base"], dropna=False).tau
                .median().reset_index())
    tau_baseline = (tau_seed[tau_seed.model == "BASE"][["base", "tau"]]
                    .rename(columns={"tau": "tau_base"}))
    tau_ratios = tau_seed[tau_seed.model != "BASE"].merge(
        tau_baseline, on="base", validate="many_to_one")
    tau_ratios["value"] = tau_ratios.tau / tau_ratios.tau_base
    tau_base = (tau_ratios.groupby(["model", "seed", "base"], dropna=False).value
                .mean().reset_index())
    tau_base = seedavg_by_base(tau_base, [])
    summarize(tau_base, ["model"]).to_csv(
        out / "LOBO_tau_ratio_vs_BASE.csv", index=False)

    weak = pd.read_csv(r / "weak_local_rows.csv")
    weak = weak[(weak.scale_basis == "arm_N0_IQR") &
                (weak.metric == "local_contrast")]
    weak_base = seedavg_by_base(weak, ["pos", "cell"])
    summarize(weak_base, ["model", "pos", "cell"]).to_csv(
        out / "weak_local_arm_N0_IQR_summary.csv", index=False)
    weak_delta = paired_vs_base(weak_base, ["pos", "cell"])
    summarize(weak_delta, ["model", "pos", "cell"]).to_csv(
        out / "weak_local_arm_N0_IQR_delta_vs_BASE.csv", index=False)

    # Query renderer effect on weak local contrast: replace q=c by q=c-tilde,
    # holding the reference fixed (tc-cc, tt-ct).
    weak_cells = (weak.groupby(["model", "seed", "base", "cond", "pos", "cell"],
                               dropna=False).value.mean().reset_index())
    weak_wide = weak_cells.pivot(
        index=["model", "seed", "base", "cond", "pos"],
        columns="cell", values="value").reset_index()
    query_rows = []
    for _, row in weak_wide.iterrows():
        query_rows.append(dict(model=row.model, seed=row.seed, base=row.base,
                               pos=row.pos, reference="ref_c",
                               value=float(row.tc - row.cc)))
        query_rows.append(dict(model=row.model, seed=row.seed, base=row.base,
                               pos=row.pos, reference="ref_ctilde",
                               value=float(row.tt - row.ct)))
    query = pd.DataFrame(query_rows)
    query_base = seedavg_by_base(query, ["pos", "reference"])
    summarize(query_base, ["model", "pos", "reference"]).to_csv(
        out / "weak_query_renderer_arm_N0_IQR_summary.csv", index=False)
    query_delta = paired_vs_base(query_base, ["pos", "reference"])
    summarize(query_delta, ["model", "pos", "reference"]).to_csv(
        out / "weak_query_renderer_arm_N0_IQR_delta_vs_BASE.csv", index=False)

    # Dimensionless cross-check: HALO Q divided by the same condition's
    # W-only weak-event local contrast. Both numerator and denominator use the
    # same arm/base N0-IQR normalization, which cancels exactly.
    q = dec[(dec.analysis == "I1") & (dec.quantity == "Q") &
            (dec.region == "HALO") & (dec.scale_basis == "arm_N0_IQR")]
    q = q[["model", "seed", "base", "cond", "value"]].rename(
        columns={"value": "q_halo"})
    w = weak[(weak.cell == "pp")][
        ["model", "seed", "base", "cond", "pos", "value"]
    ].rename(columns={"value": "w_only_local_contrast"})
    ratio = q.merge(w, on=["model", "seed", "base", "cond"],
                    validate="one_to_one")
    assert (ratio.w_only_local_contrast.abs() > 1e-12).all()
    ratio["value"] = ratio.q_halo / ratio.w_only_local_contrast
    ratio_base = seedavg_by_base(ratio, ["pos"])
    summarize(ratio_base, ["model", "pos"]).to_csv(
        out / "scale_free_Q_over_W_local_contrast.csv", index=False)
    ratio_delta = paired_vs_base(ratio_base, ["pos"])
    summarize(ratio_delta, ["model", "pos"]).to_csv(
        out / "scale_free_Q_over_W_local_contrast_delta_vs_BASE.csv", index=False)

    print(f"wrote own-scale and scale-free checks to {out}")


if __name__ == "__main__":
    main()
