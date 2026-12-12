#!/usr/bin/env python3
"""Base-level stratified summaries and invariants for H1_replay outputs."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

BOOT = 10_000
SEED = 202612021001


def offset(*parts) -> int:
    value = "\x1f".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big") % 100_000


def ci(x: np.ndarray, seed: int) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(x, size=(BOOT, len(x)), replace=True).mean(axis=1)
    return tuple(float(v) for v in np.quantile(draws, [0.025, 0.975]))


def summarize(df: pd.DataFrame, dimensions: list[str], value: str = "value") -> pd.DataFrame:
    base = (df.groupby(dimensions + ["base"], dropna=False)[value]
            .mean().reset_index())
    rows = []
    for key, group in base.groupby(dimensions, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        lo, hi = ci(group[value].to_numpy(), SEED + offset(*key))
        rows.append(dict(zip(dimensions, key), mean=float(group[value].mean()),
                         lo=lo, hi=hi, n_pos=int((group[value] > 0).sum()),
                         n_neg=int((group[value] < 0).sum()), n_base=int(group.base.nunique())))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    args = ap.parse_args()
    r = args.results
    out = r / "stratified"
    out.mkdir(parents=True, exist_ok=True)

    dec = pd.read_csv(r / "decomposition_rows.csv")
    weak_df = pd.read_csv(r / "weak_local_rows.csv")
    assert set(("BASE", "P1_MOR", "P2_A4_a1", "P2_A4_a075", "P3_R4_a1", "P3_C1_a075")) <= set(dec.model)
    assert dec.base.nunique() == 6
    assert set(dec.scale_basis) == {"base_N0_IQR", "arm_N0_IQR"}
    assert dec.value.notna().all()

    # Additive identity is checked on the unrounded time-series-derived row estimates.
    p = dec.pivot_table(index=["model", "seed", "base", "cond", "region", "scale_basis"],
                        columns="quantity", values="value")
    err = np.abs(p["orig"] - p["REND"] - p["Q"] - p["R"] - p["I"])
    assert float(err.max()) < 1e-10, float(err.max())
    (out / "identity_check.txt").write_text(
        f"rows={len(p)}\nmax_abs_orig_minus_REND_Q_R_I={float(err.max()):.12g}\n")

    dimensions = ["model", "seed", "analysis", "quantity", "region", "scale_basis", "kind"]
    summarize(dec, dimensions).to_csv(out / "decomposition_by_kind.csv", index=False)
    summarize(dec, dimensions + ["pos"]).to_csv(out / "decomposition_by_kind_pos.csv", index=False)
    summarize(dec, dimensions + ["strong"]).to_csv(out / "decomposition_by_kind_strong.csv", index=False)

    # Adapter-minus-BASE paired differences within a base, in common BASE-N0-IQR units.
    common = dec[dec.scale_basis == "base_N0_IQR"]
    base_arm = (common.groupby(["model", "seed", "base", "cond", "region", "quantity", "kind", "pos", "strong"],
                               dropna=False).value.mean().reset_index())
    base = base_arm[(base_arm.model == "BASE") & (base_arm.seed == -1)].drop(columns=["model", "seed"])
    diffs = []
    for arm in sorted(set(base_arm.model) - {"BASE"}):
        arm_part = base_arm[base_arm.model == arm].copy()
        for seed in sorted(arm_part.seed.unique()):
            part = arm_part[arm_part.seed == seed].drop(columns=["model", "seed"])
            merged = part.merge(base, on=["base", "cond", "region", "quantity", "kind", "pos", "strong"],
                                suffixes=("_arm", "_base"), validate="one_to_one")
            merged["model"] = arm
            merged["seed"] = seed
            merged["value"] = merged.value_arm - merged.value_base
            diffs.append(merged[["model", "seed", "base", "cond", "region", "quantity",
                                 "kind", "pos", "strong", "value"]])
    diff = pd.concat(diffs, ignore_index=True)
    summarize(diff, ["model", "seed", "quantity", "region", "kind", "pos"]).to_csv(
        out / "adapter_delta_vs_BASE_by_kind_pos.csv", index=False)
    summarize(diff, ["model", "seed", "quantity", "region", "kind", "strong"]).to_csv(
        out / "adapter_delta_vs_BASE_by_kind_strong.csv", index=False)

    b2 = pd.read_csv(r / "B2_renderer_held_DiD_rows.csv")
    b2["kind"] = b2.cond.str.split("|").str[0]
    b2["pos"] = b2.cond.str.split("|").str[-1]
    b2["strong"] = b2.cond.str.split("|").str[-2]
    b2 = b2[b2.scale_basis == "base_N0_IQR"]
    summarize(b2, ["model", "seed", "region", "kind", "pos"]).to_csv(
        out / "B2_by_kind_pos.csv", index=False)

    # Paired adapter-minus-BASE changes in exceedance at each arm's own LOBO
    # threshold. Average conditions and seeds within base before inference.
    lobo = pd.read_csv(r / "LOBO_halo_exceedance_rows.csv")
    lobo_seed = (lobo.groupby(["model", "seed", "base", "state", "region"],
                              dropna=False).exceed.mean().reset_index())
    lobo_base = (lobo_seed.groupby(["model", "base", "state", "region"],
                                   dropna=False).exceed.mean().reset_index())
    lobo_baseline = (lobo_base[lobo_base.model == "BASE"]
                     .drop(columns="model"))
    lobo_delta_rows = []
    for arm in sorted(set(lobo_base.model) - {"BASE"}):
        arm_rows = lobo_base[lobo_base.model == arm].drop(columns="model")
        paired = arm_rows.merge(lobo_baseline, on=["base", "state", "region"],
                                suffixes=("_arm", "_base"), validate="one_to_one")
        paired["delta"] = paired.exceed_arm - paired.exceed_base
        for (state, region), group in paired.groupby(["state", "region"], dropna=False):
            delta = group.delta.to_numpy()
            lo, hi = ci(delta, SEED + 9_400_000 + offset(arm, state, region))
            lobo_delta_rows.append(dict(model=arm, state=state, region=region,
                                        mean=float(delta.mean()), lo=lo, hi=hi,
                                        n_pos=int((delta > 0).sum()),
                                        n_neg=int((delta < 0).sum()),
                                        n_base=int(group.base.nunique())))
    pd.DataFrame(lobo_delta_rows).to_csv(out / "LOBO_halo_delta_vs_BASE.csv", index=False)

    # Query-side renderer-held changes in weak local contrast, paired within base.
    weak_local = weak_df[(weak_df.metric == "local_contrast") &
                         (weak_df.scale_basis == "base_N0_IQR")]
    weak_cells = (weak_local.groupby(["model", "seed", "base", "pos", "cell"],
                                     dropna=False).value.mean().reset_index())
    weak_wide = weak_cells.pivot(index=["model", "seed", "base", "pos"],
                                 columns="cell", values="value").reset_index()
    query_effects = []
    for _, row in weak_wide.iterrows():
        for reference, ctilde_cell, c_cell in (
            ("ref_c", "tc", "cc"), ("ref_ctilde", "tt", "ct")
        ):
            query_effects.append(dict(model=row.model, seed=row.seed, base=row.base,
                                      pos=row.pos, reference=reference,
                                      value=float(row[ctilde_cell] - row[c_cell])))
    query_effects = pd.DataFrame(query_effects)
    query_by_seed = summarize(query_effects, ["model", "seed", "pos", "reference"])
    query_seedavg = (query_effects.groupby(["model", "base", "pos", "reference"],
                                          dropna=False).value.mean().reset_index())
    query_mean_seed = summarize(query_seedavg, ["model", "pos", "reference"])
    query_mean_seed.insert(1, "seed", "mean_seed")
    pd.concat([query_by_seed, query_mean_seed], ignore_index=True).to_csv(
        out / "weak_query_renderer_effect.csv", index=False)

    query_base = (query_seedavg.groupby(["model", "base", "pos", "reference"],
                                        dropna=False).value.mean().reset_index())
    query_baseline = query_base[query_base.model == "BASE"].drop(columns="model")
    query_delta = []
    for arm in sorted(set(query_base.model) - {"BASE"}):
        arm_rows = query_base[query_base.model == arm].drop(columns="model")
        paired = arm_rows.merge(query_baseline, on=["base", "pos", "reference"],
                                suffixes=("_arm", "_base"), validate="one_to_one")
        paired["value"] = paired.value_arm - paired.value_base
        paired["model"] = arm
        query_delta.append(paired[["model", "base", "pos", "reference", "value"]])
    query_delta = pd.concat(query_delta, ignore_index=True)
    summarize(query_delta, ["model", "pos", "reference"]).to_csv(
        out / "weak_query_renderer_delta_vs_BASE.csv", index=False)

    # Paired weak-event interaction changes versus BASE, averaged within base.
    interaction = pd.read_csv(r / "weak_interaction_rows.csv")
    interaction = interaction[interaction.scale_basis == "base_N0_IQR"]
    interaction_seed = (interaction.groupby(
        ["model", "seed", "base", "pos", "region", "statistic"],
        dropna=False).value.mean().reset_index())
    interaction_base = (interaction_seed.groupby(
        ["model", "base", "pos", "region", "statistic"],
        dropna=False).value.mean().reset_index())
    interaction_baseline = (interaction_base[interaction_base.model == "BASE"]
                            .drop(columns="model"))
    interaction_delta = []
    for arm in sorted(set(interaction_base.model) - {"BASE"}):
        arm_rows = interaction_base[interaction_base.model == arm].drop(columns="model")
        paired = arm_rows.merge(
            interaction_baseline,
            on=["base", "pos", "region", "statistic"],
            suffixes=("_arm", "_base"), validate="one_to_one")
        paired["value"] = paired.value_arm - paired.value_base
        paired["model"] = arm
        interaction_delta.append(paired[["model", "base", "pos", "region",
                                         "statistic", "value"]])
    interaction_delta = pd.concat(interaction_delta, ignore_index=True)
    summarize(interaction_delta, ["model", "pos", "region", "statistic"]).to_csv(
        out / "weak_interaction_delta_vs_BASE.csv", index=False)

    print(f"validated {len(dec)} decomposition rows across {dec.base.nunique()} bases; "
          f"wrote stratified tables to {out}")


if __name__ == "__main__":
    main()
