#!/usr/bin/env python3
"""Create unstratified base-level summaries and paired contrasts from H2 CSVs."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

BOOT = 10_000
SEED = 202612021001
BASE_CONTROLS = ("BASE_P", "BASE_LMP", "TILE_P", "ZFUSE", "OVL_MIN")
CAPACITY_CONTROLS = {
    "AUG_XTYPE_P": "AUG_RAND_P",
    "AUG_XTYPE_LMP": "AUG_RAND_LMP",
    "AUG_XPOS_P": "AUG_RAND_XPOS_P",
    "AUG_XPOS_LMP": "AUG_RAND_XPOS_LMP",
    "AUG_ORACLE_P": "AUG_RAND_ORACLE_P",
    "AUG_ORACLE_LMP": "AUG_RAND_ORACLE_LMP",
}


def ci(vals: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    if not len(vals):
        return float("nan"), float("nan")
    draws = rng.choice(vals, size=(BOOT, len(vals)), replace=True).mean(axis=1)
    return float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    a = ap.parse_args()
    results = a.results
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parents[3]
    rows = pd.read_csv(results / "condition_metrics.csv")
    token_hashes_path = results / "verified_token_hashes.csv"
    if token_hashes_path.exists():
        token_hashes = pd.read_csv(token_hashes_path)
        if "kind" in token_hashes:
            token_hashes["kind"] = token_hashes["kind"].fillna("P1_c")
            assert token_hashes["kind"].value_counts().to_dict() == {
                "P1_c": 144, "I1_ctilde": 108
            }
            token_hashes.to_csv(token_hashes_path, index=False)
    # The replay code already hashes its scorer and cache inputs. Add code used
    # by the synthetic fixture builder and local post-processing/mechanism audit.
    hashes_path = results / "input_hashes.csv"
    if hashes_path.exists():
        hashes = pd.read_csv(hashes_path)
        supplemental = [
            (repo_root / "research/i96_r1_temporal_refinement_2026_11_27/code/vendor_i94/i94_fixture.py",
             "fixture_builder"),
            (script_dir / "context_delta.py", "context_delta_code"),
            (Path(__file__).resolve(), "postprocess_code"),
        ]
        known = set(hashes["path"])
        for path, category in supplemental:
            if path.exists() and str(path) not in known:
                hashes = pd.concat([hashes, pd.DataFrame([{
                    "path": str(path), "sha256": sha_file(path), "category": category,
                }])], ignore_index=True)
        hashes.to_csv(hashes_path, index=False)
    group = ["method", "m", "metric", "region", "scope", "family", "pos", "strong_type"]
    for col in group:
        if col not in rows:
            rows[col] = ""
    base = rows.groupby(group + ["base"], dropna=False)["value"].mean().reset_index()
    rng = np.random.default_rng(SEED)
    summary = []
    for keys, g in base.groupby(group, dropna=False):
        x = g["value"].to_numpy(float)
        lo, hi = ci(x, rng)
        summary.append(dict(zip(group, keys), mean=float(x.mean()), ci95_lo=lo, ci95_hi=hi,
                            n_pos=int((x > 0).sum()), n_neg=int((x < 0).sum()), n_base=len(x)))
    pd.DataFrame(summary).to_csv(results / "metric_summary_overall.csv", index=False)

    # Collapse position/type strata within each base to report family-level
    # estimates; these are the primary base-unit summaries for H-CM.
    family_group = ["method", "m", "metric", "region", "scope", "family"]
    family_base = (
        rows.groupby(family_group + ["base"], dropna=False)["value"]
        .mean().reset_index()
    )
    family_summary = []
    for keys, g in family_base.groupby(family_group, dropna=False):
        x = g["value"].to_numpy(float)
        lo, hi = ci(x, rng)
        family_summary.append(dict(zip(family_group, keys), mean=float(x.mean()),
                                  ci95_lo=lo, ci95_hi=hi, n_pos=int((x > 0).sum()),
                                  n_neg=int((x < 0).sum()), n_base=len(x)))
    pd.DataFrame(family_summary).to_csv(results / "metric_family_summary.csv", index=False)

    # Paired comparisons ignore renderer-scale stratum so every contrast shares the
    # same base-level estimand. Report scale-specific results separately.
    contrast_group = ["metric", "region", "scope", "family", "pos", "strong_type"]
    base2 = rows.groupby(["method", "m", *contrast_group, "base"], dropna=False)["value"].mean().reset_index()
    methods = sorted(x for x in base2.method.unique() if x.startswith("AUG_"))
    contrasts = []
    for method in methods:
        for m in sorted(base2.loc[base2.method == method, "m"].unique()):
            aa = base2[(base2.method == method) & (base2.m == m)]
            controls = list(BASE_CONTROLS)
            if method in CAPACITY_CONTROLS:
                controls.append(CAPACITY_CONTROLS[method])
            for control in controls:
                bb = base2[base2.method == control]
                merged = aa.merge(bb, on=contrast_group + ["base"], suffixes=("_aug", "_control"))
                if merged.empty:
                    continue
                for keys, g in merged.groupby(contrast_group, dropna=False):
                    d = (g.value_aug - g.value_control).to_numpy(float)
                    lo, hi = ci(d, rng)
                    contrasts.append(dict(method=method, control=control, m=m,
                                          **dict(zip(contrast_group, keys if isinstance(keys, tuple) else (keys,))),
                                          mean_diff=float(d.mean()), ci95_lo=lo, ci95_hi=hi,
                                          n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()), n_base=len(d)))
    pd.DataFrame(contrasts).to_csv(results / "paired_contrasts_overall.csv", index=False)

    family_contrasts = []
    family_contrast_group = ["metric", "region", "scope", "family"]
    fb = family_base.groupby(
        ["method", "m", *family_contrast_group, "base"], dropna=False
    )["value"].mean().reset_index()
    for method in sorted(x for x in fb.method.unique() if x.startswith("AUG_")):
        for m in sorted(fb.loc[fb.method == method, "m"].unique()):
            aa = fb[(fb.method == method) & (fb.m == m)]
            controls = list(BASE_CONTROLS)
            if method in CAPACITY_CONTROLS:
                controls.append(CAPACITY_CONTROLS[method])
            for control in controls:
                bb = fb[fb.method == control]
                merged = aa.merge(
                    bb, on=family_contrast_group + ["base"], suffixes=("_aug", "_control")
                )
                for keys, g in merged.groupby(family_contrast_group, dropna=False):
                    d = (g.value_aug - g.value_control).to_numpy(float)
                    lo, hi = ci(d, rng)
                    family_contrasts.append(dict(
                        method=method, control=control, m=m,
                        **dict(zip(family_contrast_group, keys if isinstance(keys, tuple) else (keys,))),
                        mean_diff=float(d.mean()), ci95_lo=lo, ci95_hi=hi,
                        n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()), n_base=len(d),
                    ))
    pd.DataFrame(family_contrasts).to_csv(
        results / "paired_family_contrasts.csv", index=False
    )

    # Nearest-neighbor mechanism summary: first average conditions within base.
    mech = pd.read_csv(results / "mechanism_nn.csv")
    if len(mech):
        mkeys = ["variant", "m", "region"]
        mb = mech.groupby(mkeys + ["base"], dropna=False).agg(
            nearest_aug_fraction=("nearest_aug_fraction", "mean"),
            mean_min_distance_original=("mean_min_distance_original", "mean"),
            mean_min_distance_after=("mean_min_distance_after", "mean"),
        ).reset_index()
        out = []
        for keys, g in mb.groupby(mkeys, dropna=False):
            for metric in ("nearest_aug_fraction", "mean_min_distance_original", "mean_min_distance_after"):
                x = g[metric].to_numpy(float)
                lo, hi = ci(x, rng)
                out.append(dict(zip(mkeys, keys), metric=metric, mean=float(x.mean()), ci95_lo=lo,
                                ci95_hi=hi, n_pos=int((x > 0).sum()), n_neg=int((x < 0).sum()),
                                n_base=len(x)))
        pd.DataFrame(out).to_csv(results / "mechanism_nn_summary.csv", index=False)

    # Base-level renderer-scale strata from generated condition metric rows.
    scale_rows = rows[rows.method.str.startswith("AUG_")].copy()
    skeys = ["method", "m", "metric", "region", "scope", "family", "pos", "strong_type", "scale_bin"]
    sb = scale_rows.groupby(skeys + ["base"], dropna=False)["value"].mean().reset_index()
    out = []
    for keys, g in sb.groupby(skeys, dropna=False):
        x = g.value.to_numpy(float)
        lo, hi = ci(x, rng)
        out.append(dict(zip(skeys, keys), mean=float(x.mean()), ci95_lo=lo, ci95_hi=hi,
                           n_pos=int((x > 0).sum()), n_neg=int((x < 0).sum()), n_base=len(x)))
    pd.DataFrame(out).to_csv(results / "renderer_scale_summary.csv", index=False)

    scale_family_keys = [
        "method", "m", "metric", "region", "scope", "family", "scale_bin"
    ]
    scale_family_base = (
        scale_rows.groupby(scale_family_keys + ["base"], dropna=False)["value"]
        .mean().reset_index()
    )
    scale_family_summary = []
    for keys, g in scale_family_base.groupby(scale_family_keys, dropna=False):
        x = g.value.to_numpy(float)
        lo, hi = ci(x, rng)
        scale_family_summary.append(dict(
            zip(scale_family_keys, keys), mean=float(x.mean()), ci95_lo=lo, ci95_hi=hi,
            n_pos=int((x > 0).sum()), n_neg=int((x < 0).sum()), n_base=len(x),
        ))
    pd.DataFrame(scale_family_summary).to_csv(
        results / "renderer_scale_family_summary.csv", index=False
    )

    print(
        f"wrote {len(summary)} stratified groups, {len(contrasts)} stratified contrasts, "
        f"{len(family_summary)} family summaries, and {len(family_contrasts)} family contrasts"
    )


if __name__ == "__main__":
    main()
