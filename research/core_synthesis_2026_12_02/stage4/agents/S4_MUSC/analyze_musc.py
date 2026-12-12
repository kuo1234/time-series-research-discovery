#!/usr/bin/env python3
"""Group-paired bootstrap for the frozen S4_MUSC result table (run remotely)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEED = 202712071604
N_BOOT = 10_000


def candidates():
    out = []
    for space in ("RAW", "PCW"):
        for stat in ("k3", "x30"):
            out.extend([
                f"{space}_LNAMD_r1_{stat}",
                f"{space}_LNAMD_r3_{stat}",
                f"{space}_LNAMD_r5_{stat}",
                f"{space}_LNAMD_mean135_{stat}",
                f"{space}_RsCIN_{stat}",
                f"{space}_LNAMD_mean135_RsCIN_{stat}",
            ])
    return out


def group_table(d: pd.DataFrame, method: str, metric: str) -> pd.Series:
    return d.groupby("group", sort=True)[f"{method}|{metric}"].mean()


def paired_boot(d: pd.DataFrame, method: str, anchor: str, metric: str, seed: int):
    a = group_table(d, method, metric)
    b = group_table(d, anchor, metric)
    common = a.index.intersection(b.index)
    dif = (a.loc[common] - b.loc[common]).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(dif), size=(N_BOOT, len(dif)))
    boot = dif[draws].mean(axis=1)
    return {
        "n_groups": int(len(dif)),
        "delta": float(dif.mean()),
        "ci_low": float(np.percentile(boot, 2.5)),
        "ci_high": float(np.percentile(boot, 97.5)),
        "groups_positive": int((dif > 0).sum()),
        "groups_negative": int((dif < 0).sum()),
        "groups_tied": int((dif == 0).sum()),
    }


def main():
    d = pd.read_csv(HERE / "musc_ts_full.csv")
    d = d.drop_duplicates("series", keep="last").reset_index(drop=True)
    d["group"] = d["group"].astype(str)
    d["stratum"] = d["stratum"].astype(str)
    frozen = pd.read_csv(HERE / "musc_eval_list.csv")
    expected_series = set(frozen["name"].astype(str))
    observed_series = set(d["series"].astype(str))
    missing = sorted(expected_series - observed_series)
    extra = sorted(observed_series - expected_series)
    if missing or extra:
        raise RuntimeError(
            f"result/list mismatch: expected={len(expected_series)} observed={len(observed_series)} "
            f"missing={missing[:5]} extra={extra[:5]}"
        )
    arms = candidates()
    for a in ("RAW_OEWK_k3", "RAW_OEWK_x30", "PCW_OEWK_k3", "PCW_OEWK_x30"):
        if a not in arms:
            arms.append(a)
    required_columns = [f"{a}|{metric}" for a in arms for metric in ("VUS_PR", "AUC_PR")]
    invalid = [c for c in required_columns if c not in d or not np.isfinite(d[c].to_numpy(dtype=float)).all()]
    if invalid:
        raise RuntimeError(f"missing/non-finite score columns: {invalid}")

    # The preregistered selection is based on group-mean VUS-PR across the full DEV-A list.
    means = {a: float(group_table(d, a, "VUS_PR").mean()) for a in arms}
    transplant = candidates()
    priority = {
        a: (0 if "LNAMD_mean135_RsCIN" in a else
            1 if "LNAMD_mean135" in a else
            2 if "_RsCIN_" in a else 3,
            0 if a.startswith("RAW_") else 1,
            0 if a.endswith("_x30") else 1,
            a,
        )
        for a in transplant
    }
    best = sorted(transplant, key=lambda a: (-means[a], priority[a]))[0]

    summary_rows, contrast_rows = [], []
    for metric in ("VUS_PR", "AUC_PR"):
        for method in arms:
            for stratum in ("ALL", "UCR", "MULTI", "NONUCR"):
                sub = d if stratum == "ALL" else d[d["stratum"] == stratum]
                gm = group_table(sub, method, metric)
                summary_rows.append({
                    "metric": metric, "method": method, "stratum": stratum,
                    "n_series": int(sub.series.nunique()), "n_groups": int(sub.group.nunique()),
                    "group_mean": float(gm.mean()), "group_median": float(gm.median()),
                })
                for anchor in ("PCW_OEWK_x30", "RAW_OEWK_x30"):
                    if method == anchor:
                        continue
                    contrast_rows.append({
                        "metric": metric, "method": method, "anchor": anchor, "stratum": stratum,
                        **paired_boot(sub, method, anchor, metric,
                                      SEED + (0 if stratum == "ALL" else {"UCR": 11, "MULTI": 22, "NONUCR": 33}[stratum])),
                    })

    # Explicit preregistered primary comparison: chosen best transplant vs both x30 anchors.
    primary = {}
    for stratum in ("ALL", "UCR", "MULTI", "NONUCR"):
        sub = d if stratum == "ALL" else d[d["stratum"] == stratum]
        primary[stratum] = {}
        for anchor in ("PCW_OEWK_x30", "RAW_OEWK_x30"):
            primary[stratum][anchor] = paired_boot(sub, best, anchor, "VUS_PR", SEED + 101)

    pd.DataFrame(summary_rows).to_csv(HERE / "musc_summary.csv", index=False)
    pd.DataFrame(contrast_rows).to_csv(HERE / "musc_contrasts.csv", index=False)
    e20_root = Path(os.environ.get(
        "S4_MUSC_E20_DIR",
        str(Path.home() / "core2612/S4_MAIN/lab_remote/code"),
    ))
    e20_paths = sorted(e20_root.glob("e20_s*.csv"))
    parity_rows = []
    if e20_paths:
        e20 = pd.concat([pd.read_csv(p) for p in e20_paths], ignore_index=True)
        e20 = e20.drop_duplicates("series", keep="first")
        joined = d.merge(e20, on="series", suffixes=("_ours", "_e20"), validate="one_to_one")
        if len(joined) != len(d):
            raise RuntimeError(f"E20 parity rows incomplete: joined={len(joined)} results={len(d)}")
        for method, old in (
            ("RAW_OEWK_k3", "RAW_k3"),
            ("RAW_OEWK_x30", "RAW_x30"),
            ("PCW_OEWK_k3", "PCW_k3"),
            ("PCW_OEWK_x30", "PCW_x30"),
        ):
            for metric in ("VUS_PR", "AUC_PR"):
                left, right = f"{method}|{metric}", f"{old}|{metric}"
                delta = (joined[left] - joined[right]).abs()
                parity_rows.append({
                    "method": method, "metric": metric, "n_series": int(delta.notna().sum()),
                    "max_abs_delta": float(delta.max()), "mean_abs_delta": float(delta.mean()),
                    "n_abs_delta_gt_1e-3": int((delta > 1e-3).sum()),
                    "e20_dir": str(e20_root),
                })
        pd.DataFrame(parity_rows).to_csv(HERE / "musc_e20_parity.csv", index=False)
    (HERE / "musc_best_arm.json").write_text(json.dumps({
        "best_transplant_arm": best,
        "selection_metric": "DEV-A group-mean VUS_PR (exploratory; same data used to select and evaluate)",
        "group_mean_vus_pr": means[best],
        "all_arm_group_mean_vus_pr": means,
        "primary_vus_pr_contrasts": primary,
        "n_series": int(d.series.nunique()),
        "n_groups": int(d.group.nunique()),
        "stratum_counts": d.groupby("stratum").agg(series=("series", "nunique"), groups=("group", "nunique")).to_dict("index"),
        "bootstrap_replicates": N_BOOT,
        "seed": SEED,
        "e20_parity": parity_rows,
    }, indent=2, ensure_ascii=False) + "\n")

    print(json.dumps({
        "best": best, "mean": means[best], "n_series": int(d.series.nunique()),
        "n_groups": int(d.group.nunique()), "primary": primary,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
