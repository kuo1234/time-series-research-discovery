#!/usr/bin/env python3
"""Group-macro calibration summaries and paired, stratified group bootstrap."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ("RAW_k3", "RAW_x30", "PCW_k3", "PCW_x30")
METHODS = ("Q_prefix", "Conformal_window_p", "Robust_z", "POT")
ALPHAS = (0.01, 0.005)
STRATA = ("UCR", "MULTI", "NONUCR")
N_BOOT = 10_000
SEED = 202712070401


def group_table(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[(df["status"] == "ok") & np.isfinite(df["point_far"])].copy()
    cols = [
        "group", "stratum", "arm", "calibrator", "alpha",
        "point_far", "event_hits", "n_test_events",
        "false_episodes_per_1k",
    ]
    out = (
        ok[cols]
        .groupby(["group", "stratum", "arm", "calibrator", "alpha"], as_index=False)
        .agg(
            point_far=("point_far", "mean"),
            event_hits=("event_hits", "sum"),
            n_test_events=("n_test_events", "sum"),
            false_episodes_per_1k=("false_episodes_per_1k", "mean"),
            n_series=("point_far", "size"),
        )
    )
    out["event_recall"] = np.divide(
        out["event_hits"], out["n_test_events"],
        out=np.full(len(out), np.nan, dtype=float), where=out["n_test_events"] > 0,
    )
    return out


def complete_groups(gt: pd.DataFrame) -> set[tuple[str, str]]:
    expected = {
        (arm, method, alpha)
        for arm in ARMS for method in METHODS for alpha in ALPHAS
    }
    result: set[tuple[str, str]] = set()
    for (group, stratum), part in gt.groupby(["group", "stratum"]):
        observed = set(zip(part.arm, part.calibrator, part.alpha))
        if expected.issubset(observed):
            result.add((str(group), str(stratum)))
    return result


def make_primary_matrix(gt: pd.DataFrame, complete: set[tuple[str, str]]) -> dict:
    use = gt[
        gt.apply(lambda r: (str(r.group), str(r.stratum)) in complete, axis=1)
    ].copy()
    lookup = {}
    for _, r in use.iterrows():
        lookup[(str(r.group), str(r.stratum), str(r.arm), str(r.calibrator), float(r.alpha))] = r
    return lookup


def boot_stratified(
    arrays_by_stratum: dict[str, np.ndarray],
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Equal-weight stratum mean; resample source groups with replacement in strata."""
    present = [s for s in STRATA if s in arrays_by_stratum and len(arrays_by_stratum[s])]
    if not present:
        return np.full(n_boot, np.nan)
    reps = []
    for s in present:
        a = np.asarray(arrays_by_stratum[s], dtype=float)
        idx = rng.integers(0, len(a), size=(n_boot, len(a)))
        reps.append(a[idx].mean(axis=1))
    return np.stack(reps, axis=1).mean(axis=1)


def point_ci(values: np.ndarray) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    return float(np.quantile(x, .025)), float(np.quantile(x, .975))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--audit", type=Path)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--nboot", type=int, default=N_BOOT)
    args = ap.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    df = pd.read_csv(args.input)
    gt = group_table(df)
    audit = (
        pd.read_csv(args.audit)
        if args.audit and args.audit.exists()
        else None
    )
    structure = (
        audit[["group", "stratum"]]
        if audit is not None and {"group", "stratum"}.issubset(audit.columns)
        else df[["group", "stratum"]]
    ).drop_duplicates()
    cross_stratum = structure.groupby("group")["stratum"].nunique()
    cross_groups = cross_stratum.index[cross_stratum > 1].astype(str).tolist()
    cross_exclusions = (
        structure.loc[structure.group.astype(str).isin(cross_groups), ["group", "stratum"]]
        .drop_duplicates()
        .sort_values(["group", "stratum"])
    )
    cross_exclusions.to_csv(
        args.outdir / "cross_stratum_group_exclusions.csv", index=False
    )
    # A source group crossing strata cannot be independently resampled in each
    # stratum. Exclude all of its stratum rows from inferential group summaries.
    if cross_groups:
        gt = gt[~gt.group.astype(str).isin(cross_groups)].copy()
    gt.to_csv(args.outdir / "group_metrics.csv", index=False)
    complete = complete_groups(gt)
    complete_set = pd.DataFrame(
        sorted((g, s) for g, s in complete), columns=["group", "stratum"]
    )
    complete_set.to_csv(args.outdir / "complete_case_groups.csv", index=False)
    lookup = make_primary_matrix(gt, complete)
    complete_counts = {s: sum(1 for _, st in complete if st == s) for s in STRATA}

    # Coverage is group-level availability before complete-case restriction.
    if audit is not None:
        clean = audit[audit["train_prefix_normal"].astype(str).str.lower().eq("true")]
        eligible_group_counts = {
            s: clean.loc[clean.stratum == s, "group"].nunique() for s in STRATA
        }
    else:
        eligible_group_counts = {
            s: gt.loc[gt.stratum == s, "group"].nunique() for s in STRATA
        }
    coverage_rows = []
    for method in METHODS:
        for arm in ARMS:
            for alpha in ALPHAS:
                cell = gt[(gt.calibrator == method) & (gt.arm == arm) & (gt.alpha == alpha)]
                for stratum in STRATA:
                    p = cell[cell.stratum == stratum]
                    coverage_rows.append({
                        "calibrator": method, "arm": arm, "alpha": alpha, "stratum": stratum,
                        "n_groups_available": p.group.nunique(),
                        "n_eligible_groups": eligible_group_counts[stratum],
                        "n_groups_complete_case": complete_counts[stratum],
                        "n_cross_stratum_groups_excluded": int(
                            cross_exclusions.stratum.eq(stratum).sum()
                        ),
                        "group_coverage_fraction": (
                            p.group.nunique() / eligible_group_counts[stratum]
                            if eligible_group_counts[stratum] else np.nan
                        ),
                    })
    pd.DataFrame(coverage_rows).to_csv(args.outdir / "coverage_summary.csv", index=False)

    # Quantify the attainable p-value floor caused by finite non-overlap references.
    conf = (
        df[df["calibrator"] == "Conformal_window_p"]
        .drop_duplicates(["series", "arm", "alpha"])
        .copy()
    )
    if len(conf):
        conf["minimum_attainable_p"] = np.where(
            conf["conformal_nonoverlap_cal_n_max"] > 0,
            1.0 / (conf["conformal_nonoverlap_cal_n_max"] + 1.0),
            np.nan,
        )
        conf["resolution_allows_rejection"] = (
            conf["minimum_attainable_p"] < conf["alpha"]
        )
        conf["any_query_rejected"] = conf["conformal_min_p"] < conf["alpha"]
        conf.to_csv(args.outdir / "conformal_resolution_by_series.csv", index=False)
        resolution_rows = []
        for (arm, alpha), part in conf.groupby(["arm", "alpha"]):
            for stratum in (*STRATA, "ALL"):
                cells = part if stratum == "ALL" else part[part.stratum == stratum]
                with_ref = cells[cells["minimum_attainable_p"].notna()]
                resolution_rows.append({
                    "arm": arm, "alpha": alpha, "stratum": stratum,
                    "n_series": len(cells),
                    "n_series_with_reference": len(with_ref),
                    "median_max_nonoverlap_references": (
                        float(with_ref["conformal_nonoverlap_cal_n_max"].median())
                        if len(with_ref) else np.nan
                    ),
                    "median_minimum_attainable_p": (
                        float(with_ref["minimum_attainable_p"].median())
                        if len(with_ref) else np.nan
                    ),
                    "fraction_resolution_allows_rejection": (
                        float(with_ref["resolution_allows_rejection"].mean())
                        if len(with_ref) else np.nan
                    ),
                    "fraction_with_any_query_rejected": (
                        float((cells["any_query_rejected"] == True).mean())
                        if len(cells) else np.nan
                    ),
                })
        pd.DataFrame(resolution_rows).to_csv(
            args.outdir / "conformal_resolution_summary.csv", index=False
        )

    rng = np.random.default_rng(SEED)
    # Primary scalar for each method, and paired method contrasts, all on the same groups.
    primary_rows = []
    method_index = {m: i for i, m in enumerate(METHODS)}
    abs_matrix: dict[str, np.ndarray] = {}
    signed_matrix: dict[str, np.ndarray] = {}
    per_stratum_abs: dict[tuple[str, str], np.ndarray] = {}
    per_stratum_signed: dict[tuple[str, str], np.ndarray] = {}
    for method in METHODS:
        abs_by_stratum = []
        signed_by_stratum = []
        for stratum in STRATA:
            group_values = []
            signed_values = []
            for group, gstratum in sorted(complete):
                if gstratum != stratum:
                    continue
                abs_cells, signed_cells = [], []
                for arm in ARMS:
                    for alpha in ALPHAS:
                        r = lookup[(group, stratum, arm, method, alpha)]
                        far = float(r.point_far)
                        abs_cells.append(abs(far - alpha))
                        signed_cells.append(far - alpha)
                group_values.append(float(np.mean(abs_cells)))
                signed_values.append(float(np.mean(signed_cells)))
            per_stratum_abs[(method, stratum)] = np.asarray(group_values)
            per_stratum_signed[(method, stratum)] = np.asarray(signed_values)
            abs_by_stratum.append(np.asarray(group_values))
            signed_by_stratum.append(np.asarray(signed_values))

        vals = [per_stratum_abs[(method, s)] for s in STRATA if len(per_stratum_abs[(method, s)])]
        signed = [per_stratum_signed[(method, s)] for s in STRATA if len(per_stratum_signed[(method, s)])]
        estimate = float(np.mean([x.mean() for x in vals])) if vals else np.nan
        bias = float(np.mean([x.mean() for x in signed])) if signed else np.nan
        abs_matrix[method] = np.concatenate(abs_by_stratum) if abs_by_stratum else np.array([])
        signed_matrix[method] = np.concatenate(signed_by_stratum) if signed_by_stratum else np.array([])
        primary_rows.append({
            "calibrator": method, "macro_abs_far_error": estimate,
            "macro_signed_far_bias": bias,
            "n_complete_groups": len(complete), "n_groups_by_stratum": json_counts(complete_counts),
        })

    # One shared stratified group-resample matrix keeps all calibration methods paired.
    complete_by_stratum = {
        s: sorted(g for g, st in complete if st == s) for s in STRATA
    }
    boot_abs_by_method = {m: np.zeros(args.nboot) for m in METHODS}
    boot_signed_by_method = {m: np.zeros(args.nboot) for m in METHODS}
    boot_method_diff = {
        (a, b): np.zeros(args.nboot) for a in METHODS for b in METHODS if a != b
    }
    present_strata = [s for s in STRATA if complete_by_stratum[s]]
    if not present_strata:
        boot_abs_by_method = {m: np.full(args.nboot, np.nan) for m in METHODS}
        boot_signed_by_method = {m: np.full(args.nboot, np.nan) for m in METHODS}
        boot_method_diff = {k: np.full(args.nboot, np.nan) for k in boot_method_diff}
    for stratum in present_strata:
        groups = complete_by_stratum[stratum]
        ix = rng.integers(0, len(groups), size=(args.nboot, len(groups)))
        abs_values = np.zeros((len(groups), len(METHODS)))
        signed_values = np.zeros((len(groups), len(METHODS)))
        for gi, group in enumerate(groups):
            for mi, method in enumerate(METHODS):
                ae, se = [], []
                for arm in ARMS:
                    for alpha in ALPHAS:
                        far = float(lookup[(group, stratum, arm, method, alpha)].point_far)
                        ae.append(abs(far - alpha))
                        se.append(far - alpha)
                abs_values[gi, mi] = np.mean(ae)
                signed_values[gi, mi] = np.mean(se)
        for mi, method in enumerate(METHODS):
            boot_abs_by_method[method] += abs_values[ix, mi].mean(axis=1) / len(present_strata)
            boot_signed_by_method[method] += signed_values[ix, mi].mean(axis=1) / len(present_strata)
        for (a, b), boot in boot_method_diff.items():
            ia, ib = method_index[a], method_index[b]
            boot += (abs_values[ix, ia] - abs_values[ix, ib]).mean(axis=1) / len(present_strata)

    for row in primary_rows:
        method = row["calibrator"]
        lo, hi = point_ci(boot_abs_by_method[method])
        blo, bhi = point_ci(boot_signed_by_method[method])
        row["macro_abs_far_error_ci_low"] = lo
        row["macro_abs_far_error_ci_high"] = hi
        row["macro_signed_bias_ci_low"] = blo
        row["macro_signed_bias_ci_high"] = bhi
    method_pair_rows = []
    for (a, b), values in boot_method_diff.items():
        lo, hi = point_ci(values)
        # Point estimate is computed from the paired per-group primary arrays.
        point = (
            float(np.mean([per_stratum_abs[(a, s)].mean() - per_stratum_abs[(b, s)].mean()
                           for s in present_strata]))
            if present_strata else np.nan
        )
        method_pair_rows.append({
            "comparison": f"{a}-{b}", "delta_macro_abs_far_error": point,
            "ci_low": lo, "ci_high": hi, "n_complete_groups": len(complete),
        })
    pd.DataFrame(method_pair_rows).to_csv(args.outdir / "calibration_method_paired_bootstrap.csv", index=False)

    # Arm-wise calibration errors and cross-arm FAR spread (macro over strata).
    arm_rows = []
    for method in METHODS:
        for alpha in ALPHAS:
            arm_means = {}
            for arm in ARMS:
                strata_means = []
                far_by_stratum: dict[str, np.ndarray] = {}
                err_by_stratum: dict[str, np.ndarray] = {}
                for stratum in STRATA:
                    far_values = [
                        float(lookup[(g, st, arm, method, alpha)].point_far)
                        for g, st in sorted(complete) if st == stratum
                    ]
                    if far_values:
                        strata_means.append(float(np.mean(far_values)))
                        far_by_stratum[stratum] = np.asarray(far_values, dtype=float)
                        err_by_stratum[stratum] = np.abs(np.asarray(far_values, dtype=float) - alpha)
                mean_far = float(np.mean(strata_means)) if strata_means else np.nan
                arm_means[arm] = mean_far
                boot_far = boot_stratified(far_by_stratum, args.nboot, rng)
                boot_err = boot_stratified(err_by_stratum, args.nboot, rng)
                far_lo, far_hi = point_ci(boot_far)
                err_lo, err_hi = point_ci(boot_err)
                abs_error = (
                    float(np.mean([x.mean() for x in err_by_stratum.values()]))
                    if err_by_stratum else np.nan
                )
                arm_rows.append({
                    "calibrator": method, "alpha": alpha, "arm": arm,
                    "macro_group_far": mean_far, "macro_group_far_ci_low": far_lo,
                    "macro_group_far_ci_high": far_hi, "signed_bias": mean_far - alpha,
                    "mean_abs_group_far_error": abs_error,
                    "mean_abs_group_far_error_ci_low": err_lo,
                    "mean_abs_group_far_error_ci_high": err_hi,
                    "abs_far_error_of_macro_far": abs(mean_far - alpha) if np.isfinite(mean_far) else np.nan,
                    "n_complete_groups": len(complete),
                })
            finite = [v for v in arm_means.values() if np.isfinite(v)]
            range_ci_low = range_ci_high = np.nan
            present_range_strata = [
                s for s in STRATA
                if any(gstratum == s for _, gstratum in complete)
            ]
            if present_range_strata:
                arm_boot = np.zeros((args.nboot, len(ARMS)), dtype=float)
                for stratum in present_range_strata:
                    groups = sorted(g for g, st in complete if st == stratum)
                    matrix = np.asarray([
                        [
                            float(lookup[(group, stratum, arm, method, alpha)].point_far)
                            for arm in ARMS
                        ]
                        for group in groups
                    ], dtype=float)
                    ix = rng.integers(0, len(groups), size=(args.nboot, len(groups)))
                    arm_boot += matrix[ix].mean(axis=1) / len(present_range_strata)
                range_ci_low, range_ci_high = point_ci(np.ptp(arm_boot, axis=1))
            arm_rows.append({
                "calibrator": method, "alpha": alpha, "arm": "CROSS_ARM_RANGE",
                "macro_group_far": max(finite) - min(finite) if finite else np.nan,
                "macro_group_far_ci_low": range_ci_low,
                "macro_group_far_ci_high": range_ci_high,
                "signed_bias": np.nan, "mean_abs_group_far_error": np.nan,
                "mean_abs_group_far_error_ci_low": np.nan,
                "mean_abs_group_far_error_ci_high": np.nan,
                "abs_far_error_of_macro_far": np.nan,
                "n_complete_groups": len(complete),
            })
    pd.DataFrame(arm_rows).to_csv(args.outdir / "arm_calibration_summary.csv", index=False)

    stratum_rows = []
    for method in METHODS:
        for arm in ARMS:
            for alpha in ALPHAS:
                for stratum in STRATA:
                    cells = [
                        lookup[(g, st, arm, method, alpha)]
                        for g, st in sorted(complete) if st == stratum
                    ]
                    fars = np.asarray([float(c.point_far) for c in cells], dtype=float)
                    recalls = np.asarray(
                        [float(c.event_recall) for c in cells if pd.notna(c.event_recall)],
                        dtype=float,
                    )
                    episodes = np.asarray(
                        [float(c.false_episodes_per_1k) for c in cells
                         if pd.notna(c.false_episodes_per_1k)],
                        dtype=float,
                    )
                    stratum_rows.append({
                        "calibrator": method, "arm": arm, "alpha": alpha, "stratum": stratum,
                        "macro_group_far": float(fars.mean()) if len(fars) else np.nan,
                        "mean_abs_group_far_error": float(np.abs(fars - alpha).mean()) if len(fars) else np.nan,
                        "signed_group_far_bias": float((fars - alpha).mean()) if len(fars) else np.nan,
                        "macro_group_event_recall": float(recalls.mean()) if len(recalls) else np.nan,
                        "false_episodes_per_1k": float(episodes.mean()) if len(episodes) else np.nan,
                        "n_groups": len(cells), "n_groups_with_events": len(recalls),
                    })
    pd.DataFrame(stratum_rows).to_csv(args.outdir / "stratum_calibration_summary.csv", index=False)

    # Event recall and false episodes, stratified group summaries and intervals.
    auxiliary_rows = []
    contrast_specs = [
        ("k3", "RAW_k3", "PCW_k3"),
        ("x30", "RAW_x30", "PCW_x30"),
    ]
    pcw_raw_rows = []
    for method in METHODS:
        for alpha in ALPHAS:
            for arm in ARMS:
                for metric in ("event_recall", "false_episodes_per_1k"):
                    values_by_stratum: dict[str, np.ndarray] = {}
                    for stratum in STRATA:
                        values = []
                        for group, gstratum in sorted(complete):
                            if gstratum != stratum:
                                continue
                            value = lookup[(group, stratum, arm, method, alpha)][metric]
                            if pd.notna(value):
                                values.append(float(value))
                        if values:
                            values_by_stratum[stratum] = np.asarray(values, dtype=float)
                            boot = boot_stratified(
                                {stratum: values_by_stratum[stratum]}, args.nboot, rng
                            )
                            lo, hi = point_ci(boot)
                            auxiliary_rows.append({
                                "calibrator": method, "alpha": alpha, "arm": arm,
                                "metric": metric, "stratum": stratum,
                                "macro_group_mean": float(np.mean(values)),
                                "ci_low": lo, "ci_high": hi, "n_groups": len(values),
                            })
                    if values_by_stratum:
                        boot = boot_stratified(values_by_stratum, args.nboot, rng)
                        lo, hi = point_ci(boot)
                        auxiliary_rows.append({
                            "calibrator": method, "alpha": alpha, "arm": arm,
                            "metric": metric, "stratum": "STRATIFIED_MACRO",
                            "macro_group_mean": float(np.mean([
                                values.mean() for values in values_by_stratum.values()
                            ])),
                            "ci_low": lo, "ci_high": hi,
                            "n_groups": int(sum(len(v) for v in values_by_stratum.values())),
                        })

            for stat, raw_arm, pcw_arm in contrast_specs:
                for stratum in STRATA:
                    diffs = []
                    for group, gstratum in sorted(complete):
                        if gstratum != stratum:
                            continue
                        raw = lookup[(group, stratum, raw_arm, method, alpha)].event_recall
                        pcw = lookup[(group, stratum, pcw_arm, method, alpha)].event_recall
                        if pd.notna(raw) and pd.notna(pcw):
                            diffs.append(float(pcw) - float(raw))
                    pcw_raw_rows.append({
                        "calibrator": method, "alpha": alpha, "comparison": f"PCW_{stat}-RAW_{stat}",
                        "stratum": stratum, "macro_group_recall_difference": (
                            float(np.mean(diffs)) if diffs else np.nan
                        ), "n_paired_groups": len(diffs),
                    })

            # Average of the k3 and x30 PCW-raw recall differences, requiring all four arms.
            for stratum in STRATA:
                diffs = []
                for group, gstratum in sorted(complete):
                    if gstratum != stratum:
                        continue
                    vals = [
                        lookup[(group, stratum, "PCW_k3", method, alpha)].event_recall,
                        lookup[(group, stratum, "RAW_k3", method, alpha)].event_recall,
                        lookup[(group, stratum, "PCW_x30", method, alpha)].event_recall,
                        lookup[(group, stratum, "RAW_x30", method, alpha)].event_recall,
                    ]
                    if all(pd.notna(v) for v in vals):
                        diffs.append(((float(vals[0]) - float(vals[1])) +
                                      (float(vals[2]) - float(vals[3]))) / 2.0)
                pcw_raw_rows.append({
                    "calibrator": method, "alpha": alpha, "comparison": "mean(PCW_k3-RAW_k3, PCW_x30-RAW_x30)",
                    "stratum": stratum,
                    "macro_group_recall_difference": float(np.mean(diffs)) if diffs else np.nan,
                    "n_paired_groups": len(diffs),
                })
    pd.DataFrame(auxiliary_rows).to_csv(args.outdir / "group_auxiliary_summary.csv", index=False)

    # Paired stratified bootstrap CIs for PCW-vs-raw group-macro recall contrasts.
    ci_rows = []
    observed = pd.DataFrame(pcw_raw_rows)
    for _, r in observed.iterrows():
        method, alpha = r.calibrator, float(r.alpha)
        comparison, stratum = r.comparison, r.stratum
        if comparison == "PCW_k3-RAW_k3":
            raw_arm, pcw_arm = "RAW_k3", "PCW_k3"
            values = {}
            for g, st in complete:
                if st != stratum:
                    continue
                a = lookup[(g, st, raw_arm, method, alpha)].event_recall
                b = lookup[(g, st, pcw_arm, method, alpha)].event_recall
                if pd.notna(a) and pd.notna(b):
                    values[g] = float(b) - float(a)
        elif comparison == "PCW_x30-RAW_x30":
            raw_arm, pcw_arm = "RAW_x30", "PCW_x30"
            values = {}
            for g, st in complete:
                if st != stratum:
                    continue
                a = lookup[(g, st, raw_arm, method, alpha)].event_recall
                b = lookup[(g, st, pcw_arm, method, alpha)].event_recall
                if pd.notna(a) and pd.notna(b):
                    values[g] = float(b) - float(a)
        else:
            values = {}
            for g, st in complete:
                if st != stratum:
                    continue
                v = [
                    lookup[(g, st, "PCW_k3", method, alpha)].event_recall,
                    lookup[(g, st, "RAW_k3", method, alpha)].event_recall,
                    lookup[(g, st, "PCW_x30", method, alpha)].event_recall,
                    lookup[(g, st, "RAW_x30", method, alpha)].event_recall,
                ]
                if all(pd.notna(x) for x in v):
                    values[g] = ((float(v[0]) - float(v[1])) +
                                 (float(v[2]) - float(v[3]))) / 2.0
        vv = np.asarray(list(values.values()), dtype=float)
        if len(vv):
            idx = rng.integers(0, len(vv), size=(args.nboot, len(vv)))
            bvals = vv[idx].mean(axis=1)
            lo, hi = point_ci(bvals)
        else:
            lo, hi = np.nan, np.nan
        ci_rows.append({
            "calibrator": method, "alpha": alpha, "comparison": comparison, "stratum": stratum,
            "estimate": r.macro_group_recall_difference,
            "ci_low": lo, "ci_high": hi, "n_paired_groups": len(values),
        })
    # Pooled, equally weighted UCR/MULTI/NONUCR contrast with paired resampling
    # inside each stratum (the key requested PCW-vs-raw recall estimate).
    for method in METHODS:
        for alpha in ALPHAS:
            for comparison in (
                "PCW_k3-RAW_k3", "PCW_x30-RAW_x30",
                "mean(PCW_k3-RAW_k3, PCW_x30-RAW_x30)",
            ):
                vals_by_stratum: dict[str, np.ndarray] = {}
                for stratum in STRATA:
                    diffs = []
                    for group, gstratum in sorted(complete):
                        if gstratum != stratum:
                            continue
                        if comparison == "PCW_k3-RAW_k3":
                            v = [
                                lookup[(group, stratum, "PCW_k3", method, alpha)].event_recall,
                                lookup[(group, stratum, "RAW_k3", method, alpha)].event_recall,
                            ]
                            if all(pd.notna(x) for x in v):
                                diffs.append(float(v[0]) - float(v[1]))
                        elif comparison == "PCW_x30-RAW_x30":
                            v = [
                                lookup[(group, stratum, "PCW_x30", method, alpha)].event_recall,
                                lookup[(group, stratum, "RAW_x30", method, alpha)].event_recall,
                            ]
                            if all(pd.notna(x) for x in v):
                                diffs.append(float(v[0]) - float(v[1]))
                        else:
                            v = [
                                lookup[(group, stratum, "PCW_k3", method, alpha)].event_recall,
                                lookup[(group, stratum, "RAW_k3", method, alpha)].event_recall,
                                lookup[(group, stratum, "PCW_x30", method, alpha)].event_recall,
                                lookup[(group, stratum, "RAW_x30", method, alpha)].event_recall,
                            ]
                            if all(pd.notna(x) for x in v):
                                diffs.append(((float(v[0]) - float(v[1])) +
                                              (float(v[2]) - float(v[3]))) / 2.0)
                    if diffs:
                        vals_by_stratum[stratum] = np.asarray(diffs, dtype=float)
                present = list(vals_by_stratum)
                if not present:
                    estimate = lo = hi = np.nan
                    n_paired = 0
                else:
                    estimate = float(np.mean([vals_by_stratum[s].mean() for s in present]))
                    bstrata = []
                    for s in present:
                        a = vals_by_stratum[s]
                        ix = rng.integers(0, len(a), size=(args.nboot, len(a)))
                        bstrata.append(a[ix].mean(axis=1))
                    bvals = np.stack(bstrata, axis=1).mean(axis=1)
                    lo, hi = point_ci(bvals)
                    n_paired = int(sum(len(a) for a in vals_by_stratum.values()))
                ci_rows.append({
                    "calibrator": method, "alpha": alpha, "comparison": comparison,
                    "stratum": "ALL_MACRO", "estimate": estimate, "ci_low": lo, "ci_high": hi,
                    "n_paired_groups": n_paired,
                })

    pd.DataFrame(ci_rows).to_csv(args.outdir / "pcw_raw_recall_bootstrap.csv", index=False)

    pd.DataFrame(primary_rows).sort_values("macro_abs_far_error").to_csv(
        args.outdir / "calibration_primary_summary.csv", index=False
    )
    primary_sorted = pd.DataFrame(primary_rows).sort_values("macro_abs_far_error")
    outputs = sorted(args.outdir.glob("*.csv"))
    input_paths = [args.input] + ([args.audit] if args.audit and args.audit.exists() else [])
    input_hash = hashlib.sha256(
        "".join(sha256_file(p) for p in input_paths).encode()
    ).hexdigest()
    code_hash = sha256_file(Path(__file__).resolve())
    run = {
        "agent": "S4_CALIB", "purpose": "10k stratified paired source-group bootstrap",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "n_boot": args.nboot, "seed": SEED, "device": "cpu", "gpu_seconds": 0.0,
        "n_input_rows": len(df), "n_group_cells": len(gt), "n_complete_groups": len(complete),
        "complete_groups_by_stratum": complete_counts, "code_sha256": code_hash,
        "n_cross_stratum_groups_excluded": len(cross_groups),
        "cross_stratum_groups_excluded": cross_groups,
        "inputs_sha256": input_hash,
        "outputs_sha256": {p.name: sha256_file(p) for p in outputs},
        "elapsed_seconds": round(time.time() - started, 3),
        "versions": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
    }
    (args.outdir / "bootstrap_run.json").write_text(json.dumps(run, indent=2) + "\n")
    entry = {
        "agent": "S4_CALIB", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": "10k stratified paired group bootstrap for train-prefix calibration; no encode",
        "n_forward": 0, "gpu_seconds": 0.0, "device": "cpu",
        "code_sha256": code_hash, "inputs_sha256": input_hash, "status": "ok",
    }
    ledger = Path(os.environ.get("S4LAB_LEDGER", Path.home() / "core2612/S4_LEDGER/stage4_ledger.jsonl"))
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    with (args.outdir / "agent_ledger.jsonl").open("a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    print({
        "n_input_rows": len(df), "n_group_cells": len(gt), "n_complete_groups": len(complete),
        "complete_groups_by_stratum": complete_counts,
        "primary": primary_sorted.to_dict("records"),
        "outputs_sha256": run["outputs_sha256"],
    })


def json_counts(x: dict[str, int]) -> str:
    import json

    return json.dumps(x, sort_keys=True)


if __name__ == "__main__":
    main()
