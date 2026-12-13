#!/usr/bin/env python3
"""Post-score label evaluation and preregistered group-bootstrap summaries."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lab  # noqa: E402

MANIFEST = HERE / "pilot_manifest.csv"
BASELINE = HERE / "e20_all.csv"
E20_LIST = HERE / "e20_list.csv"
SCORES = HERE / "scores"
RUN_ROWS = HERE / "series_run_manifest.csv"
REFS = HERE / "reference_manifest.csv"
BOOTSTRAP_SEED = 202712070402
N_BOOT = 10000


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_labels(name: str, crop: bool) -> np.ndarray:
    _, y, _ = lab.load_tsbad(name)
    y = np.asarray(y, dtype=np.int64)
    return y[:40000] if crop else y


def metric_task(args: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    scores, labels = args
    return lab.metrics(scores, labels)


def bootstrap_mean(
    frame: pd.DataFrame,
    left: str,
    right: str | None,
    metric: str,
    rng: np.random.Generator,
) -> dict[str, object]:
    left_col = f"{left}|{metric}"
    right_col = None if right is None else f"{right}|{metric}"
    cols = ["group_id", left_col] + ([] if right_col is None else [right_col])
    subset = frame[cols].replace([np.inf, -np.inf], np.nan).dropna()
    # Pilot manifest has one target per group; average again to preserve the
    # protocol if later reused for a repeated-series group.
    grouped = subset.groupby("group_id", sort=True).mean(numeric_only=True)
    if grouped.empty:
        return {
            "left": left,
            "right": right,
            "metric": metric,
            "n_groups": 0,
            "mean_left": None,
            "mean_right": None,
            "mean_difference": None,
            "ci95_low": None,
            "ci95_high": None,
        }
    left_values = grouped[left_col].to_numpy(dtype=np.float64)
    if right_col is None:
        differences = left_values
        right_mean = None
    else:
        right_values = grouped[right_col].to_numpy(dtype=np.float64)
        differences = left_values - right_values
        right_mean = float(right_values.mean())
    n = len(differences)
    draws = rng.integers(0, n, size=(N_BOOT, n))
    boot = differences[draws].mean(axis=1)
    return {
        "left": left,
        "right": right,
        "metric": metric,
        "n_groups": n,
        "mean_left": float(left_values.mean()),
        "mean_right": right_mean,
        "mean_difference": float(differences.mean()),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
    }


def prefix_audit(series_id: str, name: str, crop: bool) -> dict[str, object]:
    """Post hoc label audit only; its output never changes the scored banks."""
    if str(series_id).endswith(".txt"):
        return {
            "series_id": series_id,
            "prefix_label_status": "unavailable_raw_ucr",
            "train_end": None,
            "n_prefix_points": None,
            "n_prefix_anomaly_points": None,
            "prefix_clean": None,
        }
    _, y, train_end = lab.load_tsbad(name)
    y = np.asarray(y, dtype=np.int64)
    if crop:
        y = y[:40000]
    train_end = min(int(train_end), len(y))
    positives = int(np.count_nonzero(y[:train_end]))
    return {
        "series_id": series_id,
        "prefix_label_status": "audited",
        "train_end": train_end,
        "n_prefix_points": train_end,
        "n_prefix_anomaly_points": positives,
        "prefix_clean": positives == 0,
    }


def reference_prefix_audit(
    series_id: str,
    crop: bool,
    bank_rows: pd.DataFrame,
) -> dict[str, object]:
    """Post-score audit of source-prefix labels and sampled window overlap."""
    actual = bank_rows
    if "token_source" in actual:
        actual = actual[~actual["token_source"].eq("missing_in_target_cache")]
    starts = sorted(set(actual["window_start"].dropna().astype(int)))
    base: dict[str, object] = {
        "reference_series_id": series_id,
        "n_bank_entries": int(len(actual)),
        "n_unique_sampled_windows": len(starts),
        "n_target_groups": int(actual["target_group_id"].nunique())
        if "target_group_id" in actual
        else 0,
        "n_reference_groups": int(actual["reference_group_id"].nunique())
        if "reference_group_id" in actual
        else 0,
    }
    if str(series_id).endswith(".txt"):
        return {
            **base,
            "prefix_label_status": "unavailable_raw_ucr",
            "train_end": None,
            "n_prefix_points": None,
            "n_prefix_anomaly_points": None,
            "prefix_clean": None,
        "n_auditable_sampled_windows": 0,
        "n_sampled_windows_with_anomaly": None,
        "sampled_window_positive_point_occurrences": None,
        "n_bank_entries_with_anomaly": None,
        "bank_entry_positive_point_occurrences": None,
    }

    name = series_id[:-4] if series_id.endswith(".csv") else series_id
    _, labels, train_end = lab.load_tsbad(name)
    labels = np.asarray(labels, dtype=np.int64)
    if crop:
        labels = labels[:40000]
    train_end = min(int(train_end), len(labels))
    positives = int(np.count_nonzero(labels[:train_end]))
    window_positive_counts = {
        start: int(np.count_nonzero(labels[start : start + 240]))
        for start in starts
        if start + 240 <= train_end and start + 240 <= len(labels)
    }
    entry_starts = actual["window_start"].dropna().astype(int).tolist()
    entry_positive_counts = [
        window_positive_counts[start]
        for start in entry_starts
        if start in window_positive_counts
    ]
    return {
        **base,
        "prefix_label_status": "audited",
        "train_end": train_end,
        "n_prefix_points": train_end,
        "n_prefix_anomaly_points": positives,
        "prefix_clean": positives == 0,
        "n_auditable_sampled_windows": len(window_positive_counts),
        "n_sampled_windows_with_anomaly": sum(
            count > 0 for count in window_positive_counts.values()
        ),
        "sampled_window_positive_point_occurrences": int(
            sum(window_positive_counts.values())
        ),
        "n_bank_entries_with_anomaly": sum(
            count > 0 for count in entry_positive_counts
        ),
        "bank_entry_positive_point_occurrences": int(
            sum(entry_positive_counts)
        ),
    }


def main() -> None:
    started = time.time()
    manifest = pd.read_csv(MANIFEST)
    baseline = pd.read_csv(BASELINE)
    baseline = baseline.set_index("series")
    e20_list = pd.read_csv(E20_LIST)
    reference_crop_map = {
        str(row["name"]) + ".csv": bool(row["crop"])
        for _, row in e20_list.iterrows()
    }
    score_runs = pd.read_csv(RUN_ROWS)
    refs = pd.read_csv(REFS) if REFS.exists() and REFS.stat().st_size > 0 else pd.DataFrame()

    metric_inputs: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    score_cache: dict[str, dict[str, np.ndarray]] = {}
    usable = set()
    for _, row in manifest.iterrows():
        sid = str(row["series_id"])
        run = score_runs[score_runs["series_id"].eq(sid)]
        if run.empty or run.iloc[-1]["status"] != "ok":
            continue
        score_path = SCORES / (re.sub(r"[^A-Za-z0-9_.-]", "_", sid) + ".npz")
        if not score_path.exists():
            continue
        y = get_labels(str(row["name"]), bool(row["crop"]))
        with np.load(score_path, allow_pickle=False) as z:
            scores = {
                key: np.asarray(z[key], dtype=np.float64)
                for key in ("POP_RAW_k3", "POP_PCW_k3", "SELF_RAW_k3", "POP_SELF_RANK_MEAN")
            }
            route_gap = float(z["route_gap"])
            route_signed = float(z["route_signed"])
        if any(len(value) != len(y) for value in scores.values()):
            raise ValueError(f"Label/score length mismatch for {sid}: y={len(y)}")
        score_cache[sid] = scores
        usable.add(sid)
        for arm, values in scores.items():
            metric_inputs.append((sid, arm, values, y))

    workers = min(3, max(1, int(os.environ.get("S4_METRIC_WORKERS", "3"))))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        values = list(pool.map(metric_task, [(score, labels) for _, _, score, labels in metric_inputs]))

    metric_lookup: dict[tuple[str, str], dict[str, float]] = {}
    for (sid, arm, _, _), metric in zip(metric_inputs, values):
        metric_lookup[(sid, arm)] = metric

    rows = []
    for _, row in manifest.iterrows():
        sid = str(row["series_id"])
        if sid not in usable:
            continue
        base = baseline.loc[str(row["name"])]
        out: dict[str, object] = {
            "series_id": sid,
            "name": str(row["name"]),
            "group_id": str(row["group_id"]),
            "group_family": str(row["group_family"]),
            "stratum": str(row["stratum"]),
            "pilot_bucket": str(row["pilot_bucket"]),
            "fallback": not bool(row["has_external_group"]),
        }
        for arm in ("POP_RAW_k3", "POP_PCW_k3", "SELF_RAW_k3", "POP_SELF_RANK_MEAN"):
            met = metric_lookup[(sid, arm)]
            for key, value in met.items():
                out[f"{arm}|{key}"] = float(value)
        for arm in ("RAW_x30", "RAW_k3", "PCW_k3"):
            for metric in ("VUS_PR", "AUC_PR"):
                out[f"{arm}|{metric}"] = float(base[f"{arm}|{metric}"])
        score_file = np.load(
            SCORES / (re.sub(r"[^A-Za-z0-9_.-]", "_", sid) + ".npz"),
            allow_pickle=False,
        )
        out["route_gap"] = float(score_file["route_gap"])
        out["route_signed"] = float(score_file["route_signed"])
        score_file.close()
        rows.append(out)

    per_series = pd.DataFrame(rows)
    per_series.to_csv(HERE / "pilot_per_series_metrics.csv", index=False)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    contrasts: list[dict[str, object]] = []
    multi = per_series[per_series["stratum"].eq("MULTI")]
    multi_external = multi[~multi["fallback"]]
    ucr = per_series[per_series["stratum"].eq("UCR")]
    all_rows = per_series
    requested = [
        (multi, "POP_RAW_k3", "RAW_x30", "MULTI_all", "VUS_PR"),
        (multi_external, "POP_RAW_k3", "RAW_x30", "MULTI_external_only", "VUS_PR"),
        (ucr, "POP_PCW_k3", "PCW_k3", "UCR", "VUS_PR"),
        (all_rows, "POP_RAW_k3", "RAW_k3", "ALL_pilot", "VUS_PR"),
        (multi, "POP_RAW_k3", "RAW_x30", "MULTI_all", "AUC_PR"),
        (multi_external, "POP_RAW_k3", "RAW_x30", "MULTI_external_only", "AUC_PR"),
        (ucr, "POP_PCW_k3", "PCW_k3", "UCR", "AUC_PR"),
        (all_rows, "POP_RAW_k3", "RAW_k3", "ALL_pilot", "AUC_PR"),
    ]
    for frame, left, right, cohort, metric in requested:
        result = bootstrap_mean(frame, left, right, metric, rng)
        result["cohort"] = cohort
        contrasts.append(result)

    score_summaries = []
    for cohort_name, frame in (
        ("MULTI", multi),
        ("UCR", ucr),
        ("NONUCR", per_series[per_series["stratum"].eq("NONUCR")]),
        ("ALL_pilot", all_rows),
    ):
        for arm in ("POP_RAW_k3", "POP_PCW_k3", "SELF_RAW_k3", "POP_SELF_RANK_MEAN"):
            for metric in ("VUS_PR", "AUC_PR"):
                result = bootstrap_mean(frame, arm, None, metric, rng)
                result["cohort"] = cohort_name
                score_summaries.append(result)
    pd.DataFrame(contrasts).to_csv(HERE / "pilot_paired_bootstrap.csv", index=False)
    pd.DataFrame(score_summaries).to_csv(HERE / "pilot_score_summaries.csv", index=False)

    # Descriptive, non-selective diagnostic: does the label-free per-series
    # score-rank disagreement co-vary with which raw k3 arm scores better?
    from scipy.stats import spearmanr
    route = per_series.copy()
    route["delta_vus_pop_minus_self"] = (
        route["POP_RAW_k3|VUS_PR"] - route["RAW_k3|VUS_PR"]
    )
    rho, pvalue = spearmanr(
        route["route_gap"], route["delta_vus_pop_minus_self"], nan_policy="omit"
    )
    route["route_gap_tertile"] = pd.qcut(
        route["route_gap"].rank(method="first"), 3, labels=["low", "mid", "high"]
    )
    route_tertiles = route.groupby("route_gap_tertile", observed=False).agg(
        n_groups=("group_id", "nunique"),
        mean_route_gap=("route_gap", "mean"),
        mean_signed_route=("route_signed", "mean"),
        mean_delta_vus=("delta_vus_pop_minus_self", "mean"),
    ).reset_index()
    route_tertiles.to_csv(HERE / "pilot_route_diagnostic.csv", index=False)

    # Post hoc prefix audit: never used to alter the reference banks.
    audit_rows = []
    audit_by_id = {}
    for _, row in manifest.iterrows():
        result = prefix_audit(str(row["series_id"]), str(row["name"]), bool(row["crop"]))
        audit_rows.append(result)
        audit_by_id[result["series_id"]] = result
    prefix_audit_frame = pd.DataFrame(audit_rows)
    prefix_audit_frame.to_csv(HERE / "pilot_prefix_audit.csv", index=False)

    # Sensitivity subset only: target prefix clean and every *sampled* bank
    # source has auditable, clean prefix labels. Unknown UCR .txt labels do not
    # qualify. No source is ever removed from the primary scored bank.
    clean_target = {
        sid for sid, audit in audit_by_id.items()
        if audit["prefix_clean"] is True
    }
    ref_clean: dict[str, bool] = {}
    reference_audit_rows: list[dict[str, object]] = []
    if not refs.empty:
        for sid in refs["reference_series_id"].dropna().astype(str).unique():
            rows_for_source = refs[refs["reference_series_id"].eq(sid)]
            audit = reference_prefix_audit(
                sid, reference_crop_map.get(sid, False), rows_for_source
            )
            reference_audit_rows.append(audit)
            ref_clean[sid] = audit["prefix_clean"] is True
    reference_audit_frame = pd.DataFrame(reference_audit_rows)
    reference_audit_frame.to_csv(
        HERE / "reference_prefix_audit.csv", index=False
    )
    clean_groups: set[str] = set()
    for sid in clean_target & usable:
        selected_refs = refs[refs["target_series_id"].eq(sid)] if not refs.empty else pd.DataFrame()
        # A self-fallback uses the target itself and is clean if its target
        # prefix is clean. Empty/missing population refs do not pass.
        if bool(manifest.loc[manifest["series_id"].eq(sid), "has_external_group"].iloc[0]):
            ref_ids = set(selected_refs.get("reference_series_id", pd.Series(dtype=str)).dropna().astype(str))
            if not ref_ids or not all(ref_clean.get(ref_id, False) for ref_id in ref_ids):
                continue
        clean_groups.add(str(manifest.loc[manifest["series_id"].eq(sid), "group_id"].iloc[0]))
    clean = per_series[per_series["group_id"].isin(clean_groups)]
    clean_sensitivity = []
    for frame, left, right, cohort, metric in (
        (clean[clean["stratum"].eq("MULTI")], "POP_RAW_k3", "RAW_x30", "MULTI_clean_prefix", "VUS_PR"),
        (clean[clean["stratum"].eq("UCR")], "POP_PCW_k3", "PCW_k3", "UCR_clean_prefix", "VUS_PR"),
    ):
        result = bootstrap_mean(frame, left, right, metric, rng)
        result["cohort"] = cohort
        clean_sensitivity.append(result)
    pd.DataFrame(clean_sensitivity).to_csv(HERE / "pilot_clean_prefix_sensitivity.csv", index=False)

    run_rows = pd.read_csv(RUN_ROWS)
    target_prefix_audited = prefix_audit_frame[
        prefix_audit_frame["prefix_label_status"].eq("audited")
    ]
    ref_audited = (
        reference_audit_frame[
            reference_audit_frame["prefix_label_status"].eq("audited")
        ]
        if not reference_audit_frame.empty
        else reference_audit_frame
    )
    ref_unknown = (
        reference_audit_frame[
            reference_audit_frame["prefix_label_status"].ne("audited")
        ]
        if not reference_audit_frame.empty
        else reference_audit_frame
    )
    coverage = {
        "pilot_targets": len(manifest),
        "scored_targets": len(per_series),
        "MULTI_targets": int((manifest["stratum"] == "MULTI").sum()),
        "MULTI_scored": int((per_series["stratum"] == "MULTI").sum()),
        "MULTI_external_scored": int(
            ((per_series["stratum"] == "MULTI") & ~per_series["fallback"]).sum()
        ),
        "MULTI_fallback_scored": int(
            ((per_series["stratum"] == "MULTI") & per_series["fallback"]).sum()
        ),
        "UCR_scored": int((per_series["stratum"] == "UCR").sum()),
        "NONUCR_scored": int((per_series["stratum"] == "NONUCR").sum()),
        "sum_pool_windows": int(run_rows.get("n_pool_windows", pd.Series(dtype=float)).fillna(0).sum()),
        "sum_selected_refs": int(run_rows.get("n_selected_refs", pd.Series(dtype=float)).fillna(0).sum()),
        "sum_actual_refs": int(run_rows.get("n_actual_refs", pd.Series(dtype=float)).fillna(0).sum()),
        "new_forwards": int(run_rows.get("new_forwards", pd.Series(dtype=float)).fillna(0).sum()),
        "clean_prefix_sensitivity_groups": len(clean_groups),
        "target_prefix_audit": {
            "audited_series": int(len(target_prefix_audited)),
            "clean_series": int(target_prefix_audited["prefix_clean"].sum()),
            "contaminated_series": int((~target_prefix_audited["prefix_clean"]).sum()),
            "prefix_anomaly_points": int(
                target_prefix_audited["n_prefix_anomaly_points"].sum()
            ),
        },
        "reference_prefix_audit": {
            "unique_reference_series": int(len(reference_audit_frame)),
            "audited_series": int(len(ref_audited)),
            "clean_series": int(ref_audited["prefix_clean"].sum())
            if not ref_audited.empty
            else 0,
            "contaminated_series": int(ref_audited["prefix_clean"].eq(False).sum())
            if not ref_audited.empty
            else 0,
            "unknown_label_series": int(len(ref_unknown)),
            "audited_prefix_anomaly_points": int(
                ref_audited["n_prefix_anomaly_points"].sum()
            )
            if not ref_audited.empty
            else 0,
            "auditable_unique_sampled_windows": int(
                ref_audited["n_auditable_sampled_windows"].sum()
            )
            if not ref_audited.empty
            else 0,
            "sampled_windows_with_anomaly": int(
                ref_audited["n_sampled_windows_with_anomaly"].sum()
            )
            if not ref_audited.empty
            else 0,
            "sampled_window_positive_point_occurrences": int(
                ref_audited["sampled_window_positive_point_occurrences"].sum()
            )
            if not ref_audited.empty
            else 0,
            "bank_entries_with_anomaly": int(
                ref_audited["n_bank_entries_with_anomaly"].sum()
            )
            if not ref_audited.empty
            else 0,
            "bank_entry_positive_point_occurrences": int(
                ref_audited["bank_entry_positive_point_occurrences"].sum()
            )
            if not ref_audited.empty
            else 0,
        },
        "route_gap_vs_delta_vus_spearman_rho": float(rho) if np.isfinite(rho) else None,
        "route_gap_vs_delta_vus_spearman_p": float(pvalue) if np.isfinite(pvalue) else None,
        "utc_completed": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bootstrap_seed": BOOTSTRAP_SEED,
        "n_bootstrap": N_BOOT,
        "input_sha256": {
            str(MANIFEST): sha_file(MANIFEST),
            str(BASELINE): sha_file(BASELINE),
            str(E20_LIST): sha_file(E20_LIST),
            str(RUN_ROWS): sha_file(RUN_ROWS),
            str(REFS): sha_file(REFS) if REFS.exists() else None,
            str(HERE / "reference_prefix_audit.csv"): sha_file(
                HERE / "reference_prefix_audit.csv"
            ),
        },
        "labels_read": True,
        "labels_used_only_for_metrics_and_posthoc_prefix_audit": True,
    }
    (HERE / "pilot_evaluation_summary.json").write_text(
        json.dumps(coverage, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(coverage, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
