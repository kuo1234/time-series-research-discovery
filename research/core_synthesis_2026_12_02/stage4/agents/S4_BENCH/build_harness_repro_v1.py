#!/usr/bin/env python3
"""Build the requested per-series DEV-A reproduction table from official metrics."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


IDS = [
    "TSBADU::359_UCR_id_57_Medical_tr_1913_1st_3474",
    "TSBADU::335_UCR_id_33_Medical_tr_1875_1st_4526",
    "TSBADU::303_UCR_id_1_Medical_tr_2499_1st_8000",
    "TSBADU::395_UCR_id_93_Medical_tr_7516_1st_17390",
    "TSBADU::454_UCR_id_152_Medical_tr_9625_1st_20950",
    "TSBADU::448_UCR_id_146_Facility_tr_7482_1st_23357",
    "TSBADU::378_UCR_id_76_Medical_tr_9594_1st_11111",
    "TSBADU::524_UCR_id_222_Medical_tr_1875_1st_5865",
    "TSBADU::380_UCR_id_78_Medical_tr_1830_1st_4675",
    "TSBADU::310_UCR_id_8_HumanActivity_tr_2631_1st_8285",
    "TSBADU::508_UCR_id_206_Medical_tr_9567_1st_16000",
    "TSBADU::615_YAHOO_id_65_WebService_tr_500_1st_348",
]
VIT_METHODS = ("AP_k3_ovl", "AP_k3_ovl_PCW", "AP_k3_ovl_W", "FIXED")
REQUESTED = [
    (method, readout)
    for method in VIT_METHODS
    for readout in ("LMP", "PONLY")
] + [("MatrixProfile", "single-output")]
METRICS = ("VUS-PR", "AUC-PR", "top1_event_hit_pm100")


def assemble(metrics: pd.DataFrame) -> pd.DataFrame:
    selected = metrics[metrics.id.isin(IDS)].copy()
    metric_values: dict[tuple[str, str, str, str], float] = {}
    metadata: dict[str, dict] = {}
    for row in selected.itertuples(index=False):
        score_method = str(row.method)
        if score_method.endswith("_PONLY"):
            method, readout = score_method[:-6], "PONLY"
        elif score_method in VIT_METHODS:
            method, readout = score_method, "LMP"
        elif score_method == "MatrixProfile":
            method, readout = score_method, "single-output"
        else:
            continue
        if (method, readout) not in REQUESTED:
            continue
        sid = str(row.id)
        metadata[sid] = {
            "dataset": row.dataset,
            "family": row.family,
            "T": int(row.T),
            "train_end": int(row.train_end),
        }
        scope = str(row.scope)
        metric = str(row.metric)
        if metric not in METRICS:
            continue
        try:
            value = float(row.value)
        except (TypeError, ValueError):
            value = np.nan
        metric_values[(sid, method, readout, scope, metric)] = value

    missing_ids = sorted(set(IDS) - set(metadata))
    if missing_ids:
        raise ValueError(f"official metrics missing requested IDs: {missing_ids}")

    rows = []
    for sid in IDS:
        info = metadata[sid]
        for method, readout in REQUESTED:
            official = {
                metric: metric_values.get((sid, method, readout, "whole_series", metric), np.nan)
                for metric in ("VUS-PR", "AUC-PR", "top1_event_hit_pm100")
            }
            if info["family"] != "UCR":
                top1_status = "not_applicable_non_UCR"
            elif np.isfinite(official["top1_event_hit_pm100"]):
                top1_status = "reported"
            else:
                top1_status = "missing"
            rows.append({
                "id": sid,
                **info,
                "method": method,
                "readout": readout,
                "official_VUS-PR": official["VUS-PR"],
                "official_AUC-PR": official["AUC-PR"],
                "UCR_top1_event_hit_pm100": official["top1_event_hit_pm100"],
                "top1_status": top1_status,
            })
    result = pd.DataFrame(rows)
    if len(result) != len(IDS) * len(REQUESTED):
        raise AssertionError(f"unexpected reproduction table size: {len(result)}")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path, required=True,
                    help="official s4_metrics per_series_metrics.csv.gz")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    metrics = pd.read_csv(args.metrics)
    result = assemble(metrics)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print(f"wrote {len(result)} rows to {args.out}")


if __name__ == "__main__":
    main()
