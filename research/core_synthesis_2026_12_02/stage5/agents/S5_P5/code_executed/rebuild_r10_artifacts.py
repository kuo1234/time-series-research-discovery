#!/usr/bin/env python3
"""Rebuild compact, receipt-checked R10 tables from the frozen S5-P5 outputs.

This script performs projection and summary-table arithmetic only. It does
not load raw signals, model weights, token caches, labels, or rerun evaluation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
P5_ROOT = HERE.parent
RESULTS = P5_ROOT / "results_final"
ARTIFACTS = RESULTS / "artifacts"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_hash(path: Path, expected: str, label: str) -> None:
    actual = sha256(path)
    if actual != expected:
        raise RuntimeError(f"{label} SHA-256 mismatch: {actual} != {expected}")


def rebuild_sequence_and_da_vectors() -> dict:
    receipt = json.loads((RESULTS / "d_a_evaluation.json").read_text())
    source = ARTIFACTS / "d_a_per_series_metrics.csv"
    require_hash(source, receipt["per_series_metrics_sha256"], "D-A per-series CSV")
    frame = pd.read_csv(source)
    keys = ["series", "group", "stratum", "split", "fold"]
    if not set(keys).issubset(frame.columns):
        raise RuntimeError(f"D-A table lacks sequence/group/fold keys: {keys}")
    frame[keys].to_csv(ARTIFACTS / "sequence_group_fold.csv", index=False)

    rows: list[dict] = []
    contrast_keys: set[tuple[str, str, str]] = set()
    for contrast in receipt["contrasts"]:
        stratum = contrast["stratum"]
        left, right = contrast["left"], contrast["right"]
        subset = frame if stratum == "ALL" else frame[frame.stratum.eq(stratum)]
        grouped = subset.groupby("group", sort=True)[[left, right]].mean()
        values = grouped[left] - grouped[right]
        if len(values) != int(contrast["n_groups"]):
            raise RuntimeError(f"D-A group count mismatch: {stratum}/{left}/{right}")
        if not np.isclose(
            values.mean(), float(contrast["difference"]), rtol=0, atol=2e-15
        ):
            raise RuntimeError(f"D-A mean mismatch: {stratum}/{left}/{right}")
        key = (stratum, left, right)
        if key in contrast_keys:
            raise RuntimeError(f"Duplicate D-A contrast: {key}")
        contrast_keys.add(key)
        rows.extend(
            {
                "stratum": stratum,
                "group_id": str(group),
                "left": left,
                "right": right,
                "difference": float(value),
            }
            for group, value in values.items()
        )

    required = {
        ("ALL", "EGR-RR_VUS_PR", "EGR-old_VUS_PR"),
        ("ALL", "EGR-RR_VUS_PR", "RR-shuffle_VUS_PR"),
    }
    if not required.issubset(contrast_keys):
        raise RuntimeError("D-A RR-old / RR-shuffle group contrasts are missing")
    pd.DataFrame(rows).to_csv(
        ARTIFACTS / "d_a_group_contrast_vectors.csv", index=False
    )
    return {
        "sequence_group_fold_rows": len(frame),
        "d_a_contrasts": len(contrast_keys),
        "d_a_group_contrast_rows": len(rows),
    }


def rebuild_db_vectors() -> dict:
    receipt = json.loads((RESULTS / "d_b_evaluation.json").read_text())
    source = ARTIFACTS / "d_b_per_record_metrics.csv"
    # The D-B summary records a path but not this table's digest; this value
    # was checked against sha256sum on the remote source before copying.
    require_hash(
        source,
        "851a651e12e36dbf4a10e317e8132f1c1e2c5ea188983468ca8c7161faba4c6b",
        "D-B per-record CSV",
    )
    frame = pd.read_csv(source)
    rows: list[dict] = []
    for contrast in receipt["contrasts"]:
        scope = contrast["scope"]
        if scope == "INCART":
            subset = frame[frame.dataset.eq("INCART")]
            unit_type = "patient_id"
        elif scope == "INCART-S":
            subset = frame[
                frame.dataset.eq("INCART") & frame.cohort.eq("INCART-S")
            ]
            unit_type = "patient_id"
        elif scope == "MCM":
            subset = frame[frame.dataset.eq("MCM")]
            unit_type = "domain_id"
        else:
            raise RuntimeError(f"Unexpected D-B scope: {scope}")
        left, right = contrast["left"], contrast["right"]
        grouped = subset.groupby("unit", sort=True)[[left, right]].mean()
        values = (grouped[left] - grouped[right]).to_numpy(dtype=np.float64)
        recorded = np.asarray(contrast["unit_differences"], dtype=np.float64)
        if (
            len(values) != int(contrast["n_units"])
            or len(values) != len(recorded)
            or not np.allclose(values, recorded, rtol=0, atol=2e-15)
        ):
            raise RuntimeError(f"D-B unit-vector mismatch: {scope}/{left}/{right}")
        rows.extend(
            {
                "scope": scope,
                "unit_type": unit_type,
                "unit_id": str(unit),
                "left": left,
                "right": right,
                "difference": float(value),
            }
            for unit, value in zip(grouped.index, values, strict=True)
        )
    pd.DataFrame(rows).to_csv(
        ARTIFACTS / "d_b_unit_contrast_vectors.csv", index=False
    )
    return {
        "d_b_contrasts": len(receipt["contrasts"]),
        "d_b_unit_contrast_rows": len(rows),
    }


def rebuild_pref_score_scale_table() -> dict:
    receipt = json.loads((RESULTS / "p_ref_a_evaluation.json").read_text())
    source = ARTIFACTS / "p_ref_e1f_z.csv"
    require_hash(
        source, receipt["raw_output_sha256"]["E1-F_z"], "P-REF E1-F z CSV"
    )
    require_hash(
        ARTIFACTS / "p_ref_query_anchor_scores.csv",
        receipt["raw_output_sha256"]["percentile"],
        "P-REF percentile/anchor score CSV",
    )
    require_hash(
        ARTIFACTS / "p_ref_a_anchor_calibration.csv",
        receipt["raw_output_sha256"]["A_anchor_calibration"],
        "P-REF anchor calibration CSV",
    )
    frame = pd.read_csv(source)
    required = {
        "group",
        "group_status",
        "series",
        "shape",
        "arm",
        "copy_mode",
        "method",
        "query_zone_mean",
        "a_query_zone_mean",
        "a_anchor_iqr",
        "a_anchor_mad_scaled",
        "epsilon_m",
        "z",
        "z_mad_sensitivity",
    }
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(f"P-REF E1-F table missing fields: {sorted(missing)}")
    iqr_scale = np.maximum(
        frame.a_anchor_iqr.to_numpy(dtype=np.float64),
        frame.epsilon_m.to_numpy(dtype=np.float64),
    )
    mad_scale = np.maximum(
        frame.a_anchor_mad_scaled.to_numpy(dtype=np.float64),
        frame.epsilon_m.to_numpy(dtype=np.float64),
    )
    delta = (
        frame.query_zone_mean.to_numpy(dtype=np.float64)
        - frame.a_query_zone_mean.to_numpy(dtype=np.float64)
    )
    z_iqr = delta / iqr_scale
    z_mad = delta / mad_scale
    if not np.allclose(z_iqr, frame.z.to_numpy(dtype=np.float64), rtol=0, atol=2e-12):
        raise RuntimeError("P-REF fixed-A z formula does not match source table")
    if not np.allclose(
        z_mad,
        frame.z_mad_sensitivity.to_numpy(dtype=np.float64),
        rtol=0,
        atol=2e-12,
    ):
        raise RuntimeError("P-REF MAD sensitivity formula does not match source table")

    out = pd.DataFrame(
        {
            "group_id": frame.group.astype(str),
            "group_status": frame.group_status,
            "series_id": frame.series.astype(str),
            "shape": frame["shape"],
            "arm": frame.arm,
            "copy_mode": frame.copy_mode,
            "method": frame.method,
            "query_zone_mean": frame.query_zone_mean,
            "a_query_zone_mean": frame.a_query_zone_mean,
            "delta_from_A": delta,
            "a_anchor_iqr": frame.a_anchor_iqr,
            "epsilon_m": frame.epsilon_m,
            "fixed_A_iqr_scale": iqr_scale,
            "fixed_A_z": frame.z,
            "a_anchor_mad_scaled": frame.a_anchor_mad_scaled,
            "fixed_A_mad_scale": mad_scale,
            "fixed_A_mad_z_sensitivity": frame.z_mad_sensitivity,
            "pct_arm_anchors_secondary": frame.pct_arm_anchors_secondary,
            "pct_common_anchors_secondary": frame.pct_common_anchors_secondary,
            "a_anchor_iqr_below_floor": frame.a_anchor_iqr_below_floor,
        }
    )
    out.to_csv(
        ARTIFACTS / "p_ref_group_shape_arm_scores_scales.csv", index=False
    )
    return {
        "p_ref_rows": len(out),
        "p_ref_groups_including_lineage_excluded": int(out.group_id.nunique()),
        "p_ref_primary_groups": int(
            out.loc[
                out.group_status.eq("PRIMARY_LINEAGE_CLEAN"), "group_id"
            ].nunique()
        ),
        "p_ref_methods": int(out.method.nunique()),
    }


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    p_real = json.loads((RESULTS / "p_real_evaluation.json").read_text())
    require_hash(
        ARTIFACTS / "p_real_group_proxy_summary.csv",
        p_real["group_summary_sha256"],
        "P-REAL group summary CSV",
    )
    summary = {
        **rebuild_sequence_and_da_vectors(),
        **rebuild_db_vectors(),
        **rebuild_pref_score_scale_table(),
        "evaluation_rerun": False,
        "raw_signals_or_token_cache_loaded": False,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
