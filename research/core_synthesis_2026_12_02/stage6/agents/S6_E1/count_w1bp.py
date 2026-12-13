#!/usr/bin/env python3
"""Pre-run W1b' applicability count (geometry + labels + renderer only).

No model is loaded and no score is computed.  For each of the 40 frozen W1 groups the
script rebuilds the label-verified clean segment, applies the S6-A6 item-2 period
contract, builds the W1b' cells, renders them with the Stage 4 renderer and runs the
W0 pixel check (patch columns 6-8, all rows), the seam-quality contract and the
render-clipping contract.  Output: a JSON with per-group rows and totals.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from e1_env import get_draw  # also fixes sys.path for S6_W0
from e1_probes import audit_group
from prepare_materials import sha256_file
from run_s6_w1 import _load_clean


def run(materials: Path, data_dir: Path) -> dict:
    manifest = pd.read_csv(materials, dtype=str, keep_default_na=False)
    w1 = manifest.loc[manifest.material_class.isin(("UCR", "MULTI"))].copy()
    if len(w1) != 40:
        raise RuntimeError(f"expected 40 W1 groups, got {len(w1)}")
    draw = get_draw()
    rows = []
    for _, row in w1.iterrows():
        clean = _load_clean(data_dir, row)
        audit = audit_group(clean, draw)
        contract = audit["period_contract"]
        entry = {
            "group_id": str(row.group_id),
            "material_class": str(row.material_class),
            "family": str(row.family),
            "manifest_w1_period": float(row.w1b_period) if row.w1b_period else None,
            "manifest_w1_applicable": str(row.w1b_applicable) == "True",
            "period": contract["period"],
            "acf_at_period": contract["acf_at_period"],
            "interior": contract.get("interior"),
            "strict_local_maximum": contract.get("strict_local_maximum"),
            "acf_threshold_ok": contract.get("acf_threshold_ok"),
            "half_period": contract.get("half_period"),
            "acf_at_half_period": contract.get("acf_at_half_period"),
            "half_period_ok": contract.get("half_period_ok"),
            "period_applicable": audit["period_applicable"],
            "reasons": contract["reasons"],
            "pixel_check_pass": audit["pixel_check_pass"],
            "seam_quality_pass": audit["seam_quality_pass"],
            "render_quality_pass": audit["render_quality_pass"],
            "primary": audit["primary"],
            "seam_sensitivity": audit["seam_sensitivity"],
        }
        if audit["period_applicable"]:
            donors = audit["pixel_check"]["donors"]
            entry["identical_pixel_run"] = [d["identical_pixel_run"] for d in donors.values()]
            entry["seam_columns_differ_any"] = any(
                d["seam_left_columns_differ"] or d["seam_right_columns_differ"]
                for d in donors.values()
            )
            entry["max_unmasked_clip_fraction"] = max(
                audit["render_clipping_fractions"]["unmasked"].values()
            )
        rows.append(entry)

    def count(predicate) -> int:
        return int(sum(1 for r in rows if predicate(r)))

    totals = {
        "groups": len(rows),
        "w1_period_applicable (original W1b rule, manifest)": count(
            lambda r: r["manifest_w1_applicable"]
        ),
        "period_is_search_boundary (P in {30,240})": count(
            lambda r: r["period"] is not None and not r["interior"]
        ),
        "interior_but_not_strict_local_max": count(
            lambda r: r["interior"] and not r["strict_local_maximum"]
        ),
        "acf_below_0.5": count(lambda r: r["period"] is not None and not r["acf_threshold_ok"]),
        "half_period_acf_positive": count(
            lambda r: r["period"] is not None and r["half_period_ok"] is False
        ),
        "period_contract_applicable": count(lambda r: r["period_applicable"]),
        "pixel_check_pass_given_period": count(lambda r: r["pixel_check_pass"] is True),
        "pixel_check_fail_given_period (construction invalid)": count(
            lambda r: r["pixel_check_pass"] is False
        ),
        "seam_quality_pass_given_valid": count(
            lambda r: r["pixel_check_pass"] and r["seam_quality_pass"]
        ),
        "render_quality_pass_given_valid": count(
            lambda r: r["pixel_check_pass"] and r["render_quality_pass"]
        ),
        "W1bp_all_applicable (period contract AND pixel check)": count(
            lambda r: r["period_applicable"] and r["pixel_check_pass"]
        ),
        "W1bp_primary S6-A8 (period + pixel + render condition)": count(lambda r: r["primary"]),
        "W1bp_seam_sensitivity S6-A8 (primary AND seam quality)": count(
            lambda r: r["seam_sensitivity"]
        ),
    }
    by_class = {}
    for material_class in ("UCR", "MULTI"):
        subset = [r for r in rows if r["material_class"] == material_class]
        by_class[material_class] = {
            "groups": len(subset),
            "all_applicable": sum(
                1 for r in subset if r["period_applicable"] and r["pixel_check_pass"]
            ),
            "primary": sum(1 for r in subset if r["primary"]),
            "seam_sensitivity": sum(1 for r in subset if r["seam_sensitivity"]),
        }
    return {
        "status": "PRECOUNT_NO_MODEL_NO_SCORES",
        "materials_sha256": sha256_file(materials),
        "totals": totals,
        "by_class": by_class,
        "groups": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.materials, args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(report["totals"], indent=2))
    print(json.dumps(report["by_class"], indent=2))


if __name__ == "__main__":
    main()
