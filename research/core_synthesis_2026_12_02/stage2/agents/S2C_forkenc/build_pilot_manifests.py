#!/usr/bin/env python3
"""Build V1' M/D forward manifests from frozen DEV caches; never encodes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np


def require(condition: object, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def raw_sha(series: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(series, dtype="<f8").view(np.uint8)
    ).hexdigest()


def packed_mask_sha(mask: np.ndarray) -> str:
    return hashlib.sha256(
        np.packbits(np.asarray(mask, dtype=np.uint8), bitorder="little").tobytes()
    ).hexdigest()


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def materialize_frozen_sham_dispatch() -> dict:
    """Rebuild only the frozen S2B sham raster dispatch, without D outcomes."""
    s2c = Path(__file__).resolve().parent
    stage2 = s2c.parents[1]
    artifacts = s2c / "manifests"
    s2b_dir = stage2 / "agents/S2B_routing/pilot_d"
    s2b_d_path = s2b_dir / "d_manifest.json"
    s2b_sham_path = s2b_dir / "sham_manifest.json"
    expected_s2b_d_sha = "5be3405eadee9eedbc8baa65279aad6959eba1efb17fab3b3b18f094697066fd"
    expected_s2b_sham_sha = "21f3c4b1ebd8af79391fa175fea512e9e5e68fe4bd1887e626cd25968933aca0"

    require(file_sha(s2b_d_path) == expected_s2b_d_sha,
            "S2B D manifest SHA differs from the frozen v2 placement source")
    require(file_sha(s2b_sham_path) == expected_s2b_sham_sha,
            "S2B sham manifest SHA differs from the frozen placement source")
    for source_path, expected_sha in (
        (s2b_d_path, expected_s2b_d_sha),
        (s2b_sham_path, expected_s2b_sham_sha),
    ):
        sidecar = source_path.with_suffix(".sha256")
        require(sidecar.is_file() and sidecar.read_text().split()[0] == expected_sha,
                f"S2B source sidecar mismatch: {sidecar}")

    # Reuse S2B's CPU-only renderer parity verifier. It rebuilds from raw DEV
    # inputs and frozen masks/manifests; it does not read score/result tables.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(s2b_dir))
    import score_block_d as s2b_scorer  # noqa: PLC0415

    d_manifest, sham_manifest, fold_masks = s2b_scorer._read_frozen_manifests()
    items, _labels, _condition_meta, _metadata = s2b_scorer.h.build_data()
    expected = s2b_scorer._expected_sham_provenance(
        sham_manifest, fold_masks, d_manifest, items
    )
    require(
        len(expected["D_SHAM_KB"]) == len(expected["D_SHAM_INTERP"]) == 676,
        "frozen sham renderer did not reproduce exactly 676 views per arm",
    )

    local_main_path = artifacts / "d_fold_views.csv"
    with local_main_path.open(newline="") as handle:
        main_views = list(csv.DictReader(handle))
    main_selected = [
        row for row in main_views
        if row.get("used_for_outer_score_or_tau") == "True"
    ]
    require(len(main_selected) == 676,
            f"S2C main manifest has {len(main_selected)} selected views, expected 676")
    main_by_case: dict[tuple[str, str, str], list[dict]] = {}
    main_by_view = {}
    for row in main_selected:
        case = (row["held_base"], row["base"], row["condition"])
        key = (*case, int(row["view"]))
        require(key not in main_by_view, f"duplicate main-arm view {key}")
        main_by_view[key] = row
        main_by_case.setdefault(case, []).append(row)

    with np.load(artifacts / "d_fold_masks.npz", allow_pickle=False) as archive:
        folds = [str(value) for value in archive["folds"]]
        bases = [str(value) for value in archive["bases"]]
        conditions = [str(value) for value in archive["conditions"]]
        masks = np.asarray(archive["masks"], dtype=bool)
    require(masks.shape == (6, 144, 1440),
            f"unexpected D fold-mask shape {masks.shape}")
    fold_index = {fold: index for index, fold in enumerate(folds)}
    case_index = {
        (base, condition): index
        for index, (base, condition) in enumerate(zip(bases, conditions))
    }
    source_by_case = {
        (row["fold"], row["base"], row["condition"]): row
        for row in sham_manifest["rows"]
    }
    require(len(source_by_case) == 144,
            "frozen S2B sham source must contain 144 unique held conditions")

    sham_mask_keys: list[str] = []
    sham_masks: list[np.ndarray] = []
    sham_view_rows: list[dict] = []
    placement_rows: list[dict] = []
    pairable_count = 0
    main_rows_total = 0
    per_case_counts = []

    for case, source in source_by_case.items():
        held, base, condition = case
        main_case_rows = main_by_case.get(case, [])
        main_view_ids = sorted(int(row["view"]) for row in main_case_rows)
        require(
            len(main_view_ids) == len(set(main_view_ids))
            and len(main_view_ids) == int(source["main_raster_nonempty_view_count"]),
            f"main-arm count mismatch for {held}|{base}|{condition}: "
            f"{len(main_view_ids)}!={source['main_raster_nonempty_view_count']}",
        )
        main_rows_total += len(main_view_ids)
        fidx = fold_index[held]
        cidx = case_index[(base, condition)]
        main_mask = masks[fidx, cidx]
        placement = {
            **source,
            "fold_index": fidx,
            "primary_raster_nonempty_view_count": len(main_view_ids),
            "status": (
                "not_applicable_primary_has_no_raster_nonempty_view"
                if not main_view_ids
                else "pairable" if source.get("pairable") is True
                else "unpairable"
            ),
            "primary_mask_sha256": packed_mask_sha(main_mask),
            "primary_raster_nonempty_view_ids": main_view_ids,
        }
        placement_rows.append(placement)
        if source.get("pairable") is not True:
            continue

        pairable_count += 1
        shift = int(source["chosen_shift"])
        shifted_mask = s2b_scorer._translate_mask(main_mask, shift)
        shifted_sha = s2b_scorer.sha_mask(shifted_mask)
        require(
            shifted_sha == source["chosen_mask_sha256"],
            f"frozen chosen_mask_sha256 mismatch for {held}|{base}|{condition}",
        )
        official_views = sorted(
            source["view_key_manifest"], key=lambda row: int(row["view"])
        )
        expected_ids = sorted(int(row["view"]) for row in official_views)
        require(
            len(expected_ids) == len(main_view_ids)
            and int(source["main_raster_nonempty_view_count"]) == len(main_view_ids),
            f"sham/main per-condition raster count mismatch for "
            f"{held}|{base}|{condition}: sham={len(expected_ids)}, "
            f"main={len(main_view_ids)}",
        )
        expected_case_kb = {
            key: value for key, value in expected["D_SHAM_KB"].items()
            if key[:3] == case
        }
        expected_case_interp = {
            key: value for key, value in expected["D_SHAM_INTERP"].items()
            if key[:3] == case
        }
        require(
            {key[3] for key in expected_case_kb} == set(expected_ids)
            and {key[3] for key in expected_case_interp} == set(expected_ids),
            f"renderer produced the wrong sham view IDs for {held}|{base}|{condition}",
        )
        sham_mask_keys.append("|".join(case))
        sham_masks.append(np.asarray(shifted_mask, dtype=bool))
        for official_view in official_views:
            view = int(official_view["view"])
            key = (*case, view)
            provenance_kb = expected_case_kb[key]
            provenance_interp = expected_case_interp[key]
            require(
                provenance_kb["recipe_sha256"] == provenance_interp["recipe_sha256"],
                f"sham arm recipe SHA differs for {key}",
            )
            sham_view_rows.append({
                "held_base": held,
                "fold_index": fidx,
                "base": base,
                "condition": condition,
                "view": view,
                "view_start": int(official_view.get("view_start", view * 60)),
                "chosen_shift": shift,
                "chosen_mask_sha256": shifted_sha,
                "mask_points": int(shifted_mask.sum()),
                "original_image_bytes_sha256": provenance_kb["original_pixel_sha256"],
                "repair_image_bytes_sha256": provenance_interp["pixel_sha256"],
                "repair_recipe_sha256": provenance_interp["recipe_sha256"],
                "raster_changed_pixel_columns": official_view["pixel_columns"],
                "raster_patch_columns": official_view["patch_columns"],
                "D_SHAM_KB_key_token_ids_row_major_ex_cls": official_view["key_tokens"],
            })
        per_case_counts.append({
            "fold": held,
            "base": base,
            "condition": condition,
            "main_raster_nonempty_views": len(main_view_ids),
            "sham_raster_nonempty_views": len(expected_ids),
        })

    require(pairable_count == 114,
            f"frozen S2B pairable condition count is {pairable_count}, expected 114")
    require(main_rows_total == 676,
            f"main-arm selected view total is {main_rows_total}, expected 676")
    require(len(sham_view_rows) == 676,
            f"sham render produced {len(sham_view_rows)} views, expected 676")
    require(len(sham_mask_keys) == len(set(sham_mask_keys)) == 114
            and len(sham_masks) == 114,
            "frozen sham mask archive must contain 114 unique shifted masks")

    view_buffer = io.StringIO(newline="")
    fields = list(sham_view_rows[0])
    writer = csv.DictWriter(view_buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(sham_view_rows)
    view_bytes = view_buffer.getvalue().encode()
    placement_bytes = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        for row in placement_rows
    ).encode()
    mask_buffer = io.BytesIO()
    np.savez_compressed(
        mask_buffer,
        keys=np.asarray(sham_mask_keys, dtype=str),
        masks=np.stack(sham_masks),
    )
    mask_bytes = mask_buffer.getvalue()
    output_shas = {
        "d_sham_placements.jsonl": _sha_bytes(placement_bytes),
        "d_sham_masks.npz": _sha_bytes(mask_bytes),
        "d_sham_views.csv": _sha_bytes(view_bytes),
    }
    builder_sha = file_sha(Path(__file__))
    summary = {
        "status": "CONDITIONAL_PER_ARM_TRIGGER_ONLY",
        "official_source_manifest": s2b_sham_path.name,
        "official_source_manifest_sha256": expected_s2b_sham_sha,
        "official_d_manifest_sha256": expected_s2b_d_sha,
        "official_pairable_conditions": pairable_count,
        "official_raster_nonempty_view_rows_per_arm": len(sham_view_rows),
        "per_arm_forward_cap": 700,
        "combined_phase_forward_cap": 1400,
        "trigger_required_before_reservation": True,
        "trigger_rule": (
            "root approval binds the frozen decide output, both successful main-arm "
            "result SHAs, and every and only PENDING_CONDITIONAL_SHAM arm"
        ),
        "placement_rule": (
            "use only the independently frozen S2B chosen_shift and chosen_mask_sha256; "
            "translate each original fold mask without wrap and re-render with the "
            "same original-condition Own.fit"
        ),
        "renderer_verification": (
            "linear_interp; exact per-view pixel columns, patch columns, key tokens, "
            "original pixel SHA, repaired pixel SHA, and recipe SHA"
        ),
        "per_condition_count_verification": per_case_counts,
        "n_held_conditions": len(placement_rows),
        "n_conditions_with_primary_raster_views": sum(
            row["primary_raster_nonempty_view_count"] > 0
            for row in placement_rows
        ),
        "n_not_applicable_conditions": sum(
            row["status"] == "not_applicable_primary_has_no_raster_nonempty_view"
            for row in placement_rows
        ),
        "raster_paired_candidate_conditions": pairable_count,
        "raster_unpaired_conditions": len(placement_rows) - pairable_count,
        "raster_nonempty_view_rows": len(sham_view_rows),
        "D_SHAM_INTERP_exact_unique_forwards_if_executed": len(sham_view_rows),
        "D_SHAM_KB_exact_unique_forwards_if_executed": len(sham_view_rows),
        "both_arms_exact_unique_forwards_if_both_are_required": 2 * len(sham_view_rows),
        "D_sham_forward_cap": 1400,
        "D_main_outcomes_accessed_during_manifest_build": False,
        "builder_script_sha256": builder_sha,
        "outputs": output_shas,
    }
    summary_bytes = (
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    ).encode()
    summary_sha = _sha_bytes(summary_bytes)

    d_summary_path = artifacts / "d_manifest.json"
    d_summary = json.loads(d_summary_path.read_text())
    d_summary["builder_script_sha256"] = builder_sha
    d_summary.setdefault("counts", {})["D_sham_status"] = summary["status"]
    d_summary["counts"].pop("D_sham_geometry_match_offset_count_not_raster_verified", None)
    d_summary["sham"] = summary
    d_summary.setdefault("outputs", {}).update({
        **output_shas,
        "d_sham_summary.json": summary_sha,
    })
    d_summary_bytes = (
        json.dumps(d_summary, indent=2, sort_keys=True) + "\n"
    ).encode()
    d_summary_sha = _sha_bytes(d_summary_bytes)

    counts_path = artifacts / "pilot_forward_counts.json"
    counts = json.loads(counts_path.read_text())
    counts["builder_script_sha256"] = builder_sha
    counts.setdefault("D_main", {})["manifest_sha256"] = d_summary_sha
    counts.setdefault("D_sham", {}).update({
        "manifest_sha256": expected_s2b_sham_sha,
        "pairable_conditions": pairable_count,
        "exact_unique_forwards_per_arm": len(sham_view_rows),
        "per_arm_cap": 700,
        "phase_cap": 1400,
        "trigger_required_before_reservation": True,
        "views_manifest_sha256": output_shas["d_sham_views.csv"],
        "masks_archive_sha256": output_shas["d_sham_masks.npz"],
        "placements_manifest_sha256": output_shas["d_sham_placements.jsonl"],
        "summary_sha256": summary_sha,
    })
    cross_block = counts.setdefault("cross_block", {})
    cross_block.update({
        "D_sham_status": summary["status"],
        "D_sham_manifest_sha256": expected_s2b_sham_sha,
        "D_sham_pairable_conditions": pairable_count,
        "D_sham_pairable_views_per_arm": len(sham_view_rows),
        "D_sham_views_manifest_sha256": output_shas["d_sham_views.csv"],
        "D_sham_masks_archive_sha256": output_shas["d_sham_masks.npz"],
        "D_sham_placements_manifest_sha256": output_shas["d_sham_placements.jsonl"],
        "D_sham_summary_sha256": summary_sha,
        "s2b_d_manifest_sha256": expected_s2b_d_sha,
    })
    counts_bytes = (json.dumps(counts, indent=2, sort_keys=True) + "\n").encode()

    # All source, SHA, per-condition, and aggregate checks precede any writes.
    staged = {
        artifacts / "d_sham_views.csv": view_bytes,
        artifacts / "d_sham_masks.npz": mask_bytes,
        artifacts / "d_sham_placements.jsonl": placement_bytes,
        artifacts / "d_sham_summary.json": summary_bytes,
        d_summary_path: d_summary_bytes,
        counts_path: counts_bytes,
    }
    for path, data in staged.items():
        temp = path.with_name(path.name + f".tmp-{os.getpid()}")
        temp.write_bytes(data)
        os.replace(temp, path)

    return {
        "status": "passed",
        "pairable_conditions": pairable_count,
        "main_views": main_rows_total,
        "sham_views_per_arm": len(sham_view_rows),
        "all_per_condition_counts_match": True,
        "source_s2b_sham_sha256": expected_s2b_sham_sha,
        "artifacts_sha256": output_shas,
        "d_manifest_sha256": d_summary_sha,
        "pilot_forward_counts_sha256": _sha_bytes(counts_bytes),
        "D_main_outcomes_accessed": False,
        "encode_or_gpu_calls": 0,
    }


def json_sha(value: object) -> str:
    data = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(data).hexdigest()


def partner(cond: str) -> str:
    parts = cond.split("|")
    if parts[0] != "S":
        raise ValueError(f"c-tilde partner is defined only for S conditions: {cond}")
    return "N0"


def token_ids(columns: list[int] | np.ndarray) -> list[int]:
    return [
        row * 15 + int(col)
        for row in range(15)
        for col in sorted(set(map(int, columns)))
    ]


def render_series(pl, raw: np.ndarray, own, core) -> np.ndarray:
    normalized = own.apply(raw, own.fit(raw))
    return np.stack(
        [
            pl.draw(normalized[int(start):int(start) + core.WIN], int(start))
            for start in core.STARTS60
        ]
    )


def render_series_fixed_fit(pl, raw: np.ndarray, own, own_fit: dict, core) -> np.ndarray:
    normalized = own.apply(raw, own_fit)
    return np.stack(
        [
            pl.draw(normalized[int(start):int(start) + core.WIN], int(start))
            for start in core.STARTS60
        ]
    )


def interpolate_strong_span(raw: np.ndarray, start: int, end: int) -> np.ndarray:
    """Apply the preregistered [start,end) interpolation using both endpoints."""
    source = np.asarray(raw, dtype=np.float64)
    if source.ndim != 1 or start < 1 or end >= len(source) or start >= end:
        raise ValueError(f"invalid interpolation span [{start},{end})")
    result = source.copy()
    times = np.arange(start, end, dtype=np.float64)
    result[start:end] = source[start - 1] + (
        (source[end] - source[start - 1])
        * (times - start + 1.0)
        / (end - start + 1.0)
    )
    return result


def fit_sha(own_fit: dict, array_sha_fn) -> str:
    line = np.asarray(own_fit["line"], dtype="<f8")
    payload = {
        "const": bool(own_fit.get("const", False)),
        "line_sha256": array_sha_fn(line),
        "lo": None if own_fit.get("lo") is None else float(own_fit["lo"]),
        "hi": None if own_fit.get("hi") is None else float(own_fit["hi"]),
        "fallback": own_fit.get("fallback"),
    }
    return json_sha(payload)


def _forward_key(image_sha: str, intervention: dict | None) -> str:
    return json_sha(
        {
            "image_bytes_sha256": image_sha,
            "intervention": intervention,
            "readout_layer": 12,
        }
    )


def _translated_columns(columns: list[int], offset: int) -> list[int]:
    return [int(column) + offset for column in columns]


def _disp_candidates(columns: list[int]) -> list[int]:
    if not columns:
        return []
    shape = sorted(set(map(int, columns)))
    low, high = shape[0], shape[-1]
    valid = []
    for offset in range(-low, 15 - high):
        if offset == 0:
            continue
        shifted = _translated_columns(shape, offset)
        if any(abs(left - right) <= 1 for left in shape for right in shifted):
            continue
        valid.append(offset)
    return valid


def _translate_mask(mask: np.ndarray, offset: int) -> np.ndarray | None:
    indices = np.flatnonzero(mask)
    if not len(indices):
        return None
    shifted = indices + int(offset)
    if shifted.min() < 0 or shifted.max() >= len(mask):
        return None
    out = np.zeros_like(mask, dtype=bool)
    out[shifted] = True
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--i96-code", type=Path, required=True)
    parser.add_argument("--p1-run", type=Path, required=True)
    parser.add_argument("--i1-dir", type=Path, required=True)
    parser.add_argument("--verified-raw", type=Path, required=True)
    parser.add_argument("--fold-mask-npz", type=Path, required=True)
    parser.add_argument("--fold-mask-source", type=Path, required=True)
    parser.add_argument("--prereg", type=Path, required=True)
    parser.add_argument("--s2b-d-manifest", type=Path, required=True)
    parser.add_argument("--s2b-sham-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    s2b_d_manifest = json.loads(args.s2b_d_manifest.read_text())
    s2b_sham_manifest = json.loads(args.s2b_sham_manifest.read_text())
    require(
        s2b_d_manifest.get("status") == "CPU_ONLY_FROZEN_BEFORE_D_OUTCOME_ACCESS"
        and s2b_sham_manifest.get("status") == "BLIND_FROZEN_BEFORE_D_OUTCOME_ACCESS",
        "S2B D/sham manifests are not marked pre-outcome frozen",
    )
    official_sham_rows = s2b_sham_manifest.get("rows", [])
    official_sham_pairable = [
        row for row in official_sham_rows if row.get("pairable") is True
    ]
    official_sham_view_rows = sum(
        len(row.get("view_key_manifest", []))
        for row in official_sham_pairable
    )
    require(
        len(official_sham_rows) == 144
        and len(official_sham_pairable) == 114
        and official_sham_view_rows == 676,
        "S2B sham pairability/views differ from frozen §8.4",
    )
    i96_code = args.i96_code.resolve()
    sys.path[:0] = [str(i96_code), str(i96_code / "vendor_i94")]

    import i96_core as core  # noqa: PLC0415
    import i94_fixture as fx  # noqa: PLC0415
    import i94_pipeline as pl  # noqa: PLC0415
    from stageA_run import STRONG  # noqa: PLC0415
    from s2_fork_encoder import (  # noqa: PLC0415
        raster_diff_footprint,
        repair_render,
    )

    fold_source = json.loads(args.fold_mask_source.read_text())
    require(
        file_sha(args.fold_mask_npz) == fold_source["npz_sha256"],
        "fold-mask NPZ SHA does not match its source manifest",
    )
    with np.load(args.fold_mask_npz, allow_pickle=False) as archive:
        folds = [str(value) for value in archive["folds"]]
        mask_bases = [str(value) for value in archive["bases"]]
        mask_conditions = [str(value) for value in archive["conditions"]]
        fold_masks = np.asarray(archive["masks"], dtype=bool)
        gate_segments = np.asarray(archive["gate_segments"], dtype=bool)
    condition_keys = list(zip(mask_bases, mask_conditions))
    require(fold_masks.shape == (6, 144, core.T), f"unexpected D mask shape {fold_masks.shape}")
    require(gate_segments.shape == fold_masks.shape, "gate-segment array shape mismatch")
    require(len(folds) == 6 and len(set(condition_keys)) == 144, "fold/condition keys invalid")

    p1_plan = json.loads((args.p1_run / "plan.json").read_text())
    p1_manifest = json.loads((args.p1_run / "cache_manifest.json").read_text())
    p1_cases = {(row["base"], row["cond"]): row for row in p1_plan["cases"]}
    p1_entries = {(row["base"], row["cond"]): row for row in p1_manifest["entries"]}
    i1_rows = [
        json.loads(line)
        for line in (args.i1_dir / "ledger.jsonl").read_text().splitlines()
        if line.strip()
    ]
    i1_entries = {row["key"]: row for row in i1_rows if row.get("key") != "smoke"}
    raw_expected = {}
    with args.verified_raw.open(newline="") as handle:
        for row in csv.DictReader(handle):
            raw_expected[row["key"]] = row["raw_sha256"]
    require(len(p1_cases) == len(p1_entries) == len(raw_expected) == 144, "DEV input manifest count mismatch")

    fixtures = {base.name: base for base in fx.bases("DEV", n_per_gen=2)}
    require(sorted(fixtures) == sorted(set(mask_bases)), "fixture bases differ from D masks")
    raw_cases = {
        base: fx.conditions(fixtures[base], fx.WEAK_CORE, STRONG, fx.POS_CORE)
        for base in fixtures
    }
    condition_keys = sorted(
        tuple(raw_expected_key.split("|", 1)) for raw_expected_key in raw_expected
    )
    require(
        set(condition_keys) == set(zip(mask_bases, mask_conditions))
        and all(cond in raw_cases[base] for base, cond in condition_keys),
        "raw and D mask conditions differ or fixture condition is absent",
    )

    # Materialize and verify exact original/c-tilde renders once per condition.
    original_images: dict[tuple[str, str], np.ndarray] = {}
    original_raw: dict[tuple[str, str], np.ndarray] = {}
    original_fit: dict[tuple[str, str], dict] = {}
    ctilde_images: dict[tuple[str, str], np.ndarray] = {}
    ctilde_raw: dict[tuple[str, str], np.ndarray] = {}
    ctilde_pixel_sha: dict[tuple[str, str], str] = {}
    raw_sha_exact = 0
    original_render_exact = 0
    ctilde_render_exact = 0
    for base, cond in sorted(condition_keys):
        key = (base, cond)
        item = raw_cases[base][cond]
        raw = np.asarray(item["x"], dtype=np.float64)
        expected_raw = raw_expected[f"{base}|{cond}"]
        plan_case = p1_cases[key]
        p1_entry = p1_entries[key]
        actual_raw = raw_sha(raw)
        require(
            actual_raw == expected_raw == plan_case["raw_sha256"] == p1_entry["raw_sha256"],
            f"raw byte SHA mismatch for {base}|{cond}",
        )
        raw_sha_exact += 1
        own = pl.Own()
        own_fit = own.fit(raw)
        normalized = own.apply(raw, own_fit)
        images = np.stack(
            [
                pl.draw(normalized[int(start):int(start) + core.WIN], int(start))
                for start in core.STARTS60
            ]
        )
        image_sha = array_sha(images)
        require(
            image_sha == p1_entry["global_render_sha256"],
            f"P1 original render SHA mismatch for {base}|{cond}",
        )
        original_render_exact += 1
        original_images[key] = images
        original_raw[key] = raw
        original_fit[key] = own_fit

        if cond.startswith("S|"):
            partner_cond = partner(cond)
            partner_series = np.asarray(raw_cases[base][partner_cond]["x"], dtype=np.float64)
            partner_series_sha = raw_sha(partner_series)
            require(
                partner_series_sha
                == p1_cases[(base, partner_cond)]["raw_sha256"]
                == p1_entries[(base, partner_cond)]["raw_sha256"],
                f"S/N0 partner raw SHA mismatch for {base}|{cond}",
            )
            c_tilde = own.apply(partner_series, own_fit)
            images_tilde = np.stack(
                [
                    pl.draw(
                        c_tilde[int(start):int(start) + core.WIN],
                        int(start),
                    )
                    for start in core.STARTS60
                ]
            )
            ledger_key = f"{base}|{cond}"
            require(ledger_key in i1_entries, f"missing I1 ledger row {ledger_key}")
            ctilde_sha = array_sha(images_tilde)
            require(
                ctilde_sha == i1_entries[ledger_key]["render_sha256"],
                f"I1 c-tilde render SHA mismatch for {ledger_key}",
            )
            ctilde_render_exact += 1
            ctilde_images[key] = images_tilde
            ctilde_raw[key] = partner_series
            ctilde_pixel_sha[key] = ctilde_sha

    require(raw_sha_exact == 144, f"raw verification count {raw_sha_exact}/144")
    require(original_render_exact == 144, f"original render verification count {original_render_exact}/144")
    require(ctilde_render_exact == 36, f"S c-tilde verification count {ctilde_render_exact}/36")

    # M: exact raster K, bitwise-equal patch set O, and deterministic displaced sham.
    m_conditions = sorted(
        key for key in condition_keys
        if key[1].startswith("S|")
        and key[1].split("|")[1] in {"SPIKE4_a5", "SHIFT128_a3"}
    )
    require(len(m_conditions) == 36, f"M requires 36 S conditions, found {len(m_conditions)}")
    rng = np.random.default_rng(20261204)
    m_records: list[dict] = []
    m_forward_keys: dict[str, set[str]] = {
        "KB_ALL": set(),
        "KB_CLSOPEN": set(),
        "KB_EARLY": set(),
        "KB_LATE": set(),
        "DISP": set(),
        "INTERP": set(),
        "ID3": set(),
    }
    m_forward_rows: dict[str, list[dict]] = {arm: [] for arm in m_forward_keys}
    interp_forward_keys: set[str] = set()
    interp_forward_rows: list[dict] = []
    interp_view_records: list[dict] = []
    interp_raw_c: list[np.ndarray] = []
    interp_raw_ct: list[np.ndarray] = []
    k_nonempty_pairs = 0
    shift_pairs = 0
    disp_placed_pairs = 0
    disp_unplaced_pairs = 0
    m_k_array = np.zeros((36, len(core.STARTS60), 225), dtype=bool)
    m_o_equal_array = np.zeros_like(m_k_array)
    m_o_outside_k_array = np.zeros_like(m_k_array)
    m_interp_k_array = np.zeros((36, len(core.STARTS60), 225), dtype=bool)
    m_interp_o_array = np.zeros_like(m_k_array)
    m_disp_array = np.zeros((36, len(core.STARTS60), 15), dtype=bool)
    m_cond_order: list[str] = []

    key_interventions = {
        "KB_ALL": {"mode": "key_block", "layers": list(range(1, 13)), "cls_mode": "both"},
        "KB_CLSOPEN": {"mode": "key_block", "layers": list(range(1, 13)), "cls_mode": "none"},
        "KB_EARLY": {"mode": "key_block", "layers": list(range(1, 7)), "cls_mode": "both"},
        "KB_LATE": {"mode": "key_block", "layers": list(range(7, 13)), "cls_mode": "both"},
    }
    disp_intervention = {
        "mode": "key_block",
        "layers": list(range(1, 13)),
        "cls_mode": "both",
    }
    all_starts = [int(value) for value in core.STARTS60]
    for mci, (base, cond) in enumerate(m_conditions):
        key = (base, cond)
        m_cond_order.append(f"{base}|{cond}")
        c_images = original_images[key]
        ct_images = ctilde_images[key]
        raw = original_raw[key]
        other_raw = ctilde_raw[key]
        fit = original_fit[key]
        item = raw_cases[base][cond]
        strong_spans = [
            (int(event["start"]), int(event["end"]))
            for event in item["labels"]["events"]
            if event.get("cls") == "strong"
        ]
        require(
            len(strong_spans) == 1,
            f"INTERP requires exactly one strong span for {base}|{cond}",
        )
        interp_start, interp_end = strong_spans[0]
        c_interp_raw = interpolate_strong_span(raw, interp_start, interp_end)
        ct_interp_raw = interpolate_strong_span(other_raw, interp_start, interp_end)
        c_interp_images = render_series_fixed_fit(
            pl, c_interp_raw, own, fit, core
        )
        ct_interp_images = render_series_fixed_fit(
            pl, ct_interp_raw, own, fit, core
        )
        interp_raw_c.append(c_interp_raw)
        interp_raw_ct.append(ct_interp_raw)
        c_raw_sha = raw_sha(c_interp_raw)
        ct_raw_sha = raw_sha(ct_interp_raw)
        interp_recipe_sha = json_sha(
            {
                "mode": "linear_interp",
                "source": "frozen §8.2",
                "span_start_inclusive": interp_start,
                "span_end_exclusive": interp_end,
                "formula": (
                    "x[start-1] + (x[end]-x[start-1]) * "
                    "(t-start+1)/(end-start+1)"
                ),
                "c_own_fit_sha256": fit_sha(fit, array_sha),
                "ctilde_uses_same_c_own_fit": True,
            }
        )
        for view, start in enumerate(all_starts):
            c_image = c_images[view]
            ct_image = ct_images[view]
            c_interp_image = c_interp_images[view]
            ct_interp_image = ct_interp_images[view]
            diff_fp = raster_diff_footprint(c_image, ct_image)
            k_cols = sorted(map(int, diff_fp.patch_columns))
            k_tokens = token_ids(k_cols)
            o_ids = []
            excluded_ids = []
            for row in range(15):
                for col in range(15):
                    patch_id = row * 15 + col
                    c_patch = c_image[row * 16:(row + 1) * 16, col * 16:(col + 1) * 16, ...]
                    ct_patch = ct_image[row * 16:(row + 1) * 16, col * 16:(col + 1) * 16, ...]
                    if np.array_equal(c_patch, ct_patch):
                        o_ids.append(patch_id)
                    else:
                        excluded_ids.append(patch_id)
            k_mask = np.zeros(225, dtype=bool)
            k_mask[k_tokens] = True
            o_mask = np.zeros(225, dtype=bool)
            o_mask[o_ids] = True
            m_k_array[mci, view] = k_mask
            outside_k_ids = sorted(set(o_ids) - set(k_tokens))
            o_outside_k_mask = np.zeros(225, dtype=bool)
            o_outside_k_mask[outside_k_ids] = True
            m_o_equal_array[mci, view] = o_mask
            m_o_outside_k_array[mci, view] = o_outside_k_mask

            interp_fp = raster_diff_footprint(c_image, c_interp_image)
            interp_k_cols = sorted(map(int, interp_fp.patch_columns))
            interp_k_ids = token_ids(interp_k_cols)
            interp_k_mask = np.zeros(225, dtype=bool)
            interp_k_mask[interp_k_ids] = True
            interp_o_ids = []
            for patch_row in range(15):
                for patch_col in range(15):
                    patch_id = patch_row * 15 + patch_col
                    c_patch = c_interp_image[
                        patch_row * 16:(patch_row + 1) * 16,
                        patch_col * 16:(patch_col + 1) * 16,
                        ...,
                    ]
                    ct_patch = ct_interp_image[
                        patch_row * 16:(patch_row + 1) * 16,
                        patch_col * 16:(patch_col + 1) * 16,
                        ...,
                    ]
                    if np.array_equal(c_patch, ct_patch):
                        interp_o_ids.append(patch_id)
            interp_o_mask = np.zeros(225, dtype=bool)
            interp_o_mask[interp_o_ids] = True
            m_interp_k_array[mci, view] = interp_k_mask
            m_interp_o_array[mci, view] = interp_o_mask
            original_o_ids = set(o_ids)
            interpolated_o_ids = set(interp_o_ids)
            c_interp_sha = array_sha(c_interp_image)
            ct_interp_sha = array_sha(ct_interp_image)
            interp_row = {
                "base": base,
                "condition": cond,
                "view": view,
                "view_start": start,
                "strong_span_start": interp_start,
                "strong_span_end_exclusive": interp_end,
                "c_interp_raw_sha256": c_raw_sha,
                "ctilde_interp_raw_sha256": ct_raw_sha,
                "c_original_image_sha256": array_sha(c_image),
                "c_interp_image_sha256": c_interp_sha,
                "ctilde_original_image_sha256": array_sha(ct_image),
                "ctilde_interp_image_sha256": ct_interp_sha,
                "c_original_vs_interp_changed_pixel_columns": (
                    interp_fp.pixel_columns.tolist()
                ),
                "c_original_vs_interp_changed_patch_columns": interp_k_cols,
                "raster_nonempty": bool(interp_fp.pixel_columns.size),
                "O_interp_patch_ids_bitwise_equal": interp_o_ids,
                "O_original_patch_ids_bitwise_equal": o_ids,
                "O_interp_added_vs_original": sorted(
                    interpolated_o_ids - original_o_ids
                ),
                "O_interp_removed_vs_original": sorted(
                    original_o_ids - interpolated_o_ids
                ),
                "O_interp_outside_K_patch_ids": sorted(
                    interpolated_o_ids - set(interp_k_ids)
                ),
                "recipe_sha256": interp_recipe_sha,
            }
            interp_view_records.append(interp_row)
            if interp_fp.pixel_columns.size:
                for side, image, digest in (
                    ("c_interp", c_interp_image, c_interp_sha),
                    ("ctilde_interp", ct_interp_image, ct_interp_sha),
                ):
                    row = {
                        "arm": "INTERP",
                        "base": base,
                        "condition": cond,
                        "view": view,
                        "side": side,
                        "image_bytes_sha256": digest,
                        "intervention_sha256": json_sha(None),
                        "recipe_sha256": interp_recipe_sha,
                    }
                    interp_forward_rows.append(row)
                    interp_forward_keys.add(_forward_key(digest, None))
            require(
                len(o_ids) + len(excluded_ids) == 225,
                f"O/excluded partition invalid for {base}|{cond}|view={view}",
            )
            if k_cols:
                k_nonempty_pairs += 1
                for arm, intervention in key_interventions.items():
                    spec = {**intervention, "key_tokens": k_tokens}
                    for side, image in (("c", c_image), ("ctilde", ct_image)):
                        digest = array_sha(image)
                        row = {
                            "arm": arm,
                            "base": base,
                            "condition": cond,
                            "view": view,
                            "side": side,
                            "image_bytes_sha256": digest,
                            "intervention_sha256": json_sha(spec),
                        }
                        m_forward_rows[arm].append(row)
                        m_forward_keys[arm].add(_forward_key(digest, spec))

                valid_offsets = _disp_candidates(k_cols)
                selected_offset = (
                    int(valid_offsets[int(rng.integers(0, len(valid_offsets)))])
                    if valid_offsets
                    else None
                )
                if selected_offset is None:
                    disp_unplaced_pairs += 1
                    disp_cols = []
                    disp_status = "no_nonadjacent_equal-width_translation"
                else:
                    disp_placed_pairs += 1
                    disp_cols = _translated_columns(k_cols, selected_offset)
                    m_disp_array[mci, view, disp_cols] = True
                    disp_status = "placed"
                    disp_spec = {
                        **disp_intervention,
                        "key_tokens": token_ids(disp_cols),
                    }
                    for side, image in (("c", c_image), ("ctilde", ct_image)):
                        digest = array_sha(image)
                        row = {
                            "arm": "DISP",
                            "base": base,
                            "condition": cond,
                            "view": view,
                            "side": side,
                            "image_bytes_sha256": digest,
                            "intervention_sha256": json_sha(disp_spec),
                        }
                        m_forward_rows["DISP"].append(row)
                        m_forward_keys["DISP"].add(_forward_key(digest, disp_spec))
            else:
                valid_offsets = []
                selected_offset = None
                disp_cols = []
                disp_status = "empty_K_view"

            if cond.startswith("S|SHIFT128_a3|"):
                shift_pairs += int(bool(k_cols))
                if k_cols:
                    id3_spec = {
                        "mode": "identity",
                        "layers": [10, 11, 12],
                        "include_cls": True,
                    }
                    for side, image in (("c", c_image), ("ctilde", ct_image)):
                        digest = array_sha(image)
                        row = {
                            "arm": "ID3",
                            "base": base,
                            "condition": cond,
                            "view": view,
                            "side": side,
                            "image_bytes_sha256": digest,
                            "intervention_sha256": json_sha(id3_spec),
                        }
                        m_forward_rows["ID3"].append(row)
                        m_forward_keys["ID3"].add(_forward_key(digest, id3_spec))

            m_records.append(
                {
                    "base": base,
                    "condition": cond,
                    "view": view,
                    "view_start": start,
                    "strong_span_start": interp_start,
                    "strong_span_end_exclusive": interp_end,
                    "c_render_sha256": array_sha(c_image),
                    "ctilde_render_sha256": array_sha(ct_image),
                    "c_vs_ctilde_changed_pixel_columns": diff_fp.pixel_columns.tolist(),
                    "K_patch_columns": k_cols,
                    "K_token_ids_row_major_ex_cls": k_tokens,
                    "O_patch_ids_bitwise_equal": o_ids,
                    "O_patch_ids_bitwise_equal_outside_K": outside_k_ids,
                    "O_equal_patch_ids_inside_K_excluded_from_outside_token_analysis": sorted(
                        set(o_ids) & set(k_tokens)
                    ),
                    "O_excluded_patch_ids_not_bitwise_equal": excluded_ids,
                    "O_verified_partition_size": len(o_ids) + len(excluded_ids),
                    "disp_valid_offsets": valid_offsets,
                    "disp_selected_offset": selected_offset,
                    "DISP_patch_columns": disp_cols,
                    "DISP_token_ids_row_major_ex_cls": token_ids(disp_cols),
                    "DISP_status": disp_status,
                    "INTERP_status": (
                        "raster_nonempty" if interp_fp.pixel_columns.size
                        else "raster_empty"
                    ),
                    "INTERP_raster_nonempty": bool(interp_fp.pixel_columns.size),
                    "INTERP_c_interp_image_sha256": c_interp_sha,
                    "INTERP_ctilde_interp_image_sha256": ct_interp_sha,
                    "INTERP_recipe_sha256": interp_recipe_sha,
                    "INTERP_O_equal_patch_ids": interp_o_ids,
                    "INTERP_O_added_vs_original": interp_row[
                        "O_interp_added_vs_original"
                    ],
                    "INTERP_O_removed_vs_original": interp_row[
                        "O_interp_removed_vs_original"
                    ],
                }
            )

    m_view_path = args.out_dir / "m_view_manifest.jsonl"
    with m_view_path.open("w") as handle:
        for row in m_records:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    npz_m_path = args.out_dir / "m_token_masks.npz"
    np.savez_compressed(
        npz_m_path,
        conditions=np.asarray(m_cond_order),
        views=np.arange(len(core.STARTS60), dtype=np.int16),
        K=m_k_array,
        O_bitwise_equal=m_o_equal_array,
        O_outside_K=m_o_outside_k_array,
        K_INTERP=m_interp_k_array,
        O_INTERP_bitwise_equal=m_interp_o_array,
        DISP=m_disp_array,
    )
    interp_views_path = args.out_dir / "m_interp_view_manifest.jsonl"
    with interp_views_path.open("w") as handle:
        for row in interp_view_records:
            handle.write(
                json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            )
    interp_sequences_path = args.out_dir / "m_interp_sequences.npz"
    np.savez_compressed(
        interp_sequences_path,
        conditions=np.asarray(m_cond_order),
        strong_spans=np.asarray(
            [
                [
                    int(next(
                        row["strong_span_start"]
                        for row in interp_view_records
                        if row["base"] + "|" + row["condition"] == condition
                        and row["view"] == 0
                    )),
                    int(next(
                        row["strong_span_end_exclusive"]
                        for row in interp_view_records
                        if row["base"] + "|" + row["condition"] == condition
                        and row["view"] == 0
                    )),
                ]
                for condition in m_cond_order
            ],
            dtype=np.int16,
        ),
        c_interp_raw=np.stack(interp_raw_c).astype(np.float64),
        ctilde_interp_raw=np.stack(interp_raw_ct).astype(np.float64),
    )
    m_forward_summary = {
        arm: {
            "paired_input_rows_before_exact_cache_dedupe": len(m_forward_rows[arm]),
            "exact_unique_forwards_by_image_bytes_plus_intervention": len(m_forward_keys[arm]),
            "c_or_repaired_c_input_rows": sum(row["side"] == "c" for row in m_forward_rows[arm]),
            "ctilde_or_repaired_ctilde_input_rows": sum(row["side"] == "ctilde" for row in m_forward_rows[arm]),
        }
        for arm in m_forward_rows
    }
    interp_forwards = len(interp_forward_keys)
    known_arms_forwards = sum(
        len(m_forward_keys[arm])
        for arm in ("KB_ALL", "KB_CLSOPEN", "KB_EARLY", "KB_LATE", "DISP", "ID3")
    )
    interp_dropped_for_cap = (
        known_arms_forwards + interp_forwards > 2450
    )
    m_forward_summary["INTERP"] = {
        "status": "removed_M_cap" if interp_dropped_for_cap else "manifested",
        "paired_input_rows_before_exact_cache_dedupe": len(interp_forward_rows),
        "exact_unique_forwards_by_image_bytes_plus_intervention": interp_forwards,
        "scheduled_forwards": 0 if interp_dropped_for_cap else interp_forwards,
        "removed_by_7_6_cap_rule": interp_dropped_for_cap,
        "view_manifest_rows": len(interp_view_records),
        "raster_nonempty_views": sum(
            bool(row["raster_nonempty"]) for row in interp_view_records
        ),
        "distinct_condition_view_pairs": sum(
            bool(row["raster_nonempty"]) for row in interp_view_records
        ),
    }
    m_forward_summary["counts"] = {
        "all_S_K_nonempty_condition_views": k_nonempty_pairs,
        "SHIFT128_K_nonempty_condition_views_ID3": shift_pairs,
        "DISP_placed_pairs": disp_placed_pairs,
        "DISP_unplaced_pairs": disp_unplaced_pairs,
        "INTERP_status": m_forward_summary["INTERP"]["status"],
        "INTERP_forward_count": interp_forwards,
        "INTERP_scheduled_forward_count": m_forward_summary["INTERP"][
            "scheduled_forwards"
        ],
        "known_arms_exact_unique_forwards": known_arms_forwards,
        "M_forward_upper_cap": 2450,
        "draft_budget_formula_for_six_183_pairs_plus_ID3": 6 * 183 * 2 + 109 * 2,
    }
    m_forward_summary["known_arms_raw_input_rows"] = sum(
        m_forward_summary[arm]["paired_input_rows_before_exact_cache_dedupe"]
        for arm in ("KB_ALL", "KB_CLSOPEN", "KB_EARLY", "KB_LATE", "DISP", "ID3")
    )
    m_forward_summary["known_arms_exact_unique_forwards"] = sum(
        m_forward_summary[arm]["exact_unique_forwards_by_image_bytes_plus_intervention"]
        for arm in ("KB_ALL", "KB_CLSOPEN", "KB_EARLY", "KB_LATE", "DISP", "ID3")
    )
    m_forward_summary["M_scheduled_exact_unique_forwards"] = (
        m_forward_summary["known_arms_exact_unique_forwards"]
        + m_forward_summary["INTERP"]["scheduled_forwards"]
    )
    m_forward_summary["counts"]["M_scheduled_exact_unique_forwards"] = (
        m_forward_summary["M_scheduled_exact_unique_forwards"]
    )
    (args.out_dir / "m_forward_counts.json").write_text(
        json.dumps(m_forward_summary, indent=2, sort_keys=True) + "\n"
    )
    m_manifest = {
        "format_version": 1,
        "block": "M",
        "status": "CPU_manifest_only_no_encode",
        "builder_script_sha256": file_sha(Path(__file__)),
        "conditions": [f"{base}|{cond}" for base, cond in m_conditions],
        "n_conditions": len(m_conditions),
        "views_per_condition": len(core.STARTS60),
        "n_view_rows": len(m_records),
        "raster_K_definition": "exact c versus I1 c-tilde changed pixel columns in the same view; map pixel column // 16 to patch column; expand each selected patch column across all 15 patch rows",
        "O_definition": "list all patches whose c and I1 c-tilde 16x16 pixels compare bitwise equal; separately list equal patches inside the column-expanded K (excluded from outside-K token analysis) and non-equal patches",
        "DISP_definition": "translate the complete unique K patch-column set without wrap; preserve count, gaps, and span width; require every displaced column to be at least two columns from every K column; one NumPy Generator seed 20261204, sorted condition/view order",
        "ID3_definition": "SHIFT128_a3 S conditions only; K-nonempty views; identity layers 10-12, include_cls=True, paired c/c-tilde",
        "INTERP_definition": (
            "§8.2 strong span [start,end), explicit "
            "endpoint interpolation; c and ctilde use c Own.fit; select the "
            "same views where c_interp versus c has raster pixel differences"
        ),
        "INTERP_status": m_forward_summary["INTERP"]["status"],
        "INTERP_exact_unique_forwards": interp_forwards,
        "INTERP_scheduled_forwards": m_forward_summary["INTERP"][
            "scheduled_forwards"
        ],
        "counts": m_forward_summary["counts"],
        "forward_counts": {
            **{arm: m_forward_summary[arm] for arm in m_forward_rows},
            "INTERP": m_forward_summary["INTERP"],
        },
        "verified_raw_h1_and_p1_exact": raw_sha_exact,
        "verified_p1_original_render_exact": original_render_exact,
        "verified_i1_ctilde_render_exact": ctilde_render_exact,
        "renderer": {
            "numpy": np.__version__,
            "i96_core_sha256": file_sha(i96_code / "i96_core.py"),
            "i94_pipeline_sha256": file_sha(i96_code / "vendor_i94" / "i94_pipeline.py"),
            "i94_fixture_sha256": file_sha(i96_code / "vendor_i94" / "i94_fixture.py"),
        },
        "input_artifacts": {
            "verified_raw_inputs_sha256": file_sha(args.verified_raw),
            "p1_plan_sha256": file_sha(args.p1_run / "plan.json"),
            "p1_cache_manifest_sha256": file_sha(args.p1_run / "cache_manifest.json"),
            "i1_ledger_sha256": file_sha(args.i1_dir / "ledger.jsonl"),
            "d_fold_masks_sha256": file_sha(args.fold_mask_npz),
            "d_fold_masks_source_sha256": file_sha(args.fold_mask_source),
        },
        "outputs": {
            "m_view_manifest.jsonl": file_sha(m_view_path),
            "m_token_masks.npz": file_sha(npz_m_path),
            "m_interp_view_manifest.jsonl": file_sha(interp_views_path),
            "m_interp_sequences.npz": file_sha(interp_sequences_path),
            "m_forward_counts.json": file_sha(args.out_dir / "m_forward_counts.json"),
        },
    }
    (args.out_dir / "m_manifest.json").write_text(
        json.dumps(m_manifest, indent=2, sort_keys=True) + "\n"
    )

    smoke_key = (
        "AR2_202612010001",
        "S|SHIFT128_a3|SAME",
    )
    smoke_rows = [
        row for row in m_records
        if (row["base"], row["condition"]) == smoke_key
    ]
    require(len(smoke_rows) == len(core.STARTS60), "smoke condition must have 21 views")
    smoke_k_rows = [row for row in smoke_rows if row["K_patch_columns"]]
    smoke_views = [int(row["view"]) for row in smoke_k_rows]
    smoke_image_rows = [
        {
            "view": int(row["view"]),
            "image_bytes_sha256": row["c_render_sha256"],
            "key_tokens": row["K_token_ids_row_major_ex_cls"],
        }
        for row in smoke_k_rows
    ]
    smoke_planned = 2 * len(core.STARTS60) + 2 * len(smoke_views)
    require(smoke_planned <= 60, f"frozen smoke plan exceeds cap: {smoke_planned}")
    smoke_manifest = {
        "format_version": 1,
        "status": "CPU_manifest_only_no_encode",
        "prereg_section": "§8.3",
        "condition": f"{smoke_key[0]}|{smoke_key[1]}",
        "steps": [
            {
                "name": "no_intervention_parity",
                "mode": "no_intervention",
                "views": list(range(len(core.STARTS60))),
                "reference": "P1 cached FINAL tokens",
                "n_forward": len(core.STARTS60),
            },
            {
                "name": "full_allow_parity",
                "mode": "key_block",
                "layers": list(range(1, 13)),
                "cls_mode": "none",
                "key_tokens": [],
                "views": list(range(len(core.STARTS60))),
                "requires_exactly_equal_to": "no_intervention_parity",
                "n_forward": len(core.STARTS60),
            },
            {
                "name": "KB_ALL_c_side",
                "mode": "key_block",
                "layers": list(range(1, 13)),
                "cls_mode": "both",
                "views": smoke_image_rows,
                "requires_finite": True,
                "requires_O_cos_not_all_one": True,
                "n_forward": len(smoke_views),
            },
            {
                "name": "ID3_c_side",
                "mode": "identity",
                "layers": [10, 11, 12],
                "include_cls": True,
                "views": smoke_image_rows,
                "requires_finite": True,
                "requires_O_cos_not_all_one": True,
                "n_forward": len(smoke_views),
            },
        ],
        "K_nonempty_view_ids": smoke_views,
        "planned_exact_forwards": smoke_planned,
        "phase_cap": 60,
    }
    smoke_path = args.out_dir / "m_smoke_manifest.json"
    smoke_path.write_text(json.dumps(smoke_manifest, indent=2, sort_keys=True) + "\n")

    # D: render every fold-condition mask; only held-base conditions and the
    # five-base N0/N1 calibration rows are outer-LOBO score inputs.
    d_condition_rows: list[dict] = []
    d_view_rows: list[dict] = []
    d_main_keys: dict[str, set[str]] = {"D_INTERP": set(), "D_KB": set()}
    d_main_per_fold: dict[str, dict] = {}
    d_all_grid_keys: dict[str, set[str]] = {"D_INTERP": set(), "D_KB": set()}
    d_mask_index = {
        key: index for index, key in enumerate(condition_keys)
    }
    candidate_fn = None
    # Inputs to the S2B gate are archived score arrays in the local mask source;
    # mask generation is therefore already complete and does not consume labels.
    all_grid_views = 0
    held_candidate_views = 0
    training_normal_nonempty = 0
    for fold_index, held in enumerate(folds):
        fold_main_keys: dict[str, set[str]] = {"D_INTERP": set(), "D_KB": set()}
        fold_main_view_rows = 0
        fold_held_masks = 0
        for condition_index, (base, cond) in enumerate(condition_keys):
            key = (base, cond)
            mask = fold_masks[fold_index, condition_index]
            gate_mask = gate_segments[fold_index, condition_index]
            mask_sha = packed_mask_sha(mask)
            gate_sha = packed_mask_sha(gate_mask)
            is_held_eval = base == held
            is_train_normal = base != held and cond in {"N0", "N1"}
            score_required = is_held_eval or is_train_normal
            fold_held_masks += int(is_held_eval)
            own = pl.Own()
            fit = original_fit[key]
            original = original_images[key]
            repair = None
            repair_failure = ""
            if mask.any():
                try:
                    repair = repair_render(
                        original_raw[key],
                        fit,
                        mask,
                        "linear_interp",
                        own=own,
                        starts=core.STARTS60,
                        spill_px=1,
                    )
                except Exception as exc:  # manifest records failed candidates, never hides them
                    repair_failure = f"{type(exc).__name__}: {exc}"
            selected_views: list[int] = []
            empty_redraw_views: list[int] = []
            row_view_fps: dict[int, object] = {}
            if repair is not None:
                for view in range(len(core.STARTS60)):
                    repaired_image = repair.images_by_view.get(view)
                    if repaired_image is None:
                        continue
                    fp = raster_diff_footprint(original[view], repaired_image)
                    if len(fp.pixel_columns) == 0:
                        empty_redraw_views.append(view)
                        continue
                    selected_views.append(view)
                    row_view_fps[view] = fp
                    image_original_sha = array_sha(original[view])
                    image_repair_sha = array_sha(repaired_image)
                    patch_cols = sorted(map(int, fp.patch_columns))
                    keys = token_ids(patch_cols)
                    d_view_rows.append(
                        {
                            "held_base": held,
                            "fold_index": fold_index,
                            "base": base,
                            "condition": cond,
                            "view": view,
                            "view_start": int(core.STARTS60[view]),
                            "used_for_outer_score_or_tau": score_required,
                            "is_held_eval_condition": is_held_eval,
                            "is_training_normal_condition": is_train_normal,
                            "mask_points": int(mask.sum()),
                            "mask_sha256": mask_sha,
                            "original_image_bytes_sha256": image_original_sha,
                            "repair_image_bytes_sha256": image_repair_sha,
                            "repair_recipe_sha256": json_sha(
                                {
                                    "mode": "linear_interp",
                                    "mask_sha256": mask_sha,
                                    "own_fit_sha256": fit_sha(fit, array_sha),
                                    "spill_px_sample_margin": 1,
                                    "held_base": held,
                                    "base": base,
                                    "condition": cond,
                                    "view": view,
                                }
                            ),
                            "raster_changed_pixel_columns": fp.pixel_columns.tolist(),
                            "raster_patch_columns": patch_cols,
                            "D_KB_key_token_ids_row_major_ex_cls": keys,
                        }
                    )
                    d_interp_key = _forward_key(image_repair_sha, None)
                    kb_intervention = {
                        "mode": "key_block",
                        "layers": list(range(1, 13)),
                        "cls_mode": "both",
                        "key_tokens": keys,
                    }
                    d_kb_key = _forward_key(image_original_sha, kb_intervention)
                    d_all_grid_keys["D_INTERP"].add(d_interp_key)
                    d_all_grid_keys["D_KB"].add(d_kb_key)
                    all_grid_views += 1
                    if score_required:
                        d_main_keys["D_INTERP"].add(d_interp_key)
                        d_main_keys["D_KB"].add(d_kb_key)
                        fold_main_keys["D_INTERP"].add(d_interp_key)
                        fold_main_keys["D_KB"].add(d_kb_key)
                        fold_main_view_rows += 1
                        if is_held_eval:
                            held_candidate_views += 1
                        if is_train_normal:
                            training_normal_nonempty += 1
            s2b_condition_index = d_mask_index[key]
            d_condition_rows.append(
                {
                    "held_base": held,
                    "fold_index": fold_index,
                    "base": base,
                    "condition": cond,
                    "mask_array_index": fold_index * len(condition_keys) + s2b_condition_index,
                    "mask_points": int(mask.sum()),
                    "mask_sha256": mask_sha,
                    "gate_segment_points": int(gate_mask.sum()),
                    "gate_segment_sha256": gate_sha,
                    "used_for_outer_score_or_tau": score_required,
                    "is_held_eval_condition": is_held_eval,
                    "is_training_normal_condition": is_train_normal,
                    "raster_nonempty_view_ids": selected_views,
                    "redraw_but_raster_empty_view_ids": empty_redraw_views,
                    "raster_nonempty_view_count": len(selected_views),
                    "repair_error": repair_failure,
                }
            )
        d_main_per_fold[held] = {
            "held_eval_masks": fold_held_masks,
            "score_required_raster_view_rows": fold_main_view_rows,
            "unique_D_INTERP_forwards": len(fold_main_keys["D_INTERP"]),
            "unique_D_KB_forwards": len(fold_main_keys["D_KB"]),
            "total_unique_forwards": sum(len(keys) for keys in fold_main_keys.values()),
        }

    # Materialize the independently frozen S2B sham masks and recheck the
    # selected rendered views against its view/key manifest.
    d_sham_rows: list[dict] = []
    d_sham_view_rows: list[dict] = []
    d_sham_masks: list[np.ndarray] = []
    d_condition_lookup = {
        (row["fold_index"], row["base"], row["condition"]): row
        for row in d_condition_rows
    }
    d_sham_mask_keys: list[str] = []
    official_sham_by_case = {
        (row["fold"], row["base"], row["condition"]): row
        for row in official_sham_rows
    }
    sham_raster_mismatches: list[dict] = []
    for fold_index, held in enumerate(folds):
        for base, cond in condition_keys:
            if base != held:
                continue
            key = (held, base, cond)
            primary = d_condition_lookup[(fold_index, base, cond)]
            source_row = official_sham_by_case[key]
            main_mask = fold_masks[fold_index, d_mask_index[(base, cond)]]
            sham_row = {
                **source_row,
                "fold_index": fold_index,
                "primary_raster_nonempty_view_count": primary[
                    "raster_nonempty_view_count"
                ],
                "status": (
                    "not_applicable_primary_has_no_raster_nonempty_view"
                    if primary["raster_nonempty_view_count"] == 0
                    else "pairable" if source_row.get("pairable") is True
                    else "unpairable"
                ),
                "primary_mask_sha256": packed_mask_sha(main_mask),
                "primary_raster_nonempty_view_ids": primary[
                    "raster_nonempty_view_ids"
                ],
            }
            d_sham_rows.append(sham_row)
            if source_row.get("pairable") is not True:
                continue

            shift = int(source_row["chosen_shift"])
            shifted_mask = _translate_mask(main_mask, shift)
            require(shifted_mask is not None, f"invalid sham shift for {key}")
            shifted_sha = hashlib.sha256(
                np.ascontiguousarray(shifted_mask, dtype=np.bool_).view(np.uint8)
            ).hexdigest()
            require(
                shifted_sha == source_row["chosen_mask_sha256"],
                f"official chosen sham mask SHA mismatch for {key}",
            )
            repaired = repair_render(
                original_raw[(base, cond)],
                original_fit[(base, cond)],
                shifted_mask,
                "linear_interp",
                seed=20261204,
                own=pl.Own(),
                starts=core.STARTS60,
                spill_px=1,
            )
            official_views = source_row["view_key_manifest"]
            expected_ids = sorted(int(row["view"]) for row in official_views)
            main_ids = sorted(map(int, primary["raster_nonempty_view_ids"]))
            actual_ids = []
            for view in sorted(map(int, repaired.view_indices)):
                repaired_image = repaired.images_by_view.get(view)
                if repaired_image is None:
                    continue
                if raster_diff_footprint(
                    original_images[(base, cond)][view], repaired_image
                ).pixel_columns.size:
                    actual_ids.append(view)
            if actual_ids != expected_ids or len(expected_ids) != len(main_ids):
                sham_raster_mismatches.append(
                    {
                        "fold": held,
                        "base": base,
                        "condition": cond,
                        "main_view_count": len(main_ids),
                        "main_view_ids": main_ids,
                        "official_sham_view_count": len(expected_ids),
                        "official_sham_view_ids": expected_ids,
                        "rendered_sham_raster_nonempty_view_count": len(actual_ids),
                        "rendered_sham_raster_nonempty_view_ids": actual_ids,
                        "geometric_redraw_candidate_view_ids": sorted(
                            map(int, repaired.view_indices)
                        ),
                    }
                )
                continue
            d_sham_masks.append(shifted_mask)
            d_sham_mask_keys.append(f"{held}|{base}|{cond}")
            for official_view in official_views:
                view = int(official_view["view"])
                original_image = original_images[(base, cond)][view]
                repair_image = repaired.images_by_view[view]
                raster = raster_diff_footprint(original_image, repair_image)
                require(
                    raster.pixel_columns.tolist() == official_view["pixel_columns"]
                    and raster.patch_columns.tolist() == official_view["patch_columns"]
                    and raster.token_indices.tolist() == official_view["key_tokens"],
                    f"official sham raster/key mismatch for {key}/view={view}",
                )
                recipe = {
                    "mode": "linear_interp",
                    "seed": 20261204,
                    "chosen_shift": shift,
                    "shifted_mask_sha256": shifted_sha,
                    "own_fit_sha256": fit_sha(original_fit[(base, cond)], array_sha),
                    "view": view,
                    "original_pixel_sha256": array_sha(original_image),
                    "repair_pixel_sha256": array_sha(repair_image),
                }
                d_sham_view_rows.append(
                    {
                        "held_base": held,
                        "fold_index": fold_index,
                        "base": base,
                        "condition": cond,
                        "view": view,
                        "view_start": int(core.STARTS60[view]),
                        "chosen_shift": shift,
                        "chosen_mask_sha256": shifted_sha,
                        "mask_points": int(shifted_mask.sum()),
                        "original_image_bytes_sha256": array_sha(original_image),
                        "repair_image_bytes_sha256": array_sha(repair_image),
                        "repair_recipe_sha256": json_sha(recipe),
                        "raster_changed_pixel_columns": raster.pixel_columns.tolist(),
                        "raster_patch_columns": raster.patch_columns.tolist(),
                        "D_SHAM_KB_key_token_ids_row_major_ex_cls": raster.token_indices.tolist(),
                    }
                )

    require(
        not sham_raster_mismatches,
        "frozen S2B sham raster eligibility mismatch; no sham artifacts written: "
        + json.dumps(sham_raster_mismatches, sort_keys=True),
    )
    sham_placement_path = args.out_dir / "d_sham_placements.jsonl"
    with sham_placement_path.open("w") as handle:
        for row in d_sham_rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    sham_mask_path = args.out_dir / "d_sham_masks.npz"
    np.savez_compressed(
        sham_mask_path,
        keys=np.asarray(d_sham_mask_keys, dtype=str),
        masks=(
            np.stack(d_sham_masks)
            if d_sham_masks
            else np.zeros((0, core.T), dtype=bool)
        ),
    )
    sham_view_path = args.out_dir / "d_sham_views.csv"
    if d_sham_view_rows:
        with sham_view_path.open("w", newline="") as handle:
            fields = list(d_sham_view_rows[0])
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(d_sham_view_rows)
    else:
        sham_view_path.write_text("")
    d_sham_summary = {
        "status": "CONDITIONAL_PER_ARM_TRIGGER_ONLY",
        "official_source_manifest": str(args.s2b_sham_manifest.name),
        "official_source_manifest_sha256": file_sha(args.s2b_sham_manifest),
        "official_pairable_conditions": len(official_sham_pairable),
        "official_raster_nonempty_view_rows_per_arm": official_sham_view_rows,
        "per_arm_forward_cap": 700,
        "combined_phase_forward_cap": 1400,
        "trigger_rule": (
            "root approval binds the frozen decide output, both successful main-arm "
            "result SHAs, and every and only PENDING_CONDITIONAL_SHAM arm; each "
            "approved pending arm triggers its matching sham"
        ),
        "placement_rule": (
            "use only the independently frozen S2B chosen_shift and chosen_mask_sha256; "
            "re-render with the same original Own.fit and require exact selected-view, "
            "pixel-column, patch-column, and key-token parity"
        ),
        "n_held_conditions": len(d_sham_rows),
        "n_conditions_with_primary_raster_views": sum(
            row["primary_raster_nonempty_view_count"] > 0 for row in d_sham_rows
        ),
        "n_not_applicable_conditions": sum(
            row["status"] == "not_applicable_primary_has_no_raster_nonempty_view"
            for row in d_sham_rows
        ),
        "raster_paired_candidate_conditions": len(official_sham_pairable),
        "raster_unpaired_conditions": len(official_sham_rows) - len(official_sham_pairable),
        "raster_nonempty_view_rows": official_sham_view_rows,
        "D_SHAM_INTERP_exact_unique_forwards_if_executed": official_sham_view_rows,
        "D_SHAM_KB_exact_unique_forwards_if_executed": official_sham_view_rows,
        "both_arms_exact_unique_forwards_if_both_are_required": 2 * official_sham_view_rows,
        "D_sham_forward_cap": 1400,
        "allocation_rule": (
            "Each triggered arm consumes 676 forwards independently; both can run "
            "within the 1,400 phase cap (1,352 total), with 48 forwards of headroom"
        ),
        "D_main_outcomes_accessed_during_manifest_build": False,
        "outputs": {
            "d_sham_placements.jsonl": file_sha(sham_placement_path),
            "d_sham_masks.npz": file_sha(sham_mask_path),
            "d_sham_views.csv": file_sha(sham_view_path),
        },
    }
    (args.out_dir / "d_sham_summary.json").write_text(
        json.dumps(d_sham_summary, indent=2, sort_keys=True) + "\n"
    )

    condition_jsonl = args.out_dir / "d_fold_conditions.jsonl"
    with condition_jsonl.open("w") as handle:
        for row in d_condition_rows:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    view_path = args.out_dir / "d_fold_views.csv"
    if d_view_rows:
        with view_path.open("w", newline="") as handle:
            fields = list(d_view_rows[0])
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(d_view_rows)
    else:
        view_path.write_text("")

    d_summary = {
        "format_version": 1,
        "block": "D",
        "status": "CPU_manifest_only_no_encode",
        "builder_script_sha256": file_sha(Path(__file__)),
        "mask_rule": "S2B v2 DET_TRIM_NUM = make_candidate('DET_TRIM','NUM','GATE') using normal_calibrations(items)[held_base]; one held-fold gate is applied to all 144 conditions",
        "folds": folds,
        "n_masks": len(d_condition_rows),
        "mask_array_shape": list(fold_masks.shape),
        "outer_lobo_forward_eligibility": "all 24 held-base conditions per fold plus other-five N0/N1 for tau; no other training-base condition enters that fold's score/tau; nonempty training-normal masks are counted if present",
        "repair_recipe": {
            "mode": "linear_interp",
            "fixed_fit": "Own.fit of original condition c",
            "spill_px_sample_margin": 1,
            "encode_eligibility": "same-view original versus repaired renderer pixel diff must be nonempty",
            "D_KB": "exact same selected view IDs and raster patch columns as D_INTERP; key_tokens are all 15 patch rows for each changed patch column",
        },
        "counts": {
            "full_fold_by_all_144_condition_raster_nonempty_views": len(d_view_rows),
            "outer_lobo_held_condition_raster_view_rows": held_candidate_views,
            "outer_lobo_training_normal_raster_view_rows": training_normal_nonempty,
            "outer_lobo_score_required_raster_view_rows": sum(
                row["used_for_outer_score_or_tau"] * row["raster_nonempty_view_count"]
                for row in d_condition_rows
            ),
            "full_fold_grid_unique_D_INTERP_forwards": len(d_all_grid_keys["D_INTERP"]),
            "full_fold_grid_unique_D_KB_forwards": len(d_all_grid_keys["D_KB"]),
            "full_fold_grid_unique_forwards_both_arms": sum(
                len(value) for value in d_all_grid_keys.values()
            ),
            "outer_lobo_unique_D_INTERP_forwards": len(d_main_keys["D_INTERP"]),
            "outer_lobo_unique_D_KB_forwards": len(d_main_keys["D_KB"]),
            "outer_lobo_unique_forwards_both_arms": sum(
                len(value) for value in d_main_keys.values()
            ),
            "D_main_forward_cap": 1400,
            "training_normal_nonempty_view_rows": training_normal_nonempty,
            "D_sham_status": d_sham_summary["status"],
        },
        "sham": d_sham_summary,
        "per_fold_outer_lobo_counts": d_main_per_fold,
        "source_artifacts": {
            "d_fold_masks_npz_sha256": file_sha(args.fold_mask_npz),
            "d_fold_masks_source_sha256": file_sha(args.fold_mask_source),
            "s2b_v2_harness_sha256": fold_source["s2b_v2_harness_sha256"],
            "s2b_v2_manifest_sha256": fold_source["s2b_v2_manifest_sha256"],
            "p1_plan_sha256": file_sha(args.p1_run / "plan.json"),
            "p1_cache_manifest_sha256": file_sha(args.p1_run / "cache_manifest.json"),
            "i1_ledger_sha256": file_sha(args.i1_dir / "ledger.jsonl"),
            "verified_raw_inputs_sha256": file_sha(args.verified_raw),
        },
        "outputs": {
            "d_fold_conditions.jsonl": file_sha(condition_jsonl),
            "d_fold_views.csv": file_sha(view_path),
            "d_fold_masks.npz": file_sha(args.fold_mask_npz),
            "d_sham_placements.jsonl": file_sha(sham_placement_path),
            "d_sham_masks.npz": file_sha(sham_mask_path),
            "d_sham_views.csv": file_sha(sham_view_path),
            "d_sham_summary.json": file_sha(args.out_dir / "d_sham_summary.json"),
        },
    }
    (args.out_dir / "d_manifest.json").write_text(
        json.dumps(d_summary, indent=2, sort_keys=True) + "\n"
    )

    draft_m_budget = 6 * 183 * 2 + 109 * 2
    d_main_forwards = d_summary["counts"]["outer_lobo_unique_forwards_both_arms"]
    planned_new = (
        smoke_planned
        + m_forward_summary["M_scheduled_exact_unique_forwards"]
        + d_main_forwards
        + 1400
    )
    combined = {
        "format_version": 1,
        "status": "CPU_only_no_reservations_no_encode",
        "builder_script_sha256": file_sha(Path(__file__)),
        "M": {
            "manifest_sha256": file_sha(args.out_dir / "m_manifest.json"),
            "forward_counts_sha256": file_sha(args.out_dir / "m_forward_counts.json"),
            "known_arms_raw_input_rows": m_forward_summary["known_arms_raw_input_rows"],
            "known_arms_exact_unique_forwards": m_forward_summary["known_arms_exact_unique_forwards"],
            "INTERP_forward_count": interp_forwards,
            "INTERP_scheduled_forwards": m_forward_summary["INTERP"]["scheduled_forwards"],
            "total_scheduled_exact_unique_forwards": m_forward_summary[
                "M_scheduled_exact_unique_forwards"
            ],
            "phase_cap": 2450,
            "status": m_forward_summary["INTERP"]["status"],
            "smoke_manifest_sha256": file_sha(smoke_path),
        },
        "D_main": {
            "manifest_sha256": file_sha(args.out_dir / "d_manifest.json"),
            "phase_total_outer_lobo_unique_forwards": d_summary["counts"]["outer_lobo_unique_forwards_both_arms"],
            "phase_total_full_fold_grid_unique_forwards": d_summary["counts"]["full_fold_grid_unique_forwards_both_arms"],
            "phase_cap": 1400,
        },
        "cross_block": {
            "smoke_cap": 60,
            "smoke_planned_exact_forwards": smoke_planned,
            "smoke_manifest_sha256": file_sha(smoke_path),
            "smoke_note": "exact case and four checks are frozen in §8.3 and m_smoke_manifest.json",
            "D_sham_cap": 1400,
            "D_sham_planned_now": 0,
            "D_sham_status": d_sham_summary["status"],
            "D_sham_manifest_sha256": file_sha(args.s2b_sham_manifest),
            "D_sham_pairable_conditions": len(official_sham_pairable),
            "D_sham_pairable_views_per_arm": official_sham_view_rows,
            "D_sham_per_arm_cap": 700,
            "pilot_expected_forward_upper_bound": planned_new,
            "historical_exploration_forwards": 182,
            "exploration_cap": 7000,
            "exploration_used_upper_bound_including_history": 182 + planned_new,
            "exploration_remaining_at_manifested_upper_bound": 7000 - 182 - planned_new,
            "M_draft_formula_before_interpolation": draft_m_budget,
            "M_manifested_exact_forwards_including_INTERP": m_forward_summary[
                "M_scheduled_exact_unique_forwards"
            ],
            "M_INTERP_candidate_exact_forwards": interp_forwards,
            "M_INTERP_removed_by_7_6": interp_dropped_for_cap,
            "D_main_manifested_exact_forwards": d_main_forwards,
            "planned_new_forwards_using_exact_smoke_M_D_main_and_max_D_sham": planned_new,
            "planned_total_with_history_using_exact_smoke_M_D_main_and_max_D_sham": 182 + planned_new,
            "planned_exploration_remaining_using_exact_manifested_upper_bound": 7000 - 182 - planned_new,
            "confirmation_reserved": 2520,
            "all_stage2_cap": 9520,
            "all_stage2_used_upper_bound_including_history": 182 + planned_new,
            "gpu_device_hours_cap": 4.0,
            "s2b_d_manifest_sha256": file_sha(args.s2b_d_manifest),
        },
        "D_full_fold_grid_if_every_condition_were_forwarded": {
            "unique_forwards": d_summary["counts"]["full_fold_grid_unique_forwards_both_arms"],
            "cap": 1400,
            "over_cap_by": max(
                0,
                d_summary["counts"]["full_fold_grid_unique_forwards_both_arms"] - 1400,
            ),
            "interpretation": "diagnostic only; standard outer-LOBO scores require held-base conditions plus five-base N0/N1 tau rows, not all 144 rows under each fold; do not execute this over-cap grid",
        },
        "smoke": {
            "manifest_sha256": file_sha(smoke_path),
            "planned_exact_forwards": smoke_planned,
            "phase_cap": 60,
        },
        "D_sham": {
            "manifest_sha256": file_sha(args.s2b_sham_manifest),
            "pairable_conditions": len(official_sham_pairable),
            "exact_unique_forwards_per_arm": official_sham_view_rows,
            "per_arm_cap": 700,
            "phase_cap": 1400,
            "trigger_required_before_reservation": True,
        },
    }
    (args.out_dir / "pilot_forward_counts.json").write_text(
        json.dumps(combined, indent=2, sort_keys=True) + "\n"
    )

    print(
        json.dumps(
            {
                "M": m_manifest["counts"],
                "M_forward_counts": m_forward_summary,
                "D_counts": d_summary["counts"],
                "D_per_fold": d_main_per_fold,
                "verified_hash_counts": {
                    "raw": raw_sha_exact,
                    "original_render": original_render_exact,
                    "ctilde_render": ctilde_render_exact,
                },
                "outputs": {
                    path.name: file_sha(path)
                    for path in sorted(args.out_dir.iterdir())
                    if path.is_file()
                },
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
