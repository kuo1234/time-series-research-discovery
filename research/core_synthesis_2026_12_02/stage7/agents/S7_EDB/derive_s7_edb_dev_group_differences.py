#!/usr/bin/env python3
"""Derive Stage 7 DEV outer-OOF group deltas for the preregistered MDD."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import s7_edb_system_selector as selector


SCHEMA = "S7_EDB_DEV_GROUP_DIFFERENCES_V1"
PHASE1_SCHEMA = "s7-a4-phase1-result-v1"


def derive_group_differences(
    phase1_result: Mapping[str, Any],
    *,
    phase1_result_sha256: str,
    derivation_tool_sha256: str,
) -> dict[str, Any]:
    if phase1_result.get("schema") != PHASE1_SCHEMA:
        raise ValueError("unsupported Stage 7 Phase 1 result schema")
    if (
        not isinstance(phase1_result_sha256, str)
        or len(phase1_result_sha256) != 64
        or any(char not in "0123456789abcdef" for char in phase1_result_sha256)
    ):
        raise ValueError("Phase 1 result SHA-256 is malformed")
    outer = phase1_result.get("outer")
    oof = outer.get("oof") if isinstance(outer, dict) else None
    if not isinstance(oof, list) or not oof:
        raise ValueError("Phase 1 result has no outer OOF rows")

    group_values: dict[str, list[float]] = defaultdict(list)
    seen_record_ids: set[str] = set()
    for row in oof:
        if not isinstance(row, dict):
            raise ValueError("Phase 1 outer OOF contains a malformed row")
        record_id = row.get("id")
        group_id = row.get("group_id")
        base = row.get("B0_VUS-PR")
        combo = row.get("combo_VUS-PR")
        delta = row.get("delta_VUS-PR")
        if (
            not isinstance(record_id, str)
            or not record_id
            or record_id in seen_record_ids
            or not isinstance(group_id, str)
            or not group_id
            or any(not isinstance(value, (int, float)) or isinstance(value, bool)
                   for value in (base, combo, delta))
            or not all(math.isfinite(float(value)) for value in (base, combo, delta))
        ):
            raise ValueError("Phase 1 outer OOF row has invalid identity or metric values")
        if not math.isclose(
            float(delta), float(combo) - float(base), rel_tol=1e-12, abs_tol=1e-12
        ):
            raise ValueError("Phase 1 OOF delta is inconsistent with combo minus B0")
        seen_record_ids.add(record_id)
        group_values[group_id].append(float(delta))
    if len(group_values) < 2:
        raise ValueError("Phase 1 outer OOF must contain at least two source groups")

    # Group IDs determine stable ordering but are intentionally not exported.
    differences = [
        math.fsum(group_values[group_id]) / len(group_values[group_id])
        for group_id in sorted(group_values)
    ]
    if not all(math.isfinite(value) for value in differences):
        raise ValueError("derived DEV group differences are non-finite")
    return {
        "schema_version": SCHEMA,
        "source_phase1_schema": PHASE1_SCHEMA,
        "phase1_result_sha256": phase1_result_sha256,
        "derivation_tool_sha256": derivation_tool_sha256,
        "group_count": len(differences),
        "record_count": len(seen_record_ids),
        "aggregation": "mean outer-OOF (combo_VUS-PR - B0_VUS-PR) per source group",
        "group_differences": differences,
    }


def derive_selected_system_group_differences(
    phase1_result: Mapping[str, Any],
    *,
    phase1_result_sha256: str,
    phase2_result: Mapping[str, Any],
    phase2_result_sha256: str,
    phase3_result: Mapping[str, Any],
    phase3_result_sha256: str,
    phase3_incart_transfer: Mapping[str, Any],
    phase3_incart_transfer_sha256: str,
    selection: Mapping[str, Any],
    selection_sha256: str,
    derivation_tool_sha256: str,
) -> dict[str, Any]:
    """Re-derive the selected system's paired DEV OOF difference from row data."""
    for name, digest in (
        ("Phase 1 result", phase1_result_sha256),
        ("Phase 2 result", phase2_result_sha256),
        ("Phase 3 result", phase3_result_sha256),
        ("Phase 3 INCART transfer result", phase3_incart_transfer_sha256),
        ("selection receipt", selection_sha256),
        ("derivation tool", derivation_tool_sha256),
    ):
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError(f"{name} SHA-256 is malformed")
    if (
        selection.get("schema_version") != selector.SCHEMA
        or selection.get("status") != "SELECTED"
        or selection.get("phase1_result_sha256") != phase1_result_sha256
        or selection.get("phase2_result_sha256") != phase2_result_sha256
        or selection.get("phase3_result_sha256") != phase3_result_sha256
        or selection.get("phase3_incart_transfer_sha256")
        != phase3_incart_transfer_sha256
    ):
        raise ValueError("selection receipt is unsupported or not bound to result bytes")

    phase1_oof = phase1_result.get("outer", {}).get("oof")
    p2_per_id = phase2_result.get("per_id_metrics")
    p3_per_id = phase3_result.get("per_id_metrics")
    if (
        phase1_result.get("schema") != PHASE1_SCHEMA
        or phase2_result.get("schema") != selector.PHASE2_SCHEMA
        or phase3_result.get("schema") != selector.PHASE3_SCHEMA
        or not isinstance(phase1_oof, list)
        or not phase1_oof
        or not isinstance(p2_per_id, Mapping)
        or not isinstance(p3_per_id, Mapping)
    ):
        raise ValueError("selected-system OOF inputs are missing or unsupported")

    system_id = selection.get("system_id")
    use_p2 = system_id == "PHASE1_PLUS_P2_READOUT"
    use_p3 = system_id == "PHASE1_PLUS_P3_READOUT"
    if system_id not in {
        "PHASE1_FINAL",
        "PHASE1_PLUS_P2_READOUT",
        "PHASE1_PLUS_P3_READOUT",
    }:
        raise ValueError("selection receipt does not identify a scoreable system")
    if use_p3:
        if (
            selection.get("route") != "phase1_plus_phase3_readout"
            or selection.get("selected_p3_arm") not in selector.P3_ARMS
            or selection.get("contrast_arm")
            != f"{selection.get('selected_p3_arm')}_FINAL"
        ):
            raise ValueError("P3 selection receipt does not identify its fixed arm")

    group_values: dict[str, list[float]] = defaultdict(list)
    seen: set[str] = set()
    for row in phase1_oof:
        if not isinstance(row, Mapping):
            raise ValueError("Phase 1 outer OOF contains a malformed row")
        record_id = row.get("id")
        group_id = row.get("group_id")
        base = row.get("B0_VUS-PR")
        if (
            not isinstance(record_id, str)
            or not record_id
            or record_id in seen
            or not isinstance(group_id, str)
            or not group_id
            or not isinstance(base, (int, float))
            or isinstance(base, bool)
            or not math.isfinite(float(base))
        ):
            raise ValueError("Phase 1 outer OOF row has invalid identity or B0 metric")
        if use_p3:
            p3_arm = selection["selected_p3_arm"]
            try:
                value = p3_per_id[p3_arm][record_id]["VUS-PR"]
                p3_base = p3_per_id["B0"][record_id]["VUS-PR"]
                p3_phase1 = p3_per_id["P1"][record_id]["VUS-PR"]
                p3_p2 = p3_per_id["P2"][record_id]["VUS-PR"]
                p2_base = p2_per_id["B0"][record_id]["VUS-PR"]
                p2_phase1 = p2_per_id["P1"][record_id]["VUS-PR"]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Phase 3 metrics are incomplete for {record_id}") from exc
            if not all(
                isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(float(item))
                for item in (value, p3_base, p3_phase1, p3_p2, p2_base, p2_phase1)
            ):
                raise ValueError(f"Phase 3 metrics are non-finite for {record_id}")
            phase1_combo = row.get("combo_VUS-PR")
            if (
                not isinstance(phase1_combo, (int, float))
                or isinstance(phase1_combo, bool)
                or not math.isclose(
                    float(p3_phase1),
                    float(phase1_combo),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                or not math.isclose(
                    float(p3_base),
                    float(base),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                or not math.isclose(
                    float(p2_base),
                    float(base),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                or not math.isclose(
                    float(p2_phase1),
                    float(phase1_combo),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ):
                raise ValueError(
                    f"Phase 3 P1/B0 rows do not match the Phase 1 OOF for {record_id}"
                )
            delta = float(value) - float(p3_base)
        elif use_p2:
            try:
                value = p2_per_id["P2"][record_id]["VUS-PR"]
                p1_value = p2_per_id["P1"][record_id]["VUS-PR"]
                p2_base = p2_per_id["B0"][record_id]["VUS-PR"]
            except (KeyError, TypeError) as exc:
                raise ValueError(f"Phase 2 metrics are incomplete for {record_id}") from exc
            if not all(
                isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(float(item))
                for item in (value, p1_value, p2_base)
            ):
                raise ValueError(f"Phase 2 metrics are non-finite for {record_id}")
            phase1_combo = row.get("combo_VUS-PR")
            if (
                not isinstance(phase1_combo, (int, float))
                or isinstance(phase1_combo, bool)
                or not math.isclose(
                    float(p1_value),
                    float(phase1_combo),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                or not math.isclose(
                    float(p2_base),
                    float(base),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ):
                raise ValueError(
                    f"Phase 2 P1/B0 rows do not match the same Phase 1 OOF for {record_id}"
                )
            delta = float(value) - float(p2_base)
        else:
            value = row.get("combo_VUS-PR")
            delta_raw = row.get("delta_VUS-PR")
            if (
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
                or not isinstance(delta_raw, (int, float))
                or isinstance(delta_raw, bool)
                or not math.isfinite(float(delta_raw))
                or not math.isclose(
                    float(delta_raw),
                    float(value) - float(base),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            ):
                raise ValueError(f"Phase 1 combination/B0 rows are invalid for {record_id}")
            delta = float(value) - float(base)
        if not math.isfinite(delta):
            raise ValueError(f"selected system DEV delta is non-finite for {record_id}")
        seen.add(record_id)
        group_values[group_id].append(delta)

    expected_ids = set(seen)
    if use_p2 and any(
        not isinstance(p2_per_id.get(method), Mapping)
        or set(p2_per_id[method]) != expected_ids
        for method in ("P2", "P1", "B0")
    ):
        raise ValueError("Phase 2 P2/P1/B0 per-ID cohort differs from Phase 1 OOF")
    if use_p3 and any(
        not isinstance(p3_per_id.get(method), Mapping)
        or set(p3_per_id[method]) != expected_ids
        for method in ("P3-RANK", "P3-PATH", "P2", "P1", "B0")
    ):
        raise ValueError("Phase 3 per-ID cohort differs from Phase 1 OOF")
    differences = [
        math.fsum(group_values[group_id]) / len(group_values[group_id])
        for group_id in sorted(group_values)
    ]
    if len(differences) < 2 or not all(math.isfinite(value) for value in differences):
        raise ValueError("selected system DEV group differences are incomplete or non-finite")
    return {
        "schema_version": SCHEMA,
        "source_phase1_schema": PHASE1_SCHEMA,
        "phase1_result_sha256": phase1_result_sha256,
        "phase2_result_sha256": phase2_result_sha256,
        "phase3_result_sha256": phase3_result_sha256,
        "phase3_incart_transfer_sha256": phase3_incart_transfer_sha256,
        "selection_receipt_sha256": selection_sha256,
        "selected_system": system_id,
        "selected_contrast_arm": selection.get("contrast_arm"),
        "derivation_tool_sha256": derivation_tool_sha256,
        "group_count": len(differences),
        "record_count": len(seen),
        "aggregation": (
            "mean outer-OOF (selected P3 arm VUS-PR - B0 VUS-PR) per source group"
            if use_p3
            else "mean outer-OOF (selected_system_VUS-PR - B0_VUS-PR) per source group"
        ),
        "group_differences": differences,
    }


def derive_from_file(phase1_result_path: Path, output_path: Path) -> dict[str, Any]:
    phase1_bytes = phase1_result_path.read_bytes()
    try:
        phase1_result = json.loads(phase1_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid Phase 1 result JSON") from exc
    if not isinstance(phase1_result, dict):
        raise ValueError("Phase 1 result JSON root must be an object")
    result = derive_group_differences(
        phase1_result,
        phase1_result_sha256=hashlib.sha256(phase1_bytes).hexdigest(),
        derivation_tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(output_path, 0o600)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = derive_from_file(args.phase1_result, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "schema_version": result["schema_version"],
                "group_count": result["group_count"],
                "phase1_result_sha256": result["phase1_result_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
