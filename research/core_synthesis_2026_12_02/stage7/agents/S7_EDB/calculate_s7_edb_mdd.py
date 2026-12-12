#!/usr/bin/env python3
"""Calculate the preregistered MDD from a Phase 1-derived DEV group artifact."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import derive_s7_edb_dev_group_differences as dev_groups
from s7_edb_unseal_orchestrator import HERE, calculate_mdd


def create_mdd_receipt(
    *,
    dev_group_differences_path: Path,
    phase1_result_path: Path,
    audit_summary_path: Path,
    output_path: Path,
    phase2_result_path: Path | None = None,
    selection_path: Path | None = None,
    phase3_result_path: Path | None = None,
    phase3_incart_transfer_path: Path | None = None,
) -> dict[str, Any]:
    phase1_bytes = phase1_result_path.read_bytes()
    derived_bytes = dev_group_differences_path.read_bytes()
    try:
        phase1_result = json.loads(phase1_bytes)
        derived = json.loads(derived_bytes)
        audit_summary = json.loads(audit_summary_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid MDD input JSON") from exc
    if not isinstance(phase1_result, dict) or phase1_result.get("schema") != (
        dev_groups.PHASE1_SCHEMA
    ):
        raise ValueError("unsupported Phase 1 result")
    if not isinstance(derived, dict) or derived.get("schema_version") != dev_groups.SCHEMA:
        raise ValueError("unsupported DEV group-differences artifact")
    phase1_sha256 = hashlib.sha256(phase1_bytes).hexdigest()
    derived_sha256 = hashlib.sha256(derived_bytes).hexdigest()
    derivation_tool_sha256 = hashlib.sha256(
        Path(dev_groups.__file__).read_bytes()
    ).hexdigest()
    if (phase2_result_path is None) != (selection_path is None):
        raise ValueError("Phase 2 result and system-selection receipt must be supplied together")
    if (phase3_result_path is None) != (phase3_incart_transfer_path is None):
        raise ValueError(
            "Phase 3 evaluation and INCART transfer results must be supplied together"
        )
    if phase2_result_path is None:
        if phase3_result_path is not None:
            raise ValueError("Phase 3 selection inputs require Phase 2 and selection inputs")
        expected_derived = dev_groups.derive_group_differences(
            phase1_result,
            phase1_result_sha256=phase1_sha256,
            derivation_tool_sha256=derivation_tool_sha256,
        )
        phase2_sha256 = None
        selection_sha256 = None
    else:
        if phase3_result_path is None:
            raise ValueError(
                "A7 selected-system MDD requires Phase 3 evaluation and INCART result inputs"
            )
        phase2_bytes = phase2_result_path.read_bytes()
        selection_bytes = selection_path.read_bytes()
        phase3_bytes = phase3_result_path.read_bytes()
        phase3_incart_bytes = phase3_incart_transfer_path.read_bytes()
        try:
            phase2_result = json.loads(phase2_bytes)
            selection = json.loads(selection_bytes)
            phase3_result = json.loads(phase3_bytes)
            phase3_incart = json.loads(phase3_incart_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid Phase 2/3/system-selection JSON") from exc
        if (
            not isinstance(phase2_result, dict)
            or not isinstance(selection, dict)
            or not isinstance(phase3_result, dict)
            or not isinstance(phase3_incart, dict)
        ):
            raise ValueError("Phase 2 result and system-selection receipt must be objects")
        phase2_sha256 = hashlib.sha256(phase2_bytes).hexdigest()
        phase3_sha256 = hashlib.sha256(phase3_bytes).hexdigest()
        phase3_incart_sha256 = hashlib.sha256(phase3_incart_bytes).hexdigest()
        selection_sha256 = hashlib.sha256(selection_bytes).hexdigest()
        expected_derived = dev_groups.derive_selected_system_group_differences(
            phase1_result,
            phase1_result_sha256=phase1_sha256,
            phase2_result=phase2_result,
            phase2_result_sha256=phase2_sha256,
            phase3_result=phase3_result,
            phase3_result_sha256=phase3_sha256,
            phase3_incart_transfer=phase3_incart,
            phase3_incart_transfer_sha256=phase3_incart_sha256,
            selection=selection,
            selection_sha256=selection_sha256,
            derivation_tool_sha256=derivation_tool_sha256,
        )
    if derived != expected_derived:
        raise ValueError(
            "DEV group-differences artifact does not match Phase 1 outer OOF"
        )
    group_differences = derived.get("group_differences")
    if (
        derived.get("phase1_result_sha256") != phase1_sha256
        or derived.get("derivation_tool_sha256") != derivation_tool_sha256
        or not isinstance(group_differences, list)
        or not group_differences
        or derived.get("group_count") != len(group_differences)
    ):
        raise ValueError("DEV group-differences artifact is not bound to this Phase 1 result")
    if (
        not isinstance(audit_summary, dict)
        or audit_summary.get("schema_version") != "S7_EDB_AUDIT_SUMMARY_V1"
        or audit_summary.get("audit_status") != "PASS"
        or not isinstance(audit_summary.get("effective_subject_groups"), int)
        or isinstance(audit_summary.get("effective_subject_groups"), bool)
        or audit_summary.get("effective_subject_groups") != 62
    ):
        raise ValueError("frozen audit summary does not confirm 62 effective EDB groups")
    effective_groups = audit_summary["effective_subject_groups"]
    result = calculate_mdd(
        dev_group_differences=group_differences,
        effective_edb_groups=effective_groups,
    )
    result.update(
        {
            "phase1_result_sha256": phase1_sha256,
            "derived_group_differences_sha256": derived_sha256,
            "derived_dev_group_count": derived["group_count"],
            "derivation_tool_sha256": derived["derivation_tool_sha256"],
            "mdd_tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "audit_summary_sha256": hashlib.sha256(
                audit_summary_path.read_bytes()
            ).hexdigest(),
        }
    )
    if phase2_sha256 is not None:
        result["phase2_result_sha256"] = phase2_sha256
        result["phase3_result_sha256"] = phase3_sha256
        result["phase3_incart_transfer_sha256"] = phase3_incart_sha256
        result["selection_receipt_sha256"] = selection_sha256
        result["selected_system"] = derived["selected_system"]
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
    parser.add_argument("--dev-group-differences", type=Path, required=True)
    parser.add_argument("--phase1-result", type=Path, required=True)
    parser.add_argument("--phase2-result", type=Path)
    parser.add_argument("--phase3-result", type=Path)
    parser.add_argument("--phase3-incart-transfer", type=Path)
    parser.add_argument("--system-selection", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = create_mdd_receipt(
            dev_group_differences_path=args.dev_group_differences,
            phase1_result_path=args.phase1_result,
            audit_summary_path=HERE / "s7_edb_audit_summary_v1.json",
            output_path=args.output,
            phase2_result_path=args.phase2_result,
            selection_path=args.system_selection,
            phase3_result_path=args.phase3_result,
            phase3_incart_transfer_path=args.phase3_incart_transfer,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            {
                "schema_version": result["schema_version"],
                "effective_edb_groups": result["effective_edb_groups"],
                "phase1_result_sha256": result["phase1_result_sha256"],
                "derived_group_differences_sha256": result[
                    "derived_group_differences_sha256"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
