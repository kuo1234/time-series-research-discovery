"""Aggregate-only Stage 7 EDB audit entry point.

The caller is responsible for supplying in-custody, metadata-qualified
annotation iterators.  This module does not locate or open WFDB files.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Iterable

from edb_annotation_core import (
    EDBCodebook,
    EDBParseResult,
    EDBRecordError,
    audit_record,
    contract_status,
    error_gate,
    load_codebook,
)


HERE = Path(__file__).resolve().parent


def has_signal_one_marker(result: EDBParseResult | EDBRecordError) -> bool:
    """Count a record once if parsing observed any descriptive signal-1 marker."""
    return result.signal_one_marker_count > 0


@dataclass(frozen=True)
class AuditRecordInput:
    annotations: Iterable[object]
    record_length: int
    subject_group_token: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_records(
    records: Iterable[AuditRecordInput],
    *,
    codebook: EDBCodebook | None = None,
) -> dict[str, object]:
    """Return aggregate dispositions only; never return record/group tokens."""
    frozen = codebook or load_codebook()
    qualified = ambiguous_excluded = unpaired_excluded = 0
    no_target_marker_records = 0
    note_shadow_all_records = note_shadow_nonshadow_records = 0
    signal_one_marker_records = 0
    global_categories: set[str] = set()
    effective_groups: set[str] = set()

    for item in records:
        qualified += 1
        try:
            parsed = audit_record(
                item.annotations,
                frozen,
                record_length=item.record_length,
            )
        except EDBRecordError as exc:
            signal_one_marker_records += has_signal_one_marker(exc)
            no_target_marker_records += exc.target_marker_count == 0
            note_shadow_all_records += exc.note_shadow_all
            note_shadow_nonshadow_records += exc.note_shadow_nonshadow
            gates = {error_gate(frozen, category) for category in exc.categories}
            if "OVERALL_BLOCK" in gates:
                global_categories.update(
                    category
                    for category in exc.categories
                    if error_gate(frozen, category) == "OVERALL_BLOCK"
                )
            elif "AMBIGUOUS_EXCLUSION" in gates:
                ambiguous_excluded += 1
            elif "UNPAIRED_EXCLUSION" in gates:
                unpaired_excluded += 1
            else:
                raise
            continue

        signal_one_marker_records += has_signal_one_marker(parsed)
        no_target_marker_records += parsed.target_marker_count == 0
        note_shadow_all_records += parsed.note_shadow_all
        note_shadow_nonshadow_records += parsed.note_shadow_nonshadow
        if any(interval.signal == 0 for interval in parsed.intervals):
            effective_groups.add(item.subject_group_token)

    status = contract_status(
        frozen,
        qualified_records=qualified,
        ambiguous_excluded_records=ambiguous_excluded,
        unpaired_excluded_records=unpaired_excluded,
        effective_subject_groups=len(effective_groups),
        overall_block_categories=global_categories,
    )
    return {
        "schema_version": "S7_EDB_AGGREGATE_AUDIT_V1",
        "audit_status": status,
        "qualified_metadata_records": qualified,
        "ambiguous_excluded_records": ambiguous_excluded,
        "unpaired_excluded_records": unpaired_excluded,
        "effective_subject_groups": len(effective_groups),
        "no_signal_zero_target_marker_records": no_target_marker_records,
        "no_signal_zero_target_marker_fraction": (
            no_target_marker_records / qualified if qualified else None
        ),
        "note_shadow_all_records": note_shadow_all_records,
        "note_shadow_nonshadow_records": note_shadow_nonshadow_records,
        "aux_n_vs_chan_disagreement_record_count_proxy": signal_one_marker_records,
        "overall_block_categories": sorted(global_categories),
    }


def audit_receipt_hashes(
    *,
    codebook_path: Path | None = None,
    core_path: Path | None = None,
    converter_path: Path | None = None,
) -> dict[str, str]:
    """Return the three required dependency hashes for a future audit receipt."""
    return {
        "codebook_sha256": sha256_file(codebook_path or HERE / "edb_s7_codebook_v1.json"),
        "annotation_core_sha256": sha256_file(core_path or HERE / "edb_annotation_core.py"),
        "converter_sha256": sha256_file(converter_path or HERE / "edb_s7_label_converter.py"),
    }
