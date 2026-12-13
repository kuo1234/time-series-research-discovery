"""Stage 7 EDB converter backed exclusively by the shared frozen parser."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from edb_annotation_core import (
    EDBCodebook,
    EDBParseResult,
    EDBRecordError,
    load_codebook,
    parse_record,
    point_labels_by_signal,
)


LABEL_RECEIPT_SCHEMA = "S7_EDB_LABEL_RECEIPT_V2"
TOKEN_RE = re.compile(r"EDB-HMAC-SHA256:[0-9a-f]{64}\Z")
OVERALL_BLOCK_CATEGORIES = {"NEW_STYLE", "AMBIGUOUS_CHANNEL"}
AMBIGUOUS_CATEGORIES = {
    "AMBIGUOUS_AUX",
    "AMBIGUOUS_NOTE_EPISODE",
    "AMBIGUOUS_STRUCTURE",
    "EXTREMUM_OUTSIDE_EPISODE",
}
UNPAIRED_CATEGORIES = {
    "UNPAIRED_ST_START",
    "UNPAIRED_ST_END",
    "UNPAIRED_T_START",
    "UNPAIRED_T_END",
}


@dataclass(frozen=True)
class LabelRecordInput:
    """Custody-only input; raw record identifiers must never leave the caller."""

    record_token: str
    subject_group_token: str
    annotations: Iterable[object]
    record_length: int


class LabelContractBlocked(RuntimeError):
    """The frozen parser found a global contract error or failed its gate."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_npy(path: Path, values: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    with path.open("xb") as stream:
        np.save(stream, values, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(path, 0o600)
    return _sha256_file(path)


def convert_record(
    annotations: Iterable[object],
    *,
    record_length: int,
    codebook: EDBCodebook | None = None,
) -> tuple[EDBParseResult, dict[int, bytearray]]:
    frozen = codebook or load_codebook()
    parsed = parse_record(
        annotations,
        frozen,
        record_length=record_length,
    )
    return parsed, point_labels_by_signal(record_length, parsed)


def segment_mask(mask: bytearray, segment_length: int = 40_000) -> list[bytearray]:
    """Slice full-record labels only; never extend episodes across boundaries."""
    if segment_length <= 0:
        raise ValueError("segment_length must be positive")
    return [
        mask[start : start + segment_length]
        for start in range(0, len(mask), segment_length)
    ]


def load_frozen_codebook(path: Path | None = None) -> EDBCodebook:
    return load_codebook(path) if path is not None else load_codebook()


def build_label_bundle(
    records: Iterable[LabelRecordInput],
    *,
    label_root: Path,
    codebook_path: Path | None = None,
    segment_length: int = 40_000,
    enforce_global_gate: bool = True,
) -> dict[str, Any]:
    """Convert INCLUDE records and emit a custody-only disposition/label receipt.

    A CONTRACT_EXCLUDED record has a disposition and parser provenance but no
    label files. In particular, no synthetic all-zero label is written for it.
    """
    frozen = load_frozen_codebook(codebook_path)
    source_records = list(records)
    if not source_records or segment_length <= 0:
        raise ValueError("label bundle requires records and a positive segment length")
    if label_root.exists():
        raise FileExistsError("refusing to overwrite an existing label directory")

    tokens = [record.record_token for record in source_records]
    if (
        len(tokens) != len(set(tokens))
        or any(not TOKEN_RE.fullmatch(token) for token in tokens)
        or any(not TOKEN_RE.fullmatch(record.subject_group_token) for record in source_records)
    ):
        raise ValueError("label input tokens are invalid or duplicated")

    here = Path(__file__).resolve().parent
    core_path = here / "edb_annotation_core.py"
    provenance = {
        "parser": "edb_annotation_core.parse_record",
        "codebook_sha256": _sha256_file(codebook_path or here / "edb_s7_codebook_v1.json"),
        "annotation_core_sha256": _sha256_file(core_path),
        "converter_sha256": _sha256_file(Path(__file__).resolve()),
    }

    label_root.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(label_root.parent, 0o700)
    staged_root: Path | None = None
    dispositions: list[dict[str, Any]] = []
    label_files: list[dict[str, Any]] = []
    excluded_count = 0
    effective_groups: set[str] = set()
    try:
        with tempfile.TemporaryDirectory(
            prefix=f".{label_root.name}.staging-",
            dir=label_root.parent,
        ) as temporary:
            staged_root = Path(temporary) / "labels"
            staged_root.mkdir(mode=0o700)
            for record in source_records:
                if record.record_length <= 0 or record.record_length % segment_length:
                    raise ValueError("record length must be an exact segment multiple")
                try:
                    parsed, masks = convert_record(
                        record.annotations,
                        record_length=record.record_length,
                        codebook=frozen,
                    )
                except EDBRecordError as exc:
                    categories = sorted(exc.categories)
                    if any(category in OVERALL_BLOCK_CATEGORIES for category in categories):
                        raise LabelContractBlocked(
                            "frozen parser reported an overall contract block"
                        ) from exc
                    if any(
                        category not in AMBIGUOUS_CATEGORIES | UNPAIRED_CATEGORIES
                        for category in categories
                    ):
                        raise LabelContractBlocked(
                            "frozen parser reported a non-exclusion contract error"
                        ) from exc
                    excluded_count += 1
                    reason = next(
                        (
                            category
                            for category in categories
                            if category in AMBIGUOUS_CATEGORIES
                        ),
                        categories[0],
                    )
                    dispositions.append(
                        {
                            "record_token": record.record_token,
                            "disposition": "CONTRACT_EXCLUDED",
                            "reason_category": reason,
                            "reason_categories": categories,
                            "parser_provenance": dict(provenance),
                        }
                    )
                    continue

                mask = masks[0]
                pieces = segment_mask(mask, segment_length)
                if len(pieces) != record.record_length // segment_length:
                    raise ValueError("converter emitted an incomplete segment grid")
                if any(parsed_interval.signal == 0 for parsed_interval in parsed.intervals):
                    effective_groups.add(record.subject_group_token)
                dispositions.append(
                    {
                        "record_token": record.record_token,
                        "disposition": "INCLUDE",
                        "reason_category": None,
                        "reason_categories": [],
                        "parser_provenance": dict(provenance),
                    }
                )
                record_digest = record.record_token.split(":", 1)[1]
                for segment_index, piece in enumerate(pieces):
                    relative = (
                        f"{record_digest}/segment-{segment_index:02d}.npy"
                    )
                    digest = _write_npy(
                        staged_root / relative,
                        np.frombuffer(piece, dtype=np.uint8),
                    )
                    label_files.append(
                        {
                            "record_token": record.record_token,
                            "segment_index": segment_index,
                            "path": relative,
                            "sha256": digest,
                            "sample_count": len(piece),
                        }
                    )

            exclusion_fraction = excluded_count / len(source_records)
            if enforce_global_gate and (
                exclusion_fraction > 0.20 or len(effective_groups) < 30
            ):
                raise LabelContractBlocked(
                    "frozen label-contract exclusion/unit gate failed"
                )
            os.replace(staged_root, label_root)
    except BaseException:
        # TemporaryDirectory owns and removes the staging tree; no partial
        # production label directory is left behind.
        raise

    return {
        "schema_version": LABEL_RECEIPT_SCHEMA,
        "status": "COMPLETE",
        "record_dispositions": dispositions,
        "label_files": label_files,
        "metadata_qualified_records": len(source_records),
        "included_records": len(source_records) - excluded_count,
        "contract_excluded_records": excluded_count,
        "contract_exclusion_fraction": excluded_count / len(source_records),
        "effective_subject_groups_with_signal0_intervals": len(effective_groups),
        "parser_provenance": provenance,
    }
