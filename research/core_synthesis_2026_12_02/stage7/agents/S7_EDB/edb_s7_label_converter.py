"""Stage 7 EDB converter backed exclusively by the shared frozen parser."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from edb_annotation_core import (
    EDBCodebook,
    EDBParseResult,
    load_codebook,
    parse_record,
    point_labels_by_signal,
)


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
