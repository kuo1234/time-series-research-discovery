"""Metadata-safe WFDB auxiliary-note episode-to-point-label converter.

WFDB annotation structure (generic format):
  - annotation time is a sample index;
  - chan is an integer channel association (the exact semantics are
    database-specific);
  - aux_note is free text, not a standardized episode vocabulary.

This converter therefore accepts an explicit, pre-frozen aux-note vocabulary.
It does not read WFDB files; callers pass parsed annotation structures. EDB
annotations must not be passed to this code in the pre-E1 development phase.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass(frozen=True)
class Annotation:
    sample: int
    symbol: str
    chan: int
    aux_note: str | None = None


@dataclass(frozen=True)
class ConversionDiagnostics:
    paired_episodes: int
    tail_closed_starts: int
    unmatched_ends: int
    ignored_non_target_channel: int
    ignored_non_note_symbol: int
    ignored_non_episode_note: int
    out_of_range_markers: int


# This is the normalized contract vocabulary used by synthetic fixtures.
# The generic WFDB specification does not standardize these strings; a
# custodian-supplied source-string map is required before real-label use.
DEFAULT_AUX_MAP: Mapping[str, tuple[str, str]] = {
    "ST_EPISODE_START": ("ST", "start"),
    "ST_EPISODE_END": ("ST", "end"),
    "T_EPISODE_START": ("T", "start"),
    "T_EPISODE_END": ("T", "end"),
}

NOTE_SYMBOLS = {'"', "NOTE"}


def episode_labels(
    record_length: int,
    annotations: Iterable[Annotation],
    *,
    target_channel: int = 0,
    aux_map: Mapping[str, tuple[str, str]] = DEFAULT_AUX_MAP,
) -> tuple[list[int], ConversionDiagnostics]:
    """Return one binary point label per sample.

    The normalized end marker is an exclusive boundary, producing the
    half-open point interval ``[start, end)``.
    Intervals are clipped to this record. An open start at record end is
    conservatively closed at ``record_length``. Annotation state never carries
    between records. Unmatched end markers are ignored and counted.

    Only WFDB NOTE/comment annotations (symbol ``\"`` or normalized ``NOTE``),
    an exact aux-map entry, and ``chan == target_channel`` can contribute.
    Thus beat symbols never create positives, even if they contain aux text.
    """
    if record_length < 0:
        raise ValueError("record_length must be non-negative")

    labels = [0] * record_length
    pending: dict[str, list[int]] = {"ST": [], "T": []}
    paired = tail_closed = unmatched_ends = 0
    ignored_channel = ignored_symbol = ignored_note = out_of_range = 0

    ordered = sorted(enumerate(annotations), key=lambda pair: (pair[1].sample, pair[0]))
    for _, ann in ordered:
        if ann.chan != target_channel:
            ignored_channel += 1
            continue
        if ann.symbol not in NOTE_SYMBOLS:
            ignored_symbol += 1
            continue
        note = (ann.aux_note or "").replace("\x00", "").strip()
        marker = aux_map.get(note)
        if marker is None:
            ignored_note += 1
            continue

        kind, edge = marker
        if kind not in pending or edge not in {"start", "end"}:
            raise ValueError(f"invalid aux_map entry for {note!r}")
        if ann.sample < 0 or ann.sample >= record_length:
            out_of_range += 1
            continue

        if edge == "start":
            pending[kind].append(ann.sample)
            continue

        if not pending[kind]:
            unmatched_ends += 1
            continue

        start = pending[kind].pop(0)
        stop = min(record_length, ann.sample)
        if stop <= start:
            unmatched_ends += 1
            continue
        for point in range(start, stop):
            labels[point] = 1
        paired += 1

    for starts in pending.values():
        for start in starts:
            if start < record_length:
                for point in range(start, record_length):
                    labels[point] = 1
                tail_closed += 1

    diagnostics = ConversionDiagnostics(
        paired_episodes=paired,
        tail_closed_starts=tail_closed,
        unmatched_ends=unmatched_ends,
        ignored_non_target_channel=ignored_channel,
        ignored_non_note_symbol=ignored_symbol,
        ignored_non_episode_note=ignored_note,
        out_of_range_markers=out_of_range,
    )
    return labels, diagnostics
