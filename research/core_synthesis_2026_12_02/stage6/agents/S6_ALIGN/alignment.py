"""Label-free, bounded time/phase alignment for the Stage 6 reference pilot.

This module deliberately accepts only raw signal windows, frozen W2-R tokens,
and W2-R's already-selected references.  It has no label/event/copy input.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

W2R_DIR = Path(__file__).resolve().parents[1] / "S6_W2R"
if str(W2R_DIR) not in sys.path:
    sys.path.insert(0, str(W2R_DIR))

from w2r_selection import (
    K_REFERENCES,
    PATCH_COUNT,
    TOKEN_DIM,
    WINDOW,
    PairSelection,
    gather_selected_reference_tokens,
)

GRID_SIDE = 15
POINTS_PER_COLUMN = 16
MAX_LAG_COLUMNS = 7
ALLOWED_BANDWIDTHS = (0, 1, 2)
MISALIGN_CONTROL_SEED = 20261221


@dataclass(frozen=True)
class AlignmentConfig:
    """Frozen-at-registration alignment settings (candidate values only here)."""

    bandwidth: int = 1
    temperature: float = 0.05
    confidence_threshold: float = 0.05
    max_lag_columns: int = MAX_LAG_COLUMNS
    control_seed: int = MISALIGN_CONTROL_SEED

    def validate(self) -> None:
        if (
            isinstance(self.bandwidth, bool)
            or not isinstance(self.bandwidth, (int, np.integer))
            or int(self.bandwidth) not in ALLOWED_BANDWIDTHS
        ):
            raise ValueError(
                f"bandwidth must be one of {ALLOWED_BANDWIDTHS}, got {self.bandwidth}"
            )
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("soft-match temperature must be positive and finite")
        if (
            not np.isfinite(self.confidence_threshold)
            or self.confidence_threshold < 0
            or self.confidence_threshold > 2
        ):
            raise ValueError("confidence threshold must be in [0,2]")
        if (
            isinstance(self.max_lag_columns, bool)
            or not isinstance(self.max_lag_columns, (int, np.integer))
            or not 1 <= int(self.max_lag_columns) <= MAX_LAG_COLUMNS
        ):
            raise ValueError(f"max_lag_columns must be in [1,{MAX_LAG_COLUMNS}]")
        if (
            isinstance(self.control_seed, bool)
            or not isinstance(self.control_seed, (int, np.integer))
            or int(self.control_seed) != MISALIGN_CONTROL_SEED
        ):
            raise ValueError(
                f"control_seed is fixed by PREREG_ALIGN to {MISALIGN_CONTROL_SEED}"
            )


@dataclass(frozen=True)
class AlignmentEstimate:
    """Estimated reference-column offset and label-free cross-correlation receipt."""

    shift_columns: int
    lag_points: int
    peak_correlation: float
    confidence: float


class AlignmentCache:
    """Small per-sequence LRU for deterministic raw-waveform alignment estimates."""

    def __init__(self, max_entries: int = 100_000):
        if int(max_entries) < 1:
            raise ValueError("alignment cache capacity must be positive")
        self.max_entries = int(max_entries)
        self._values: OrderedDict[tuple[int, int], AlignmentEstimate] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: tuple[int, int]) -> AlignmentEstimate | None:
        value = self._values.get(key)
        if value is None:
            self.misses += 1
            return None
        self._values.move_to_end(key)
        self.hits += 1
        return value

    def put(self, key: tuple[int, int], value: AlignmentEstimate) -> None:
        self._values[key] = value
        self._values.move_to_end(key)
        if len(self._values) > self.max_entries:
            self._values.popitem(last=False)


@dataclass(frozen=True)
class PairFeatureView:
    """Reference tokens/scalars for one matching rule, with the frozen W2-R mask."""

    reference_tokens: np.ndarray  # [Q,225,8,896]
    distances: np.ndarray  # [Q,225,8]
    delta_t_points: np.ndarray  # [Q,225,8]
    mask: np.ndarray  # [Q,225,8], copied without modification
    fallback_mask: np.ndarray  # [Q,225,8], true only for valid fallback entries
    match_mode: str

    @property
    def fallback_fraction(self) -> float:
        valid = int(self.mask.sum())
        return float(self.fallback_mask.sum() / valid) if valid else 0.0


@dataclass(frozen=True)
class PairFeatureViews:
    """The global-argmax primary and the two same-selection matching controls."""

    global_argmax: PairFeatureView
    aligned: PairFeatureView
    misaligned: PairFeatureView
    estimates: tuple[tuple[AlignmentEstimate, ...], ...]
    diagnostics: dict


@dataclass(frozen=True)
class AlignmentGatherPlan:
    """Reference-row plan that can be deduplicated before disk-backed reads."""

    reference_window_rows: np.ndarray  # [225,8,C], sequence-local window rows
    candidate_patch_ids: np.ndarray  # [225,8,C], same-row patch candidates
    candidate_mask: np.ndarray  # [225,8,C]
    fallback_mask: np.ndarray  # [225,8]
    estimates: tuple[AlignmentEstimate, ...]
    diagnostics: dict


def _as_channels(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 1:
        array = array[:, None]
    if (
        array.ndim != 2
        or array.shape[0] < WINDOW
        or array.shape[1] < 1
        or not np.isfinite(array).all()
    ):
        raise ValueError(f"{name} must be finite [time,channels] with >=240 points")
    return array


def _as_signal_bank(values: np.ndarray) -> np.ndarray:
    """Check raw-series geometry without rescanning the full series per batch."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2 or array.shape[0] < WINDOW or array.shape[1] < 1:
        raise ValueError("raw_signal must have shape [time,channels] with >=240 points")
    return array


def estimate_alignment(
    query_waveform: np.ndarray,
    reference_waveform: np.ndarray,
    *,
    max_lag_columns: int = MAX_LAG_COLUMNS,
) -> AlignmentEstimate:
    """Estimate coarse lag by channel-wise normalized raw-waveform correlation.

    The correlation at lag ``l`` compares ``query[t]`` with ``reference[t+l]``.
    Thus a positive lag means the matching reference patch is to the right of
    the query column.  Lags are sampled at 16 raw points (one ViT patch column).
    Confidence is positive peak strength times the gap to the strongest
    non-neighbouring peak (outside ±1 column), reducing sensitivity to broad
    peaks and avoiding confident anti-correlation. Exact equal maxima use the
    numerically smallest signed lag (the most-negative lag on the ascending grid).
    """
    if isinstance(max_lag_columns, bool) or not 1 <= int(max_lag_columns) <= 7:
        raise ValueError("max_lag_columns must be an integer in [1,7]")
    query = _as_channels(query_waveform, "query_waveform")
    reference = _as_channels(reference_waveform, "reference_waveform")
    if query.shape != reference.shape or query.shape[0] != WINDOW:
        raise ValueError("query and reference waveforms must both have shape [240,C]")

    correlations: list[float] = []
    lag_columns = np.arange(
        -int(max_lag_columns), int(max_lag_columns) + 1, dtype=np.int32
    )
    for lag_column in lag_columns:
        lag = int(lag_column) * POINTS_PER_COLUMN
        if lag >= 0:
            left, right = query[: WINDOW - lag], reference[lag:]
        else:
            left, right = query[-lag:], reference[: WINDOW + lag]
        if len(left) < WINDOW // 2:
            correlations.append(0.0)
            continue
        left_centered = left - left.mean(axis=0, keepdims=True)
        right_centered = right - right.mean(axis=0, keepdims=True)
        numerator = np.sum(left_centered * right_centered, axis=0, dtype=np.float64)
        left_energy = np.sum(np.square(left_centered), axis=0, dtype=np.float64)
        right_energy = np.sum(np.square(right_centered), axis=0, dtype=np.float64)
        denominator = np.sqrt(left_energy * right_energy)
        usable = denominator > 1e-12
        channel_corr = np.zeros(query.shape[1], dtype=np.float64)
        channel_corr[usable] = numerator[usable] / denominator[usable]
        correlations.append(
            float(np.mean(channel_corr[usable])) if usable.any() else 0.0
        )

    values = np.asarray(correlations, dtype=np.float64)
    # Exact correlation ties choose the numerically smallest signed lag (the
    # leftmost/most-negative lag in the ascending lag grid).
    best_index = int(np.flatnonzero(values == np.max(values))[0])
    peak = float(values[best_index])
    separated = np.abs(lag_columns - lag_columns[best_index]) > 1
    runner_up = float(np.max(values[separated])) if separated.any() else peak
    confidence = max(0.0, peak) * max(0.0, peak - runner_up)
    lag_column = int(lag_columns[best_index])
    return AlignmentEstimate(
        shift_columns=lag_column,
        lag_points=lag_column * POINTS_PER_COLUMN,
        peak_correlation=peak,
        confidence=float(confidence),
    )


def _validate_inputs(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    selection: PairSelection,
    query_starts: Sequence[int],
    raw_signal: np.ndarray,
    reference_window_indices: Sequence[int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    query = np.asarray(query_tokens, dtype=np.float32)
    references = np.asanyarray(reference_tokens)
    qstarts = np.asarray(query_starts, dtype=np.int64)
    signal = _as_signal_bank(raw_signal)
    selection.validate(allow_empty_patch=True, allow_empty_query=True)
    if query.shape != (selection.n_queries, PATCH_COUNT, TOKEN_DIM):
        raise ValueError("query_tokens must match [Q,225,896] selection rows")
    if (
        references.ndim != 3
        or references.shape[1:] != (PATCH_COUNT, TOKEN_DIM)
        or references.dtype not in (np.dtype("float16"), np.dtype("float32"))
        or not len(references)
    ):
        raise ValueError("reference_tokens must be float16/float32 [R,225,896]")
    if qstarts.shape != (selection.n_queries,) or np.any(qstarts < 0):
        raise ValueError("query_starts must match selection rows and be nonnegative")
    if not np.isfinite(query).all():
        raise ValueError("query token bank contains nonfinite values")
    if reference_window_indices is None:
        mapping = np.arange(len(references), dtype=np.int64)
    else:
        mapping = np.asarray(reference_window_indices, dtype=np.int64)
        if (
            mapping.ndim != 1
            or np.any(mapping < 0)
            or np.any(mapping >= len(references))
            or np.any(selection.reference_indices[selection.mask] >= len(mapping))
        ):
            raise ValueError("reference_window_indices is malformed or out of range")
    if np.any(selection.reference_starts[selection.mask] + WINDOW > len(signal)):
        raise ValueError("selected reference window extends beyond raw waveform")
    if np.any(qstarts + WINDOW > len(signal)):
        raise ValueError("query window extends beyond raw waveform")
    return query, references, qstarts, signal, mapping


def _control_center(
    aligned_center: int,
    query_start: int,
    reference_start: int,
    seed: int,
    bandwidth: int,
    query_patch: int,
    reference_rank: int,
) -> int | None:
    """Pick a center outside the estimated center's ±1-column neighborhood."""
    lower = int(bandwidth)
    upper = GRID_SIDE - 1 - int(bandwidth)
    candidates = [
        center
        for center in range(lower, upper + 1)
        if abs(center - int(aligned_center)) > 1
    ]
    if not candidates:
        return None
    value = (
        (int(query_start) * 0x9E3779B1)
        ^ (int(reference_start) * 0x85EBCA77)
        ^ int(seed)
        ^ (int(query_patch) * 0xC2B2AE3D)
        ^ (int(reference_rank) * 0x27D4EB2F)
    ) & 0xFFFFFFFF
    value ^= value >> 16
    value = (value * 0x7FEB352D) & 0xFFFFFFFF
    value ^= value >> 15
    return int(candidates[value % len(candidates)])


def _alignment_diagnostic_summary(
    mask: np.ndarray,
    col: np.ndarray,
    center_shift: np.ndarray,
    confidence: np.ndarray,
    reference_starts: np.ndarray,
    query_start: int,
    config: AlignmentConfig,
) -> dict:
    """Summarize lag, clipping, and the realized aligned/control band overlap."""
    mask = np.asarray(mask, dtype=bool)
    shifts = np.asarray(center_shift, dtype=np.int64)
    confidence = np.asarray(confidence, dtype=np.float32)
    starts = np.asarray(reference_starts, dtype=np.int64)
    if shifts.shape != mask.shape or confidence.shape != mask.shape or starts.shape != mask.shape:
        raise ValueError("alignment diagnostics require pair-shaped arrays")

    valid_lag = mask & (confidence >= config.confidence_threshold)
    all_lags = {
        str(lag): int(np.count_nonzero(mask & (shifts == lag)))
        for lag in range(-int(config.max_lag_columns), int(config.max_lag_columns) + 1)
    }
    valid_lags = {
        str(lag): int(np.count_nonzero(valid_lag & (shifts == lag)))
        for lag in range(-int(config.max_lag_columns), int(config.max_lag_columns) + 1)
    }
    lower = int(config.bandwidth)
    upper = GRID_SIDE - 1 - int(config.bandwidth)
    raw_centers = col[:, None] + shifts
    clipped_centers = np.clip(raw_centers, lower, upper)
    clipped = valid_lag & (raw_centers != clipped_centers)

    comparable = 0
    overlap_entries = 0
    intersection_total = 0
    union_total = 0
    jaccard_total = 0.0
    no_control = 0
    rows, ranks = np.nonzero(valid_lag)
    width = 2 * int(config.bandwidth) + 1
    for patch_row, reference_rank in zip(rows, ranks):
        aligned_center = int(clipped_centers[patch_row, reference_rank])
        misaligned_center = _control_center(
            aligned_center,
            int(query_start),
            int(starts[patch_row, reference_rank]),
            int(config.control_seed),
            int(config.bandwidth),
            int(patch_row),
            int(reference_rank),
        )
        if misaligned_center is None:
            no_control += 1
            continue
        separation = abs(aligned_center - int(misaligned_center))
        intersection = max(0, width - separation)
        union = 2 * width - intersection
        comparable += 1
        intersection_total += intersection
        union_total += union
        jaccard_total += intersection / union
        if intersection:
            overlap_entries += 1

    valid_count = int(valid_lag.sum())
    return {
        "alignment_estimated_entries": int(mask.sum()),
        "alignment_valid_lag_entries": valid_count,
        "alignment_all_lag_column_counts": all_lags,
        "alignment_valid_lag_column_counts": valid_lags,
        "alignment_clipped_entries": int(clipped.sum()),
        "alignment_clipping_fraction": (
            float(clipped.sum() / valid_count) if valid_count else 0.0
        ),
        "alignment_band_overlap_comparable_entries": comparable,
        "alignment_band_overlap_entries": overlap_entries,
        "alignment_band_overlap_intersection_candidates": intersection_total,
        "alignment_band_overlap_union_candidates": union_total,
        "alignment_band_overlap_no_control_entries": no_control,
        "alignment_candidate_band_overlap_fraction": (
            float(overlap_entries / comparable) if comparable else 0.0
        ),
        "alignment_candidate_band_mean_jaccard": (
            float(jaccard_total / comparable) if comparable else 0.0
        ),
        "alignment_candidate_band_jaccard_sum": float(jaccard_total),
        "alignment_candidate_band_pooled_jaccard": (
            float(intersection_total / union_total) if union_total else 0.0
        ),
        "alignment_candidate_band_intersection_fraction": (
            float(intersection_total / (width * comparable)) if comparable else 0.0
        ),
    }


def build_pair_gather_plan(
    query_tokens: np.ndarray,
    selection: PairSelection,
    query_start: int,
    raw_signal: np.ndarray,
    *,
    reference_window_indices: Sequence[int] | None,
    mode: str,
    config: AlignmentConfig = AlignmentConfig(),
    alignment_cache: AlignmentCache | None = None,
) -> AlignmentGatherPlan:
    """Plan band/fallback references without reading token rows.

    The returned window/patch indices are suitable for the W2-R sorted,
    deduplicated memmap gather path. No reference token is indexed here.
    """
    if mode not in ("aligned", "misaligned"):
        raise ValueError("gather plans support aligned or misaligned matching")
    config.validate()
    query = np.asarray(query_tokens, dtype=np.float32)
    starts = np.asarray([query_start], dtype=np.int64)
    signal = _as_signal_bank(raw_signal)
    selection.validate(allow_empty_patch=True, allow_empty_query=True)
    if query.shape != (1, PATCH_COUNT, TOKEN_DIM):
        raise ValueError("gather planning accepts one [225,896] query window")
    if not np.isfinite(query).all():
        raise ValueError("query token bank contains nonfinite values")
    if starts[0] < 0 or starts[0] + WINDOW > len(signal):
        raise ValueError("query window extends beyond raw waveform")
    if reference_window_indices is None:
        mapped_count = (
            int(selection.reference_indices[selection.mask].max()) + 1
            if selection.mask.any()
            else 1
        )
        mapping = np.arange(max(mapped_count, 1), dtype=np.int64)
    else:
        mapping = np.asarray(reference_window_indices, dtype=np.int64)
    if (
        mapping.ndim != 1
        or not len(mapping)
        or np.any(mapping < 0)
        or np.any(selection.reference_indices[selection.mask] >= len(mapping))
    ):
        raise ValueError("reference_window_indices is malformed or out of range")
    if np.any(selection.reference_starts[selection.mask] + WINDOW > len(signal)):
        raise ValueError("selected reference window extends beyond raw waveform")

    mask = selection.mask[0].copy()
    ref_ids = selection.reference_indices[0].astype(np.int64, copy=False)
    ref_starts = selection.reference_starts[0].astype(np.int64, copy=False)
    unique_refs = np.unique(ref_ids[mask])
    estimates_by_ref: dict[int, AlignmentEstimate] = {}
    query_wave = signal[int(query_start) : int(query_start) + WINDOW]
    cache_hit_before = alignment_cache.hits if alignment_cache else 0
    cache_miss_before = alignment_cache.misses if alignment_cache else 0
    for ref_id in unique_refs:
        locations = np.argwhere(mask & (ref_ids == ref_id))
        ref_start = int(ref_starts[tuple(locations[0])])
        key = (int(query_start), ref_start)
        estimate = alignment_cache.get(key) if alignment_cache else None
        if estimate is None:
            estimate = estimate_alignment(
                query_wave,
                signal[ref_start : ref_start + WINDOW],
                max_lag_columns=config.max_lag_columns,
            )
            if alignment_cache:
                alignment_cache.put(key, estimate)
        estimates_by_ref[int(ref_id)] = estimate

    row = np.arange(PATCH_COUNT, dtype=np.int64) // GRID_SIDE
    col = np.arange(PATCH_COUNT, dtype=np.int64) % GRID_SIDE
    center_shift = np.zeros((PATCH_COUNT, K_REFERENCES), dtype=np.int16)
    confidence = np.zeros((PATCH_COUNT, K_REFERENCES), dtype=np.float32)
    for ref_id, estimate in estimates_by_ref.items():
        pair_mask = mask & (ref_ids == ref_id)
        center_shift[pair_mask] = np.int16(estimate.shift_columns)
        confidence[pair_mask] = np.float32(estimate.confidence)

    fallback = mask & (confidence < config.confidence_threshold)
    no_control_candidate = np.zeros_like(mask)
    rows, ranks = np.nonzero(mask & ~fallback)
    if len(rows):
        lower_center = int(config.bandwidth)
        upper_center = GRID_SIDE - 1 - int(config.bandwidth)
        estimated_center = np.clip(
            col[rows] + center_shift[rows, ranks],
            lower_center,
            upper_center,
        )
        if mode == "misaligned":
            control_centers = [
                _control_center(
                    int(current_center),
                    int(query_start),
                    int(ref_starts[p, k]),
                    config.control_seed,
                    config.bandwidth,
                    int(p),
                    int(k),
                )
                for current_center, p, k in zip(estimated_center, rows, ranks)
            ]
            legal_control = np.asarray(
                [center is not None for center in control_centers], dtype=bool
            )
            if not legal_control.all():
                no_control_candidate[rows[~legal_control], ranks[~legal_control]] = True
                fallback |= no_control_candidate
            rows = rows[legal_control]
            ranks = ranks[legal_control]
            centers = np.asarray(
                [value for value in control_centers if value is not None],
                dtype=np.int16,
            )
        else:
            centers = estimated_center
    else:
        centers = np.zeros(0, dtype=np.int16)

    candidate_count = 2 * int(config.bandwidth) + 1
    window_rows = np.zeros(
        (PATCH_COUNT, K_REFERENCES, candidate_count), dtype=np.int64
    )
    patch_ids = np.zeros_like(window_rows)
    candidate_mask = np.zeros_like(window_rows, dtype=bool)
    fallback_rows, fallback_ranks = np.nonzero(fallback)
    if len(fallback_rows):
        window_rows[fallback_rows, fallback_ranks, 0] = mapping[
            ref_ids[fallback_rows, fallback_ranks]
        ]
        patch_ids[fallback_rows, fallback_ranks, 0] = selection.patch_indices[0][
            fallback_rows, fallback_ranks
        ]
        candidate_mask[fallback_rows, fallback_ranks, 0] = True

    if len(rows):
        band_offsets = np.arange(
            -config.bandwidth, config.bandwidth + 1, dtype=np.int64
        )
        candidate_cols = centers[:, None] + band_offsets[None, :]
        candidate_rows = row[rows, None]
        candidate_patches = candidate_rows * GRID_SIDE + candidate_cols
        window_rows[rows, ranks] = mapping[ref_ids[rows, ranks], None]
        patch_ids[rows, ranks] = candidate_patches
        candidate_mask[rows, ranks] = True

    alignment_diagnostics = _alignment_diagnostic_summary(
        mask,
        col,
        center_shift,
        confidence,
        ref_starts,
        int(query_start),
        config,
    )
    return AlignmentGatherPlan(
        reference_window_rows=window_rows,
        candidate_patch_ids=patch_ids,
        candidate_mask=candidate_mask,
        fallback_mask=fallback,
        estimates=tuple(estimates_by_ref.values()),
        diagnostics={
            **alignment_diagnostics,
            "valid_entries": int(mask.sum()),
            "fallback_entries": int(fallback.sum()),
            "unique_selected_pairs": int(len(unique_refs)),
            "fallback_unique_pairs": int(
                len({int(ref_ids[p, k]) for p, k in zip(fallback_rows, fallback_ranks)})
            ),
            "fallback_no_control_candidate_entries": int(
                no_control_candidate.sum()
            ),
            "alignment_cache_hits": (
                alignment_cache.hits - cache_hit_before if alignment_cache else 0
            ),
            "alignment_cache_misses": (
                alignment_cache.misses - cache_miss_before if alignment_cache else 0
            ),
        },
    )


def _soft_match_one_query(
    query: np.ndarray,
    reference_bank: np.ndarray,
    mapping: np.ndarray,
    selection: PairSelection,
    query_start: int,
    *,
    raw_signal: np.ndarray,
    mode: str,
    config: AlignmentConfig,
    alignment_cache: AlignmentCache | None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[AlignmentEstimate, ...],
    np.ndarray,
    dict,
]:
    """Vectorized over 225×K; only one query window is resident at a time."""
    if mode not in ("global_argmax", "aligned", "misaligned"):
        raise ValueError("mode must be global_argmax, aligned, or misaligned")
    mask = selection.mask[0].copy()
    refs_out = np.empty(
        (1, PATCH_COUNT, K_REFERENCES, TOKEN_DIM), dtype=np.float32
    )
    distances = selection.distances.astype(np.float32, copy=True)
    if mode == "global_argmax":
        refs_out = np.asarray(
            gather_selected_reference_tokens(selection, reference_bank, mapping),
            dtype=np.float32,
        )
        return (
            refs_out,
            distances,
            mask,
            (),
            np.zeros_like(mask),
            {
                "valid_entries": int(mask.sum()),
                "fallback_entries": 0,
                "unique_selected_pairs": 0,
                "fallback_unique_pairs": 0,
                "fallback_no_control_candidate_entries": 0,
                "selected_patch_same_as_global_entries": int(mask.sum()),
                "alignment_cache_hits": 0,
                "alignment_cache_misses": 0,
            },
        )

    ref_ids = selection.reference_indices[0].astype(np.int64, copy=False)
    ref_starts = selection.reference_starts[0].astype(np.int64, copy=False)
    unique_refs = np.unique(ref_ids[mask])
    estimates_by_ref: dict[int, AlignmentEstimate] = {}
    query_wave = raw_signal[int(query_start) : int(query_start) + WINDOW]
    cache_hit_before = alignment_cache.hits if alignment_cache else 0
    cache_miss_before = alignment_cache.misses if alignment_cache else 0
    for ref_id in unique_refs:
        locations = np.argwhere(mask & (ref_ids == ref_id))
        ref_start = int(ref_starts[tuple(locations[0])])
        key = (int(query_start), ref_start)
        estimate = alignment_cache.get(key) if alignment_cache else None
        if estimate is None:
            ref_wave = raw_signal[ref_start : ref_start + WINDOW]
            estimate = estimate_alignment(
                query_wave,
                ref_wave,
                max_lag_columns=config.max_lag_columns,
            )
            if alignment_cache:
                alignment_cache.put(key, estimate)
        estimates_by_ref[int(ref_id)] = estimate

    row = np.arange(PATCH_COUNT, dtype=np.int64) // GRID_SIDE
    col = np.arange(PATCH_COUNT, dtype=np.int64) % GRID_SIDE
    center_shift = np.zeros((PATCH_COUNT, K_REFERENCES), dtype=np.int16)
    confidence = np.zeros((PATCH_COUNT, K_REFERENCES), dtype=np.float32)
    estimates: list[AlignmentEstimate] = []
    for ref_id, estimate in estimates_by_ref.items():
        pair_mask = mask & (ref_ids == ref_id)
        center_shift[pair_mask] = np.int16(estimate.shift_columns)
        confidence[pair_mask] = np.float32(estimate.confidence)
        estimates.append(estimate)

    alignment_diagnostics = _alignment_diagnostic_summary(
        mask,
        np.arange(PATCH_COUNT, dtype=np.int64) % GRID_SIDE,
        center_shift,
        confidence,
        ref_starts,
        int(query_start),
        config,
    )
    fallback = mask & (confidence < config.confidence_threshold)
    selected_patch_same = int(fallback.sum())
    no_control_candidate = np.zeros_like(mask)
    rows, ranks = np.nonzero(mask & ~fallback)
    if len(rows):
        lower_center = int(config.bandwidth)
        upper_center = GRID_SIDE - 1 - int(config.bandwidth)
        estimated_center = np.clip(
            col[rows] + center_shift[rows, ranks],
            lower_center,
            upper_center,
        )
        if mode == "misaligned":
            control_centers = [
                _control_center(
                    int(current_center),
                    int(query_start),
                    int(ref_starts[p, k]),
                    config.control_seed,
                    config.bandwidth,
                    int(p),
                    int(k),
                )
                for current_center, p, k in zip(estimated_center, rows, ranks)
            ]
            legal_control = np.asarray(
                [center is not None for center in control_centers], dtype=bool
            )
            if not legal_control.all():
                no_control_candidate[rows[~legal_control], ranks[~legal_control]] = True
                fallback |= no_control_candidate
                selected_patch_same += int(no_control_candidate.sum())
            rows = rows[legal_control]
            ranks = ranks[legal_control]
            center = np.asarray(
                [value for value in control_centers if value is not None],
                dtype=np.int16,
            )
        else:
            center = estimated_center

    # Low-confidence pairs and misalign pairs without a legal center use the
    # exact frozen W2-R full-grid argmax.
    fallback_rows, fallback_ranks = np.nonzero(fallback)
    if len(fallback_rows):
        fallback_ref_ids = mapping[ref_ids[fallback_rows, fallback_ranks]]
        fallback_patch_ids = selection.patch_indices[0][
            fallback_rows, fallback_ranks
        ]
        refs_out[0, fallback_rows, fallback_ranks] = np.asarray(
            reference_bank[fallback_ref_ids, fallback_patch_ids],
            dtype=np.float32,
        )

    if len(rows):
        candidate_offsets = np.arange(
            -config.bandwidth, config.bandwidth + 1, dtype=np.int16
        )
        candidate_cols = center[:, None] + candidate_offsets[None, :]
        candidate_rows = np.broadcast_to(row[rows, None], candidate_cols.shape)
        candidate_patch_ids = candidate_rows * GRID_SIDE + candidate_cols
        mapped_ref_ids = mapping[ref_ids[rows, ranks]]
        flat_reference = reference_bank.reshape(-1, TOKEN_DIM)
        candidate_flat_rows = (
            mapped_ref_ids[:, None] * PATCH_COUNT + candidate_patch_ids
        )
        candidates = np.asarray(
            flat_reference[candidate_flat_rows], dtype=np.float32
        )
        similarities = np.einsum(
            "nd,ncd->nc",
            query[0, rows],
            candidates,
            optimize=True,
        )
        best_candidate = np.argmax(similarities, axis=1)
        best_patch_ids = candidate_patch_ids[
            np.arange(len(rows)), best_candidate
        ]
        selected_patch_same += int(
            np.sum(best_patch_ids == selection.patch_indices[0, rows, ranks])
        )
        logits = similarities / np.float32(config.temperature)
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits).astype(np.float32)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-30)
        matched = np.einsum("nc,ncd->nd", weights, candidates, optimize=True)
        expected_similarity = np.sum(similarities * weights, axis=1)
        refs_out[0, rows, ranks] = matched
        distances[0, rows, ranks] = np.clip(
            0.5 * (1.0 - expected_similarity), 0.0, 1.0
        )

    # Masked padding must remain exact zero after all operations.
    refs_out[0, ~mask] = 0.0
    distances[0, ~mask] = 0.0
    if not np.isfinite(refs_out).all() or not np.isfinite(distances).all():
        raise FloatingPointError("soft-matched pair features are nonfinite")
    if np.any(refs_out[0, ~mask] != 0) or np.any(distances[0, ~mask] != 0):
        raise AssertionError("soft matching changed masked padding")
    return (
        refs_out,
        distances,
        mask,
        tuple(estimates),
        fallback,
        {
            "valid_entries": int(mask.sum()),
            "fallback_entries": int(fallback.sum()),
            "unique_selected_pairs": int(len(unique_refs)),
            "fallback_unique_pairs": int(
                len(
                    {
                        int(ref_ids[p, k])
                        for p, k in zip(fallback_rows, fallback_ranks)
                    }
                )
            ),
            "fallback_no_control_candidate_entries": int(
                no_control_candidate.sum()
            ),
            "selected_patch_same_as_global_entries": selected_patch_same,
            "alignment_cache_hits": (
                alignment_cache.hits - cache_hit_before if alignment_cache else 0
            ),
            "alignment_cache_misses": (
                alignment_cache.misses - cache_miss_before if alignment_cache else 0
            ),
            **alignment_diagnostics,
        },
    )


def build_pair_view(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    selection: PairSelection,
    query_starts: Sequence[int],
    raw_signal: np.ndarray,
    *,
    mode: str,
    reference_window_indices: Sequence[int] | None = None,
    config: AlignmentConfig = AlignmentConfig(),
    alignment_cache: AlignmentCache | None = None,
) -> tuple[PairFeatureView, tuple[tuple[AlignmentEstimate, ...], ...], dict]:
    """Materialize only one arm's view, avoiding work for unused controls."""
    mode_to_name = {
        "global_argmax": "global_argmax",
        "aligned": "estimated_alignment_band",
        "misaligned": "same_width_misaligned_band",
    }
    if mode not in mode_to_name:
        raise ValueError(f"unsupported pair matching mode: {mode}")
    config.validate()
    query, references, qstarts, signal, mapping = _validate_inputs(
        query_tokens,
        reference_tokens,
        selection,
        query_starts,
        raw_signal,
        reference_window_indices,
    )
    if mode == "global_argmax":
        tokens = gather_selected_reference_tokens(selection, references, mapping)
        view = PairFeatureView(
            reference_tokens=np.asarray(tokens, dtype=np.float32),
            distances=selection.distances.astype(np.float32, copy=True),
            delta_t_points=selection.delta_t.astype(np.float32, copy=True),
            mask=selection.mask.copy(),
            fallback_mask=np.zeros_like(selection.mask),
            match_mode=mode_to_name[mode],
        )
        totals = {
            "valid_entries": int(selection.mask.sum()),
            "fallback_entries": 0,
            "unique_selected_pairs": 0,
            "fallback_unique_pairs": 0,
            "fallback_no_control_candidate_entries": 0,
            "selected_patch_same_as_global_entries": int(selection.mask.sum()),
            "alignment_cache_hits": 0,
            "alignment_cache_misses": 0,
            "alignment_estimated_entries": 0,
            "alignment_valid_lag_entries": 0,
            "alignment_clipped_entries": 0,
            "alignment_band_overlap_comparable_entries": 0,
            "alignment_band_overlap_entries": 0,
            "alignment_band_overlap_intersection_candidates": 0,
            "alignment_band_overlap_union_candidates": 0,
            "alignment_band_overlap_no_control_entries": 0,
            "alignment_all_lag_column_counts": {},
            "alignment_valid_lag_column_counts": {},
            "alignment_candidate_band_jaccard_sum": 0.0,
        }
        estimates_rows: tuple[tuple[AlignmentEstimate, ...], ...] = tuple(
            () for _ in range(selection.n_queries)
        )
    else:
        tokens = np.zeros(
            (selection.n_queries, PATCH_COUNT, K_REFERENCES, TOKEN_DIM),
            dtype=np.float32,
        )
        distances = np.zeros_like(selection.distances, dtype=np.float32)
        fallback_mask = np.zeros_like(selection.mask)
        estimates_rows_list = []
        totals = {
            "valid_entries": 0,
            "fallback_entries": 0,
            "unique_selected_pairs": 0,
            "fallback_unique_pairs": 0,
            "fallback_no_control_candidate_entries": 0,
            "selected_patch_same_as_global_entries": 0,
            "alignment_cache_hits": 0,
            "alignment_cache_misses": 0,
            "alignment_estimated_entries": 0,
            "alignment_valid_lag_entries": 0,
            "alignment_clipped_entries": 0,
            "alignment_band_overlap_comparable_entries": 0,
            "alignment_band_overlap_entries": 0,
            "alignment_band_overlap_intersection_candidates": 0,
            "alignment_band_overlap_union_candidates": 0,
            "alignment_band_overlap_no_control_entries": 0,
            "alignment_all_lag_column_counts": {},
            "alignment_valid_lag_column_counts": {},
            "alignment_candidate_band_jaccard_sum": 0.0,
        }
        cache = alignment_cache or AlignmentCache()
        # One query at a time bounds temporary memory for realistic batches.
        for qi in range(selection.n_queries):
            row = PairSelection(
                selection.reference_indices[qi : qi + 1].copy(),
                selection.reference_starts[qi : qi + 1].copy(),
                selection.patch_indices[qi : qi + 1].copy(),
                selection.distances[qi : qi + 1].copy(),
                selection.delta_t[qi : qi + 1].copy(),
                selection.mask[qi : qi + 1].copy(),
            )
            matched = _soft_match_one_query(
                query[qi : qi + 1],
                references,
                mapping,
                row,
                int(qstarts[qi]),
                raw_signal=signal,
                mode=mode,
                config=config,
                alignment_cache=cache,
            )
            tokens[qi] = matched[0][0]
            distances[qi] = matched[1][0]
            fallback_mask[qi] = matched[4][0]
            for key in totals:
                if key in (
                    "alignment_all_lag_column_counts",
                    "alignment_valid_lag_column_counts",
                ):
                    for lag, count in matched[5][key].items():
                        totals[key][lag] = totals[key].get(lag, 0) + int(count)
                elif key == "alignment_candidate_band_jaccard_sum":
                    totals[key] += float(matched[5][key])
                else:
                    totals[key] += int(matched[5][key])
            estimates_rows_list.append(matched[3])
        estimates_rows = tuple(estimates_rows_list)
        view = PairFeatureView(
            tokens,
            distances,
            selection.delta_t.astype(np.float32, copy=True),
            selection.mask.copy(),
            fallback_mask,
            mode_to_name[mode],
        )

    if not np.array_equal(view.mask, selection.mask):
        raise AssertionError("matching condition changed the frozen W2-R mask")
    if not np.array_equal(
        view.delta_t_points[view.mask], selection.delta_t[view.mask]
    ):
        raise AssertionError("matching condition changed selected reference times")
    valid_entries = totals["valid_entries"]
    diagnostics = {
        **totals,
        "fallback_fraction": (
            totals["fallback_entries"] / valid_entries if valid_entries else 0.0
        ),
        "bandwidth": int(config.bandwidth),
        "band_candidate_count": 2 * int(config.bandwidth) + 1,
        "candidate_width_fixed": True,
        "temperature": float(config.temperature),
        "confidence_threshold": float(config.confidence_threshold),
        "control_seed": int(config.control_seed),
        "confidence_is_label_free": True,
        "reference_count_and_mask_multiplier": 1.0,
        "matching_mode": mode,
        "alignment_clipping_fraction": (
            totals["alignment_clipped_entries"]
            / totals["alignment_valid_lag_entries"]
            if totals["alignment_valid_lag_entries"]
            else 0.0
        ),
        "alignment_candidate_band_overlap_fraction": (
            totals["alignment_band_overlap_entries"]
            / totals["alignment_band_overlap_comparable_entries"]
            if totals["alignment_band_overlap_comparable_entries"]
            else 0.0
        ),
        "alignment_candidate_band_mean_jaccard": (
            totals["alignment_candidate_band_jaccard_sum"]
            / totals["alignment_band_overlap_comparable_entries"]
            if totals["alignment_band_overlap_comparable_entries"]
            else 0.0
        ),
        "alignment_candidate_band_pooled_jaccard": (
            totals["alignment_band_overlap_intersection_candidates"]
            / totals["alignment_band_overlap_union_candidates"]
            if totals["alignment_band_overlap_union_candidates"]
            else 0.0
        ),
        "alignment_candidate_band_intersection_fraction": (
            totals["alignment_band_overlap_intersection_candidates"]
            / (
                (2 * int(config.bandwidth) + 1)
                * totals["alignment_band_overlap_comparable_entries"]
            )
            if totals["alignment_band_overlap_comparable_entries"]
            else 0.0
        ),
    }
    return view, estimates_rows, diagnostics


def build_pair_views(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    selection: PairSelection,
    query_starts: Sequence[int],
    raw_signal: np.ndarray,
    *,
    reference_window_indices: Sequence[int] | None = None,
    config: AlignmentConfig = AlignmentConfig(),
    alignment_cache: AlignmentCache | None = None,
) -> PairFeatureViews:
    """Build global, estimated-alignment and same-width misaligned views.

    All views use the exact same W2-R ``PairSelection``.  No view reselects a
    reference, changes K, applies a second de-duplication rule, or changes the
    validity mask.  ``reference_window_indices`` is the W2-R disk-store map
    from its sampled reference bank into the full token memmap.
    """
    cache = alignment_cache or AlignmentCache()
    global_view, _, _ = build_pair_view(
        query_tokens,
        reference_tokens,
        selection,
        query_starts,
        raw_signal,
        mode="global_argmax",
        reference_window_indices=reference_window_indices,
        config=config,
        alignment_cache=cache,
    )
    aligned_view, estimates, diagnostics = build_pair_view(
        query_tokens,
        reference_tokens,
        selection,
        query_starts,
        raw_signal,
        mode="aligned",
        reference_window_indices=reference_window_indices,
        config=config,
        alignment_cache=cache,
    )
    misaligned_view, _, _ = build_pair_view(
        query_tokens,
        reference_tokens,
        selection,
        query_starts,
        raw_signal,
        mode="misaligned",
        reference_window_indices=reference_window_indices,
        config=config,
        alignment_cache=cache,
    )
    return PairFeatureViews(
        global_view,
        aligned_view,
        misaligned_view,
        estimates,
        diagnostics,
    )


__all__ = [
    "ALLOWED_BANDWIDTHS",
    "AlignmentCache",
    "AlignmentConfig",
    "AlignmentEstimate",
    "PairFeatureView",
    "PairFeatureViews",
    "build_pair_view",
    "build_pair_views",
    "estimate_alignment",
]
