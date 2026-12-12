"""W2-R-compatible batches with label-free, raw-waveform pair alignment."""
from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
W2R_DIR = HERE.parent / "S6_W2R"
if str(W2R_DIR) not in sys.path:
    sys.path.insert(0, str(W2R_DIR))

from w2r_data import W2RBatchSource, assert_rss_limit  # noqa: E402
from w2r_selection import PATCH_COUNT, TOKEN_DIM, slice_pair_selection  # noqa: E402

try:
    from .alignment import (  # noqa: E402
        AlignmentCache,
        AlignmentConfig,
        build_pair_gather_plan,
    )
    from .align_contract import ALIGNMENT_ARMS, ARM_MATCH_MODE  # noqa: E402
except ImportError:  # direct script/test invocation from this directory
    from alignment import (  # noqa: E402
        AlignmentCache,
        AlignmentConfig,
        build_pair_gather_plan,
    )
    from align_contract import ALIGNMENT_ARMS, ARM_MATCH_MODE  # noqa: E402


def load_raw_signal_column(
    data_dir: str | Path,
    sequence: str,
    *,
    expected_length: int | None = None,
    crop: bool = False,
) -> np.ndarray:
    """Compatibility re-export; implementation lives in torch-free raw_signal.py."""
    try:
        from .raw_signal import load_raw_signal_column as _load
    except ImportError:
        from raw_signal import load_raw_signal_column as _load
    return _load(
        data_dir,
        sequence,
        expected_length=expected_length,
        crop=crop,
    )


def _checked_signal(value: np.ndarray, name: str) -> np.ndarray:
    signal = np.asarray(value, dtype=np.float32)
    if signal.ndim == 1:
        signal = signal[:, None]
    if (
        signal.ndim != 2
        or signal.shape[0] < 240
        or signal.shape[1] < 1
        or not np.isfinite(signal).all()
    ):
        raise ValueError(f"{name}: raw signal must be finite [time,channels]")
    return signal


class AlignmentBatchSource(W2RBatchSource):
    """Same W2-R group draws/targets, but a selected arm-specific pair view.

    ``labels_by_sequence`` is passed only to W2-R's target builder.  Matching
    calls receive tokens, starts, the original ``PairSelection``, and the raw
    ``Data`` signal column; no label/event array is forwarded to alignment.
    """

    def __init__(
        self,
        feature_by_sequence: dict,
        labels_by_sequence: dict[str, Sequence[int]],
        group_by_sequence: dict[str, str],
        raw_signal_by_sequence: Mapping[str, np.ndarray],
        arm: str,
        *,
        alignment_config: AlignmentConfig = AlignmentConfig(),
        alignment_cache_entries: int = 100_000,
        standardizer=None,
        max_rss_gib: float | None = None,
        token_bank: np.ndarray | None = None,
        token_window_offsets: Mapping[str, int] | None = None,
    ):
        if arm not in ALIGNMENT_ARMS:
            raise ValueError(f"unknown S6_ALIGN arm: {arm}")
        alignment_config.validate()
        match_mode = ARM_MATCH_MODE[arm]
        needs_raw_signal = match_mode in ("aligned", "misaligned")
        if needs_raw_signal and set(raw_signal_by_sequence) != set(feature_by_sequence):
            raise ValueError("raw-signal and W2-R feature sequence sets must match")
        if not needs_raw_signal and raw_signal_by_sequence and (
            set(raw_signal_by_sequence) != set(feature_by_sequence)
        ):
            raise ValueError("provided raw-signal and feature sequence sets differ")
        # Use W2-R's exact selection/intervention, scaler, group sampling,
        # target reduction, and pair-bank mapping. The matching arm is applied
        # only after this common source has frozen its selections.
        super().__init__(
            feature_by_sequence,
            labels_by_sequence,
            group_by_sequence,
            "B" if arm == "B" else "C",
            standardizer=standardizer,
            max_rss_gib=max_rss_gib,
            token_bank=token_bank,
            token_window_offsets=token_window_offsets,
        )
        self.arm = arm
        self.match_mode = match_mode
        self.alignment_config = alignment_config
        self.raw_signal_by_sequence = {
            str(name): _checked_signal(raw_signal_by_sequence[name], str(name))
            for name in raw_signal_by_sequence
        }
        self.alignment_caches = {
            str(name): AlignmentCache(alignment_cache_entries)
            for name in feature_by_sequence
        }
        self.alignment_totals: Counter = Counter()
        self.alignment_lag_counts = {
            "alignment_all_lag_column_counts": Counter(),
            "alignment_valid_lag_column_counts": Counter(),
        }
        self.alignment_candidate_jaccard_sum = 0.0

    def _build_batch(self, samples, weights) -> dict:
        assert_rss_limit(self.max_rss_gib)
        if self.match_mode in ("aligned", "misaligned"):
            # The alignment view replaces W2-R's argmax candidate tensor. Build
            # the identical targets/query/e batch directly so that the base
            # source does not first read and materialize a throwaway C-full bank.
            selection_rows = [
                slice_pair_selection(
                    self.selection_by_sequence[sequence], [int(window_index)]
                )
                for sequence, window_index in samples
            ]
            batch = {
                "query_tokens": np.stack(
                    [
                        self.features[sequence].query_tokens[int(window_index)]
                        for sequence, window_index in samples
                    ]
                ).astype(np.float32, copy=False),
                "e_features": np.stack(
                    [
                        self.e_features[sequence][int(window_index)]
                        for sequence, window_index in samples
                    ]
                ).astype(np.float32, copy=False),
                "targets": np.stack(
                    [
                        self.targets[sequence][int(window_index)]
                        for sequence, window_index in samples
                    ]
                ).astype(np.float32, copy=False),
                "weights": np.asarray(weights, dtype=np.float32),
                "distances": np.concatenate(
                    [row.distances for row in selection_rows], axis=0
                ),
                "delta_t_points": np.concatenate(
                    [row.delta_t for row in selection_rows], axis=0
                ),
                "mask": np.concatenate(
                    [row.mask for row in selection_rows], axis=0
                ),
            }
        else:
            batch = super()._build_batch(samples, weights)
        if self.match_mode not in ("aligned", "misaligned"):
            return batch
        batch_size = len(samples)
        pair_distances = np.asarray(batch["distances"], dtype=np.float32).copy()
        pair_masks = np.asarray(batch["mask"], dtype=bool)
        fallback_masks = np.zeros_like(pair_masks)
        candidate_count = 2 * int(self.alignment_config.bandwidth) + 1
        candidate_file_rows = np.zeros(
            (batch_size, PATCH_COUNT, 8, candidate_count), dtype=np.int64
        )
        candidate_masks = np.zeros_like(candidate_file_rows, dtype=bool)
        candidate_indices = np.zeros(candidate_file_rows.shape, dtype=np.int32)
        plan_diagnostics: Counter = Counter()
        local_candidate_chunks = []
        local_candidate_count = 0
        for batch_index, (sequence, window_index) in enumerate(samples):
            feature = self.features[sequence]
            index = int(window_index)
            row_selection = slice_pair_selection(
                self.selection_by_sequence[sequence], [index]
            )
            plan = build_pair_gather_plan(
                batch["query_tokens"][batch_index : batch_index + 1],
                row_selection,
                int(feature.starts[index]),
                self.raw_signal_by_sequence[sequence],
                reference_window_indices=(
                    self.reference_window_indices_by_sequence[sequence]
                ),
                mode=self.match_mode,
                config=self.alignment_config,
                alignment_cache=self.alignment_caches[sequence],
            )
            bank_sequence = str(
                self.intervention_receipts.get(sequence, {}).get(
                    "donor_sequence", sequence
                )
            )
            active = plan.candidate_mask
            candidate_masks[batch_index] = active
            fallback_masks[batch_index] = plan.fallback_mask
            if self.token_bank is not None:
                sequence_offset = int(self.token_window_offsets[bank_sequence])
                candidate_file_rows[batch_index] = (
                    sequence_offset * PATCH_COUNT
                    + plan.reference_window_rows * PATCH_COUNT
                    + plan.candidate_patch_ids
                )
            elif active.any():
                local_bank = self.reference_bank_by_sequence[sequence]
                local_windows = plan.reference_window_rows[active]
                local_patches = plan.candidate_patch_ids[active]
                local_candidate_chunks.append(
                    np.asarray(local_bank[local_windows, local_patches])
                )
                active_count = int(active.sum())
                candidate_indices[batch_index][active] = np.arange(
                    local_candidate_count,
                    local_candidate_count + active_count,
                    dtype=np.int32,
                )
                local_candidate_count += active_count
            for key, value in plan.diagnostics.items():
                if key in self.alignment_lag_counts:
                    self.alignment_lag_counts[key].update(value)
                elif key == "alignment_candidate_band_jaccard_sum":
                    self.alignment_candidate_jaccard_sum += float(value)
                elif isinstance(value, (int, np.integer, bool, np.bool_)):
                    plan_diagnostics[key] += int(value)
            plan_diagnostics["fallback_exact_c_full_patch_entries"] += int(
                plan.diagnostics["fallback_entries"]
            )

        if not np.array_equal(pair_masks, batch["mask"]):
            raise AssertionError("alignment changed the W2-R reference-validity mask")
        if np.any(candidate_masks & ~pair_masks[..., None]):
            raise AssertionError("invalid W2-R pairs received alignment candidates")

        flattened_active_rows = candidate_file_rows[candidate_masks]
        if self.token_bank is not None and len(flattened_active_rows):
            if (
                np.any(flattened_active_rows < 0)
                or np.any(
                    flattened_active_rows
                    >= self.token_bank.shape[0] * PATCH_COUNT
                )
            ):
                raise IndexError("alignment candidate row is outside the token store")
            unique_file_rows, inverse = np.unique(
                flattened_active_rows, return_inverse=True
            )
            token_read_started = time.perf_counter()
            candidate_tokens = np.ascontiguousarray(
                self.token_bank.reshape(-1, TOKEN_DIM)[unique_file_rows]
            )
            token_read_seconds = time.perf_counter() - token_read_started
            candidate_indices[candidate_masks] = inverse.astype(
                np.int32, copy=False
            )
        elif self.token_bank is None and local_candidate_chunks:
            unique_file_rows = np.zeros(0, dtype=np.int64)
            candidate_tokens = np.ascontiguousarray(
                np.concatenate(local_candidate_chunks, axis=0)
            )
            token_read_seconds = 0.0
        else:
            unique_file_rows = np.zeros(0, dtype=np.int64)
            candidate_tokens = np.zeros(
                (1, TOKEN_DIM),
                dtype=(self.token_bank.dtype if self.token_bank is not None else np.float16),
            )
            token_read_seconds = 0.0

        batch["reference_candidate_tokens"] = candidate_tokens
        batch["reference_candidate_indices"] = candidate_indices
        batch["reference_candidate_mask"] = candidate_masks
        batch["fallback_mask"] = fallback_masks
        batch["_alignment_temperature"] = float(
            self.alignment_config.temperature
        )
        batch["distances"] = pair_distances
        batch["mask"] = pair_masks
        batch["_pair_token_read_seconds"] = float(token_read_seconds)
        batch["_pair_selected_row_count"] = int(candidate_masks.sum())
        batch["_pair_unique_file_row_count"] = int(
            len(unique_file_rows)
            if self.token_bank is not None
            else len(candidate_tokens)
        )
        batch["_pair_io_mode"] = (
            "alignment-sorted-deduplicated-memmap"
            if self.token_bank is not None
            else "alignment-local-bank-gather"
        )
        self.alignment_totals.update(
            {
                key: int(plan_diagnostics[key])
                for key in (
                    "valid_entries",
                    "fallback_entries",
                    "unique_selected_pairs",
                "fallback_unique_pairs",
                "fallback_no_control_candidate_entries",
                "fallback_exact_c_full_patch_entries",
                "alignment_cache_hits",
                "alignment_cache_misses",
                "alignment_estimated_entries",
                "alignment_valid_lag_entries",
                "alignment_clipped_entries",
                "alignment_band_overlap_comparable_entries",
                "alignment_band_overlap_entries",
                "alignment_band_overlap_intersection_candidates",
                "alignment_band_overlap_union_candidates",
                "alignment_band_overlap_no_control_entries",
            )
            }
        )
        # Δt comes from the original selected reference windows and is not
        # recomputed from the alignment shift.
        if self.max_rss_gib is not None:
            self._release_token_map_residency()
        assert_rss_limit(self.max_rss_gib)
        return batch

    def alignment_receipt(self) -> dict:
        valid = int(self.alignment_totals["valid_entries"])
        return {
            "arm": self.arm,
            "matching_mode": self.match_mode,
            "bandwidth": self.alignment_config.bandwidth,
            "temperature": self.alignment_config.temperature,
            "confidence_threshold": self.alignment_config.confidence_threshold,
            "control_seed": self.alignment_config.control_seed,
            **{key: int(value) for key, value in self.alignment_totals.items()},
            "fallback_fraction": (
                float(self.alignment_totals["fallback_entries"] / valid)
                if valid
                else 0.0
            ),
            "valid_lag_column_counts": {
                key: int(value)
                for key, value in sorted(
                    self.alignment_lag_counts[
                        "alignment_valid_lag_column_counts"
                    ].items(),
                    key=lambda item: int(item[0]),
                )
            },
            "all_estimated_lag_column_counts": {
                key: int(value)
                for key, value in sorted(
                    self.alignment_lag_counts[
                        "alignment_all_lag_column_counts"
                    ].items(),
                    key=lambda item: int(item[0]),
                )
            },
            "boundary_clipping_fraction": (
                float(
                    self.alignment_totals["alignment_clipped_entries"]
                    / self.alignment_totals["alignment_valid_lag_entries"]
                )
                if self.alignment_totals["alignment_valid_lag_entries"]
                else 0.0
            ),
            "candidate_band_overlap_fraction": (
                float(
                    self.alignment_totals["alignment_band_overlap_entries"]
                    / self.alignment_totals[
                        "alignment_band_overlap_comparable_entries"
                    ]
                )
                if self.alignment_totals[
                    "alignment_band_overlap_comparable_entries"
                ]
                else 0.0
            ),
            "candidate_band_mean_jaccard": (
                float(
                    self.alignment_candidate_jaccard_sum
                    / self.alignment_totals[
                        "alignment_band_overlap_comparable_entries"
                    ]
                )
                if self.alignment_totals[
                    "alignment_band_overlap_comparable_entries"
                ]
                else 0.0
            ),
            "c_full_same_top_patch_fraction": None,
            "c_full_same_top_patch_note": (
                "not computed in token-free gather planning; reported from OOF inference"
            ),
        }


__all__ = ["AlignmentBatchSource", "load_raw_signal_column"]
