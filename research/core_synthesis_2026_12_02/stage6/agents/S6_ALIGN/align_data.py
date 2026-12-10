"""W2-R-compatible batches with label-free, raw-waveform pair alignment."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
W2R_DIR = HERE.parent / "S6_W2R"
if str(W2R_DIR) not in sys.path:
    sys.path.insert(0, str(W2R_DIR))

from w2r_data import W2RBatchSource  # noqa: E402
from w2r_selection import slice_pair_selection  # noqa: E402

try:
    from .alignment import (  # noqa: E402
        AlignmentCache,
        AlignmentConfig,
        build_pair_views,
    )
    from .align_contract import ALIGNMENT_ARMS, ARM_MATCH_MODE  # noqa: E402
except ImportError:  # direct script/test invocation from this directory
    from alignment import AlignmentCache, AlignmentConfig, build_pair_views  # noqa: E402
    from align_contract import ALIGNMENT_ARMS, ARM_MATCH_MODE  # noqa: E402


def load_raw_signal_column(data_dir: str | Path, sequence: str) -> np.ndarray:
    """Compatibility re-export; implementation lives in torch-free raw_signal.py."""
    try:
        from .raw_signal import load_raw_signal_column as _load
    except ImportError:
        from raw_signal import load_raw_signal_column as _load
    return _load(data_dir, sequence)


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
    ):
        if arm not in ALIGNMENT_ARMS:
            raise ValueError(f"unknown S6_ALIGN arm: {arm}")
        alignment_config.validate()
        if set(raw_signal_by_sequence) != set(feature_by_sequence):
            raise ValueError("raw-signal and W2-R feature sequence sets must match")
        # Use W2-R's exact C selection/intervention, scaler, group sampling,
        # target reduction, and pair-bank mapping. The matching arm is applied
        # only after this common source has frozen its selections.
        super().__init__(
            feature_by_sequence,
            labels_by_sequence,
            group_by_sequence,
            "C",
            standardizer=standardizer,
            max_rss_gib=max_rss_gib,
        )
        self.arm = arm
        self.match_mode = ARM_MATCH_MODE[arm]
        self.alignment_config = alignment_config
        self.raw_signal_by_sequence = {
            str(name): _checked_signal(value, str(name))
            for name, value in raw_signal_by_sequence.items()
        }
        self.alignment_caches = {
            str(name): AlignmentCache(alignment_cache_entries)
            for name in feature_by_sequence
        }
        self.alignment_totals: Counter = Counter()

    def _build_batch(self, samples, weights) -> dict:
        batch = super()._build_batch(samples, weights)
        if self.match_mode == "global_argmax":
            return batch

        # Drop W2-R's one-token-per-pair gather before constructing the band
        # version, keeping peak batch memory close to the original C arm.
        batch.pop("reference_tokens", None)
        batch_size = len(samples)
        pair_tokens = np.zeros(
            (batch_size, 225, 8, 896), dtype=np.float32
        )
        pair_distances = np.zeros((batch_size, 225, 8), dtype=np.float32)
        pair_masks = np.zeros((batch_size, 225, 8), dtype=bool)

        for batch_index, (sequence, window_index) in enumerate(samples):
            feature = self.features[sequence]
            index = int(window_index)
            row_selection = slice_pair_selection(
                self.selection_by_sequence[sequence], [index]
            )
            views = build_pair_views(
                batch["query_tokens"][batch_index : batch_index + 1],
                self.reference_bank_by_sequence[sequence],
                row_selection,
                [int(feature.starts[index])],
                self.raw_signal_by_sequence[sequence],
                reference_window_indices=(
                    self.reference_window_indices_by_sequence[sequence]
                ),
                config=self.alignment_config,
                alignment_cache=self.alignment_caches[sequence],
            )
            view = (
                views.aligned
                if self.match_mode == "aligned"
                else views.misaligned
            )
            pair_tokens[batch_index] = view.reference_tokens[0]
            pair_distances[batch_index] = view.distances[0]
            pair_masks[batch_index] = view.mask[0]
            self.alignment_totals.update(
                {
                    key: int(views.diagnostics[key])
                    for key in (
                        "valid_entries",
                        "fallback_entries",
                        "unique_selected_pairs",
                        "fallback_unique_pairs",
                        "alignment_cache_hits",
                        "alignment_cache_misses",
                    )
                }
            )

        if not np.array_equal(pair_masks, batch["mask"]):
            raise AssertionError("alignment changed the W2-R reference-validity mask")
        batch["reference_tokens"] = pair_tokens
        batch["distances"] = pair_distances
        batch["mask"] = pair_masks
        # Δt comes from the original selected reference windows and is not
        # recomputed from the alignment shift.
        return batch

    def alignment_receipt(self) -> dict:
        valid = int(self.alignment_totals["valid_entries"])
        return {
            "arm": self.arm,
            "matching_mode": self.match_mode,
            "bandwidth": self.alignment_config.bandwidth,
            "temperature": self.alignment_config.temperature,
            "confidence_threshold": self.alignment_config.confidence_threshold,
            **{key: int(value) for key, value in self.alignment_totals.items()},
            "fallback_fraction": (
                float(self.alignment_totals["fallback_entries"] / valid)
                if valid
                else 0.0
            ),
        }


__all__ = ["AlignmentBatchSource", "load_raw_signal_column"]
