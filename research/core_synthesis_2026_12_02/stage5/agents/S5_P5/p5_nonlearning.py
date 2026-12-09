"""S5-P5 non-learning diagnostic arms; no labels or performance metrics."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from rr_features import (
    PATCH_COUNT,
    WINDOW,
    _greedy_td3,
    allowed_reference_mask,
    reference_pool_indices,
    stable_distance_order,
)


def td_k3_grid(
    distances: np.ndarray,
    starts: Sequence[int],
    reference_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """PCW time-de-duplicated k3 grid (TD3); returns grid and valid-window mask."""
    values = np.asarray(distances, dtype=np.float32)
    start_array = np.asarray(starts, dtype=np.int64)
    refs = np.asarray(reference_indices, dtype=np.int64)
    if values.shape != (len(start_array), PATCH_COUNT, len(refs)):
        raise ValueError("distance grid shape does not match starts/reference indices")
    allowed = allowed_reference_mask(start_array, refs)
    ref_starts = start_array[refs]
    counts = allowed.sum(axis=1)
    grid = np.full((len(start_array), PATCH_COUNT), np.inf, dtype=np.float32)
    for window_index, count in enumerate(counts):
        if count == 0:
            continue
        allowed_starts = ref_starts[allowed[window_index]]
        distances_allowed = values[window_index][:, allowed[window_index]]
        for patch_index in range(PATCH_COUNT):
            order = stable_distance_order(
                distances_allowed[patch_index], allowed_starts
            )
            ordered_d = distances_allowed[patch_index, order]
            ordered_s = allowed_starts[order]
            grid[window_index, patch_index] = _greedy_td3(ordered_d, ordered_s)[0]
    return grid, counts > 0


def lbo_k3_grid(
    distances: np.ndarray,
    starts: Sequence[int],
    reference_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """PCW leave-block-out k3; when c'<3, fall back to ordinary d_(3)."""
    values = np.asarray(distances, dtype=np.float32)
    start_array = np.asarray(starts, dtype=np.int64)
    refs = np.asarray(reference_indices, dtype=np.int64)
    if values.shape != (len(start_array), PATCH_COUNT, len(refs)):
        raise ValueError("distance grid shape does not match starts/reference indices")
    allowed = allowed_reference_mask(start_array, refs)
    ref_blocks = start_array[refs] // WINDOW
    counts = allowed.sum(axis=1)
    grid = np.full((len(start_array), PATCH_COUNT), np.inf, dtype=np.float32)
    for window_index, count in enumerate(counts):
        if count == 0:
            continue
        allowed_mask = allowed[window_index]
        for patch_index in range(PATCH_COUNT):
            row = values[window_index, patch_index]
            allowed_ref_indices = np.flatnonzero(allowed_mask)
            order = stable_distance_order(row[allowed_mask], start_array[refs][allowed_mask])
            ordered_refs = allowed_ref_indices[order]
            ordered_values = row[ordered_refs]
            base_d3 = float(ordered_values[min(3, int(count)) - 1])
            nearest_ref = ordered_refs[0]
            nearest_block = int(ref_blocks[nearest_ref])
            remaining = allowed_mask & (np.abs(ref_blocks - nearest_block) > 1)
            remaining_count = int(remaining.sum())
            if remaining_count < 3:
                grid[window_index, patch_index] = base_d3
            else:
                remaining_refs = np.flatnonzero(remaining)
                remaining_order = stable_distance_order(
                    row[remaining], start_array[refs][remaining]
                )
                grid[window_index, patch_index] = row[
                    remaining_refs[remaining_order[2]]
                ]
    return grid, counts > 0


def _average_percentile(values: np.ndarray) -> np.ndarray:
    """Average-tie empirical percentile ranks on [0,1], independently per series."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("FUSE2 expects nonempty finite one-dimensional scores")
    order = np.argsort(x, kind="stable")
    sorted_values = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    left = 0
    while left < len(x):
        right = left + 1
        while right < len(x) and sorted_values[right] == sorted_values[left]:
            right += 1
        average_rank_one_based = ((left + 1) + right) / 2.0
        ranks[order[left:right]] = (average_rank_one_based - 0.5) / len(x)
        left = right
    return ranks.astype(np.float32)


def fuse2(raw_x30_score: np.ndarray, pcw_x30_score: np.ndarray) -> np.ndarray:
    """P5 FUSE2: average within-series percentile ranks of RAW_x30 and PCW_x30."""
    raw = np.asarray(raw_x30_score, dtype=np.float64)
    pcw = np.asarray(pcw_x30_score, dtype=np.float64)
    if raw.shape != pcw.shape:
        raise ValueError("FUSE2 input score vectors must have identical shapes")
    return ((_average_percentile(raw) + _average_percentile(pcw)) / 2.0).astype(
        np.float32
    )


def readout_nonlearning_grid(
    grid: np.ndarray,
    starts: Sequence[int],
    sequence_length: int,
    lab,
) -> np.ndarray:
    """Route TD-k3/LBO-k3 patch grids through the registered S4 lab readout."""
    values = np.asarray(grid, dtype=np.float32)
    score = np.asarray(lab.readout(values, np.asarray(starts), sequence_length, WINDOW))
    if score.shape != (sequence_length,) or not np.isfinite(score).all():
        raise RuntimeError("Non-learning lab readout returned invalid point scores")
    return score.astype(np.float32, copy=False)


def synthetic_nonlearning_checks() -> dict:
    # Small synthetic distance table: six windows, 225 patches, all legal
    # distances generated independently of any time-series labels.
    rng = np.random.default_rng(20261210)
    starts = np.arange(6, dtype=np.int64) * 240
    refs = reference_pool_indices(len(starts))
    distances = rng.uniform(0.0, 1.0, (len(starts), PATCH_COUNT, len(refs))).astype(
        np.float32
    )
    td_grid, td_valid = td_k3_grid(distances, starts, refs)
    lbo_grid, lbo_valid = lbo_k3_grid(distances, starts, refs)
    raw_score = rng.normal(size=600).astype(np.float32)
    pcw_score = rng.normal(size=600).astype(np.float32)
    fused = fuse2(raw_score, pcw_score)
    if td_grid.shape != (6, PATCH_COUNT) or lbo_grid.shape != (6, PATCH_COUNT):
        raise AssertionError("TD-k3/LBO-k3 grid shape mismatch")
    if not td_valid.all() or not lbo_valid.all():
        raise AssertionError("Synthetic non-learning fixture unexpectedly invalid")
    if fused.shape != raw_score.shape or not np.isfinite(fused).all():
        raise AssertionError("FUSE2 synthetic output shape/finiteness mismatch")
    if len(np.unique(fused)) < 2:
        raise AssertionError("FUSE2 synthetic output unexpectedly constant")
    return {
        "status": "PASS_SYNTHETIC_NONLEARNING_SHAPES",
        "td_k3_grid_shape": list(td_grid.shape),
        "lbo_k3_grid_shape": list(lbo_grid.shape),
        "fuse2_point_shape": list(fused.shape),
        "td_k3_readout_interface": "lab.readout(grid, starts, T, W=240)",
        "lbo_k3_readout_interface": "lab.readout(grid, starts, T, W=240)",
        "parameter_count": 0,
        "labels_read": False,
        "metrics_computed": False,
    }


__all__ = [
    "fuse2",
    "lbo_k3_grid",
    "readout_nonlearning_grid",
    "synthetic_nonlearning_checks",
    "td_k3_grid",
]
