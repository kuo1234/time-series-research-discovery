"""CPU NumPy port of the pinned ViT4TS native patch-memory scoring path.

This module starts from final CLIP patch tokens. The official implementation
derives its 3x3 and 2x2 multiscale tokens by pooling those tokens, so cached
14x14 patch tokens are sufficient; no masked encoder pass is involved.

Source: ZLHe0/VLM4TS commit 8ab8c16414eb2c1a861dfc3e76f458180035a879,
src/models/{clip_vision.py,model_utils.py,vit4ts.py}. This deliberately keeps
the source's lower-median, universal matching, 0.5 distance scale, and
harmonic mask membership (`patch_index + 1`) behavior.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


GRID_SIDE = 14
PATCH_COUNT = GRID_SIDE * GRID_SIDE
IMAGE_SIZE = 224


@dataclass(frozen=True)
class NativeMemory:
    """Precomputed official-style medianed token banks for one channel."""

    patch: np.ndarray  # [196,D]
    mid: np.ndarray  # [169,D], pooled with a 2x2 patch kernel
    large: np.ndarray  # [144,D], pooled with a 3x3 patch kernel
    mid_mask: np.ndarray  # [169,4]
    large_mask: np.ndarray  # [144,9]


def _tokens(values: np.ndarray, *, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 3 or result.shape[1] != PATCH_COUNT or result.shape[2] < 1:
        raise ValueError(f"{name} must have shape (N, 196, D) with D >= 1")
    if result.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one window")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result


def _unit_rows(values: np.ndarray, *, name: str) -> np.ndarray:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    # torch.nn.functional.normalize uses an epsilon floor and leaves zero
    # descriptors at zero; this matters because coordinate-wise medians can
    # produce zero even when every stored row is nonzero.
    return values / np.maximum(norms, 1e-12)


def _pool_windows(tokens: np.ndarray, kernel: int) -> tuple[np.ndarray, np.ndarray]:
    """Return pooled tokens [N,G,D] and their source patch ids [G,K*K]."""
    n, _, dim = tokens.shape
    grid = tokens.reshape(n, GRID_SIDE, GRID_SIDE, dim)
    groups = []
    indices = []
    for row in range(GRID_SIDE - kernel + 1):
        for col in range(GRID_SIDE - kernel + 1):
            patch_ids = [
                (row + dr) * GRID_SIDE + col + dc
                for dr in range(kernel)
                for dc in range(kernel)
            ]
            indices.append(patch_ids)
            groups.append(tokens[:, patch_ids, :].mean(axis=1))
    return np.stack(groups, axis=1), np.asarray(indices, dtype=np.int64)


def _lower_median(values: np.ndarray, axis: int) -> np.ndarray:
    """Match torch.median(dim=...).values (lower middle value when even)."""
    count = values.shape[axis]
    return np.partition(values, (count - 1) // 2, axis=axis).take(
        (count - 1) // 2, axis=axis
    )


def _memory_dissimilarity(query: np.ndarray, retrieved: np.ndarray) -> np.ndarray:
    """Official universal matching against one medianed memory [G,D]."""
    query = _unit_rows(query, name="query tokens")
    retrieved = _unit_rows(retrieved, name="median memory")
    similarity = query @ retrieved.T
    return 0.5 * (1.0 - similarity.max(axis=1))


def _harmonic_aggregate(group_scores: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Port model_utils.harmonic_aggregation, including its +1 membership."""
    # group_scores: [G]; source masks: [G,K]. Source transposes then tests
    # (flat_patch_index + 1) against each group row.
    # Source initializes zeros, but assigns count / harmonic_sum for every
    # index. With no matching group that is 0/0 -> NaN, later converted only
    # after the three scale maps have been combined in ViT4TS._run_inference.
    result = np.full(PATCH_COUNT, np.nan, dtype=np.float64)
    for patch_index in range(PATCH_COUNT):
        selected = np.any(masks == patch_index + 1, axis=1)
        count = int(selected.sum())
        if count:
            with np.errstate(divide="ignore", invalid="ignore"):
                reciprocal_sum = np.sum(1.0 / group_scores[selected])
            result[patch_index] = count / reciprocal_sum
    return result


def prepare_native_memory(reference_tokens: np.ndarray) -> NativeMemory:
    """Pool and median normal references once for repeated query scoring."""
    references = _tokens(reference_tokens, name="reference_tokens")
    large, large_mask = _pool_windows(references, 3)
    mid, mid_mask = _pool_windows(references, 2)
    return NativeMemory(
        patch=_lower_median(references, axis=0),
        mid=_lower_median(mid, axis=0),
        large=_lower_median(large, axis=0),
        mid_mask=mid_mask,
        large_mask=large_mask,
    )


def score_native_with_memory(query_tokens: np.ndarray, memory: NativeMemory) -> np.ndarray:
    """Score one query window against a prepared normal memory bank.

    Args:
        query_tokens: one window's final patch tokens, shape (196, D).
        memory: output of :func:`prepare_native_memory` for this channel.

    Returns:
        Native ViT4TS patch anomaly map with shape (14, 14), before bilinear
        upsampling, top-column aggregation, and temporal stitching.
    """
    query = _tokens(np.asarray(query_tokens)[None, ...], name="query_tokens")[0]
    if memory.patch.shape[-1] != query.shape[-1]:
        raise ValueError("query and reference descriptor widths must match")

    large_query, _ = _pool_windows(query[None, ...], 3)
    mid_query, _ = _pool_windows(query[None, ...], 2)
    large_scores = _memory_dissimilarity(large_query[0], memory.large)
    mid_scores = _memory_dissimilarity(mid_query[0], memory.mid)
    large_map = _harmonic_aggregate(large_scores, memory.large_mask)
    mid_map = _harmonic_aggregate(mid_scores, memory.mid_mask)
    patch_scores = _memory_dissimilarity(query, memory.patch)
    return np.nan_to_num(
        (large_map + mid_map + patch_scores) / 3.0,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).reshape(GRID_SIDE, GRID_SIDE)


def score_native_multiscale(
    query_tokens: np.ndarray, reference_tokens: np.ndarray
) -> np.ndarray:
    """Compatibility wrapper: prepare a bank and score a single query."""
    return score_native_with_memory(
        query_tokens, prepare_native_memory(reference_tokens)
    )


def finish_native_score_window(
    patch_map: np.ndarray, *, agg_percent: float = 0.25
) -> np.ndarray:
    """Apply official 14->224 bilinear upsampling and top-column reduction.

    Returns the 224-point score vector for this image window. Temporal
    overlap averaging/stitching remains a separate downstream operation.
    """
    values = np.asarray(patch_map, dtype=np.float64)
    if values.shape != (GRID_SIDE, GRID_SIDE) or not np.isfinite(values).all():
        raise ValueError("patch_map must be a finite (14, 14) array")
    if not np.isfinite(agg_percent) or not 0 < agg_percent <= 1:
        raise ValueError("agg_percent must be in (0, 1]")

    # Match torch F.interpolate(..., size=(224,224), mode='bilinear'), whose
    # default align_corners=False maps output pixel centers to input centers.
    coordinates = (np.arange(IMAGE_SIZE, dtype=np.float64) + 0.5) / 16.0 - 0.5
    coordinates = np.clip(coordinates, 0.0, GRID_SIDE - 1.0)
    lower = np.floor(coordinates).astype(np.int64)
    upper = np.minimum(lower + 1, GRID_SIDE - 1)
    fraction = coordinates - lower
    vertical = values[lower, :] * (1.0 - fraction[:, None]) + values[upper, :] * fraction[:, None]
    image = vertical[:, lower] * (1.0 - fraction[None, :]) + vertical[:, upper] * fraction[None, :]

    k = max(1, int(np.ceil(IMAGE_SIZE * agg_percent)))
    return np.partition(image, IMAGE_SIZE - k, axis=0)[-k:, :].mean(axis=0)
