"""S5-P5 label-free reference-redundancy (RR) proxy features.

This module only consumes layer-12 token arrays, window starts, and sequence
length.  It never opens labels or computes evaluation metrics.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

WINDOW = 240
STRIDE = 60
REFERENCE_LIMIT = 400
PATCH_SIDE = 15
PATCH_COUNT = PATCH_SIDE * PATCH_SIDE
TOKEN_DIM = 896
EPS = 1e-6
LOG_FLOOR = 1e-6
GEOMETRIES = ("RAW", "PCW")
PATCH_STATS = ("L1", "L3", "L30", "G3", "G30", "NR", "TDR", "R3", "delta_R3")


def reference_pool_indices(n_windows: int, limit: int = REFERENCE_LIMIT) -> np.ndarray:
    """E21-A1 reference pool: all windows up to R, otherwise rounded linspace."""
    if n_windows < 0:
        raise ValueError("n_windows must be nonnegative")
    if limit < 1:
        raise ValueError("reference limit must be positive")
    if n_windows <= limit:
        return np.arange(n_windows, dtype=np.int64)
    return np.unique(
        np.linspace(0, n_windows - 1, limit).round().astype(np.int64)
    )


def allowed_reference_mask(
    starts: Sequence[int],
    reference_indices: Sequence[int],
    min_start_distance: int = WINDOW,
) -> np.ndarray:
    starts_array = np.asarray(starts, dtype=np.int64)
    refs = np.asarray(reference_indices, dtype=np.int64)
    return np.abs(starts_array[:, None] - starts_array[refs][None, :]) >= int(
        min_start_distance
    )


def distance_from_cosine(similarity: np.ndarray | float) -> np.ndarray:
    """Apply the RR contract's [0, 1] distance clip, including cos > 1."""
    return np.clip(0.5 * (1.0 - np.asarray(similarity, dtype=np.float32)), 0.0, 1.0)


def log_distance(distance: np.ndarray | float) -> np.ndarray:
    return np.log(np.maximum(np.asarray(distance, dtype=np.float32), LOG_FLOOR))


def fit_pcw_transform(
    clean_tokens: np.ndarray, shrinkage: float = 0.1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit E21-A1 position centring + shrinkage-ZCA on a clean token pool."""
    tokens = np.asarray(clean_tokens, dtype=np.float32)
    if tokens.ndim != 3 or tokens.shape[1:] != (PATCH_COUNT, TOKEN_DIM):
        raise ValueError(f"Expected [n,225,896] tokens, got {tokens.shape}")
    if len(tokens) < 1 or not np.isfinite(tokens).all():
        raise ValueError("PCW fit requires a nonempty finite token pool")
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must be in [0, 1]")

    position_mean = tokens.mean(axis=0, keepdims=True, dtype=np.float64)
    centered = (tokens.astype(np.float64) - position_mean).reshape(-1, TOKEN_DIM)
    mean = centered.mean(axis=0)
    centered -= mean
    covariance = centered.T @ centered / len(centered)
    covariance = (1.0 - shrinkage) * covariance + (
        shrinkage
        * np.trace(covariance)
        / TOKEN_DIM
        * np.eye(TOKEN_DIM, dtype=np.float64)
    )
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    # Positive shrinkage makes the covariance positive definite in the normal
    # case.  A fail-closed check is preferable to inventing a regularizer.
    if not np.isfinite(eigenvalues).all() or np.any(eigenvalues <= 0):
        raise FloatingPointError("PCW covariance is not positive definite")
    whitening = (eigenvectors * (eigenvalues ** -0.5)) @ eigenvectors.T
    return position_mean, mean, whitening


def apply_pcw_transform(
    tokens: np.ndarray,
    state: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    position_mean, mean, whitening = state
    values = np.asarray(tokens, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (PATCH_COUNT, TOKEN_DIM):
        raise ValueError(f"Expected [n,225,896] tokens, got {values.shape}")
    centered = (values.astype(np.float64) - position_mean).reshape(-1, TOKEN_DIM)
    result = ((centered - mean) @ whitening).reshape(values.shape)
    if not np.isfinite(result).all():
        raise FloatingPointError("PCW transformed tokens are nonfinite")
    return result.astype(np.float32)


def geometry_tokens(tokens: np.ndarray) -> dict[str, np.ndarray]:
    raw = np.asarray(tokens, dtype=np.float32)
    state = fit_pcw_transform(raw, shrinkage=0.1)
    return {"RAW": raw, "PCW": apply_pcw_transform(raw, state)}


def pairwise_best_patch_distances(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    *,
    device: str = "cpu",
    batch_windows: int = 2,
    clip: bool = True,
) -> np.ndarray:
    """Return [query, 225, reference] best-patch cosine distances in float32."""
    query = np.asarray(query_tokens, dtype=np.float32)
    reference = np.asarray(reference_tokens, dtype=np.float32)
    expected_tail = (PATCH_COUNT, TOKEN_DIM)
    if query.ndim != 3 or query.shape[1:] != expected_tail:
        raise ValueError(f"Invalid query token shape {query.shape}")
    if reference.ndim != 3 or reference.shape[1:] != expected_tail:
        raise ValueError(f"Invalid reference token shape {reference.shape}")
    if len(reference) == 0:
        return np.empty((len(query), PATCH_COUNT, 0), dtype=np.float32)
    if not np.isfinite(query).all() or not np.isfinite(reference).all():
        raise ValueError("Token arrays must be finite")
    if batch_windows < 1:
        raise ValueError("batch_windows must be positive")

    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        if device != "cpu":
            raise RuntimeError("PyTorch is required for non-CPU RR distance computation")
        q_norm = np.maximum(
            np.linalg.norm(query, axis=-1, keepdims=True), np.float32(1e-12)
        )
        r_norm = np.maximum(
            np.linalg.norm(reference, axis=-1, keepdims=True), np.float32(1e-12)
        )
        q = (query / q_norm).astype(np.float32, copy=False)
        r = (reference / r_norm).astype(np.float32, copy=False)
        flat_r = r.reshape(len(r) * PATCH_COUNT, TOKEN_DIM)
        outputs = []
        for begin in range(0, len(q), batch_windows):
            q_batch = q[begin : begin + batch_windows]
            similarities = (
                q_batch.reshape(-1, TOKEN_DIM) @ flat_r.T
            ).reshape(len(q_batch), PATCH_COUNT, len(r), PATCH_COUNT)
            distances = 0.5 * (1.0 - similarities.max(axis=-1))
            if clip:
                distances = np.clip(distances, 0.0, 1.0)
            outputs.append(distances.astype(np.float32, copy=False))
        return np.concatenate(outputs, axis=0)

    target = torch.device(device)
    q = F.normalize(torch.from_numpy(query).to(target), dim=-1)
    r = F.normalize(torch.from_numpy(reference).to(target), dim=-1)
    flat_r = r.reshape(len(r) * PATCH_COUNT, TOKEN_DIM)
    outputs = []
    for begin in range(0, len(q), batch_windows):
        q_batch = q[begin : begin + batch_windows]
        similarities = (
            q_batch.reshape(-1, TOKEN_DIM) @ flat_r.T
        ).reshape(len(q_batch), PATCH_COUNT, len(r), PATCH_COUNT)
        best = similarities.amax(dim=-1)
        distances = 0.5 * (1.0 - best)
        if clip:
            distances = distances.clamp(0.0, 1.0)
        outputs.append(distances.cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(outputs, axis=0)


def e21_k3_x30_grids(
    tokens: np.ndarray,
    starts: Sequence[int],
    *,
    device: str = "cpu",
    batch_windows: int = 2,
) -> dict[str, np.ndarray]:
    """Float32 E21-A1 k3/x30 parity grids; preserves E21 c=0 readout semantics."""
    values = np.asarray(tokens, dtype=np.float32)
    start_array = np.asarray(starts, dtype=np.int64)
    if values.ndim != 3 or len(values) != len(start_array):
        raise ValueError("tokens and starts must have the same window count")
    refs = reference_pool_indices(len(values))
    allowed = allowed_reference_mask(start_array, refs)
    counts = allowed.sum(axis=1).astype(np.int64)
    d = pairwise_best_patch_distances(
        values, values[refs], device=device, batch_windows=batch_windows, clip=False
    )
    k3 = np.full((len(values), PATCH_COUNT), np.inf, dtype=np.float32)
    x30 = np.zeros((len(values), PATCH_COUNT), dtype=np.float32)
    for i, c in enumerate(counts):
        if c == 0:
            # Matches e20_equal_count.dist_stats: k3 is +inf, x30 is 0.
            continue
        row = d[i].copy()
        row[:, ~allowed[i]] = np.inf
        ordered = np.sort(row, axis=-1, kind="stable")
        k = min(3, int(c))
        k3[i] = ordered[:, k - 1]
        m = max(1, (3 * int(c) + 9) // 10)
        x30[i] = np.mean(ordered[:, :m], axis=-1, dtype=np.float32)
    return {"k3": k3, "x30": x30}


def _greedy_td3(
    ordered_distances: np.ndarray, ordered_starts: np.ndarray
) -> tuple[float, int]:
    selected_distance: list[float] = []
    selected_starts: list[int] = []
    for distance, start in zip(ordered_distances, ordered_starts):
        if all(abs(int(start) - chosen) >= WINDOW for chosen in selected_starts):
            selected_distance.append(float(distance))
            selected_starts.append(int(start))
            if len(selected_distance) == 3:
                break
    if not selected_distance:
        raise ValueError("TD3 requires at least one legal reference")
    return selected_distance[-1], int(len(selected_distance) < 3)


def stable_distance_order(distances: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Sort by distance, then by reference start for exact ties."""
    values = np.asarray(distances, dtype=np.float32)
    start_values = np.asarray(starts, dtype=np.int64)
    if values.ndim != 1 or start_values.shape != values.shape:
        raise ValueError("distances and starts must be equal-length vectors")
    return np.lexsort((start_values, values))


def _one_patch_stats(
    distances: np.ndarray,
    reference_starts: np.ndarray,
    sham_order: np.ndarray,
    *,
    include_nonlearning_diagnostics: bool = False,
):
    """Nine RR values for one patch, plus td_lt3 and rm_lt3 flags."""
    order = stable_distance_order(distances, reference_starts)
    sorted_d = np.asarray(distances[order], dtype=np.float32)
    sorted_starts = np.asarray(reference_starts[order], dtype=np.int64)
    c = len(sorted_d)
    if c < 1:
        raise ValueError("Patch statistics require at least one legal reference")

    d1 = float(sorted_d[0])
    d3 = float(sorted_d[min(3, c) - 1])
    m10_count = max(1, (3 * c + 9) // 10)
    m10 = float(np.mean(sorted_d[:m10_count], dtype=np.float32))

    k = min(10, c)
    blocks, block_counts = np.unique(
        sorted_starts[:k] // WINDOW, return_counts=True
    )
    del blocks
    probabilities = block_counts.astype(np.float64) / float(k)
    nr = float(1.0 / np.square(probabilities).sum() / k)

    td3, td_lt3 = _greedy_td3(sorted_d, sorted_starts)
    tdr = (td3 - d3) / (d3 + EPS)

    nearest_block = int(sorted_starts[0] // WINDOW)
    keep = np.abs(reference_starts // WINDOW - nearest_block) > 1
    remaining = np.asarray(distances[keep], dtype=np.float32)
    c_prime = len(remaining)
    if c_prime < 3:
        r3 = 0.0
        delta_r3 = 0.0
        rm_lt3 = 1
        lbo_d3 = d3
    else:
        d3_removed = float(np.sort(remaining, kind="stable")[2])
        lbo_d3 = d3_removed
        r3 = (d3_removed - d3) / (d3 + EPS)
        remove_count = c - c_prime
        sham_removed = sham_order[:remove_count]
        sham_keep = np.ones(c, dtype=bool)
        sham_keep[sham_removed] = False
        sham_remaining = np.asarray(distances[sham_keep], dtype=np.float32)
        if len(sham_remaining) < 3:
            raise AssertionError("Matched sham removal must retain at least 3 refs")
        d3_sham = float(np.sort(sham_remaining, kind="stable")[2])
        r3_sham = (d3_sham - d3) / (d3 + EPS)
        delta_r3 = r3 - r3_sham
        rm_lt3 = 0

    result = np.asarray(
        [
            float(log_distance(d1)),
            float(log_distance(d3)),
            float(log_distance(m10)),
            (d3 - d1) / (d3 + EPS),
            (m10 - d1) / (m10 + EPS),
            nr,
            tdr,
            r3,
            delta_r3,
        ],
        dtype=np.float32,
    )
    if include_nonlearning_diagnostics:
        return result, td_lt3, rm_lt3, td3, lbo_d3
    return result, td_lt3, rm_lt3


def feature_names() -> tuple[str, ...]:
    names: list[str] = []
    for geometry in GEOMETRIES:
        for stat in PATCH_STATS:
            names.extend((f"{geometry}_{stat}_mean", f"{geometry}_{stat}_max"))
    names.extend(("log_c", "c_lt3", "td_lt3", "rm_lt3"))
    if len(names) != 40:
        raise AssertionError(f"RR feature schema must have 40 values, got {len(names)}")
    return tuple(names)


@dataclass(frozen=True)
class RRFeatureResult:
    # [n_windows, 15 time columns, 40 RR features]; invalid windows are NaN.
    features: np.ndarray
    valid: np.ndarray
    reference_counts: np.ndarray
    sequence_context: np.ndarray
    feature_names: tuple[str, ...]
    td_k3_grid: np.ndarray
    lbo_k3_grid: np.ndarray


def compute_rr_features(
    geometry_token_arrays: dict[str, np.ndarray],
    starts: Sequence[int],
    sequence_length: int,
    *,
    device: str = "cpu",
    batch_windows: int = 2,
) -> RRFeatureResult:
    """Compute 40 features per temporal column and the 4-D sequence context."""
    start_array = np.asarray(starts, dtype=np.int64)
    if start_array.ndim != 1 or np.any(np.diff(start_array) < 0):
        raise ValueError("starts must be a sorted one-dimensional array")
    if sequence_length < 1:
        raise ValueError("sequence_length must be positive")
    grids: dict[str, np.ndarray] = {}
    for geometry in GEOMETRIES:
        if geometry not in geometry_token_arrays:
            raise ValueError(f"Missing {geometry} tokens")
        token_array = np.asarray(geometry_token_arrays[geometry], dtype=np.float32)
        if token_array.shape != (len(start_array), PATCH_COUNT, TOKEN_DIM):
            raise ValueError(f"{geometry} token shape mismatch: {token_array.shape}")
        grids[geometry] = pairwise_best_patch_distances(
            token_array,
            token_array[reference_pool_indices(len(token_array))],
            device=device,
            batch_windows=batch_windows,
            clip=True,
        )

    refs = reference_pool_indices(len(start_array))
    ref_starts_all = start_array[refs]
    allowed = allowed_reference_mask(start_array, refs)
    counts = allowed.sum(axis=1).astype(np.int32)
    valid = counts > 0
    output = np.full((len(start_array), PATCH_SIDE, 40), np.nan, dtype=np.float32)
    td_k3_grid = np.full((len(start_array), PATCH_COUNT), np.nan, dtype=np.float32)
    lbo_k3_grid = np.full_like(td_k3_grid, np.nan)

    stat_indices = {name: i for i, name in enumerate(PATCH_STATS)}
    for window_index in np.flatnonzero(valid):
        c = int(counts[window_index])
        mask = allowed[window_index]
        ref_starts = ref_starts_all[mask]
        # One deterministic sham draw per query window, reused across patches.
        sham_order = np.random.default_rng(20261209 + int(window_index)).permutation(c)
        geom_column_features: list[np.ndarray] = []
        td_lt3_any = False
        rm_lt3_any = False
        for geometry in GEOMETRIES:
            patch_values = np.empty((PATCH_COUNT, len(PATCH_STATS)), dtype=np.float32)
            distances_for_window = grids[geometry][window_index][:, mask]
            for patch_index in range(PATCH_COUNT):
                patch_result = _one_patch_stats(
                    distances_for_window[patch_index],
                    ref_starts,
                    sham_order,
                    include_nonlearning_diagnostics=(geometry == "PCW"),
                )
                if geometry == "PCW":
                    values, td_lt3, rm_lt3, td3, lbo_d3 = patch_result
                    td_k3_grid[window_index, patch_index] = td3
                    lbo_k3_grid[window_index, patch_index] = lbo_d3
                else:
                    values, td_lt3, rm_lt3 = patch_result
                patch_values[patch_index] = values
                td_lt3_any |= bool(td_lt3)
                rm_lt3_any |= bool(rm_lt3)
            patch_grid = patch_values.reshape(PATCH_SIDE, PATCH_SIDE, len(PATCH_STATS))
            # Reduce the 15 vertical patches within each temporal column.
            means = patch_grid.mean(axis=0, dtype=np.float32)
            maxima = patch_grid.max(axis=0)
            reduced = np.empty((PATCH_SIDE, 2 * len(PATCH_STATS)), dtype=np.float32)
            for stat_index in range(len(PATCH_STATS)):
                reduced[:, 2 * stat_index] = means[:, stat_index]
                reduced[:, 2 * stat_index + 1] = maxima[:, stat_index]
            geom_column_features.append(reduced)

        column_features = np.concatenate(geom_column_features, axis=1)
        flags = np.asarray(
            [
                np.log(float(c)),
                float(c < 3),
                float(td_lt3_any),
                float(rm_lt3_any),
            ],
            dtype=np.float32,
        )
        output[window_index] = np.concatenate(
            (column_features, np.broadcast_to(flags, (PATCH_SIDE, 4))), axis=1
        )

    if valid.any():
        pcw_tdr_max_index = feature_names().index("PCW_TDR_max")
        pcw_delta_r3_max_index = feature_names().index("PCW_delta_R3_max")
        tdr_values = output[valid, :, pcw_tdr_max_index].reshape(-1)
        delta_values = output[valid, :, pcw_delta_r3_max_index].reshape(-1)
        context = np.asarray(
            [
                np.median(tdr_values),
                np.median(delta_values),
                np.mean(counts[valid] < 10, dtype=np.float64),
                np.log(float(sequence_length)),
            ],
            dtype=np.float32,
        )
    else:
        context = np.full(4, np.nan, dtype=np.float32)

    return RRFeatureResult(
        features=output,
        valid=valid,
        reference_counts=counts,
        sequence_context=context,
        feature_names=feature_names(),
        td_k3_grid=td_k3_grid,
        lbo_k3_grid=lbo_k3_grid,
    )


class RRFoldStandardizer:
    """Group-equal training-fold scaler; invalid query windows remain invalid."""

    def __init__(self, minimum_std: float = 1e-8):
        self.minimum_std = float(minimum_std)
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.constant_: np.ndarray | None = None
        self.context_mean_: np.ndarray | None = None
        self.context_scale_: np.ndarray | None = None
        self.context_constant_: np.ndarray | None = None

    @staticmethod
    def _weighted_moments(
        values: np.ndarray, weights: np.ndarray, axis: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        total = np.sum(weights)
        if total <= 0:
            raise ValueError("No valid training observations for standardization")
        mean = np.sum(values * weights[:, None], axis=0) / total
        variance = np.sum(np.square(values - mean) * weights[:, None], axis=0) / total
        return mean.astype(np.float32), np.sqrt(np.maximum(variance, 0)).astype(
            np.float32
        )

    def fit(
        self,
        sequence_features: Sequence[np.ndarray],
        valid_masks: Sequence[np.ndarray],
        group_ids: Sequence[str],
        sequence_contexts: Sequence[np.ndarray],
    ) -> "RRFoldStandardizer":
        n = len(sequence_features)
        if not (
            len(valid_masks) == len(group_ids) == len(sequence_contexts) == n
        ):
            raise ValueError("All scaler inputs must have the same sequence count")
        if n == 0:
            raise ValueError("Cannot fit RR standardizer on no sequences")
        grouped_rows: dict[str, list[np.ndarray]] = {}
        grouped_context: dict[str, list[np.ndarray]] = {}
        for features, valid, group, context in zip(
            sequence_features, valid_masks, group_ids, sequence_contexts
        ):
            array = np.asarray(features, dtype=np.float32)
            mask = np.asarray(valid, dtype=bool)
            ctx = np.asarray(context, dtype=np.float32)
            if array.ndim != 3 or array.shape[1:] != (PATCH_SIDE, 40):
                raise ValueError("RR features must have shape [windows,15,40]")
            if mask.shape != (len(array),) or ctx.shape != (4,):
                raise ValueError("RR valid mask or sequence context has wrong shape")
            if mask.any():
                selected = array[mask].reshape(-1, 40)
                if not np.isfinite(selected).all() or not np.isfinite(ctx).all():
                    raise ValueError("Valid training RR features/context must be finite")
                grouped_rows.setdefault(str(group), []).append(selected)
                grouped_context.setdefault(str(group), []).append(ctx[None, :])
        if not grouped_rows:
            raise ValueError("No valid training windows")

        values_list: list[np.ndarray] = []
        weights_list: list[np.ndarray] = []
        groups = sorted(grouped_rows)
        for group in groups:
            value = np.concatenate(grouped_rows[group], axis=0)
            values_list.append(value)
            weights_list.append(
                np.full(len(value), 1.0 / len(groups) / len(value), dtype=np.float64)
            )
        all_values = np.concatenate(values_list, axis=0).astype(np.float64)
        all_weights = np.concatenate(weights_list)
        self.mean_, self.scale_ = self._weighted_moments(all_values, all_weights)
        self.constant_ = self.scale_ < self.minimum_std
        self.scale_ = np.where(self.constant_, 1.0, self.scale_).astype(np.float32)

        context_values: list[np.ndarray] = []
        context_weights: list[np.ndarray] = []
        for group in groups:
            per_group = np.concatenate(grouped_context[group], axis=0).astype(
                np.float64
            )
            group_context = per_group.mean(axis=0, keepdims=True)
            context_values.append(group_context)
            context_weights.append(np.asarray([1.0 / len(groups)], dtype=np.float64))
        all_context = np.concatenate(context_values, axis=0)
        self.context_mean_, self.context_scale_ = self._weighted_moments(
            all_context, np.concatenate(context_weights)
        )
        self.context_constant_ = self.context_scale_ < self.minimum_std
        self.context_scale_ = np.where(
            self.context_constant_, 1.0, self.context_scale_
        ).astype(np.float32)
        return self

    def transform(
        self, features: np.ndarray, valid: np.ndarray, sequence_context: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if any(
            item is None
            for item in (
                self.mean_,
                self.scale_,
                self.constant_,
                self.context_mean_,
                self.context_scale_,
                self.context_constant_,
            )
        ):
            raise RuntimeError("RR standardizer has not been fitted")
        values = np.asarray(features, dtype=np.float32).copy()
        mask = np.asarray(valid, dtype=bool)
        context = np.asarray(sequence_context, dtype=np.float32)
        if values.ndim != 3 or values.shape[1:] != (PATCH_SIDE, 40):
            raise ValueError("RR features must have shape [windows,15,40]")
        if mask.shape != (len(values),) or context.shape != (4,):
            raise ValueError("RR valid mask or sequence context has wrong shape")
        transformed = (values[mask] - self.mean_) / self.scale_
        transformed[..., self.constant_] = 0.0
        values[mask] = transformed
        transformed_context = (context - self.context_mean_) / self.context_scale_
        transformed_context[self.context_constant_] = 0.0
        return values, transformed_context.astype(np.float32)

    def state_dict(self) -> dict:
        if self.mean_ is None:
            raise RuntimeError("RR standardizer has not been fitted")
        return {
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
            "constant": self.constant_.astype(bool).tolist(),
            "context_mean": self.context_mean_.tolist(),
            "context_scale": self.context_scale_.tolist(),
            "context_constant": self.context_constant_.astype(bool).tolist(),
            "minimum_std": self.minimum_std,
            "weighting": "equal total mass per training source group",
        }


def training_lineage_filter(
    rows,
    exclusion_csv: str | Path,
    *,
    series_columns: Sequence[str] = ("series", "series_id", "name"),
    group_columns: Sequence[str] = ("group", "group_id", "source_group"),
    family_columns: Sequence[str] = ("family", "group_family", "source_family"),
    stem_columns: Sequence[str] = ("source_stem", "stem"),
):
    """Remove whole excluded source groups/families using the S5_DATA CSV.

    This is metadata-only. Missing or unrecognized exclusion manifests fail
    closed; no default empty exclusion set is allowed.
    """
    import pandas as pd

    path = Path(exclusion_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Required S5 lineage exclusion list missing: {path}")
    pool = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    excluded = pd.read_csv(path, dtype=str, keep_default_na=False)
    aliases = {
        "series": tuple(series_columns),
        "group": tuple(group_columns),
        "family": tuple(family_columns),
        "stem": tuple(stem_columns),
    }
    available = {
        kind: [column for column in names if column in excluded.columns]
        for kind, names in aliases.items()
    }
    if not any(available.values()):
        raise ValueError(
            "S5 lineage exclusion list has no recognized series/group/family/stem key"
        )

    populated = {
        kind: {
            str(value).strip()
            for column in columns
            for value in excluded[column].tolist()
            if str(value).strip()
        }
        for kind, columns in available.items()
    }
    if not any(populated.values()):
        raise ValueError("S5 lineage exclusion list contains no exclusion keys")

    pool_aliases = {
        "series": tuple(series_columns),
        "group": tuple(group_columns),
        "family": tuple(family_columns),
        "stem": tuple(stem_columns),
    }
    pool_columns = {
        kind: [column for column in names if column in pool]
        for kind, names in pool_aliases.items()
    }

    # Prefer the source-group key when available: the frozen E1-A manifest
    # records HMAC series names and a group HMAC, while the D-A pool has raw
    # series IDs but the same group HMAC.  Family is descriptive, not a reason
    # to drop every group belonging to that family.
    match_kind = next(
        (
            kind
            for kind in ("group", "series", "family", "stem")
            if populated[kind] and pool_columns[kind]
        ),
        None,
    )
    if match_kind is None and populated["stem"] and pool_columns["series"]:
        match_kind = "stem"
    if match_kind is None:
        raise ValueError(
            "Training pool has no identity key that can match the exclusion manifest"
        )

    excluded_values = populated[match_kind]
    columns = pool_columns[match_kind]
    remove = np.zeros(len(pool), dtype=bool)
    matched_key_columns: dict[str, list[str]] = {match_kind: list(columns)}
    if match_kind == "stem":
        # A source stem can be explicit or derived from the source token in a
        # conventional TSB series ID. Do not derive from an opaque HMAC ID.
        stem_values = {value.lower().strip() for value in excluded_values}
        for column in columns:
            remove |= (
                pool[column].astype(str).str.strip().str.lower().isin(stem_values)
            ).to_numpy()
        if not remove.any() and pool_columns["series"]:
            series_column = pool_columns["series"][0]
            series_values = pool[series_column].astype(str)
            if series_values.str.match(r"^\d+_").any():
                derived = (
                    series_values.str.replace(r"^\d+_", "", regex=True)
                    .str.split("_", n=1)
                    .str[0]
                    .str.lower()
                )
                remove |= derived.isin(stem_values).to_numpy()
    else:
        pool_key_values = {
            str(value).strip()
            for column in columns
            for value in pool[column].tolist()
            if str(value).strip()
        }
        unmatched = excluded_values - pool_key_values
        if unmatched:
            raise ValueError(
                f"Exclusion {match_kind} keys do not map to D-A pool: "
                f"{sorted(unmatched)[:5]}"
            )
        for column in columns:
            remove |= (
                pool[column].astype(str).str.strip().isin(excluded_values)
            ).to_numpy()
    if not remove.any():
        raise ValueError(f"Exclusion {match_kind} keys matched no D-A rows")
    return pool.loc[~remove].reset_index(drop=True), {
        "input_rows": int(len(pool)),
        "excluded_rows": int(remove.sum()),
        "remaining_rows": int((~remove).sum()),
        "manifest_path": str(path),
        "manifest_sha256": _sha256_file(path),
        "match_strategy": match_kind,
        "matched_key_columns": matched_key_columns,
    }


def _sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "EPS",
    "GEOMETRIES",
    "PATCH_SIDE",
    "RRFeatureResult",
    "RRFoldStandardizer",
    "allowed_reference_mask",
    "apply_pcw_transform",
    "compute_rr_features",
    "distance_from_cosine",
    "e21_k3_x30_grids",
    "feature_names",
    "fit_pcw_transform",
    "geometry_tokens",
    "log_distance",
    "pairwise_best_patch_distances",
    "reference_pool_indices",
    "stable_distance_order",
    "training_lineage_filter",
]
