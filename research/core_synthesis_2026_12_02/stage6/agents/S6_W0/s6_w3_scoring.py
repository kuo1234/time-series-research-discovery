"""Whole-sequence W3 score adapters for frozen feature/window banks.

The module operates on synthetic- or model-produced feature tensors. It does
not load datasets or instantiate model backbones; the inference runner owns
those concerns and supplies the complete whole-sequence feature bank.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from s6_scoring import (
    apply_pcw_state,
    fit_pcw_state,
    k3_patch_grid,
    readout_point_scores,
)
from s6_evaluation import evaluate_w3_group
from w1_probes import WINDOW

W3_REFERENCE_LIMIT = 400
W3_REFERENCE_POOL_RULE = "all if <=400 else rounded evenly spaced indices"
W3_SCALE_FLOOR = 1e-6


def reference_pool_indices(count: int, limit: int = W3_REFERENCE_LIMIT) -> np.ndarray:
    if count < 1 or limit < 1:
        raise ValueError("W3 needs a positive feature bank and reference limit")
    if count <= limit:
        return np.arange(count, dtype=np.int64)
    return np.unique(np.linspace(0, count - 1, limit).round().astype(np.int64))


def _validate_starts(
    tokens: np.ndarray, starts: Sequence[int], *, length: int
) -> np.ndarray:
    start_array = np.asarray(starts, dtype=np.int64)
    if (
        tokens.ndim != 3
        or start_array.ndim != 1
        or len(tokens) != len(start_array)
        or np.any(start_array < 0)
        or np.any(start_array + WINDOW > int(length))
        or len(np.unique(start_array)) != len(start_array)
        or not np.isfinite(tokens).all()
    ):
        raise ValueError("W3 tokens and unique nonnegative starts must match")
    return start_array


def stitch_window_points(
    window_points: np.ndarray, starts: Sequence[int], length: int
) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(window_points, dtype=np.float64)
    start_array = np.asarray(starts, dtype=np.int64)
    if (
        points.ndim != 2
        or points.shape[1] != WINDOW
        or start_array.ndim != 1
        or len(points) != len(start_array)
    ):
        raise ValueError("window point scores must be [N,240] with matching starts")
    if not np.isfinite(points).all() or length < 1:
        raise ValueError("W3 point scores and sequence length must be finite/positive")
    total = np.zeros(int(length), dtype=np.float64)
    counts = np.zeros(int(length), dtype=np.int64)
    for values, start in zip(points, start_array):
        end = min(int(start) + WINDOW, int(length))
        if start < 0 or start >= length:
            raise ValueError("W3 window starts must lie inside the series")
        total[start:end] += values[: end - start]
        counts[start:end] += 1
    covered = counts > 0
    if not covered.all():
        # Whole-sequence windows use stride 60 and include the terminal view;
        # a gap indicates a construction error, not a value to silently fill.
        raise ValueError("W3 windows do not cover the entire source sequence")
    return total / counts, counts


def score_same_time_visual_head(
    tokens: np.ndarray,
    starts: Sequence[int],
    *,
    length: int,
    readout: Callable,
) -> dict:
    """Common label-free position-wise standardized prototype head.

    Mean/scale are fit from all views in the sequence, without labels. This is
    a transductive, per-sequence representation comparison.
    """
    values = np.asarray(tokens)
    start_array = _validate_starts(values, starts, length=length)
    total = np.zeros(values.shape[1:], dtype=np.float64)
    total_squares = np.zeros_like(total)
    fit_batch_size = 128
    for begin in range(0, len(values), fit_batch_size):
        batch = np.asarray(values[begin : begin + fit_batch_size], dtype=np.float64)
        total += batch.sum(axis=0)
        total_squares += np.square(batch).sum(axis=0)
    mean = total / len(values)
    variance = np.maximum(total_squares / len(values) - np.square(mean), 0.0)
    scale = np.maximum(np.sqrt(variance), W3_SCALE_FLOOR)
    point_scores = []
    for begin in range(0, len(values), fit_batch_size):
        batch = np.asarray(values[begin : begin + fit_batch_size], dtype=np.float64)
        normalized = (batch - mean) / scale
        for window_tokens in normalized:
            grid = np.sqrt(np.mean(np.square(window_tokens), axis=-1)).astype(
                np.float32
            )
            point_scores.append(readout_point_scores(grid, readout))
    stitched, coverage = stitch_window_points(
        np.stack(point_scores), start_array, length
    )
    return {
        "point_scores": stitched,
        "coverage_counts": coverage,
        "fit_window_count": int(len(values)),
        "head": "all-view position-wise standardized Euclidean distance to mean; P-only readout",
    }


def score_native_visual_reference(
    tokens: np.ndarray,
    starts: Sequence[int],
    *,
    length: int,
    readout: Callable,
    left_only: bool = False,
    denoise: bool = False,
    reference_limit: int = W3_REFERENCE_LIMIT,
    device: str = "cpu",
) -> dict:
    """PCW-k3 native visual reference pipeline with fixed pool and LEFT option."""
    from w1_probes import denoise_reference_patch_mask

    values = np.asarray(tokens)
    start_array = _validate_starts(values, starts, length=length)
    pool_indices = reference_pool_indices(len(values), reference_limit)
    if len(pool_indices) < 2:
        raise ValueError("native W3 PCW requires at least two reference windows")
    reference_tokens = np.asarray(values[pool_indices], dtype=np.float32)
    state = fit_pcw_state(reference_tokens)
    references = apply_pcw_state(reference_tokens, state)
    ref_starts = start_array[pool_indices]
    keep = None
    if denoise:
        keep, _ = denoise_reference_patch_mask(references, device=device)
    window_scores = np.zeros((len(values), WINDOW), dtype=np.float64)
    reference_counts = np.zeros(len(values), dtype=np.int64)
    batch_windows = 8
    for begin in range(0, len(start_array), batch_windows):
        end = min(len(start_array), begin + batch_windows)
        query_starts = start_array[begin:end]
        queries = apply_pcw_state(
            np.asarray(values[begin:end], dtype=np.float32), state
        )
        if left_only:
            allowed = (ref_starts[None, :] < query_starts[:, None]) & (
                ref_starts[None, :] + WINDOW <= query_starts[:, None]
            )
        else:
            allowed = (
                np.abs(ref_starts[None, :] - query_starts[:, None]) >= WINDOW
            )
        reference_counts[begin:end] = allowed.sum(axis=1)
        active = np.flatnonzero(allowed.any(axis=1))
        if not len(active):
            continue
        grids = k3_patch_grid(
            queries[active],
            references,
            allowed_references=allowed[active],
            keep_mask=keep,
            device=device,
        )
        for local_index, grid in zip(active, grids):
            window_scores[begin + int(local_index)] = readout_point_scores(
                grid, readout
            )
    stitched, coverage = stitch_window_points(window_scores, start_array, length)
    return {
        "point_scores": stitched,
        "coverage_counts": coverage,
        "reference_counts": reference_counts,
        "zero_reference_windows": int((reference_counts == 0).sum()),
        "pcw_fit_window_count": int(len(pool_indices)),
        "reference_pool_indices": pool_indices,
        "reference_pool_rule": W3_REFERENCE_POOL_RULE,
        "left_only": bool(left_only),
        "denoise": bool(denoise),
    }


def raw_window_features(series: Sequence[float], starts: Sequence[int]) -> np.ndarray:
    """Fixed raw subsequence + morphology/spectrum feature bank."""
    values = np.asarray(series, dtype=np.float64)
    start_array = np.asarray(starts, dtype=np.int64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("raw W3 series must be a finite vector")
    windows = []
    for start in start_array:
        window = values[int(start) : int(start) + WINDOW]
        if window.shape != (WINDOW,):
            raise ValueError("raw W3 view falls outside the source sequence")
        centered = window - window.mean()
        std = float(window.std(ddof=0))
        z = centered / max(std, W3_SCALE_FLOOR)
        spectrum = np.abs(np.fft.rfft(z, n=WINDOW))[1:4]
        morphology = np.asarray(
            [
                window.mean(),
                std,
                window.max() - window.min(),
                np.abs(np.diff(window)).mean(),
                np.sqrt(np.mean(np.square(np.diff(window)))),
                *spectrum.tolist(),
            ],
            dtype=np.float64,
        )
        windows.append(np.r_[z, morphology])
    return np.asarray(windows, dtype=np.float64)


def score_native_raw_reference(
    series: Sequence[float],
    starts: Sequence[int],
    *,
    length: int,
    reference_limit: int = W3_REFERENCE_LIMIT,
) -> dict:
    """Raw subsequence/morphology/spectrum k3 Euclidean reference baseline."""
    values = np.asarray(series, dtype=np.float64)
    start_array = np.asarray(starts, dtype=np.int64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("raw W3 series must be a finite vector")
    features = raw_window_features(values, start_array)
    pool = reference_pool_indices(len(features), reference_limit)
    center = features[pool].mean(axis=0)
    scale = np.maximum(
        features[pool].std(axis=0, ddof=0), W3_SCALE_FLOOR
    )
    normalized = (features - center) / scale
    reference_features = normalized[pool]
    reference_starts = start_array[pool]
    window_values = np.zeros(len(features), dtype=np.float64)
    reference_counts = np.zeros(len(features), dtype=np.int64)
    for index, (start, query) in enumerate(zip(start_array, normalized)):
        allowed = np.abs(reference_starts - start) >= WINDOW
        reference_counts[index] = int(allowed.sum())
        if not allowed.any():
            continue
        distances = np.linalg.norm(reference_features[allowed] - query, axis=1)
        k = min(3, len(distances))
        window_values[index] = float(np.partition(distances, k - 1)[k - 1])
    # A native raw window distance is constant over that window's support.
    window_points = np.repeat(window_values[:, None], WINDOW, axis=1)
    stitched, coverage = stitch_window_points(window_points, start_array, length)
    return {
        "point_scores": stitched,
        "coverage_counts": coverage,
        "reference_counts": reference_counts,
        "zero_reference_windows": int((reference_counts == 0).sum()),
        "fit_window_count": int(len(pool)),
        "reference_pool_indices": pool,
        "reference_pool_rule": W3_REFERENCE_POOL_RULE,
        "feature_dim": int(features.shape[1]),
        "feature_contract": "z-normalized 240-point subsequence plus 8 fixed morphology/spectrum features",
    }


def raw_same_time_scores(
    series: Sequence[float],
    starts: Sequence[int],
    *,
    length: int,
) -> dict:
    """Common support raw baseline: aligned all-view mean/SD deviations."""
    values = np.asarray(series, dtype=np.float64)
    start_array = np.asarray(starts, dtype=np.int64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("raw W3 series must be finite")
    if (
        start_array.ndim != 1
        or not len(start_array)
        or np.any(start_array < 0)
        or np.any(start_array + WINDOW > len(values))
        or len(np.unique(start_array)) != len(start_array)
    ):
        raise ValueError("raw W3 view starts fall outside the source sequence")
    windows = np.stack(
        [values[start : start + WINDOW] for start in start_array]
    )
    mean = windows.mean(axis=0)
    scale = np.maximum(
        windows.std(axis=0, ddof=0), W3_SCALE_FLOOR
    )
    window_points = np.abs((windows - mean) / scale)
    stitched, coverage = stitch_window_points(window_points, start_array, length)
    return {
        "point_scores": stitched,
        "coverage_counts": coverage,
        "fit_window_count": int(len(windows)),
        "head": "aligned absolute standardized deviation from all-view pointwise mean",
    }


def score_w3_feature_banks(
    *,
    group_id: str,
    series: Sequence[float],
    labels: Sequence[int],
    starts: Sequence[int],
    token_banks: dict[str, np.ndarray],
    readout: Callable,
    vus_pr: Callable[[np.ndarray, np.ndarray], float],
    device: str = "cpu",
    hydra_scores: Sequence[float] | None = None,
    hydra_repo: str | Path | None = None,
    hydra_runner: Callable[[np.ndarray], Sequence[float]] | None = None,
) -> dict:
    """Connect whole-series feature banks to both fixed W3 contracts/metrics.

    Required token keys are ``clip``, ``dino``, and the two named random-ViT
    seeds. CLEAR and DINOv2 are optional A1 sensitivity banks. All arrays are
    whole-sequence windows at the supplied starts.
    """
    values = np.asarray(series, dtype=np.float64)
    y = np.asarray(labels)
    start_array = np.asarray(starts, dtype=np.int64)
    if values.ndim != 1 or y.shape != values.shape or not np.isfinite(values).all():
        raise ValueError("W3 needs matching full-series data and labels")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("W3 labels must be binary")
    required = {
        "clip",
        "dino",
        "random_vit_seed20261213",
        "random_vit_seed20261214",
    }
    if not required.issubset(token_banks):
        raise ValueError(f"W3 token banks missing {sorted(required - set(token_banks))}")
    same_time: dict[str, object] = {}
    native: dict[str, object] = {}
    diagnostics: dict[str, dict] = {"same_time": {}, "native": {}}

    for method, tokens in token_banks.items():
        if method.startswith("random_vit_seed"):
            output_method = "random_vit"
            seed_name = method.removeprefix("random_vit_")
        else:
            output_method = method
            seed_name = None
        same = score_same_time_visual_head(
            tokens,
            start_array,
            length=len(values),
            readout=readout,
        )
        native_result = score_native_visual_reference(
            tokens,
            start_array,
            length=len(values),
            readout=readout,
            denoise=(method == "denoise"),
            left_only=(method == "left"),
            device=device,
        )
        same_time.setdefault(output_method, {})
        native.setdefault(output_method, {})
        if seed_name is not None:
            same_time[output_method][seed_name] = same["point_scores"]
            native[output_method][seed_name] = native_result["point_scores"]
        else:
            same_time[output_method] = same["point_scores"]
            native[output_method] = native_result["point_scores"]
        diagnostics["same_time"][method] = {
            "fit_window_count": same["fit_window_count"],
            "head": same["head"],
        }
        diagnostics["native"][method] = {
            "pcw_fit_window_count": native_result["pcw_fit_window_count"],
            "zero_reference_windows": native_result["zero_reference_windows"],
            "reference_pool_rule": native_result["reference_pool_rule"],
            "left_only": native_result["left_only"],
            "denoise": native_result["denoise"],
        }

    # S6-A1's memory-selection controls do not need separate backbone tokens.
    # Use the same CLIP representation and fixed PCW state, changing only the
    # preregistered reference selection rule.
    for method, options in (
        ("left", {"left_only": True}),
        ("denoise", {"denoise": True}),
    ):
        if method in native:
            continue
        result = score_native_visual_reference(
            token_banks["clip"],
            start_array,
            length=len(values),
            readout=readout,
            **options,
            device=device,
        )
        native[method] = result["point_scores"]
        diagnostics["native"][method] = {
            "pcw_fit_window_count": result["pcw_fit_window_count"],
            "zero_reference_windows": result["zero_reference_windows"],
            "reference_pool_rule": result["reference_pool_rule"],
            "left_only": result["left_only"],
            "denoise": result["denoise"],
        }

    raw_same = raw_same_time_scores(
        values, start_array, length=len(values)
    )
    raw_native = score_native_raw_reference(
        values, start_array, length=len(values)
    )
    same_time["raw"] = raw_same["point_scores"]
    native["raw"] = raw_native["point_scores"]
    diagnostics["same_time"]["raw"] = {
        "head": raw_same["head"]
    }
    diagnostics["native"]["raw"] = {
        "fit_window_count": raw_native["fit_window_count"],
        "zero_reference_windows": raw_native["zero_reference_windows"],
        "reference_pool_rule": raw_native["reference_pool_rule"],
        "feature_contract": raw_native["feature_contract"],
    }
    hydra_status = {
        "status": "INFEASIBLE",
        "reason": "HYDRA_REPO was not configured",
    }
    if hydra_repo is not None:
        try:
            from hydra_adapter import run_official_hydra

            hydra_scores = run_official_hydra(values, repo_root=hydra_repo)
            hydra_status = {
                "status": "CALLED",
                "repository": str(Path(hydra_repo).resolve()),
            }
        except Exception as exc:
            hydra_status = {
                "status": "INFEASIBLE",
                "reason": f"{type(exc).__name__}: {exc}",
                "repository": str(hydra_repo),
            }
    elif hydra_runner is not None:
        try:
            hydra_scores = hydra_runner(values)
            hydra_status = {
                "status": "CALLED",
                "source": "injected runner (synthetic test seam)",
            }
        except Exception as exc:
            hydra_status = {
                "status": "INFEASIBLE",
                "reason": f"{type(exc).__name__}: {exc}",
            }
    elif hydra_scores is not None:
        hydra_status = {
            "status": "PRECOMPUTED_SUPPLIED",
            "reason": "scores were supplied by caller; official HYDRA call not verified",
        }
    if hydra_scores is not None:
        hydra = np.asarray(hydra_scores, dtype=np.float64)
        if hydra.shape != values.shape or not np.isfinite(hydra).all():
            raise ValueError("HYDRA W3 scores must be finite and series-length")
        # HYDRA is an A1 sensitivity baseline, not a primary comparison.
        same_time["hydra"] = hydra
        native["hydra"] = hydra
    evaluation = evaluate_w3_group(
        str(group_id),
        y,
        {
            "same_time_support_head": same_time,
            "native_reference_pipeline": native,
        },
        vus_pr=vus_pr,
    )
    evaluation["scoring_diagnostics"] = diagnostics
    evaluation["hydra"] = hydra_status
    return evaluation


__all__ = [
    "W3_REFERENCE_LIMIT",
    "W3_SCALE_FLOOR",
    "raw_same_time_scores",
    "raw_window_features",
    "reference_pool_indices",
    "score_native_raw_reference",
    "score_native_visual_reference",
    "score_same_time_visual_head",
    "score_w3_feature_banks",
    "stitch_window_points",
]
