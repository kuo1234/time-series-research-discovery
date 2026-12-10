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
    state_sha256,
    x30_patch_grid,
)
from s6_evaluation import evaluate_w3_group
from w1_probes import WINDOW, filter_empty_denoise_references

W3_REFERENCE_LIMIT = 400
W3_REFERENCE_POOL_RULE = "all if <=400 else rounded evenly spaced indices"
W3_SCALE_FLOOR = 1e-6
W3_RAW_COLUMN_POINTS = 16
W3_RAW_GRID_COLUMNS = 15
W3_MATRIX_PROFILE_WINDOW = 64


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
    ):
        raise ValueError("W3 tokens and unique nonnegative starts must match")
    # Feature banks can exceed 4 GiB. Keep the finite-value check chunked so it
    # does not allocate a full-sized boolean array alongside a mapped bank.
    for begin in range(0, len(tokens), 16):
        if not np.isfinite(tokens[begin : begin + 16]).all():
            raise ValueError("W3 tokens contain nonfinite values")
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
    statistic: str = "k3",
) -> dict:
    """PCW scoring over a fixed R<=400 pool.

    ``k3`` is the common zero-shot contract; ``x30`` is the native visual
    contract. Each invocation independently fits PCW on its own reference pool.
    """
    from w1_probes import denoise_reference_patch_mask

    if statistic not in ("k3", "x30"):
        raise ValueError("visual reference statistic must be k3 or x30")
    values = np.asarray(tokens)
    start_array = _validate_starts(values, starts, length=length)
    if values.shape[1] != 225:
        raise ValueError("visual W3 representations must have a 15x15 patch grid")
    pool_indices = reference_pool_indices(len(values), reference_limit)
    if len(pool_indices) < 2:
        raise ValueError("native W3 PCW requires at least two reference windows")
    reference_tokens = np.asarray(values[pool_indices], dtype=np.float32)
    state = fit_pcw_state(reference_tokens)
    references = apply_pcw_state(reference_tokens, state)
    ref_starts = start_array[pool_indices]
    keep = None
    denoise_filter = None
    if denoise:
        keep, _ = denoise_reference_patch_mask(references, device=device)
        retained_before_filter = keep.any(axis=1)
        removed_reference_starts = ref_starts[~retained_before_filter].copy()
        references, keep, ref_starts, denoise_filter = (
            filter_empty_denoise_references(references, keep, ref_starts)
        )
        denoise_filter.update(
            {
                "backbone": "clip",
                "reference_pool_limit": int(reference_limit),
                "fully_removed_reference_starts": removed_reference_starts.astype(
                    int
                ).tolist(),
            }
        )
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
        scorer = k3_patch_grid if statistic == "k3" else x30_patch_grid
        grids = scorer(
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
    invalid_queries = reference_counts == 0
    if denoise:
        scored_queries = ~invalid_queries
        if not scored_queries.any():
            raise ValueError(
                "DENOISE invalidated every query window; W3 sequence has no stitchable views"
            )
        stitched, coverage = stitch_window_points(
            window_scores[scored_queries],
            start_array[scored_queries],
            length,
        )
        if denoise_filter is None:
            raise AssertionError("DENOISE reference-filter diagnostics are missing")
        removed_starts = set(denoise_filter["fully_removed_reference_starts"])
        affected_queries = np.asarray(
            [
                any(
                    abs(int(query_start) - int(reference_start)) >= WINDOW
                    for reference_start in removed_starts
                )
                for query_start in start_array
            ],
            dtype=bool,
        )
        reduced_k_queries = (reference_counts > 0) & (reference_counts < 3)
        denoise_filter.update(
            {
                "query_window_count": int(len(start_array)),
                "affected_query_window_count": int(affected_queries.sum()),
                "affected_query_window_proportion": float(
                    affected_queries.mean()
                ),
                "invalid_query_window_count": int(invalid_queries.sum()),
                "invalid_query_window_proportion": float(invalid_queries.mean()),
                "invalid_query_window_starts": start_array[
                    invalid_queries
                ].astype(int).tolist(),
                "reduced_k_query_window_count": int(reduced_k_queries.sum()),
                "reduced_k_query_window_starts": start_array[
                    reduced_k_queries
                ].astype(int).tolist(),
            }
        )
    else:
        # The frozen LEFT sensitivity retains its pre-existing zero-score
        # behavior for windows without a legal left reference.
        stitched, coverage = stitch_window_points(window_scores, start_array, length)
    result = {
        "point_scores": stitched,
        "coverage_counts": coverage,
        "reference_counts": reference_counts,
        "zero_reference_windows": int((reference_counts == 0).sum()),
        "pcw_fit_window_count": int(len(pool_indices)),
        "pcw_state_sha256": state_sha256(state),
        "reference_pool_indices": pool_indices,
        "reference_pool_rule": W3_REFERENCE_POOL_RULE,
        "statistic": statistic,
        "left_only": bool(left_only),
        "denoise": bool(denoise),
    }
    if denoise:
        result["denoise_reference_filter"] = denoise_filter
    return result


def raw_window_features(series: Sequence[float], starts: Sequence[int]) -> np.ndarray:
    """Return the S6-A3 1x15 grid of 24-feature raw tokens per W240 view."""
    values = np.asarray(series, dtype=np.float64)
    start_array = np.asarray(starts, dtype=np.int64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("raw W3 series must be a finite vector")
    windows = []
    for start in start_array:
        window = values[int(start) : int(start) + WINDOW]
        if window.shape != (WINDOW,):
            raise ValueError("raw W3 view falls outside the source sequence")
        windows.append(raw_window_tokens(window))
    return np.asarray(windows, dtype=np.float64)


def raw_window_tokens(window: Sequence[float]) -> np.ndarray:
    """Encode one W240 raw view as the fixed 1x15x24 representation."""
    values = np.asarray(window, dtype=np.float64)
    if values.shape != (WINDOW,) or not np.isfinite(values).all():
        raise ValueError("raw tokenization requires one finite 240-point window")
    columns = []
    for column in range(W3_RAW_GRID_COLUMNS):
        begin = column * W3_RAW_COLUMN_POINTS
        segment = values[begin : begin + W3_RAW_COLUMN_POINTS]
        mean = float(segment.mean())
        std = float(segment.std(ddof=0))
        z = (segment - mean) / max(std, W3_SCALE_FLOOR)
        differences = np.diff(segment)
        second_differences = np.diff(segment, n=2)
        morphology = np.asarray(
            [
                segment.max() - segment.min(),
                differences.mean(),
                np.abs(second_differences).mean(),
                np.count_nonzero(np.signbit(z[1:]) != np.signbit(z[:-1])),
            ],
            dtype=np.float64,
        )
        fft_magnitudes = np.abs(np.fft.rfft(z))[1:5]
        token = np.r_[z, morphology, fft_magnitudes]
        if token.shape != (24,):
            raise AssertionError("raw W3 token must contain exactly 24 values")
        columns.append(token)
    return np.asarray(columns, dtype=np.float64)


def _score_raw_reference_tokens(
    tokens: np.ndarray,
    starts: Sequence[int],
    *,
    length: int,
    reference_limit: int = W3_REFERENCE_LIMIT,
    device: str = "cpu",
) -> dict:
    """PCW-k3 over raw 1x15 tokens, repeated over each 16-point column."""
    values = np.asarray(tokens, dtype=np.float32)
    start_array = np.asarray(starts, dtype=np.int64)
    if (
        values.ndim != 3
        or values.shape[1:] != (W3_RAW_GRID_COLUMNS, 24)
        or len(values) != len(start_array)
        or not np.isfinite(values).all()
    ):
        raise ValueError("raw W3 tokens must be finite [N,15,24] arrays")
    pool = reference_pool_indices(len(values), reference_limit)
    if len(pool) < 2:
        raise ValueError("raw W3 PCW requires at least two reference windows")
    state = fit_pcw_state(values[pool])
    references = apply_pcw_state(values[pool], state)
    reference_starts = start_array[pool]
    window_points = np.zeros((len(values), WINDOW), dtype=np.float64)
    reference_counts = np.zeros(len(values), dtype=np.int64)
    for begin in range(0, len(values), 8):
        end = min(len(values), begin + 8)
        queries = apply_pcw_state(values[begin:end], state)
        allowed = (
            np.abs(start_array[begin:end, None] - reference_starts[None, :])
            >= WINDOW
        )
        reference_counts[begin:end] = allowed.sum(axis=1)
        active = np.flatnonzero(allowed.any(axis=1))
        if not len(active):
            continue
        grids = k3_patch_grid(
            queries[active],
            references,
            allowed_references=allowed[active],
            device=device,
        )
        for local_index, grid in zip(active, grids):
            window_points[begin + int(local_index)] = np.repeat(
                grid, W3_RAW_COLUMN_POINTS
            )
    stitched, coverage = stitch_window_points(window_points, start_array, length)
    return {
        "point_scores": stitched,
        "coverage_counts": coverage,
        "reference_counts": reference_counts,
        "zero_reference_windows": int((reference_counts == 0).sum()),
        "pcw_fit_window_count": int(len(pool)),
        "pcw_state_sha256": state_sha256(state),
        "reference_pool_indices": pool,
        "reference_pool_rule": W3_REFERENCE_POOL_RULE,
        "feature_dim": int(values.shape[-1]),
        "feature_contract": (
            "15 columns x 24 values: z-normalized 16 raw values, amplitude, "
            "mean slope, mean absolute second difference, zero-crossing count, "
            "and first four non-DC FFT magnitudes"
        ),
        "readout": "repeat each column score over its 16-point support; overlap-average views",
    }


def score_zero_shot_raw_reference(
    series: Sequence[float],
    starts: Sequence[int],
    *,
    length: int,
    tokens: np.ndarray | None = None,
    reference_limit: int = W3_REFERENCE_LIMIT,
    device: str = "cpu",
) -> dict:
    """Apply the shared PCW-k3 reference rule to the fixed raw token grid."""
    token_bank = (
        raw_window_features(series, starts)
        if tokens is None
        else np.asarray(tokens)
    )
    return _score_raw_reference_tokens(
        token_bank,
        starts,
        length=length,
        reference_limit=reference_limit,
        device=device,
    )


def score_native_raw_reference(
    series: Sequence[float],
    *,
    matrix_profile: Callable | None = None,
    window_size: int = W3_MATRIX_PROFILE_WINDOW,
) -> dict:
    """Native raw baseline using a z-normalized univariate Matrix Profile."""
    values = np.asarray(series, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("raw Matrix Profile input must be finite and univariate")
    if window_size < 3 or len(values) <= window_size:
        raise ValueError("raw Matrix Profile series must exceed its window size")
    z = (values - values.mean()) / max(float(values.std(ddof=0)), W3_SCALE_FLOOR)
    if matrix_profile is None:
        try:
            import stumpy
        except ImportError as exc:
            raise RuntimeError("STUMPY is required for the W3 native raw arm") from exc
        matrix_profile = stumpy.stump
    profile = np.asarray(matrix_profile(z, m=int(window_size)))
    if profile.ndim != 2 or profile.shape[0] != len(values) - window_size + 1:
        raise ValueError("Matrix Profile adapter returned an invalid profile shape")
    subsequence_scores = np.asarray(profile[:, 0], dtype=np.float64)
    if not np.isfinite(subsequence_scores).all():
        raise ValueError("Matrix Profile distances must be finite")
    total = np.zeros(len(values), dtype=np.float64)
    counts = np.zeros(len(values), dtype=np.int64)
    for index, score in enumerate(subsequence_scores):
        total[index : index + window_size] += score
        counts[index : index + window_size] += 1
    if np.any(counts == 0):
        raise AssertionError("Matrix Profile subsequences failed to cover the series")
    return {
        "point_scores": total / counts,
        "coverage_counts": counts,
        "matrix_profile_window_size": int(window_size),
        "matrix_profile_subsequence_count": int(len(subsequence_scores)),
        "normalization": "whole-series z normalization; STUMPY default z-normalized MP",
        "readout": "overlap-average each subsequence MP distance across its m points",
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
    hydra_repo: str | Path | None = None,
    hydra_runner: Callable[[np.ndarray], Sequence[float]] | None = None,
    matrix_profile: Callable | None = None,
) -> dict:
    """Score both S6-A3 W3 contracts from whole-sequence representation banks."""
    if hydra_repo is None and hydra_runner is None:
        raise RuntimeError(
            "HYDRA is required; configure the official repository or inject "
            "a synthetic test runner"
        )
    if hydra_repo is not None:
        from hydra_adapter import require_official_hydra_repo

        hydra_repo = require_official_hydra_repo(hydra_repo)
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
    common_pipeline: dict[str, object] = {}
    native: dict[str, object] = {}
    diagnostics: dict[str, dict] = {
        "zero_shot_common_pipeline": {},
        "native_reference_pipeline": {},
    }

    for method in list(token_banks):
        if method == "raw":
            continue
        tokens = token_banks.pop(method)
        if method.startswith("random_vit_seed"):
            output_method = "random_vit"
            seed_name = method.removeprefix("random_vit_")
        else:
            output_method = method
            seed_name = None
        common_result = score_native_visual_reference(
            tokens,
            start_array,
            length=len(values),
            readout=readout,
            device=device,
            statistic="k3",
        )
        native_result = score_native_visual_reference(
            tokens,
            start_array,
            length=len(values),
            readout=readout,
            device=device,
            statistic="x30",
        )
        common_pipeline.setdefault(output_method, {})
        native.setdefault(output_method, {})
        if seed_name is not None:
            common_pipeline[output_method][seed_name] = common_result["point_scores"]
            native[output_method][seed_name] = native_result["point_scores"]
        else:
            common_pipeline[output_method] = common_result["point_scores"]
            native[output_method] = native_result["point_scores"]
        diagnostics["zero_shot_common_pipeline"][method] = {
            "pcw_fit_window_count": common_result["pcw_fit_window_count"],
            "pcw_state_sha256": common_result["pcw_state_sha256"],
            "reference_pool_rule": common_result["reference_pool_rule"],
            "statistic": "PCW-k3",
            "readout": "Stage 4 P-only",
        }
        diagnostics["native_reference_pipeline"][method] = {
            "pcw_fit_window_count": native_result["pcw_fit_window_count"],
            "pcw_state_sha256": native_result["pcw_state_sha256"],
            "zero_reference_windows": native_result["zero_reference_windows"],
            "reference_pool_rule": native_result["reference_pool_rule"],
            "statistic": "PCW-x30",
            "readout": "Stage 4 P-only",
        }
        if method == "clip":
            # S6-A1 LEFT-k3 and DENOISE-k3 retain the common PCW-k3 statistic.
            for sensitivity, options in (
                ("left", {"left_only": True}),
                ("denoise", {"denoise": True}),
            ):
                result = score_native_visual_reference(
                    tokens,
                    start_array,
                    length=len(values),
                    readout=readout,
                    statistic="k3",
                    **options,
                    device=device,
                )
                common_pipeline[sensitivity] = result["point_scores"]
                diagnostics["zero_shot_common_pipeline"][sensitivity] = {
                    "pcw_fit_window_count": result["pcw_fit_window_count"],
                    "pcw_state_sha256": result["pcw_state_sha256"],
                    "zero_reference_windows": result["zero_reference_windows"],
                    "reference_pool_rule": result["reference_pool_rule"],
                    "left_only": result["left_only"],
                    "statistic": "PCW-k3",
                    "denoise": result["denoise"],
                    "denoise_reference_filter": result.get(
                        "denoise_reference_filter"
                    ),
                }
        if isinstance(tokens, np.memmap):
            mapped_file = tokens._mmap
            del tokens
            mapped_file.close()

    raw_bank = token_banks.pop("raw") if "raw" in token_banks else None
    raw_tokens = np.asarray(raw_bank) if raw_bank is not None else None
    raw_common = score_zero_shot_raw_reference(
        values,
        start_array,
        length=len(values),
        tokens=raw_tokens,
        device=device,
    )
    raw_native = score_native_raw_reference(values, matrix_profile=matrix_profile)
    common_pipeline["raw"] = raw_common["point_scores"]
    native["raw"] = raw_native["point_scores"]
    diagnostics["zero_shot_common_pipeline"]["raw"] = {
        "pcw_fit_window_count": raw_common["pcw_fit_window_count"],
        "pcw_state_sha256": raw_common["pcw_state_sha256"],
        "reference_pool_rule": raw_common["reference_pool_rule"],
        "statistic": "PCW-k3",
        "readout": raw_common["readout"],
        "feature_contract": raw_common["feature_contract"],
    }
    diagnostics["native_reference_pipeline"]["raw"] = {
        "matrix_profile_window_size": raw_native["matrix_profile_window_size"],
        "matrix_profile_subsequence_count": raw_native["matrix_profile_subsequence_count"],
        "normalization": raw_native["normalization"],
        "readout": raw_native["readout"],
    }
    if isinstance(raw_bank, np.memmap):
        mapped_file = raw_bank._mmap
        del raw_bank
        mapped_file.close()
    hydra_status = {"status": "INFEASIBLE", "reason": None}
    hydra_scores = None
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
    if hydra_scores is not None:
        hydra = np.asarray(hydra_scores, dtype=np.float64)
        if hydra.shape != values.shape or not np.isfinite(hydra).all():
            raise ValueError("HYDRA W3 scores must be finite and series-length")
        # HYDRA is the official-default arm of native contract 2, not part of
        # the shared zero-shot PCW-k3 pipeline in contract 1.
        native["hydra"] = hydra
    evaluation = evaluate_w3_group(
        str(group_id),
        y,
        {
            "zero_shot_common_pipeline": common_pipeline,
            "native_reference_pipeline": native,
        },
        vus_pr=vus_pr,
    )
    evaluation["scoring_diagnostics"] = diagnostics
    evaluation["hydra"] = hydra_status
    return evaluation


__all__ = [
    "W3_MATRIX_PROFILE_WINDOW",
    "W3_REFERENCE_LIMIT",
    "W3_RAW_COLUMN_POINTS",
    "W3_RAW_GRID_COLUMNS",
    "W3_SCALE_FLOOR",
    "raw_window_features",
    "raw_window_tokens",
    "reference_pool_indices",
    "score_native_raw_reference",
    "score_native_visual_reference",
    "score_w3_feature_banks",
    "score_zero_shot_raw_reference",
    "stitch_window_points",
]
