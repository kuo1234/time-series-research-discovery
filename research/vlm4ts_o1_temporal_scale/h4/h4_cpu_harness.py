"""Fail-closed O1-H4 CPU pilot harness.

The default `selftest`/`prepare` modes exercise algebraic geometry only.  The
private-data path is intentionally unavailable without a separate owner grant,
an exact protocol+seal digest, a pushed clean Git head, and a permanent
run-root claim.  It never constructs an encoder and always scores on CPU.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import math
import os
import pathlib
import resource
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

CPU_THREADS = 4
for _thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_env] = str(CPU_THREADS)

import numpy as np


HERE = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
PROTOCOL_PATH = HERE / "H4_CPU_PROTOCOL.md"
SEAL_PATH = HERE / "H4_CPU_SEAL.json"
INVENTORY_PATH = HERE.parent / "h3" / "inventory.json"
P0_PATH = HERE.parent / "g2" / "g2_p0_harness.py"
FC_PATH = HERE.parent / "g2" / "g2_fc_harness.py"
HARNESS_PATH = pathlib.Path(__file__).resolve()
TEST_PATH = HERE / "test_h4_cpu_harness.py"
FIXTURE_PATH = HERE / "mock_fixtures.json"

SOURCE_ROOT = pathlib.Path("/home/p76141495/vlm4ts_phase_r")
UPSTREAM_ROOT = SOURCE_ROOT / "VLM4TS"
CACHE_ROOT = SOURCE_ROOT / "g2_p0_cache"
# Owner explicitly authorized attempt2 after the preserved terminal attempt1.
# Keep attempt1 claim untouched; this fixed claim permits only one new attempt.
RUN_CLAIM_NAME = "h4_cpu_pilot_attempt2_once.claim"
REMOTE_URL = "https://github.com/kuo1234/time-series-research-discovery.git"
REMOTE_BRANCH = "research/vlm4ts-o1-temporal-scale"
REMOTE_REF = f"refs/heads/{REMOTE_BRANCH}"
UPSTREAM_REF = "0be0fc5"
UPSTREAM_FULL_SHA = "0be0fc57112debc488b646202884547465d4a0fa"
UPSTREAM_MODEL_UTILS_BLOB = "1c2468d7da8c4ea33fc9da62b9f8bc4108f153e8"
ORION_REF = "10b76ac4830af1750c67c85e002a0f36f4395807"
ORION_COMMON_BLOB = "6d85c35e86fa4c2b617732a48d5a0e84c699b8b5"
ORION_CONTEXTUAL_BLOB = "e1f092a900b6468a9840b8fc9233aac67ea1d357"
P0_SHA256 = "8f66b96a61401f72873ece58b63a60d43d9d708db486e01f974b7dcbd54e0954"
FC_SHA256 = "b236faa96e839bafee4a79a31f0066d801bcb37e199d13ae42e813aa735783c2"

SERIES = (
    "A3Benchmark-TS2",
    "A3Benchmark-TS4",
    "A3Benchmark-TS5",
    "A3Benchmark-TS13",
    "A3Benchmark-TS23",
)
SERIES_SET = frozenset(SERIES)
WINDOW_COUNT = 237
PIXEL_WIDTH = 240
PIXEL_STEP = 60
TIME_WIDTH = 28
TIME_STEP = 7
TOP_K = 10
ANCHORS = 5
MEMORY_COUNT = 12
CANDIDATE_EXCLUSION = 3
MEMORY_SEED = 20261024
RANDOM_VIEW_SEED = 20261025
EWMA_ALPHAS = (0.01, 0.1, 0.001)
EWMA_PRIMARY_ALPHA = 0.01
PARITY_TOLERANCE = 1e-6
WALL_CAP_SECONDS = 900
PROTOCOL_SCHEMA = "o1-h4-run-authorization-v1"
SEAL_SCHEMA = "o1-h4-cpu-seal-v1"

MERGE_ARMS = ("OWNER", "MEAN", "MAX", "MIN", "CENTER", "RANDOM_OWNER")
VIEW_CONFIGS = ("P5", "S10", "UNIFORM10", "RANDOM10")
REQUIRED_SEAL_FILES = {
    "research/vlm4ts_o1_temporal_scale/h4/H4_CPU_PROTOCOL.md",
    "research/vlm4ts_o1_temporal_scale/h4/h4_cpu_harness.py",
    "research/vlm4ts_o1_temporal_scale/h4/test_h4_cpu_harness.py",
    "research/vlm4ts_o1_temporal_scale/h4/test_h4_barriers.py",
    "research/vlm4ts_o1_temporal_scale/h4/mock_fixtures.json",
    "research/vlm4ts_o1_temporal_scale/h3/inventory.json",
    "research/vlm4ts_o1_temporal_scale/g2/g2_p0_harness.py",
    "research/vlm4ts_o1_temporal_scale/g2/g2_fc_harness.py",
}


class AuthorizationError(RuntimeError):
    """Raised before output or private inputs are touched when a grant is invalid."""


class RunBlocked(RuntimeError):
    """Raised for any fixed-protocol condition that requires stopping the run."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _stable_rank(seed: int, scope: str, item: int) -> bytes:
    token = f"{seed}:{scope}:{item}".encode("utf-8")
    return hashlib.sha256(token).digest()


def _finite_vector(values: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or not np.isfinite(arr).all():
        raise RunBlocked(f"{name} must be one-dimensional and finite")
    return arr


def views_for_anchors(anchors: Sequence[int], n_windows: int, reserve: int = 10) -> list[int]:
    """Return each anchor and its fixed neighbor; a final-window anchor uses k-1.

    `reserve` is the pre-reserved view budget.  Deduplication never replenishes
    a missing slot, so it cannot silently introduce another candidate.
    """
    if n_windows < 1 or reserve < 0:
        raise RunBlocked("invalid window count or view reserve")
    views: set[int] = set()
    for anchor_value in anchors:
        anchor = int(anchor_value)
        if anchor < 0 or anchor >= n_windows:
            raise RunBlocked("anchor outside the legal window grid")
        neighbor = anchor - 1 if anchor == n_windows - 1 else anchor + 1
        views.update((anchor, neighbor))
    result = sorted(views)
    if len(result) > reserve:
        raise RunBlocked("deduplicated P5 views exceed the fixed reserve")
    return result


def _top_candidates(coarse: np.ndarray, n_windows: int) -> tuple[list[int], np.ndarray]:
    values = _finite_vector(coarse, "coarse score")
    if n_windows != (len(values) - TIME_WIDTH) // TIME_STEP + 1:
        raise RunBlocked("coarse length does not match the fixed w28/stride7 grid")
    if n_windows < TOP_K:
        raise RunBlocked("fewer than ten legal w28 windows")
    maxima = np.asarray(
        [np.max(values[k * TIME_STEP : k * TIME_STEP + TIME_WIDTH]) for k in range(n_windows)],
        dtype=np.float64,
    )
    ranked = sorted(range(n_windows), key=lambda k: (-float(maxima[k]), k))
    selected: list[int] = []
    for idx in ranked:
        if all(abs(idx - previous) >= 4 for previous in selected):
            selected.append(idx)
        if len(selected) == TOP_K:
            break
    if len(selected) != TOP_K:
        raise RunBlocked("coarse top-K selector could not produce ten spaced candidates")
    return sorted(selected), maxima


def fc_candidate_source_parity(
    fc_module: Any, coarse: Sequence[float], n_windows: int
) -> tuple[list[int], np.ndarray]:
    """Require the pinned FC candidate selector to match the fixed helper."""
    values = _finite_vector(coarse, "coarse score")
    expected, maxima = _top_candidates(values, n_windows)
    actual = [int(index) for index in fc_module.candidates(values, n_windows)]
    if actual != expected:
        raise RunBlocked("FC candidates differ from fixed selector")
    return actual, maxima


def _uniform10(n_windows: int) -> list[int]:
    if n_windows < 10:
        raise RunBlocked("fewer than ten legal positions for UNIFORM10")
    # Round half up; ties never depend on Python's bankers-rounding rule.
    positions = [int(math.floor(i * (n_windows - 1) / 9.0 + 0.5)) for i in range(10)]
    if len(set(positions)) != 10 or any(b - a < 4 for a, b in zip(positions, positions[1:])):
        raise RunBlocked("fixed equal-grid UNIFORM10 violates unique/spacing constraints")
    return positions


def _random10(n_windows: int, series_id: str) -> list[int]:
    priorities = sorted(range(n_windows), key=lambda k: (_stable_rank(RANDOM_VIEW_SEED, series_id, k), k))
    selected: list[int] = []
    for idx in priorities:
        if all(abs(idx - previous) >= 4 for previous in selected):
            selected.append(idx)
        if len(selected) == 10:
            break
    if len(selected) != 10:
        raise RunBlocked("fixed RANDOM10 priority order could not produce ten spaced positions")
    return sorted(selected)


def select_view_sets(coarse: Sequence[float], n_windows: int, series_id: str) -> dict[str, list[int]]:
    """Select P5 and fixed-budget comparison configurations without labels."""
    if series_id not in SERIES_SET:
        raise RunBlocked("series outside the fixed five-series allowlist")
    candidates, maxima = _top_candidates(np.asarray(coarse), n_windows)
    anchors = sorted(candidates, key=lambda k: (-float(maxima[k]), k))[:ANCHORS]
    return _view_sets_from_selection(candidates, anchors, n_windows, series_id)


def _view_sets_from_selection(
    candidates: Sequence[int], anchors: Sequence[int], n_windows: int, series_id: str
) -> dict[str, list[int]]:
    return {
        "P5": views_for_anchors(anchors, n_windows, reserve=TOP_K),
        "S10": sorted(int(k) for k in candidates),
        "UNIFORM10": _uniform10(n_windows),
        "RANDOM10": _random10(n_windows, series_id),
    }


def _near_exclusion(views: Iterable[int], n_windows: int) -> set[int]:
    blocked: set[int] = set()
    for view in views:
        for idx in range(int(view) - CANDIDATE_EXCLUSION, int(view) + CANDIDATE_EXCLUSION + 1):
            if 0 <= idx < n_windows:
                blocked.add(idx)
    return blocked


def memory_positions(
    n_windows: int,
    view_sets: Mapping[str, Sequence[int]],
    series_id: str,
    count: int = MEMORY_COUNT,
) -> list[int]:
    """Choose a deterministic M12 from one shared candidate-excluded pool."""
    if series_id not in SERIES_SET:
        raise RunBlocked("series outside the fixed five-series allowlist")
    if count != MEMORY_COUNT:
        raise RunBlocked("M12 is frozen; another reference count is forbidden")
    all_views = [view for config in view_sets.values() for view in config]
    excluded = _near_exclusion(all_views, n_windows)
    pool = [idx for idx in range(n_windows) if idx not in excluded]
    if len(pool) < count:
        raise RunBlocked(f"common candidate-excluded memory pool has {len(pool)} < M12")
    rng = np.random.default_rng(MEMORY_SEED)
    return sorted(int(idx) for idx in rng.choice(pool, size=count, replace=False).tolist())


def deployment_cost(
    nA: int, memory_count: int, view_counts: Mapping[str, int]
) -> dict[str, dict[str, Any]]:
    if nA <= 0 or memory_count != MEMORY_COUNT:
        raise RunBlocked("invalid cached coarse count or non-frozen memory count")
    report: dict[str, dict[str, Any]] = {}
    for config, count in view_counts.items():
        deployment = int(nA) + int(memory_count) + int(count)
        report[config] = {
            "cached_nA": int(nA),
            "memory_count": int(memory_count),
            "unique_views": int(count),
            "deployment_count": deployment,
            "ratio": round(deployment / int(nA), 6),
            "within_2x": bool(deployment <= 2 * int(nA)),
        }
    return report


def coverage_geometry(view_sets: Mapping[str, Sequence[int]], n_windows: int) -> dict[str, dict[str, Any]]:
    """Report pixel/time unions and exact multiplicity without score values."""
    pixel_length = PIXEL_STEP * (n_windows - 1) + PIXEL_WIDTH
    time_length = TIME_STEP * (n_windows - 1) + TIME_WIDTH
    masks: dict[str, np.ndarray] = {}
    pixel_masks: dict[str, np.ndarray] = {}
    result: dict[str, dict[str, Any]] = {}
    for config, views in view_sets.items():
        pixel_multiplicity = np.zeros(pixel_length, dtype=np.int16)
        time_multiplicity = np.zeros(time_length, dtype=np.int16)
        for raw_idx in views:
            idx = int(raw_idx)
            if idx < 0 or idx >= n_windows:
                raise RunBlocked("view outside legal window grid")
            p0 = idx * PIXEL_STEP
            t0 = idx * TIME_STEP
            pixel_multiplicity[p0 : p0 + PIXEL_WIDTH] += 1
            time_multiplicity[t0 : t0 + TIME_WIDTH] += 1
        masks[config] = time_multiplicity > 0
        pixel_masks[config] = pixel_multiplicity > 0
        pixel_hist = {
            str(level): int(np.count_nonzero(pixel_multiplicity == level))
            for level in sorted(set(int(x) for x in pixel_multiplicity if x > 0))
        }
        time_hist = {
            str(level): int(np.count_nonzero(time_multiplicity == level))
            for level in sorted(set(int(x) for x in time_multiplicity if x > 0))
        }
        unique_pixels = int(np.count_nonzero(pixel_multiplicity))
        unique_times = int(np.count_nonzero(time_multiplicity))
        result[config] = {
            "unique_pixels": unique_pixels,
            "pixel_union_share": round(unique_pixels / pixel_length, 8),
            "multiplicity": pixel_hist,
            "overlap_pixels": int(np.count_nonzero(pixel_multiplicity >= 2)),
            "pixels_with_two_or_more_views_share": round(float(np.count_nonzero(pixel_multiplicity >= 2) / max(unique_pixels, 1)), 8),
            "unique_time_points": unique_times,
            "time_union_share": round(unique_times / time_length, 8),
            "time_multiplicity": time_hist,
            "time_points_with_two_or_more_views_share": round(float(np.count_nonzero(time_multiplicity >= 2) / max(unique_times, 1)), 8),
        }
    if "P5" in masks and "S10" in masks:
        p5 = masks["P5"]
        s10 = masks["S10"]
        p5_pixels = pixel_masks["P5"]
        s10_pixels = pixel_masks["S10"]
        result["P5"]["pixel_intersection_with_S10"] = int(np.count_nonzero(p5_pixels & s10_pixels))
        result["P5"]["union_vs_S10_dropped_pixels"] = int(np.count_nonzero(s10_pixels & ~p5_pixels))
        result["P5"]["union_vs_S10_new_pixels"] = int(np.count_nonzero(p5_pixels & ~s10_pixels))
        result["P5"]["time_intersection_with_S10"] = int(np.count_nonzero(p5 & s10))
        result["P5"]["union_vs_S10_dropped_time_points"] = int(np.count_nonzero(s10 & ~p5))
        result["P5"]["union_vs_S10_new_time_points"] = int(np.count_nonzero(p5 & ~s10))
    return result


def _overlap_components(view_indices: Sequence[int]) -> list[list[int]]:
    """Connected components of windows whose 240-pixel supports intersect."""
    indices = sorted({int(k) for k in view_indices})
    if not indices:
        return []
    components: list[list[int]] = [[indices[0]]]
    for idx in indices[1:]:
        if (idx - components[-1][-1]) * PIXEL_STEP < PIXEL_WIDTH:
            components[-1].append(idx)
        else:
            components.append([idx])
    return components


def merge_pixel_maps(
    maps: Sequence[Sequence[float]],
    view_indices: Sequence[int],
    n_windows: int,
    mode: str,
    seed: int = RANDOM_VIEW_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge equal-sized w240 maps on the P0 global pixel lattice.

    All values are finite-checked before merging.  A pixel with no contributing
    view is NaN and false in the returned mask.  RANDOM_OWNER fixes a
    deterministic priority independently within each connected overlap group.
    """
    mode = mode.upper()
    if mode not in MERGE_ARMS:
        raise RunBlocked(f"unsupported merge arm {mode}")
    values = np.asarray(maps, dtype=np.float64)
    if values.ndim != 2 or values.shape != (len(view_indices), PIXEL_WIDTH):
        raise RunBlocked("per-view maps must have shape [views,240]")
    if not np.isfinite(values).all():
        raise RunBlocked("non-finite per-view map blocks the run")
    if len(set(int(k) for k in view_indices)) != len(view_indices):
        raise RunBlocked("duplicate view map supplied; no silent last-write")
    if any(int(k) < 0 or int(k) >= n_windows for k in view_indices):
        raise RunBlocked("view index outside the legal global lattice")
    length = PIXEL_STEP * (n_windows - 1) + PIXEL_WIDTH
    out = np.full(length, np.nan, dtype=np.float64)
    multiplicity = np.zeros(length, dtype=np.int16)
    accum = np.zeros(length, dtype=np.float64)
    weighted = np.zeros(length, dtype=np.float64)
    max_values = np.full(length, -np.inf, dtype=np.float64)
    min_values = np.full(length, np.inf, dtype=np.float64)
    owner_depth = np.full(length, -1, dtype=np.int16)
    owner_view = np.full(length, np.iinfo(np.int32).max, dtype=np.int64)
    random_values = np.full(length, np.nan, dtype=np.float64)
    random_rank = np.full(length, np.iinfo(np.int32).max, dtype=np.int64)

    priorities: dict[int, int] = {}
    if mode == "RANDOM_OWNER":
        for component in _overlap_components(view_indices):
            ranked = sorted(component, key=lambda k: (_stable_rank(seed, f"component:{component[0]}", k), k))
            priorities.update({view: rank for rank, view in enumerate(ranked)})

    for row, raw_idx in enumerate(view_indices):
        idx = int(raw_idx)
        start = idx * PIXEL_STEP
        end = start + PIXEL_WIDTH
        local = np.arange(PIXEL_WIDTH, dtype=np.int64)
        depth = 1 + np.minimum(local, PIXEL_WIDTH - 1 - local)
        accum[start:end] += values[row]
        multiplicity[start:end] += 1
        weighted[start:end] += values[row] * depth
        max_values[start:end] = np.maximum(max_values[start:end], values[row])
        min_values[start:end] = np.minimum(min_values[start:end], values[row])
        better = (depth > owner_depth[start:end]) | ((depth == owner_depth[start:end]) & (idx < owner_view[start:end]))
        owner_depth[start:end][better] = depth[better]
        owner_view[start:end][better] = idx
        if mode == "RANDOM_OWNER":
            rank = priorities[idx]
            choose = rank < random_rank[start:end]
            random_rank[start:end][choose] = rank
            random_values[start:end][choose] = values[row][choose]

    mask = multiplicity > 0
    if mode == "MEAN":
        out[mask] = accum[mask] / multiplicity[mask]
    elif mode == "OWNER":
        # The ownership array is reconstructed without write-order dependence.
        for row, raw_idx in enumerate(view_indices):
            idx = int(raw_idx)
            start = idx * PIXEL_STEP
            end = start + PIXEL_WIDTH
            local = np.arange(PIXEL_WIDTH, dtype=np.int64)
            depth = 1 + np.minimum(local, PIXEL_WIDTH - 1 - local)
            pick = (owner_view[start:end] == idx) & (owner_depth[start:end] == depth)
            target = out[start:end]
            target[pick] = values[row][pick]
    elif mode == "CENTER":
        denominator = _center_denominator(view_indices, length)
        out[mask] = weighted[mask] / denominator[mask]
    elif mode == "MAX":
        out[mask] = max_values[mask]
    elif mode == "MIN":
        out[mask] = min_values[mask]
    else:  # RANDOM_OWNER
        out[mask] = random_values[mask]
    return out, mask, multiplicity


def _center_denominator(view_indices: Sequence[int], length: int) -> np.ndarray:
    denominator = np.zeros(length, dtype=np.float64)
    local = np.arange(PIXEL_WIDTH, dtype=np.int64)
    depth = 1 + np.minimum(local, PIXEL_WIDTH - 1 - local)
    for raw_idx in view_indices:
        start = int(raw_idx) * PIXEL_STEP
        denominator[start : start + PIXEL_WIDTH] += depth
    return denominator


def align_global_to_time(
    global_values: Sequence[float],
    observed_pixels: Sequence[bool],
    n_windows: int,
    T: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Project global w240 pixels to time; interpolation needs both endpoints."""
    values = np.asarray(global_values, dtype=np.float64)
    observed = np.asarray(observed_pixels, dtype=bool)
    expected_length = PIXEL_STEP * (n_windows - 1) + PIXEL_WIDTH
    covered = TIME_WIDTH + (n_windows - 1) * TIME_STEP
    if n_windows < 1 or T < covered or values.shape != (expected_length,) or observed.shape != (expected_length,):
        raise RunBlocked("global pixel geometry does not match the frozen projection")
    if np.any(observed & ~np.isfinite(values)):
        raise RunBlocked("observed global pixel has a non-finite score")
    x = np.linspace(0, expected_length - 1, covered)
    lo = np.floor(x).astype(np.int64)
    hi = np.minimum(lo + 1, expected_length - 1)
    fraction = x - lo
    mask = observed[lo] & observed[hi]
    out = np.full(T, np.nan, dtype=np.float64)
    projected = values[lo] * (1.0 - fraction) + values[hi] * fraction
    out[:covered][mask] = projected[mask]
    return out, np.pad(mask, (0, T - covered), constant_values=False)


def shared_owner_affine(
    coarse: Sequence[float],
    owner_fine: Sequence[float],
    fine_by_arm: Mapping[str, Sequence[float]],
    common_mask: Sequence[bool],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Fit one ddof=0 owner-derived mapping and reuse it for every A arm."""
    coarse_values = _finite_vector(coarse, "coarse score")
    owner = np.asarray(owner_fine, dtype=np.float64)
    mask = np.asarray(common_mask, dtype=bool)
    if owner.shape != coarse_values.shape or mask.shape != coarse_values.shape or not mask.any():
        raise RunBlocked("OWNER affine inputs have incompatible or empty common support")
    if not np.isfinite(owner[mask]).all():
        raise RunBlocked("OWNER affine support contains a non-finite value")
    sd_fine = float(np.std(owner[mask], ddof=0))
    sd_coarse = float(np.std(coarse_values[mask], ddof=0))
    if sd_fine == 0.0:
        raise RunBlocked("OWNER affine reference has zero population standard deviation")
    scale = sd_coarse / sd_fine
    offset = float(np.mean(coarse_values[mask]) - scale * np.mean(owner[mask]))
    params = {"scale": float(scale), "offset": offset, "ddof": 0, "reference": "OWNER", "support_count": int(mask.sum())}
    mapped: dict[str, np.ndarray] = {}
    for arm, raw_values in fine_by_arm.items():
        values = np.asarray(raw_values, dtype=np.float64)
        if values.shape != coarse_values.shape or not np.isfinite(values[mask]).all():
            raise RunBlocked(f"{arm} affine input is invalid on common support")
        result = np.full(values.shape, np.nan, dtype=np.float64)
        result[mask] = scale * values[mask] + offset
        mapped[arm] = result
    return params, mapped


_NORMAL_Z = {
    0.5: 0.0,
    0.1: 1.2815515655446004,
    0.01: 2.3263478740408408,
    0.001: 3.0902323061678132,
}


def coarse_phase_threshold(coarse_phase: Sequence[float], alpha: float) -> float:
    values = _finite_vector(coarse_phase, "coarse phase")
    if alpha not in _NORMAL_Z:
        raise RunBlocked("alpha is outside the frozen normal-threshold set")
    return float(np.mean(values) + _NORMAL_Z[alpha] * np.std(values, ddof=0))


def ewma_adjust_true(values: Sequence[float], span: int) -> np.ndarray:
    """Pandas-compatible EWM(span=..., adjust=True), with no pandas dependency."""
    arr = _finite_vector(values, "EWMA input")
    if span < 1 or not len(arr):
        raise RunBlocked("EWMA requires a nonempty series and positive span")
    decay = 1.0 - 2.0 / (span + 1.0)
    numerator = float(arr[0])
    denominator = 1.0
    output = np.empty(len(arr), dtype=np.float64)
    output[0] = numerator
    for idx in range(1, len(arr)):
        numerator = float(arr[idx]) + decay * numerator
        denominator = 1.0 + decay * denominator
        output[idx] = numerator / denominator
    return output


def alerts_strict(scores: Sequence[float], threshold: float) -> np.ndarray:
    values = _finite_vector(scores, "alert score")
    if not math.isfinite(float(threshold)):
        raise RunBlocked("alert threshold must be finite")
    return values > float(threshold)


def intervals_from_mask(mask: Sequence[bool]) -> list[tuple[int, int]]:
    values = np.asarray(mask, dtype=bool)
    if values.ndim != 1:
        raise RunBlocked("alert mask must be one-dimensional")
    intervals: list[tuple[int, int]] = []
    starts = np.flatnonzero(values & ~np.r_[False, values[:-1]])
    ends = np.flatnonzero(values & ~np.r_[values[1:], False])
    intervals.extend((int(start), int(end)) for start, end in zip(starts, ends))
    return intervals


def signed_mechanism_gate(differences: Sequence[float | None]) -> str:
    """Interpret MEAN-OWNER fine-U raw AP; this is descriptive for n=5."""
    if len(differences) != len(SERIES) or any(value is None for value in differences):
        return "NOT_EVALUABLE"
    vals = np.asarray(differences, dtype=np.float64)
    if not np.isfinite(vals).all():
        return "NOT_EVALUABLE"
    non_ts5 = [value for series, value in zip(SERIES, vals) if series != "A3Benchmark-TS5"]
    if float(np.mean(vals)) >= 0.02 and int(np.count_nonzero(vals > 0)) >= 4 and float(np.mean(non_ts5)) > 0:
        return "H4_AVERAGING_HELPS"
    if float(np.mean(vals)) <= -0.02 and int(np.count_nonzero(vals < 0)) >= 4 and float(np.mean(non_ts5)) < 0:
        return "H4_AVERAGING_HARMS"
    return "H4_NO_ACTIONABLE_AGGREGATION_EFFECT_IN_THIS_PILOT"


def a_method_alerts_gate(candidate: Mapping[str, float], owner: Mapping[str, float]) -> bool:
    """Separate A method guard; never substitutes for the signed mechanism result."""
    required = ("post_ap", "event_f1", "fp", "event_coverage")
    if any(key not in candidate or key not in owner for key in required):
        return False
    try:
        if any(not math.isfinite(float(candidate[key])) or not math.isfinite(float(owner[key])) for key in required):
            return False
    except (TypeError, ValueError):
        return False
    return bool(
        candidate["post_ap"] >= owner["post_ap"] - 0.02
        and candidate["event_f1"] >= owner["event_f1"] - 0.02
        and candidate["fp"] <= max(1.2 * owner["fp"], owner["fp"] + 2)
        and candidate["event_coverage"] >= owner["event_coverage"] - 0.05
    )


def b_method_alerts_gate(candidate: Mapping[str, float], owner: Mapping[str, float]) -> None:
    """B quality is descriptive; the allocation comparison has no quality gate."""
    return None


def validate_authorization(
    auth: Mapping[str, Any],
    protocol_sha256: str,
    seal_sha256: str,
    current_head_sha: str,
) -> None:
    if auth.get("schema_version") != PROTOCOL_SCHEMA or auth.get("authorized") is not True:
        raise AuthorizationError("explicit H4 run authorization is absent or has the wrong schema")
    if not auth.get("authorization_id"):
        raise AuthorizationError("authorization_id is required")
    for name, value in (("protocol_sha256", auth.get("protocol_sha256")), ("seal_sha256", auth.get("seal_sha256"))):
        if not isinstance(value, str) or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise AuthorizationError(f"{name} must be a lowercase SHA-256 digest")
    if auth.get("protocol_sha256") != protocol_sha256 or auth.get("seal_sha256") != seal_sha256:
        raise AuthorizationError("protocol or seal bytes do not match the separate authorization")
    expected = auth.get("expected_git_head_sha")
    pushed = auth.get("remotely_pushed_commit_sha")
    if (
        not isinstance(expected, str)
        or len(expected) != 40
        or any(ch not in "0123456789abcdef" for ch in expected)
        or expected != pushed
        or expected != current_head_sha
    ):
        raise AuthorizationError("local, preregistered, and remotely pushed commit SHAs must match")
    if auth.get("remote_branch") != REMOTE_BRANCH:
        raise AuthorizationError("authorization names a branch outside the fixed research branch")
    if auth.get("series_ids") != list(SERIES):
        raise AuthorizationError("authorization must name the exact fixed five-series allowlist")


def create_one_run_marker(
    run_root: pathlib.Path | str,
    out: pathlib.Path | str,
    authorization_id: str,
    head_sha: str,
) -> pathlib.Path:
    """Claim the fixed private run root once, then create one fresh output dir."""
    root = pathlib.Path(run_root)
    output = pathlib.Path(out)
    marker = root / RUN_CLAIM_NAME
    if not root.is_dir():
        raise RunBlocked("fixed run root is unavailable")
    if not output.parent.is_dir():
        raise RunBlocked("output parent must already exist")
    if output.exists() or output.is_symlink():
        raise RunBlocked("output path already exists; it cannot be reused")
    record = {
        "status": "RUN_STARTED",
        "authorization_id": authorization_id,
        "git_head_sha": head_sha,
        "output_path": str(output),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "retry_allowed": False,
    }
    try:
        fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise RunBlocked("the fixed run-root one-run claim already exists") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        # O_EXCL consumed the claim.  It is deliberately never removed.
        raise
    try:
        output.mkdir()
    except Exception as exc:
        record["status"] = "CLAIMED_OUTPUT_CREATION_FAILED"
        record["error"] = f"{type(exc).__name__}: {exc}"
        marker.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        raise RunBlocked("one-run claim was consumed but the output directory could not be created") from exc
    return marker


def update_run_marker(marker_path: pathlib.Path, updates: Mapping[str, Any]) -> None:
    payload = json.loads(marker_path.read_text(encoding="utf-8"))
    payload.update(dict(updates))
    marker_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pathlib.Path):
        return str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def write_json(path: pathlib.Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default, allow_nan=False) + "\n", encoding="utf-8")


def selftest_summary() -> dict[str, Any]:
    """Run a compact geometry-only check; no private inputs, labels, or scores."""
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    if fixture.get("schema_version") != "o1-h4-mock-geometry-v1" or any(
        fixture.get(key) is not None for key in ("labels", "anomaly_intervals", "dataset")
    ):
        raise RunBlocked("mock fixture must remain geometry-only and label-free")
    overlap = next(item for item in fixture["fixtures"] if item["name"] == "two_view_overlap")
    maps = np.stack([np.full(PIXEL_WIDTH, value) for value in overlap["map_values_by_view"]])
    mean, _, multiplicity = merge_pixel_maps(maps, overlap["view_indices"], overlap["n_windows"], "MEAN")
    owner, _, _ = merge_pixel_maps(maps, overlap["view_indices"], overlap["n_windows"], "OWNER")
    projection = next(item for item in fixture["fixtures"] if item["name"] == "interpolation_missing_endpoint")
    observed = np.zeros(projection["global_pixel_length"], dtype=bool)
    observed[: projection["observed_prefix_length"]] = True
    observed[projection["missing_pixel_indices"]] = False
    _, aligned_mask = align_global_to_time(
        np.arange(projection["global_pixel_length"], dtype=np.float64),
        observed,
        n_windows=projection["n_windows"],
        T=projection["T"],
    )
    geometry = coverage_geometry({"P5": [0, 1]}, 5)["P5"]
    return {
        "status": "MOCK_GEOMETRY_ONLY",
        "labels_read": 0,
        "new_encodes": 0,
        "overlap_mean_owner_distinct": bool(mean[90] != owner[90]),
        "interpolation_missing_endpoint_rejected": bool(not aligned_mask[1]),
        "overlap_multiplicity_two_pixels": int(np.count_nonzero(multiplicity >= 2)),
        "p5_union_pixels_in_two_view_fixture": geometry["unique_pixels"],
        "one_run_authorization_required": True,
        "geometry_fixtures_loaded": len(fixture["fixtures"]),
        "quality_metrics": "NOT_COMPUTED",
    }


def _load_module(path: pathlib.Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RunBlocked(f"cannot load required source module: {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_pinned_fc() -> Any:
    """Load only the pinned FC module; its top-level imports are CPU-safe."""
    try:
        actual_hash = _sha256_bytes(FC_PATH.read_bytes())
    except OSError as exc:
        raise RunBlocked(f"cannot read pinned FC source ({type(exc).__name__})") from exc
    if actual_hash != FC_SHA256:
        raise RunBlocked("FC source SHA-256 differs from the fixed G2-FC harness")
    return _load_module(FC_PATH, "h4_pinned_g2_fc_harness")


def _run_git(project_root: pathlib.Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(project_root), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except Exception as exc:
        raise AuthorizationError(f"Git seal check failed: {type(exc).__name__}") from exc
    return completed.stdout.strip()


def verify_committed_seal(auth_path: pathlib.Path) -> tuple[dict[str, Any], str, str, str]:
    """Verify the owner grant, repo bytes, clean committed state, and pushed head.

    This function only reads the project checkout and authorization file.  It
    runs before inspecting `out`, the fixed private run root, labels, or caches.
    """
    try:
        auth = json.loads(auth_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AuthorizationError("separate authorization JSON is missing or unreadable") from exc
    if not PROTOCOL_PATH.is_file() or not SEAL_PATH.is_file():
        raise AuthorizationError("frozen H4 protocol or seal file is missing")
    protocol_bytes = PROTOCOL_PATH.read_bytes()
    seal_bytes = SEAL_PATH.read_bytes()
    protocol_sha = _sha256_bytes(protocol_bytes)
    seal_sha = _sha256_bytes(seal_bytes)
    try:
        seal = json.loads(seal_bytes)
    except Exception as exc:
        raise AuthorizationError("seal file is not valid JSON") from exc
    if seal.get("schema_version") != SEAL_SCHEMA:
        raise AuthorizationError("seal file has an unsupported schema")
    if set(seal.get("files", {})) != REQUIRED_SEAL_FILES:
        raise AuthorizationError("seal manifest does not bind the complete fixed source set")
    current_head = _run_git(PROJECT_ROOT, "rev-parse", "HEAD")
    validate_authorization(auth, protocol_sha, seal_sha, current_head)
    branch = _run_git(PROJECT_ROOT, "branch", "--show-current")
    if branch != REMOTE_BRANCH:
        raise AuthorizationError("checkout is not on the frozen H4 research branch")
    if _run_git(PROJECT_ROOT, "status", "--porcelain", "--untracked-files=no"):
        raise AuthorizationError("tracked worktree must be clean at the sealed commit")
    for relative, expected in seal["files"].items():
        path = PROJECT_ROOT / relative
        try:
            current_bytes = path.read_bytes()
            committed_bytes = subprocess.run(
                ["git", "-C", str(PROJECT_ROOT), "show", f"HEAD:{relative}"],
                check=True,
                capture_output=True,
                timeout=15,
            ).stdout
        except Exception as exc:
            raise AuthorizationError(f"sealed source is absent from committed HEAD: {relative}") from exc
        if current_bytes != committed_bytes or _sha256_bytes(current_bytes) != expected:
            raise AuthorizationError(f"working bytes differ from the sealed commit: {relative}")
    if _sha256_bytes(P0_PATH.read_bytes()) != P0_SHA256:
        raise AuthorizationError("P0 scoring harness hash mismatch")
    if _sha256_bytes(FC_PATH.read_bytes()) != FC_SHA256:
        raise AuthorizationError("FC candidate-source hash mismatch")
    remote_sha = _run_remote_head()
    if remote_sha != current_head:
        raise AuthorizationError("remote branch head differs from the local committed head")
    if seal.get("expected_upstream_ref") != UPSTREAM_REF:
        raise AuthorizationError("sealed upstream ref is not the pinned paper-era source")
    if seal.get("expected_cache_sha256", {}) == {}:
        raise AuthorizationError("seal lacks the five expected cache hashes")
    return auth, current_head, protocol_sha, seal_sha


def _run_remote_head() -> str:
    try:
        completed = subprocess.run(
            ["git", "ls-remote", REMOTE_URL, REMOTE_REF],
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except Exception as exc:
        raise AuthorizationError("cannot verify the pushed research branch head") from exc
    rows = [line.split() for line in completed.stdout.splitlines() if line.strip()]
    if len(rows) != 1 or len(rows[0]) < 2 or rows[0][1] != REMOTE_REF:
        raise AuthorizationError("canonical remote branch did not return exactly one ref")
    return rows[0][0]


def _check_fixed_upstream(upstream_root: pathlib.Path) -> str:
    try:
        revision = subprocess.run(
            ["git", "-C", str(upstream_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip()
        blob = subprocess.run(
            ["git", "-C", str(upstream_root), "rev-parse", f"{revision}:src/models/model_utils.py"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(upstream_root), "diff", "--quiet", "HEAD", "--", "src/models/model_utils.py", "src/models/clip_vision.py", "src/evaluation/evaluation_utils.py"],
            timeout=15,
        ).returncode
    except Exception as exc:
        raise RunBlocked("upstream source checkout is unavailable") from exc
    if revision != UPSTREAM_FULL_SHA or blob != UPSTREAM_MODEL_UTILS_BLOB or dirty != 0:
        raise RunBlocked("upstream scoring/alignment source is not the pinned clean revision")
    return revision


def _git_blob_sha1(path: pathlib.Path) -> str:
    content = path.read_bytes()
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content).hexdigest()


def _check_fixed_orion(source_root: pathlib.Path) -> dict[str, str]:
    orion_root = source_root / "orion_eval"
    try:
        common = orion_root / "orion" / "evaluation" / "common.py"
        contextual = orion_root / "orion" / "evaluation" / "contextual.py"
        package_inits = (orion_root / "orion" / "__init__.py", orion_root / "orion" / "evaluation" / "__init__.py")
        common_sha = _git_blob_sha1(common)
        contextual_sha = _git_blob_sha1(contextual)
        for init_file in package_inits:
            if not init_file.is_file() or init_file.read_bytes() != b"":
                raise RunBlocked("Orion package initializer must be the pinned empty file")
    except Exception as exc:
        raise RunBlocked("pinned Orion evaluator sources are unavailable") from exc
    if common_sha != ORION_COMMON_BLOB or contextual_sha != ORION_CONTEXTUAL_BLOB:
        raise RunBlocked("Orion evaluator provenance differs from the frozen public implementation")
    return {
        "source_ref_not_repo_HEAD": ORION_REF,
        "common_blob": common_sha,
        "contextual_blob": contextual_sha,
        "empty_package_inits_verified": True,
    }


def _sha256_file(path: pathlib.Path, deadline: float) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
            _check_deadline(deadline)
    return digest.hexdigest()


def _check_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise RunBlocked("fixed 900-second CPU wall cap exceeded; no retry")


def _wall_cap_handler(signum: int, frame: Any) -> None:
    raise RunBlocked("fixed 900-second CPU wall cap interrupted the run; no retry")


def _peak_memory_bytes() -> int | None:
    try:
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        return None
    return peak if sys.platform == "darwin" else peak * 1024


def _package_versions() -> dict[str, str | None]:
    from importlib import metadata

    packages = {"numpy": "numpy", "torch": "torch", "pandas": "pandas", "scikit-learn": "scikit-learn"}
    versions: dict[str, str | None] = {"python": sys.version.split()[0]}
    for label, package in packages.items():
        try:
            versions[label] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[label] = None
    return versions


def _inventory_rows() -> dict[str, dict[str, Any]]:
    payload = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
    rows = {row.get("series"): row for row in payload.get("p0", [])}
    if set(SERIES) - rows.keys():
        raise RunBlocked("H3 inventory lacks one or more fixed series")
    return {series: rows[series] for series in SERIES}


def _load_cpu_scoring(upstream_root: pathlib.Path) -> tuple[Any, Any, Any, pathlib.Path]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(CPU_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(CPU_THREADS)
    os.environ["OPENBLAS_NUM_THREADS"] = str(CPU_THREADS)
    os.environ["NUMEXPR_NUM_THREADS"] = str(CPU_THREADS)
    source = upstream_root / "src"
    if not source.is_dir():
        raise RunBlocked("pinned upstream src directory is unavailable")
    sys.path.insert(0, str(source))
    os.chdir(source)
    import torch
    import models.model_utils as model_utils

    torch.set_num_threads(CPU_THREADS)
    try:
        torch.set_num_interop_threads(CPU_THREADS)
    except RuntimeError:
        pass
    eval_path = source / "evaluation" / "evaluation_utils.py"
    evaluation = _load_module(eval_path, "h4_pinned_evaluation_utils")
    return torch, model_utils, evaluation, source


def _validate_all_cache_tensors(
    records: Mapping[str, Mapping[str, Any]],
    torch: Any,
    model_utils: Any,
    deadline: float,
    cache_root: pathlib.Path = CACHE_ROOT,
    on_record: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate all five exact token/mask payloads before calling P0 scoring."""
    mask_helper = model_utils.patch_scale(image_size=(240, 240))
    expected_lm = mask_helper.make_mask(kernel_size=48, patch_size=16, stride_size=16).squeeze(0)
    expected_mm = mask_helper.make_mask(kernel_size=32, patch_size=16, stride_size=16).squeeze(0)
    if tuple(expected_lm.shape) != (9, 169) or tuple(expected_mm.shape) != (4, 196):
        raise RunBlocked("pinned patch-scale geometry did not produce the frozen lm/mm mask shapes")
    expected_masks = {"lm": expected_lm, "mm": expected_mm}
    expected_keys = {"large", "mid", "patch"}
    validated: dict[str, dict[str, Any]] = {}
    for series in SERIES:
        _check_deadline(deadline)
        record = records[series]
        cache_path = cache_root / f"{series}.pt"
        try:
            payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise RunBlocked(f"{series}: safe CPU cache load failed ({type(exc).__name__})") from exc
        if set(payload) != {"cache", "lm", "mm"} or set(payload["cache"]) != expected_keys:
            raise RunBlocked(f"{series}: token cache keys differ from the frozen P0 contract")
        for key in ("large", "mid", "patch"):
            tensor = payload["cache"][key]
            metadata = record["cache_metadata"]["tensors"][key]
            expected_shape = tuple(metadata["shape"])
            if not torch.is_tensor(tensor) or tuple(tensor.shape) != expected_shape or tensor.dtype != torch.float32:
                raise RunBlocked(f"{series}: {key} tensor shape/dtype differs from H3 inventory")
            if not bool(torch.isfinite(tensor).all().item()):
                raise RunBlocked(f"{series}: {key} token tensor contains non-finite values")
        for key in ("lm", "mm"):
            tensor = payload[key]
            expected = expected_masks[key]
            if (
                not torch.is_tensor(tensor)
                or tuple(tensor.shape) != tuple(expected.shape)
                or tensor.dtype != expected.dtype
                or not torch.equal(tensor, expected)
                or not bool(torch.isfinite(tensor).all().item())
            ):
                raise RunBlocked(f"{series}: {key} mask shape/dtype/value differs from pinned geometry")
        validated[series] = {
            "cache_keys": sorted(expected_keys),
            "large_shape": list(payload["cache"]["large"].shape),
            "mid_shape": list(payload["cache"]["mid"].shape),
            "patch_shape": list(payload["cache"]["patch"].shape),
            "large_dtype": str(payload["cache"]["large"].dtype),
            "mid_dtype": str(payload["cache"]["mid"].dtype),
            "patch_dtype": str(payload["cache"]["patch"].dtype),
            "lm_shape": list(payload["lm"].shape),
            "mm_shape": list(payload["mm"].shape),
            "lm_dtype": str(payload["lm"].dtype),
            "mm_dtype": str(payload["mm"].dtype),
            "all_finite": True,
            "mask_matches_pinned_geometry": True,
        }
        if on_record is not None:
            on_record(series, validated[series])
        del payload
    if set(validated) != SERIES_SET:
        raise RunBlocked("all-five cache shape/type/finite-value preflight did not complete")
    return validated


def _coarse_path(series: str, upstream_root: pathlib.Path = UPSTREAM_ROOT) -> pathlib.Path:
    return upstream_root / "results" / "YAHOOA3" / series / f"{series}_agg.npy"


def _load_all_preflight(
    deadline: float,
    seal: Mapping[str, Any],
    cache_root: pathlib.Path = CACHE_ROOT,
    upstream_root: pathlib.Path = UPSTREAM_ROOT,
    on_record: Any | None = None,
) -> dict[str, dict[str, Any]]:
    inventory = _inventory_rows()
    expected_cache = seal.get("expected_cache_sha256", {})
    if set(expected_cache) != SERIES_SET:
        raise RunBlocked("sealed cache-hash map must contain exactly the fixed five series")
    if any(expected_cache[series] != inventory[series]["cache"].get("sha256") for series in SERIES):
        raise RunBlocked("seal cache hashes do not match the committed H3 inventory")
    fc_module = _load_pinned_fc()
    checked: dict[str, dict[str, Any]] = {}
    for series in SERIES:
        _check_deadline(deadline)
        row = inventory[series]
        cache_path = cache_root / f"{series}.pt"
        expected = expected_cache[series]
        expected_bytes = int(row["cache"]["bytes"])
        if not cache_path.is_file() or cache_path.stat().st_size != expected_bytes:
            raise RunBlocked(f"{series}: cache file missing or byte count differs from H3")
        cache_bytes = int(cache_path.stat().st_size)
        actual_hash = _sha256_file(cache_path, deadline)
        if actual_hash != expected:
            raise RunBlocked(f"{series}: cache SHA-256 differs from H3 inventory")
        coarse_path = _coarse_path(series, upstream_root)
        if not coarse_path.is_file():
            raise RunBlocked(f"{series}: required coarse score file is missing")
        coarse_hash = _sha256_file(coarse_path, deadline)
        coarse = np.asarray(np.load(coarse_path, mmap_mode="r"), dtype=np.float64)
        if coarse.ndim != 1 or not np.isfinite(coarse).all():
            raise RunBlocked(f"{series}: coarse score must be one-dimensional and finite")
        if len(coarse) != 1680:
            raise RunBlocked(f"{series}: fixed A3 score length must be exactly 1680")
        n_windows = WINDOW_COUNT
        if (len(coarse) - TIME_WIDTH) // TIME_STEP + 1 != n_windows:
            raise RunBlocked(f"{series}: coarse length does not imply the cached 237-window grid")
        nA = (len(coarse) - PIXEL_WIDTH) // PIXEL_STEP + 1
        checked[series] = {
            "coarse": coarse.copy(),
            "T": int(len(coarse)),
            "nA": int(nA),
            "nB": int(n_windows),
            "coarse_sha256_observed": coarse_hash,
            "coarse_bytes_observed": int(coarse_path.stat().st_size),
            "coarse_sha256_historical": "UNAVAILABLE_IN_H3_INVENTORY",
            "cache_sha256_verified": actual_hash,
            "cache_bytes_verified": cache_bytes,
            "cache_metadata": row,
        }

    # Complete all five source selector checks before constructing any M12 pool.
    for series in SERIES:
        _check_deadline(deadline)
        record = checked[series]
        candidates, maxima = fc_candidate_source_parity(fc_module, record["coarse"], record["nB"])
        anchors = sorted(candidates, key=lambda k: (-float(maxima[k]), k))[:ANCHORS]
        views = _view_sets_from_selection(candidates, anchors, record["nB"], series)
        record.update({"views": views, "S10_candidates": candidates, "P5_anchors": anchors})

    # B common M12 is mandatory for all five series; no partial A-only scoring.
    for series in SERIES:
        _check_deadline(deadline)
        record = checked[series]
        n_windows = record["nB"]
        views = record["views"]
        a_memory = memory_positions(n_windows, {"P5": views["P5"]}, series)
        b_memory = memory_positions(n_windows, views, series)
        nA = record["nA"]
        costs = deployment_cost(nA, MEMORY_COUNT, {key: len(views[key]) for key in VIEW_CONFIGS})
        failed_costs = [name for name, value in costs.items() if not value["within_2x"]]
        if failed_costs:
            raise RunBlocked(f"{series}: 2x encode budget exceeded for {','.join(failed_costs)}")
        record.update({
            "A_M12": a_memory,
            "B_common_M12": b_memory,
            "geometry": coverage_geometry(views, n_windows),
            "deployment_cost": costs,
        })
        if on_record is not None:
            on_record(series, _preflight_record_summary(record))
    return checked


def _preflight_record_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "T": record["T"],
        "nA": record["nA"],
        "nB": record["nB"],
        "views": record["views"],
        "S10_candidates": record["S10_candidates"],
        "P5_anchors": record["P5_anchors"],
        "A_M12_positions": record["A_M12"],
        "B_common_M12_positions": record["B_common_M12"],
        "memory_equal_A_B": record["A_M12"] == record["B_common_M12"],
        "geometry": record["geometry"],
        "deployment_cost": record["deployment_cost"],
        "cache_sha256_verified": record["cache_sha256_verified"],
        "cache_bytes_verified": record["cache_bytes_verified"],
        "coarse_sha256_observed": record["coarse_sha256_observed"],
        "coarse_bytes_observed": record["coarse_bytes_observed"],
        "coarse_sha256_historical": "UNAVAILABLE_IN_H3_INVENTORY",
    }


def _parity_check(
    p0: Any,
    vectors: np.ndarray,
    views: Sequence[int],
    n_windows: int,
    T: int,
    mode_values: np.ndarray,
    mode_mask: np.ndarray,
) -> dict[str, Any]:
    expected = p0.local_stitch_align(vectors, views, n_windows, T, None)
    expected_mask = np.isfinite(expected)
    if not np.array_equal(mode_mask, expected_mask):
        raise RunBlocked("MEAN projection mask differs from P0.local_stitch_align")
    if not mode_mask.any():
        raise RunBlocked("MEAN projection has zero coverage")
    delta = float(np.max(np.abs(mode_values[mode_mask] - expected[expected_mask])))
    if not math.isfinite(delta) or delta > PARITY_TOLERANCE:
        raise RunBlocked(f"MEAN projection parity exceeds 1e-6 (max_abs={delta})")
    return {"max_abs": delta, "mask_exact": True, "pass": True}


def _score_vector_maps(
    p0: Any,
    cache_blob: Mapping[str, Any],
    memory: Sequence[int],
    views: Sequence[int],
    torch: Any,
    model_utils: Any,
    series: str,
) -> np.ndarray:
    try:
        maps = p0.score_windows(
            cache_blob["cache"],
            cache_blob["lm"],
            cache_blob["mm"],
            list(memory),
            list(views),
            torch,
            model_utils,
            cls=series,
        )
        vectors = p0.window_vectors(maps, model_utils)
    except Exception as exc:
        raise RunBlocked(f"{series}: P0 CPU score_windows failed ({type(exc).__name__})") from exc
    vectors = np.asarray(vectors, dtype=np.float64)
    if vectors.shape != (len(views), PIXEL_WIDTH) or not np.isfinite(vectors).all():
        raise RunBlocked(f"{series}: P0 per-window score vectors have invalid shape or non-finite values")
    return vectors


def _mask_digest(mask: np.ndarray) -> str:
    packed = np.packbits(np.asarray(mask, dtype=bool), bitorder="little").tobytes()
    return _sha256_bytes(packed)


def _time_mask_summary(mask: np.ndarray) -> dict[str, Any]:
    values = np.asarray(mask, dtype=bool)
    return {
        "length": int(len(values)),
        "observed_points": int(values.sum()),
        "observed_share": float(values.mean()) if len(values) else 0.0,
        "mask_sha256_packed_little_bit_order": _mask_digest(values),
    }


def _pixel_multiplicity_summary(multiplicity: np.ndarray) -> dict[str, Any]:
    values = np.asarray(multiplicity, dtype=np.int64)
    observed = values > 0
    hist = {
        str(level): int(np.count_nonzero(values == level))
        for level in sorted(set(int(x) for x in values if x > 0))
    }
    union_count = int(observed.sum())
    multi_count = int(np.count_nonzero(values >= 2))
    return {
        "pixel_union_count": union_count,
        "pixel_multiplicity_histogram": hist,
        "pixels_with_two_or_more_views": multi_count,
        "pixels_with_two_or_more_views_share_of_union": float(multi_count / union_count) if union_count else 0.0,
    }


def _actual_coverage_summary(
    p5_mask: np.ndarray,
    p5_multiplicity: np.ndarray,
    b_scores: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    config_masks = {name: np.asarray(record["mask"], dtype=bool) for name, record in b_scores.items()}
    config_multiplicity = {
        name: _pixel_multiplicity_summary(np.asarray(record["pixel_multiplicity"]))
        for name, record in b_scores.items()
    }
    actual_masks = {"A_P5": _time_mask_summary(p5_mask), **{name: _time_mask_summary(mask) for name, mask in config_masks.items()}}
    p5 = config_masks["P5"]
    s10 = config_masks["S10"]
    intersection = p5 & s10
    union = p5 | s10
    dropped = s10 & ~p5
    gained = p5 & ~s10
    return {
        "A_P5_pixel_multiplicity": _pixel_multiplicity_summary(p5_multiplicity),
        "B_pixel_multiplicity": config_multiplicity,
        "time_masks": actual_masks,
        "P5_S10_time_intersection": _time_mask_summary(intersection),
        "P5_S10_time_union": _time_mask_summary(union),
        "S10_to_P5_dropped_time_mask": _time_mask_summary(dropped),
        "S10_to_P5_new_time_mask": _time_mask_summary(gained),
    }


def _score_all_series(
    records: dict[str, dict[str, Any]],
    deadline: float,
    output: pathlib.Path,
    runtime: tuple[Any, Any, Any, pathlib.Path],
    cache_root: pathlib.Path,
    cache_validation: Mapping[str, Mapping[str, Any]],
    on_record: Any | None = None,
) -> dict[str, dict[str, Any]]:
    torch, model_utils, evaluation, source = runtime
    p0 = _load_module(P0_PATH, "h4_pinned_p0_harness")
    scored: dict[str, dict[str, Any]] = {}
    for series in SERIES:
        _check_deadline(deadline)
        record = records[series]
        cache_path = cache_root / f"{series}.pt"
        try:
            cache_blob = torch.load(cache_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            raise RunBlocked(f"{series}: validated cache could not be reloaded safely ({type(exc).__name__})") from exc
        a_vectors = _score_vector_maps(p0, cache_blob, record["A_M12"], record["views"]["P5"], torch, model_utils, series)
        a_modes: dict[str, np.ndarray] = {}
        common_mask: np.ndarray | None = None
        a_pixel_multiplicity: np.ndarray | None = None
        parity: dict[str, Any] = {}
        for mode in MERGE_ARMS:
            global_values, global_mask, multiplicity = merge_pixel_maps(a_vectors, record["views"]["P5"], record["nB"], mode)
            if a_pixel_multiplicity is None:
                a_pixel_multiplicity = multiplicity
            aligned, mask = align_global_to_time(global_values, global_mask, record["nB"], record["T"])
            if common_mask is None:
                common_mask = mask
            elif not np.array_equal(common_mask, mask):
                raise RunBlocked(f"{series}: A merge arms do not share an identical time mask")
            a_modes[mode] = aligned
            if mode == "MEAN":
                parity["A_P5_MEAN"] = _parity_check(p0, a_vectors, record["views"]["P5"], record["nB"], record["T"], aligned, mask)
        assert common_mask is not None
        if not common_mask.any():
            raise RunBlocked(f"{series}: A common support is empty")
        affine, affine_maps = shared_owner_affine(record["coarse"], a_modes["OWNER"], a_modes, common_mask)
        a_fusions: dict[str, np.ndarray] = {}
        for mode in MERGE_ARMS:
            fused = record["coarse"].copy()
            fused[common_mask] = affine_maps[mode][common_mask]
            a_fusions[mode] = fused

        b_scores: dict[str, dict[str, Any]] = {}
        for config in VIEW_CONFIGS:
            _check_deadline(deadline)
            views = record["views"][config]
            vectors = _score_vector_maps(p0, cache_blob, record["B_common_M12"], views, torch, model_utils, series)
            global_values, global_mask, multiplicity = merge_pixel_maps(vectors, views, record["nB"], "MEAN")
            aligned, mask = align_global_to_time(global_values, global_mask, record["nB"], record["T"])
            parity[f"B_{config}_MEAN"] = _parity_check(p0, vectors, views, record["nB"], record["T"], aligned, mask)
            fused = record["coarse"].copy()
            fused[mask] = aligned[mask]  # B identity fusion; descriptive quality only.
            b_scores[config] = {
                "fine": aligned,
                "mask": mask,
                "fused": fused,
                "vectors": vectors,
                "pixel_multiplicity": multiplicity,
            }
        scored[series] = {
            "coarse": record["coarse"],
            "T": record["T"],
            "views": record["views"],
            "A_M12": record["A_M12"],
            "B_common_M12": record["B_common_M12"],
            "A_mask": common_mask,
            "A_pixel_multiplicity": a_pixel_multiplicity,
            "A_fine": a_modes,
            "A_fused": a_fusions,
            "A_affine": affine,
            "B": b_scores,
            "parity": parity,
            "deployment_cost": record["deployment_cost"],
            "geometry": record["geometry"],
            "actual_coverage": _actual_coverage_summary(common_mask, a_pixel_multiplicity, b_scores),
            "cache_tensor_validation": cache_validation[series],
            "nA": record["nA"],
            "nB": record["nB"],
            "coarse_sha256_observed": record["coarse_sha256_observed"],
            "coarse_bytes_observed": record["coarse_bytes_observed"],
            "coarse_sha256_historical": record["coarse_sha256_historical"],
            "cache_sha256_verified": record["cache_sha256_verified"],
            "cache_bytes_verified": record["cache_bytes_verified"],
        }
        if on_record is not None:
            on_record(series, {
                "parity": parity,
                "A_affine": affine,
                "actual_coverage": scored[series]["actual_coverage"],
                "all_arms_finite": True,
            })
        # The cache leaves scope after one series; no token or map array is written.
        del cache_blob
        write_json(output / "no_label_preflight.json", _preflight_summary(scored, records))
    if set(scored) != SERIES_SET:
        raise RunBlocked("all-five score preflight did not complete")
    return scored


def _preflight_summary(
    scored: Mapping[str, Mapping[str, Any]], records: Mapping[str, Mapping[str, Any]]
) -> dict[str, Any]:
    return {
        "status": "NO_LABEL_SCORE_PREFLIGHT_PASS" if set(scored) == SERIES_SET else "IN_PROGRESS",
        "series_complete": list(scored),
        "all_five_complete": set(scored) == SERIES_SET,
        "labels_read": 0,
        "new_encodes": 0,
        "series": {
            series: {
                # Selector metadata is owned by the source/preflight record;
                # the score record intentionally carries only scoring outputs.
                "T": int(rec["T"]),
                "nA": int(rec["nA"]),
                "nB": int(rec["nB"]),
                "views": rec["views"],
                "S10_candidates": rec["S10_candidates"],
                "P5_anchors": rec["P5_anchors"],
                "A_M12_positions": rec["A_M12"],
                "B_common_M12_positions": rec["B_common_M12"],
                "memory_equal_A_B": rec["A_M12"] == rec["B_common_M12"],
                "geometry": rec["geometry"],
                "deployment_cost": rec["deployment_cost"],
                "parity": scored[series]["parity"],
                "cache_tensor_validation": scored[series]["cache_tensor_validation"],
                "actual_masks_and_multiplicity": scored[series]["actual_coverage"],
                "coarse_derived_thresholds": {
                    "raw": {
                        f"{alpha:g}": coarse_phase_threshold(scored[series]["coarse"], alpha)
                        for alpha in EWMA_ALPHAS
                    },
                    "ewma": {
                        f"{alpha:g}": coarse_phase_threshold(
                            ewma_adjust_true(scored[series]["coarse"], max(1, math.floor(0.01 * rec["T"]))), alpha
                        )
                        for alpha in EWMA_ALPHAS
                    },
                },
                "cache_sha256_verified": scored[series]["cache_sha256_verified"],
                "cache_bytes_verified": scored[series]["cache_bytes_verified"],
                "coarse_sha256_observed": scored[series]["coarse_sha256_observed"],
                "coarse_bytes_observed": scored[series]["coarse_bytes_observed"],
                "coarse_sha256_historical": "UNAVAILABLE_IN_H3_INVENTORY",
            }
            for series in scored
            for rec in (records[series],)
        },
    }


def _load_five_labels(
    data_root: pathlib.Path,
    expected_lengths: Mapping[str, int] | None = None,
    on_label_access: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Read labels only after every series passed geometry/pool/score parity."""
    import pandas as pd

    # Validate all five non-label timestamp geometries before reading any event entry.
    timestamps_by_series: dict[str, list[Any]] = {}
    source_hashes: dict[str, str] = {}
    for series in SERIES:
        series_path = data_root / f"{series}.csv"
        frame = pd.read_csv(series_path, usecols=["timestamp"])
        timestamps = frame["timestamp"].tolist()
        if expected_lengths is not None and len(timestamps) != expected_lengths[series]:
            raise RunBlocked(f"{series}: timestamp geometry differs from all-series score preflight")
        try:
            if any(later <= earlier for earlier, later in zip(timestamps, timestamps[1:])):
                raise RunBlocked(f"{series}: timestamps are not strictly increasing")
        except TypeError as exc:
            raise RunBlocked(f"{series}: timestamp order cannot be validated") from exc
        timestamps_by_series[series] = timestamps
        source_hashes[series] = _sha256_bytes(series_path.read_bytes())

    anomaly_path = data_root / "anomalies.csv"
    selected_events: dict[str, Any] = {}
    selected_event_hashes: dict[str, str] = {}
    with anomaly_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            signal = row.get("signal")
            if signal in SERIES_SET:
                if signal in selected_events:
                    raise RunBlocked(f"duplicate anomaly-label record for {signal}")
                event_text = row["events"]
                if on_label_access is not None:
                    on_label_access(signal)
                selected_event_hashes[signal] = _sha256_bytes(event_text.encode("utf-8"))
                selected_events[signal] = ast.literal_eval(event_text)
    if set(selected_events) != SERIES_SET:
        raise RunBlocked("label table does not contain exactly the five required A3 series")
    result: dict[str, dict[str, Any]] = {}
    for series in SERIES:
        series_path = data_root / f"{series}.csv"
        timestamps = timestamps_by_series[series]
        T = len(timestamps)
        labels = np.zeros(T, dtype=bool)
        intervals: list[tuple[int, int]] = []
        for start, end in selected_events[series]:
            a = int(np.searchsorted(timestamps, start, side="left"))
            b = int(np.searchsorted(timestamps, end, side="right") - 1)
            if a < 0 or b < a or b >= T:
                raise RunBlocked(f"{series}: anomaly interval is outside the series index")
            labels[a : b + 1] = True
            intervals.append((a, b))
        result[series] = {
            "labels": labels,
            "intervals": intervals,
            "T": T,
            "series_source_sha256": source_hashes[series],
            "selected_event_text_sha256": selected_event_hashes[series],
        }
    return result


def _average_precision(scores: np.ndarray, labels: np.ndarray) -> float | None:
    if not np.any(labels):
        return None
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(labels, scores))


def _event_overlap_metrics(
    detections: Sequence[tuple[int, int]],
    truth: Sequence[tuple[int, int]],
    labels: np.ndarray,
) -> dict[str, Any]:
    detected_events = 0
    interval_coverages: list[float] = []
    for start, end in truth:
        covered = sum(max(0, min(end, b) - max(start, a) + 1) for a, b in detections)
        detected_events += int(covered > 0)
        interval_coverages.append(float(covered / (end - start + 1)))
    total_events = len(truth)
    event_share = float(detected_events / total_events) if total_events else None
    total_points = int(labels.sum())
    alert_mask = np.zeros(len(labels), dtype=bool)
    for start, end in detections:
        alert_mask[start : end + 1] = True
    covered_event_points = int(np.count_nonzero(labels & alert_mask))
    return {
        "predicted_interval_count": int(len(detections)),
        "detected_event_count": int(detected_events),
        "event_count": int(total_events),
        "event_detection_coverage": event_share,
        "event_interval_coverage": _mean_or_none(interval_coverages),
        "event_point_alert_count": int(covered_event_points),
        "event_point_count": total_points,
        "event_point_alert_share": float(covered_event_points / total_points) if total_points else None,
    }


def _evaluate_series_arm(
    scores: np.ndarray,
    coarse: np.ndarray,
    labels: np.ndarray,
    truth: Sequence[tuple[int, int]],
    evaluation: Any,
    orion_context: Any,
    observed_mask: np.ndarray | None = None,
    fine_values: np.ndarray | None = None,
) -> dict[str, Any]:
    T = len(scores)
    if any(len(values) != T for values in (coarse, labels)) or not np.isfinite(scores).all():
        raise RunBlocked("evaluation vectors have invalid length or non-finite values")
    smoothed = ewma_adjust_true(scores, max(1, math.floor(0.01 * T)))
    coarse_smoothed = ewma_adjust_true(coarse, max(1, math.floor(0.01 * T)))
    result: dict[str, Any] = {
        "T": int(T),
        "raw_full_ap": _average_precision(scores, labels),
        "ewma_full_ap": _average_precision(smoothed, labels),
        "ewma": {"span": max(1, math.floor(0.01 * T)), "adjust": True},
    }
    if observed_mask is not None:
        mask = np.asarray(observed_mask, dtype=bool)
        if mask.shape != labels.shape:
            raise RunBlocked("observed mask length differs from the label sequence")
        positive_points = int(labels.sum())
        observed_positive_points = int(np.count_nonzero(labels & mask))
        event_shares = [float(mask[a : b + 1].mean()) for a, b in truth]
        result["observed_anomaly_point_coverage"] = (
            float(observed_positive_points / positive_points) if positive_points else None
        )
        result["observed_event_interval_share"] = (
            float(sum(share > 0 for share in event_shares) / len(event_shares)) if event_shares else None
        )
        result["mean_observed_fraction_per_event"] = _mean_or_none(event_shares)
        result["observed_positive_point_count"] = observed_positive_points
        result["observed_mask_count"] = int(mask.sum())
    if observed_mask is not None and fine_values is not None:
        mask = np.asarray(observed_mask, dtype=bool)
        local_labels = labels[mask]
        result["fine_u_raw_ap"] = _average_precision(np.asarray(fine_values)[mask], local_labels)
        result["fine_u_count"] = int(mask.sum())
        result["fine_u_positive_count"] = int(local_labels.sum())
    alpha_metrics: dict[str, Any] = {}
    for phase, phase_scores, phase_coarse in (
        ("raw", scores, coarse),
        ("ewma", smoothed, coarse_smoothed),
    ):
        for alpha in EWMA_ALPHAS:
            threshold = coarse_phase_threshold(phase_coarse, alpha)
            alerts = alerts_strict(phase_scores, threshold)
            detections = intervals_from_mask(alerts)
            _, fp, fn, tp = orion_context.contextual_confusion_matrix(
                list(truth), detections, start=0, end=T - 1, weighted=False
            )
            fp, fn, tp = int(fp), int(fn), int(tp)
            denom = 2 * tp + fp + fn
            event_metrics = _event_overlap_metrics(detections, truth, labels)
            alpha_metrics[f"{phase}_{alpha:g}"] = {
                "threshold": threshold,
                "threshold_source": "coarse_same_phase",
                "strict_gt": True,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
                "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
                "f1": float(2 * tp / denom) if denom else 0.0,
                "alert_point_count": int(alerts.sum()),
                "alert_point_share": float(alerts.mean()),
                "positive_time_fraction": float(alerts.mean()),
                **event_metrics,
            }
    result["fixed_threshold_alerts"] = alpha_metrics
    return result


def _event_support_loss_counts(
    events: Sequence[tuple[int, int]],
    p5_mask: Sequence[bool],
    s10_mask: Sequence[bool],
) -> dict[str, int]:
    """Count event support losses independently of gains elsewhere in an event."""
    p5_support = np.asarray(p5_mask, dtype=bool)
    s10_support = np.asarray(s10_mask, dtype=bool)
    partly_dropped = 0
    fully_dropped = 0
    for start, end in events:
        p5_interval = p5_support[start : end + 1]
        s10_interval = s10_support[start : end + 1]
        any_lost = bool(np.any(s10_interval & ~p5_interval))
        if any_lost:
            if np.any(p5_interval):
                partly_dropped += 1
            else:
                fully_dropped += 1
    return {
        "partly_dropped_event_count": partly_dropped,
        "fully_dropped_event_count": fully_dropped,
    }


def _coverage_label_counts(
    labels: np.ndarray,
    events: Sequence[tuple[int, int]],
    p5_mask: np.ndarray,
    s10_mask: np.ndarray,
) -> dict[str, Any]:
    p5_events = sum(any(p5_mask[a : b + 1]) for a, b in events)
    s10_events = sum(any(s10_mask[a : b + 1]) for a, b in events)
    jointly_seen = 0
    support_loss = _event_support_loss_counts(events, p5_mask, s10_mask)
    partly_dropped = support_loss["partly_dropped_event_count"]
    fully_dropped = support_loss["fully_dropped_event_count"]
    newly_seen = 0
    for a, b in events:
        p5_count = int(np.count_nonzero(p5_mask[a : b + 1]))
        s10_count = int(np.count_nonzero(s10_mask[a : b + 1]))
        jointly_seen += int(p5_count > 0 and s10_count > 0)
        newly_seen += int(p5_count > 0 and s10_count == 0)
    p5_points = int(np.count_nonzero(labels & p5_mask))
    s10_points = int(np.count_nonzero(labels & s10_mask))
    return {
        "p5_observed_anomaly_points": p5_points,
        "s10_observed_anomaly_points": s10_points,
        "s10_to_p5_dropped_anomaly_points": int(np.count_nonzero(labels & s10_mask & ~p5_mask)),
        "s10_to_p5_new_anomaly_points": int(np.count_nonzero(labels & p5_mask & ~s10_mask)),
        "p5_events_with_any_observation_count": int(p5_events),
        "s10_events_with_any_observation_count": int(s10_events),
        "s10_to_p5_dropped_event_count": int(fully_dropped),
        "s10_to_p5_fully_dropped_event_count": int(fully_dropped),
        "s10_to_p5_partly_dropped_event_count": int(partly_dropped),
        "s10_to_p5_new_event_count": int(newly_seen),
        "p5_s10_jointly_observed_event_count": int(jointly_seen),
        "event_ids_written": False,
    }


def _evaluate_all(
    scored: Mapping[str, Mapping[str, Any]],
    labels_by_series: Mapping[str, Mapping[str, Any]],
    evaluation: Any,
    output: pathlib.Path,
) -> dict[str, Any]:
    orion_root = SOURCE_ROOT / "orion_eval"
    sys.path.insert(0, str(orion_root))
    from orion.evaluation import contextual as orion_context

    per_series: dict[str, Any] = {}
    arm_names = [f"A_{arm}" for arm in MERGE_ARMS] + [f"B_{config}" for config in VIEW_CONFIGS] + ["COARSE"]
    for series in SERIES:
        data = scored[series]
        label_data = labels_by_series[series]
        if label_data["T"] != data["T"]:
            raise RunBlocked(f"{series}: timestamp/label series length differs from coarse score")
        labels = label_data["labels"]
        truth = label_data["intervals"]
        arms: dict[str, Any] = {}
        for mode in MERGE_ARMS:
            arms[f"A_{mode}"] = _evaluate_series_arm(
                data["A_fused"][mode], data["coarse"], labels, truth, evaluation,
                orion_context, data["A_mask"], data["A_fine"][mode],
            )
        fine_score_delta = data["A_fine"]["MEAN"][data["A_mask"]] - data["A_fine"]["OWNER"][data["A_mask"]]
        for config in VIEW_CONFIGS:
            b_data = data["B"][config]
            arms[f"B_{config}"] = _evaluate_series_arm(
                b_data["fused"], data["coarse"], labels, truth, evaluation,
                orion_context, b_data["mask"],
            )
        arms["COARSE"] = _evaluate_series_arm(
            data["coarse"], data["coarse"], labels, truth, evaluation, orion_context
        )
        coverage = _coverage_label_counts(labels, truth, data["B"]["P5"]["mask"], data["B"]["S10"]["mask"])
        per_series[series] = {
            "T": int(data["T"]),
            "event_count": len(truth),
            "series_source_sha256": label_data["series_source_sha256"],
            "selected_event_text_sha256": label_data["selected_event_text_sha256"],
            "A_affine": data["A_affine"],
            "A_fine_u_raw_ap_by_arm": {mode: arms[f"A_{mode}"].get("fine_u_raw_ap") for mode in MERGE_ARMS},
            "A_mean_minus_owner_raw_fine_u_score_difference": {
                "mean_signed": float(np.mean(fine_score_delta)),
                "median_signed": float(np.median(fine_score_delta)),
                "mean_absolute": float(np.mean(np.abs(fine_score_delta))),
                "max_absolute": float(np.max(np.abs(fine_score_delta))),
                "support_count": int(data["A_mask"].sum()),
            },
            "coverage_tradeoff": coverage,
            "arms": arms,
            "B_quality_role": "DESCRIPTIVE_ONLY",
            "A_full_length_role": "CONDITIONAL_ON_OWNER_AFFINE",
        }
    aggregate = _aggregate_results(per_series, arm_names)
    aggregate["series"] = per_series
    aggregate["labels_read"] = len(SERIES)
    aggregate["new_encodes"] = 0
    aggregate["NAB_guardrail"] = "NOT_ASSESSED"
    aggregate["A4"] = "NOT_ASSESSED"
    aggregate["confirmation"] = "NOT_ASSESSED"
    aggregate["novelty"] = "H4_LOW_NOVELTY"
    write_json(output / "h4_aggregate.json", aggregate)
    return aggregate


def _aggregate_results(per_series: Mapping[str, Mapping[str, Any]], arm_names: Sequence[str]) -> dict[str, Any]:
    def summarize_arm(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        raw_values = [record["raw_full_ap"] for record in records if record["raw_full_ap"] is not None]
        ewma_values = [record["ewma_full_ap"] for record in records if record["ewma_full_ap"] is not None]
        fine_values = [record.get("fine_u_raw_ap") for record in records if record.get("fine_u_raw_ap") is not None]
        alert_pooled: dict[str, Any] = {}
        for key in records[0]["fixed_threshold_alerts"]:
            fields = ("tp", "fp", "fn", "predicted_interval_count", "alert_point_count", "event_point_alert_count", "event_point_count")
            counts = {field: sum(rec["fixed_threshold_alerts"][key][field] for rec in records) for field in fields}
            denom = 2 * counts["tp"] + counts["fp"] + counts["fn"]
            precision_denominator = counts["tp"] + counts["fp"]
            recall_denominator = counts["tp"] + counts["fn"]
            event_positive_count = counts["event_point_count"]
            total_points = sum(rec["T"] for rec in records)
            alert_pooled[key] = {
                **counts,
                "precision_pooled": float(counts["tp"] / precision_denominator) if precision_denominator else 0.0,
                "recall_pooled": float(counts["tp"] / recall_denominator) if recall_denominator else 0.0,
                "f1_pooled": float(2 * counts["tp"] / denom) if denom else 0.0,
                "positive_time_fraction_pooled": float(counts["alert_point_count"] / total_points) if total_points else 0.0,
                "event_point_alert_share_pooled": (
                    float(counts["event_point_alert_count"] / event_positive_count) if event_positive_count else None
                ),
                "event_detection_coverage_macro": _mean_or_none(
                    rec["fixed_threshold_alerts"][key]["event_detection_coverage"] for rec in records
                ),
                "event_interval_coverage_macro": _mean_or_none(
                    rec["fixed_threshold_alerts"][key]["event_interval_coverage"] for rec in records
                ),
            }
        return {
            "raw_full_ap_macro": _mean_or_none(raw_values),
            "ewma_full_ap_macro": _mean_or_none(ewma_values),
            "fine_u_raw_ap_macro": _mean_or_none(fine_values) if fine_values else None,
            "fine_u_valid_series": len(fine_values),
            "pooled_event_counts": alert_pooled,
        }

    summary: dict[str, Any] = {"arms": {}, "leave_TS5_out": {"arms": {}}}
    for arm in arm_names:
        records = [per_series[series]["arms"][arm] for series in SERIES]
        summary["arms"][arm] = {
            **summarize_arm(records),
            "quality_role": "DESCRIPTIVE_IDENTITY_FUSION" if arm.startswith("B_") else "CONDITIONAL_OR_BASELINE",
        }
        remaining = [per_series[series]["arms"][arm] for series in SERIES if series != "A3Benchmark-TS5"]
        summary["leave_TS5_out"]["arms"][arm] = summarize_arm(remaining)
    diffs: list[float | None] = []
    full_diffs: list[float | None] = []
    for series in SERIES:
        arms = per_series[series]["arms"]
        mean_ap = arms["A_MEAN"].get("fine_u_raw_ap")
        owner_ap = arms["A_OWNER"].get("fine_u_raw_ap")
        diffs.append(None if mean_ap is None or owner_ap is None else float(mean_ap - owner_ap))
        raw_mean = arms["A_MEAN"]["raw_full_ap"]
        raw_owner = arms["A_OWNER"]["raw_full_ap"]
        full_diffs.append(None if raw_mean is None or raw_owner is None else float(raw_mean - raw_owner))
    summary["A_signed_mechanism"] = {
        "primary_metric": "MEAN_MINUS_OWNER_FINE_ONLY_COMMON_U_RAW_AP",
        "per_series_difference": dict(zip(SERIES, diffs)),
        "interpretation": signed_mechanism_gate(diffs),
        "n": len(SERIES),
        "statistical_confirmation": False,
    }
    summary["A_conditional_full_raw_ap"] = {
        "per_series_mean_minus_owner": dict(zip(SERIES, full_diffs)),
        "macro_difference": _mean_or_none(value for value in full_diffs if value is not None),
        "reference": "OWNER_AFFINE_SHARED_MAPPING",
    }
    mean_record = summary["arms"]["A_MEAN"]
    owner_record = summary["arms"]["A_OWNER"]
    mean_primary = mean_record["pooled_event_counts"][f"ewma_{EWMA_PRIMARY_ALPHA:g}"]
    owner_primary = owner_record["pooled_event_counts"][f"ewma_{EWMA_PRIMARY_ALPHA:g}"]
    mean_gate = {
        "post_ap": mean_record["ewma_full_ap_macro"],
        "event_f1": mean_primary["f1_pooled"],
        "fp": mean_primary["fp"],
        "event_coverage": mean_primary["event_interval_coverage_macro"],
    }
    owner_gate = {
        "post_ap": owner_record["ewma_full_ap_macro"],
        "event_f1": owner_primary["f1_pooled"],
        "fp": owner_primary["fp"],
        "event_coverage": owner_primary["event_interval_coverage_macro"],
    }
    summary["A_method_alerts_gate"] = {
        "arm": "MEAN_vs_OWNER",
        "pass": a_method_alerts_gate(mean_gate, owner_gate),
        "separate_from_signed_mechanism": True,
    }
    center_record = summary["arms"]["A_CENTER"]
    center_alerts = center_record["pooled_event_counts"][f"ewma_{EWMA_PRIMARY_ALPHA:g}"]
    center_gate = {
        "post_ap": center_record["ewma_full_ap_macro"],
        "event_f1": center_alerts["f1_pooled"],
        "fp": center_alerts["fp"],
        "event_coverage": center_alerts["event_interval_coverage_macro"],
    }
    center_differences = {
        competitor: (
            None if summary["arms"][f"A_{competitor}"]["raw_full_ap_macro"] is None or center_record["raw_full_ap_macro"] is None
            else center_record["raw_full_ap_macro"] - summary["arms"][f"A_{competitor}"]["raw_full_ap_macro"]
        )
        for competitor in ("MEAN", "MAX", "MIN", "RANDOM_OWNER")
    }
    summary["A_CENTER_continuation_screen"] = {
        "raw_full_ap_difference_vs": center_differences,
        "improves_each_by_at_least_0_02": all(value is not None and value >= 0.02 for value in center_differences.values()),
        "same_owner_alert_safeguard": a_method_alerts_gate(center_gate, owner_gate),
        "pass": all(value is not None and value >= 0.02 for value in center_differences.values())
        and a_method_alerts_gate(center_gate, owner_gate),
        "novelty_upgrade": False,
    }
    summary["B_interpretation"] = "COVERAGE_SELECTION_TRADEOFF; IDENTITY_FUSION_QUALITY_DESCRIPTIVE_ONLY"
    summary["B_method_alerts_gate"] = "NOT_APPLICABLE"
    summary["leave_TS5_out_signed_mean"] = _mean_or_none(
        diff for series, diff in zip(SERIES, diffs)
        if series != "A3Benchmark-TS5" and diff is not None
    )
    return summary


def _mean_or_none(values: Iterable[float | None]) -> float | None:
    valid = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return float(np.mean(valid)) if valid else None


def _write_failure(
    output: pathlib.Path,
    marker: pathlib.Path,
    stage: str,
    error: BaseException,
    partial: Mapping[str, Any],
    elapsed_seconds: float,
) -> None:
    failure = {
        **dict(partial),
        "status": "H4_TECH_BLOCKED",
        "stage": stage,
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
        "retry_allowed": False,
        "labels_read": int(partial.get("labels_read", 0)),
        "new_encodes": 0,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "peak_memory_bytes": _peak_memory_bytes(),
        "NAB": "NOT_ASSESSED",
        "A4": "NOT_ASSESSED",
        "confirmation": "NOT_ASSESSED",
    }
    if output.is_dir():
        write_json(output / "partial_failure.json", failure)
        write_json(output / "run_manifest.json", failure)
    update_run_marker(marker, {
        "status": "H4_TECH_BLOCKED",
        "failure_stage": stage,
        "failure_type": type(error).__name__,
        "elapsed_seconds": round(elapsed_seconds, 3),
    })


def run_authorized(auth_path: pathlib.Path, output: pathlib.Path) -> int:
    # Authorization/seal checks precede even output or run-root path checks.
    auth, head_sha, protocol_sha, seal_sha = verify_committed_seal(auth_path)
    if output.exists() or output.is_symlink():
        raise RunBlocked("output directory already exists; one-run output is never reused")
    if not output.parent.is_dir():
        raise RunBlocked("output parent directory must exist before the authorized run")
    resolved_output = output.parent.resolve() / output.name
    if resolved_output.is_relative_to(PROJECT_ROOT.resolve()) or resolved_output.is_relative_to(SOURCE_ROOT.resolve()):
        raise RunBlocked("private run output must be outside the repository and fixed input root")
    marker_path = create_one_run_marker(SOURCE_ROOT, output, auth["authorization_id"], head_sha)
    started = time.monotonic()
    deadline = started + WALL_CAP_SECONDS
    manifest: dict[str, Any] = {
        "status": "RUN_STARTED",
        "authorization_id": auth["authorization_id"],
        "git_head_sha": head_sha,
        "protocol_sha256": protocol_sha,
        "seal_sha256": seal_sha,
        "upstream_ref": UPSTREAM_REF,
        "cpu_threads": CPU_THREADS,
        "wall_cap_seconds": WALL_CAP_SECONDS,
        "new_encodes": 0,
        "labels_read": 0,
        "label_series_accessed": [],
        "preflight_records": {},
        "cache_shape_records": {},
        "score_preflight_records": {},
        "stage_timings_seconds": {},
        "retry_allowed": False,
        "NAB": "NOT_ASSESSED",
        "A4": "NOT_ASSESSED",
        "confirmation": "NOT_ASSESSED",
    }
    stage = "source_and_cache_preflight"
    stage_started = time.monotonic()
    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _wall_cap_handler)
    signal.setitimer(signal.ITIMER_REAL, WALL_CAP_SECONDS)
    try:
        write_json(output / "run_manifest.json", manifest)
        upstream_revision = _check_fixed_upstream(UPSTREAM_ROOT)
        orion_sources = _check_fixed_orion(SOURCE_ROOT)
        manifest["upstream_revision"] = upstream_revision
        manifest["orion_sources"] = orion_sources
        manifest["source_sha256"] = {
            "h4_protocol": protocol_sha,
            "h4_seal": seal_sha,
            "p0_harness": _sha256_bytes(P0_PATH.read_bytes()),
            "fc_harness": _sha256_bytes(FC_PATH.read_bytes()),
            "h3_inventory": _sha256_bytes(INVENTORY_PATH.read_bytes()),
        }
        manifest["cache_sha256_expected"] = json.loads(SEAL_PATH.read_text(encoding="utf-8"))["expected_cache_sha256"]
        manifest["stage_timings_seconds"][stage] = round(time.monotonic() - stage_started, 3)
        stage = "all_five_geometry_and_memory_preflight"
        stage_started = time.monotonic()

        def save_preflight_record(series: str, record: Mapping[str, Any]) -> None:
            manifest["preflight_records"][series] = dict(record)
            write_json(output / "run_manifest.json", manifest)

        seal = json.loads(SEAL_PATH.read_text(encoding="utf-8"))
        records = _load_all_preflight(deadline, seal, CACHE_ROOT, UPSTREAM_ROOT, save_preflight_record)
        manifest["stage_timings_seconds"][stage] = round(time.monotonic() - stage_started, 3)
        stage = "all_five_cache_shape_and_finite_preflight"
        stage_started = time.monotonic()
        runtime = _load_cpu_scoring(UPSTREAM_ROOT)
        torch, model_utils, evaluation, _ = runtime

        def save_cache_record(series: str, record: Mapping[str, Any]) -> None:
            manifest["cache_shape_records"][series] = dict(record)
            write_json(output / "run_manifest.json", manifest)

        cache_validation = _validate_all_cache_tensors(
            records, torch, model_utils, deadline, CACHE_ROOT, save_cache_record
        )
        manifest["stage_timings_seconds"][stage] = round(time.monotonic() - stage_started, 3)
        stage = "all_five_no_label_score_and_parity_preflight"
        stage_started = time.monotonic()
        write_json(output / "run_manifest.json", manifest)

        def save_score_record(series: str, record: Mapping[str, Any]) -> None:
            manifest["score_preflight_records"][series] = dict(record)
            write_json(output / "run_manifest.json", manifest)

        scored = _score_all_series(
            records, deadline, output, runtime, CACHE_ROOT, cache_validation, save_score_record
        )
        manifest["all_five_geometry_pool_parity_score_preflight"] = True
        manifest["labels_read"] = 0
        manifest["stage_timings_seconds"][stage] = round(time.monotonic() - stage_started, 3)
        write_json(output / "run_manifest.json", manifest)
        stage = "five_series_label_evaluation"

        def record_label_access(series: str) -> None:
            manifest["label_series_accessed"] = sorted(set(manifest["label_series_accessed"]) | {series})
            manifest["labels_read"] = len(manifest["label_series_accessed"])
            write_json(output / "run_manifest.json", manifest)

        stage_started = time.monotonic()
        labels = _load_five_labels(
            UPSTREAM_ROOT / "data" / "raw",
            expected_lengths={series: records[series]["T"] for series in SERIES},
            on_label_access=record_label_access,
        )
        manifest["labels_read"] = len(manifest["label_series_accessed"])
        manifest["stage_timings_seconds"][stage] = round(time.monotonic() - stage_started, 3)
        write_json(output / "run_manifest.json", manifest)
        stage = "aggregate_metrics"
        stage_started = time.monotonic()
        result = _evaluate_all(scored, labels, evaluation, output)
        manifest["stage_timings_seconds"][stage] = round(time.monotonic() - stage_started, 3)
        manifest.update({
            "status": "H4_EXPLORATORY_CPU_RUN_COMPLETE",
            "stage": "complete",
            "labels_read": len(labels),
            "series_count": len(SERIES),
            "all_five_preflight_pass": True,
            "mechanism_interpretation": result["A_signed_mechanism"]["interpretation"],
            "B_interpretation": result["B_interpretation"],
            "NAB": "NOT_ASSESSED",
            "A4": "NOT_ASSESSED",
            "confirmation": "NOT_ASSESSED",
            "novelty": "H4_LOW_NOVELTY",
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "peak_memory_bytes": _peak_memory_bytes(),
            "package_versions": _package_versions(),
        })
        write_json(output / "run_manifest.json", manifest)
        update_run_marker(marker_path, {"status": manifest["status"], "completed_utc": datetime.now(timezone.utc).isoformat()})
        return 0
    except Exception as exc:
        manifest.setdefault("stage_timings_seconds", {})[stage] = round(time.monotonic() - stage_started, 3)
        _write_failure(output, marker_path, stage, exc, manifest, time.monotonic() - started)
        return 3
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("selftest", help="run algebraic geometry checks only")
    subparsers.add_parser("prepare", help="alias for selftest; no private inputs")
    run_parser = subparsers.add_parser("run", help="guarded CPU pilot; not enabled by default")
    run_parser.add_argument("--execute-authorized", action="store_true", help="assert the separate owner grant is present")
    run_parser.add_argument("--authorization-json", type=pathlib.Path)
    run_parser.add_argument("--out", type=pathlib.Path, required=True, help="new external output directory")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        args_list = ["selftest"]
    parser = build_parser()
    args = parser.parse_args(args_list)
    if args.command in ("selftest", "prepare"):
        print(json.dumps(selftest_summary(), indent=2, sort_keys=True))
        return 0
    if args.command != "run":
        parser.print_help()
        return 2
    if not args.execute_authorized:
        print("REFUSED: run requires --execute-authorized and a separate owner authorization JSON", file=sys.stderr)
        return 2
    if args.authorization_json is None:
        print("REFUSED: --authorization-json is required before any input/output access", file=sys.stderr)
        return 2
    try:
        return run_authorized(args.authorization_json, args.out)
    except (AuthorizationError, RunBlocked) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
