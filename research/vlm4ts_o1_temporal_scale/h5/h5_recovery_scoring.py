"""Separately versioned H5 numerical recovery scorer over pinned H4/P0 sources.

This module has no run entry point.  It only prepares fixed score/cache
metadata, loads the H4 CPU runtime, validates already-pinned caches, and
scores one explicitly requested view at a time.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import pathlib
import sys
from collections.abc import Mapping, Sequence
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np


HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
H4_PATH = HERE.parent / "h4" / "h4_cpu_harness.py"
H5_POLICY_PATH = HERE / "h5_recovery_policy.py"
P0_PATH = HERE.parent / "g2" / "g2_p0_harness.py"

SOURCE_PIN_PATHS = (
    "research/vlm4ts_o1_temporal_scale/g2/g2_fc_harness.py",
    "research/vlm4ts_o1_temporal_scale/g2/g2_p0_harness.py",
    "research/vlm4ts_o1_temporal_scale/h3/inventory.json",
    "research/vlm4ts_o1_temporal_scale/h4/H4_CPU_SEAL.json",
    "research/vlm4ts_o1_temporal_scale/h4/h4_cpu_harness.py",
    "research/vlm4ts_o1_temporal_scale/h5/h5_recovery_policy.py",
    "research/vlm4ts_o1_temporal_scale/h5/h5_recovery_numerics.py",
)

_H4: ModuleType | None = None
_H5_POLICY: ModuleType | None = None


def _load_module(path: pathlib.Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"required pinned source cannot be loaded: {path.name}")
    module = importlib.util.module_from_spec(spec)
    # Register before execution to match ordinary import semantics for helper
    # modules that inspect their own module entry.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def _get_h4() -> ModuleType:
    global _H4
    if _H4 is None:
        _H4 = _load_module(H4_PATH, "h5_pinned_h4_cpu_harness")
    return _H4


def _get_h5_policy() -> ModuleType:
    global _H5_POLICY
    if _H5_POLICY is None:
        _H5_POLICY = _load_module(H5_POLICY_PATH, "h5_recovery_policy")
    return _H5_POLICY


def _raise_blocked(h4: Any, message: str) -> None:
    raise h4.RunBlocked(message)


def _get_recovery_numerics() -> ModuleType:
    path = HERE / "h5_recovery_numerics.py"
    return _load_module(path, "h5_recovery_numerics")


def _sha256(path: pathlib.Path, deadline: float, h4: Any) -> str:
    return h4._sha256_file(path, deadline)


def _verify_source_manifest(seal: Mapping[str, Any], h4: Any) -> None:
    """Require the runner seal to bind every local source used by scoring."""
    manifest = seal.get("files")
    if not isinstance(manifest, Mapping):
        _raise_blocked(h4, "H5 runner seal lacks its fixed source-file manifest")
    for relative in SOURCE_PIN_PATHS:
        expected = manifest.get(relative)
        if not isinstance(expected, str) or len(expected) != 64:
            _raise_blocked(h4, f"H5 runner seal lacks a SHA-256 pin for {relative}")
        path = REPO_ROOT / relative
        try:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            _raise_blocked(h4, f"cannot read fixed scoring source {relative} ({type(exc).__name__})")
        if actual != expected:
            _raise_blocked(h4, f"fixed scoring source hash differs from H5 runner seal: {relative}")


def _as_index_list(values: Any, count: int, n_windows: int, label: str, h4: Any) -> list[int]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        _raise_blocked(h4, f"{label} must be a fixed sequence of legal window indices")
    result: list[int] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            _raise_blocked(h4, f"{label} contains a non-integer window index")
        index = int(value)
        if index < 0 or index >= n_windows:
            _raise_blocked(h4, f"{label} contains a window outside the fixed grid")
        result.append(index)
    if count >= 0 and len(result) != count:
        _raise_blocked(h4, f"{label} must contain exactly {count} indices")
    if len(set(result)) != len(result):
        _raise_blocked(h4, f"{label} contains duplicate window indices")
    return result


def _validate_geometry(
    geometry: Any,
    fc_candidates: Sequence[int],
    n_windows: int,
    h4: Any,
) -> list[int]:
    if not isinstance(geometry, Mapping):
        _raise_blocked(h4, "H5 policy geometry is not a mapping")
    view_sets = geometry.get("view_sets")
    required_views = ("S10", "P5", "UNIFORM10", "RANDOM10", "GREEDY")
    if not isinstance(view_sets, Mapping) or set(view_sets) != set(required_views):
        _raise_blocked(h4, "H5 geometry lacks the exact fixed view-set names")
    fixed: set[int] = set()
    for name in required_views:
        selected = _as_index_list(view_sets[name], -1, n_windows, f"{name} views", h4)
        fixed.update(selected)
    s10 = {int(value) for value in view_sets["S10"]}
    if s10 != set(int(value) for value in fc_candidates):
        _raise_blocked(h4, "H5 S10 geometry differs from the pinned FC selector")

    expected_possible = set(fixed)
    for anchor in fc_candidates:
        for neighbor in (int(anchor) - 1, int(anchor) + 1):
            if 0 <= neighbor < n_windows:
                expected_possible.add(neighbor)
    possible = _as_index_list(
        geometry.get("possible_views"), -1, n_windows, "all fixed and K10-neighbor views", h4
    )
    if possible != sorted(expected_possible):
        _raise_blocked(h4, "H5 possible-view union omits or adds fixed geometry")

    # Check policy metadata against the independently reconstructed exclusion
    # set. This is geometry only and is completed for all series before M12 is
    # sampled.
    exclusion = geometry.get("memory_exclusion")
    if not isinstance(exclusion, Mapping) or exclusion.get("reference_union") != possible:
        _raise_blocked(h4, "H5 memory-exclusion reference union differs from possible views")
    expected_excluded = sorted(
        index
        for index in range(n_windows)
        if any(abs(index - view) <= h4.CANDIDATE_EXCLUSION for view in possible)
    )
    expected_pool = [index for index in range(n_windows) if index not in set(expected_excluded)]
    if exclusion.get("excluded_indices") != expected_excluded:
        _raise_blocked(h4, "H5 memory-exclusion indices differ from the fixed ±3 geometry")
    if exclusion.get("eligible_pool") != expected_pool:
        _raise_blocked(h4, "H5 common-M12 eligible pool differs from the fixed geometry")
    return possible


def _validate_memory(memory: Any, possible: Sequence[int], n_windows: int, h4: Any) -> list[int]:
    result = _as_index_list(memory, h4.MEMORY_COUNT, n_windows, "common M12", h4)
    if result != sorted(result):
        _raise_blocked(h4, "common M12 positions must be sorted")
    if any(abs(index - view) <= h4.CANDIDATE_EXCLUSION for index in result for view in possible):
        _raise_blocked(h4, "common M12 overlaps the fixed ±3 view-exclusion union")
    return result


def _preflight_record_summary(record: Mapping[str, Any]) -> dict[str, Any]:
    geometry = record["geometry"]
    exclusion = geometry["memory_exclusion"]
    return {
        "T": int(record["T"]),
        "nA": int(record["nA"]),
        "nB": int(record["nB"]),
        "series": record["series"],
        "views": geometry["view_sets"],
        "possible_views": geometry["possible_views"],
        "memory_positions": list(record["memory"]),
        "memory_exclusion_count": len(exclusion["excluded_indices"]),
        "memory_pool_count": len(exclusion["eligible_pool"]),
        "upstream_revision": record["upstream_revision"],
        "orion_sources": dict(record["orion_sources"]),
        "cache_sha256_verified": record["cache_sha256_verified"],
        "cache_bytes_verified": int(record["cache_bytes_verified"]),
        "coarse_sha256_observed": record["coarse_sha256_observed"],
        "coarse_bytes_observed": int(record["coarse_bytes_observed"]),
        "coarse_sha256_historical": record["coarse_sha256_historical"],
    }


def load_preflight(
    deadline: float,
    seal: Mapping[str, Any],
    on_record: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Validate all five source/cache records and common H5 reference geometry."""
    h4 = _get_h4()
    h4._check_deadline(deadline)
    if not isinstance(seal, Mapping):
        _raise_blocked(h4, "H5 runner seal must be a mapping")
    _verify_source_manifest(seal, h4)
    # Match H4's source-first ordering: confirm the fixed upstream commit before
    # examining any cache/coarse input bytes.
    upstream_revision = h4._check_fixed_upstream(h4.UPSTREAM_ROOT)
    if upstream_revision != h4.UPSTREAM_FULL_SHA:
        _raise_blocked(h4, "fixed upstream revision differs from the pinned H4 source")
    orion_sources = h4._check_fixed_orion(h4.SOURCE_ROOT)
    if not isinstance(orion_sources, Mapping):
        _raise_blocked(h4, "pinned Orion source audit returned invalid metadata")

    inventory = h4._inventory_rows()
    expected_cache = seal.get("expected_cache_sha256")
    if not isinstance(expected_cache, Mapping) or set(expected_cache) != h4.SERIES_SET:
        _raise_blocked(h4, "H5 sealed cache-hash map must contain exactly the fixed five series")
    if set(inventory) != h4.SERIES_SET:
        _raise_blocked(h4, "H3 inventory does not contain exactly the fixed five series")
    if any(expected_cache[series] != inventory[series]["cache"].get("sha256") for series in h4.SERIES):
        _raise_blocked(h4, "H5 cache hashes differ from the pinned H3 inventory")

    # H4 owns the fixed FC implementation and source pin. No H4 memory pool is
    # constructed here; H5 uses the broader fixed-view/K±1 exclusion union.
    fc_module = h4._load_pinned_fc()
    checked: dict[str, dict[str, Any]] = {}
    for series in h4.SERIES:
        h4._check_deadline(deadline)
        inventory_row = inventory[series]
        cache_path = h4.CACHE_ROOT / f"{series}.pt"
        expected_bytes = int(inventory_row["cache"]["bytes"])
        if not cache_path.is_file() or cache_path.stat().st_size != expected_bytes:
            _raise_blocked(h4, f"{series}: cache file missing or byte count differs from H3 inventory")
        cache_bytes = int(cache_path.stat().st_size)
        cache_hash = _sha256(cache_path, deadline, h4)
        if cache_hash != expected_cache[series]:
            _raise_blocked(h4, f"{series}: cache SHA-256 differs from the H5 runner seal")

        coarse_path = h4._coarse_path(series, h4.UPSTREAM_ROOT)
        if not coarse_path.is_file():
            _raise_blocked(h4, f"{series}: fixed coarse score file is missing")
        coarse_hash = _sha256(coarse_path, deadline, h4)
        try:
            coarse = np.asarray(np.load(coarse_path, mmap_mode="r"), dtype=np.float64)
        except Exception as exc:
            _raise_blocked(h4, f"{series}: fixed coarse score cannot be loaded ({type(exc).__name__})")
        if coarse.ndim != 1 or not np.isfinite(coarse).all() or len(coarse) != 1680:
            _raise_blocked(h4, f"{series}: coarse score must be the finite fixed 1680-point vector")
        n_windows = h4.WINDOW_COUNT
        if (len(coarse) - h4.TIME_WIDTH) // h4.TIME_STEP + 1 != n_windows:
            _raise_blocked(h4, f"{series}: coarse score does not imply the fixed 237-window grid")
        n_coarse = (len(coarse) - h4.PIXEL_WIDTH) // h4.PIXEL_STEP + 1
        checked[series] = {
            "series": series,
            "coarse": coarse.copy(),
            "T": int(len(coarse)),
            "nA": int(n_coarse),
            "nB": int(n_windows),
            "coarse_sha256_observed": coarse_hash,
            "coarse_bytes_observed": int(coarse_path.stat().st_size),
            "coarse_sha256_historical": "UNAVAILABLE_IN_H3_INVENTORY",
            "cache_sha256_verified": cache_hash,
            "cache_bytes_verified": cache_bytes,
            "cache_metadata": inventory_row,
            "upstream_revision": upstream_revision,
            "orion_sources": dict(orion_sources),
        }

    # Match the pinned FC selector for all five series before constructing any
    # H5 geometry or M12 pool.
    fc_candidates: dict[str, list[int]] = {}
    for series in h4.SERIES:
        h4._check_deadline(deadline)
        candidates, _maxima = h4.fc_candidate_source_parity(
            fc_module, checked[series]["coarse"], checked[series]["nB"]
        )
        fc_candidates[series] = [int(index) for index in candidates]
        checked[series]["fc_candidates"] = fc_candidates[series]

    policy = _get_h5_policy()
    geometries: dict[str, dict[str, Any]] = {}
    possible_by_series: dict[str, list[int]] = {}
    for series in h4.SERIES:
        h4._check_deadline(deadline)
        record = checked[series]
        geometry = policy.build_geometry(record["coarse"], record["nB"], series, record["T"])
        possible = _validate_geometry(geometry, fc_candidates[series], record["nB"], h4)
        geometries[series] = dict(geometry)
        possible_by_series[series] = possible

    # Use the immutable H4 deterministic sampler on the complete H5 possible
    # view union. This avoids using H4's narrower legacy A/B reference pools.
    for series in h4.SERIES:
        h4._check_deadline(deadline)
        record = checked[series]
        possible = possible_by_series[series]
        memory = h4.memory_positions(
            record["nB"], {"H5_all_fixed_and_K10_neighbors": possible}, series
        )
        memory = _validate_memory(memory, possible, record["nB"], h4)
        policy_positions = geometries[series]["memory_exclusion"].get("memory_positions")
        if policy_positions is not None and list(policy_positions) != memory:
            _raise_blocked(h4, f"{series}: H5 policy and pinned H4 M12 samplers disagree")
        record["geometry"] = geometries[series]
        record["memory"] = memory

    if set(checked) != h4.SERIES_SET:
        _raise_blocked(h4, "all-five H5 geometry and common-M12 preflight did not complete")
    if on_record is not None:
        for series in h4.SERIES:
            on_record(series, _preflight_record_summary(checked[series]))
    return checked


def load_runtime() -> tuple[Any, Any, Any, pathlib.Path]:
    """Load the H4-verified upstream CPU scoring runtime exactly once per call."""
    h4 = _get_h4()
    h4._check_fixed_upstream(h4.UPSTREAM_ROOT)
    return h4._load_cpu_scoring(h4.UPSTREAM_ROOT)


def validate_caches(
    records: Mapping[str, Mapping[str, Any]],
    runtime: tuple[Any, Any, Any, pathlib.Path],
    deadline: float,
    on_record: Any | None = None,
) -> dict[str, dict[str, Any]]:
    """Delegate tensor shape/dtype/finite/mask checks to the pinned H4 validator."""
    h4 = _get_h4()
    if not isinstance(records, Mapping) or set(records) != h4.SERIES_SET:
        _raise_blocked(h4, "cache validation requires exactly the five fixed H5 records")
    if not isinstance(runtime, tuple) or len(runtime) != 4:
        _raise_blocked(h4, "H4 CPU runtime must contain torch, model_utils, evaluator, and source")
    torch, model_utils, _evaluation, _source = runtime
    return h4._validate_all_cache_tensors(
        records,
        torch,
        model_utils,
        deadline,
        cache_root=h4.CACHE_ROOT,
        on_record=on_record,
    )


def _support_summary(mask: Any) -> dict[str, Any]:
    values = np.asarray(mask, dtype=np.bool_)
    return {
        "valid_count": int(values.sum()),
        "mask_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
    }


def _load_p0(h4: Any) -> Any:
    try:
        actual = hashlib.sha256(P0_PATH.read_bytes()).hexdigest()
    except OSError as exc:
        _raise_blocked(h4, f"pinned P0 harness is unavailable ({type(exc).__name__})")
    if actual != h4.P0_SHA256:
        _raise_blocked(h4, "P0 harness SHA-256 differs from the pinned H4 source")
    return h4._load_module(P0_PATH, "h5_pinned_p0_harness")


def _to_numpy(value: Any) -> np.ndarray:
    current = value
    if hasattr(current, "detach"):
        current = current.detach()
    if hasattr(current, "cpu"):
        current = current.cpu()
    if hasattr(current, "numpy"):
        current = current.numpy()
    return np.array(current, copy=True)


def _compare_arrays(actual: Any, expected: Any, name: str, tolerance: float) -> dict[str, Any]:
    left = np.asarray(actual)
    right = np.asarray(expected)
    shape_exact = left.shape == right.shape
    dtype_exact = left.dtype == right.dtype
    if not shape_exact:
        return {
            "name": name,
            "shape_exact": False,
            "dtype_exact": dtype_exact,
            "finite_exact": False,
            "max_abs": None,
            "pass": False,
        }
    finite_left = np.isfinite(left)
    finite_right = np.isfinite(right)
    finite_exact = np.array_equal(finite_left, finite_right)
    if not finite_exact or not finite_left.all():
        return {
            "name": name,
            "shape_exact": True,
            "dtype_exact": dtype_exact,
            "finite_exact": finite_exact,
            "max_abs": None,
            "pass": False,
        }
    delta = float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64)))) if left.size else math.inf
    return {
        "name": name,
        "shape_exact": True,
        "dtype_exact": dtype_exact,
        "finite_exact": finite_exact,
        "max_abs": delta,
        "pass": bool(dtype_exact and math.isfinite(delta) and delta <= tolerance),
    }


class _ModelUtilsCapture:
    """Per-call proxy that captures P0 intermediates without global mutation."""

    def __init__(self, model_utils: Any):
        self._model_utils = model_utils
        self.few_shot_outputs: list[np.ndarray] = []
        self.harmonic_outputs: list[np.ndarray] = []

    def few_shot(self, *args: Any, **kwargs: Any) -> Any:
        output = self._model_utils.few_shot(*args, **kwargs)
        self.few_shot_outputs.append(_to_numpy(output))
        return output

    def harmonic_aggregation(self, *args: Any, **kwargs: Any) -> Any:
        output = self._model_utils.harmonic_aggregation(*args, **kwargs)
        self.harmonic_outputs.append(_to_numpy(output))
        return output

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model_utils, name)


class _FunctionalCapture:
    def __init__(self, functional: Any):
        self._functional = functional
        self.before_resize: list[np.ndarray] = []
        self.after_resize: list[np.ndarray] = []

    def interpolate(self, input: Any, *args: Any, **kwargs: Any) -> Any:
        self.before_resize.append(_to_numpy(input))
        output = self._functional.interpolate(input, *args, **kwargs)
        self.after_resize.append(_to_numpy(output))
        return output

    def __getattr__(self, name: str) -> Any:
        return getattr(self._functional, name)


class _TorchCapture:
    def __init__(self, torch: Any):
        self._torch = torch
        self.functional = _FunctionalCapture(torch.nn.functional)
        self.nn = SimpleNamespace(functional=self.functional)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._torch, name)


def _explicit_p0_path(
    cache: Mapping[str, Any],
    masks: Mapping[str, Any],
    memory: Sequence[int],
    view: int,
    series: str,
    torch: Any,
    model_utils: Any,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Re-express P0's fused and sanitized map-first scoring body."""
    batch = 1
    image_size = 240
    patch_size = 16
    names = [series]
    local_memory = {
        key: {series: cache[key][list(memory)]}
        for key in ("large", "mid", "patch")
    }
    query = {key: cache[key][[int(view)]] for key in ("large", "mid", "patch")}
    large_raw = model_utils.few_shot(local_memory["large"], query["large"], names)
    mid_raw = model_utils.few_shot(local_memory["mid"], query["mid"], names)
    patch_raw = model_utils.few_shot(local_memory["patch"], query["patch"], names)
    large = model_utils.harmonic_aggregation(
        (batch, image_size // patch_size, image_size // patch_size), large_raw, masks["lm"]
    )
    mid = model_utils.harmonic_aggregation(
        (batch, image_size // patch_size, image_size // patch_size), mid_raw, masks["mm"]
    )
    patch = patch_raw.reshape((batch, image_size // patch_size, image_size // patch_size))
    branches = {
        "large": _to_numpy(large),
        "mid": _to_numpy(mid),
        "patch": _to_numpy(patch),
    }
    # This order exactly matches frozen P0: fuse raw maps, sanitize the fused
    # tensor, then bilinearly resize it. Raw harmonic branches may contain the
    # structurally expected zero-count NaNs.
    fused = (large + mid + patch) / 3.0
    pre_resize = torch.nan_to_num(fused.unsqueeze(1), nan=0.0, posinf=0.0, neginf=0.0)
    resized = torch.nn.functional.interpolate(
        pre_resize,
        size=(image_size, image_size),
        mode="bilinear",
    ).squeeze(1).cpu()
    return branches, _to_numpy(pre_resize), _to_numpy(resized)


def _project_vector(
    h4: Any,
    vector: np.ndarray,
    view: int,
    n_windows: int,
    T: int,
) -> tuple[np.ndarray, np.ndarray]:
    global_values, global_mask, _multiplicity = h4.merge_pixel_maps(
        vector, [int(view)], n_windows, "MEAN"
    )
    return h4.align_global_to_time(global_values, global_mask, n_windows, T)


def _edge_by_time(h4: Any, view: int, n_windows: int, T: int, mask: np.ndarray) -> np.ndarray:
    pixel_length = h4.PIXEL_STEP * (n_windows - 1) + h4.PIXEL_WIDTH
    covered = h4.TIME_WIDTH + (n_windows - 1) * h4.TIME_STEP
    positions = np.linspace(0, pixel_length - 1, covered, dtype=np.float64)
    low = np.floor(positions).astype(np.int64)
    high = np.minimum(low + 1, pixel_length - 1)
    start = int(view) * h4.PIXEL_STEP
    local = positions - start
    endpoints_inside = (low >= start) & (high < start + h4.PIXEL_WIDTH)
    valid = np.asarray(mask, dtype=bool).copy()
    valid[covered:] = False
    valid &= endpoints_inside
    if np.any(valid & ((local < 0.0) | (local > h4.PIXEL_WIDTH - 1))):
        raise h4.RunBlocked("projected time point maps outside its exact source-view pixel range")
    result = np.full(T, np.nan, dtype=np.float64)
    half_width = (h4.PIXEL_WIDTH - 1) / 2.0
    result[:covered][valid[:covered]] = 1.0 - np.minimum(
        local[valid[:covered]], (h4.PIXEL_WIDTH - 1) - local[valid[:covered]]
    ) / half_width
    return result


def make_scorer(
    record: Mapping[str, Any],
    runtime: tuple[Any, Any, Any, pathlib.Path],
    deadline: float,
) -> Any:
    """Return a view-at-a-time scorer with hidden, one-series cache state."""
    h4 = _get_h4()
    if not isinstance(record, Mapping) or not isinstance(runtime, tuple) or len(runtime) != 4:
        _raise_blocked(h4, "scorer inputs do not match the fixed H5 record/runtime contract")
    series = record.get("series")
    if series not in h4.SERIES_SET:
        _raise_blocked(h4, "scorer record is outside the fixed five-series allowlist")
    n_windows = record.get("nB")
    T = record.get("T")
    if n_windows != h4.WINDOW_COUNT or T != 1680:
        _raise_blocked(h4, f"{series}: scorer record has non-frozen time/window geometry")
    geometry = record.get("geometry")
    if not isinstance(geometry, Mapping) or "possible_views" not in geometry:
        _raise_blocked(h4, f"{series}: scorer record lacks the validated H5 geometry")
    memory = _validate_memory(record.get("memory"), geometry["possible_views"], n_windows, h4)
    torch, model_utils, evaluation, source = runtime
    fixed_source = (pathlib.Path(h4.UPSTREAM_ROOT) / "src").resolve()
    if pathlib.Path(source).resolve() != fixed_source:
        _raise_blocked(h4, "scorer runtime source path differs from the fixed upstream checkout")
    model_utils_file = getattr(model_utils, "__file__", None)
    if model_utils_file is not None and pathlib.Path(model_utils_file).resolve() != (
        fixed_source / "models" / "model_utils.py"
    ).resolve():
        _raise_blocked(h4, "scorer model_utils module is outside the fixed upstream source")
    p0 = _load_p0(h4)
    cache_path = h4.CACHE_ROOT / f"{series}.pt"
    expected_hash = record.get("cache_sha256_verified")
    expected_bytes = record.get("cache_bytes_verified")
    if not isinstance(expected_hash, str) or len(expected_hash) != 64 or not isinstance(expected_bytes, int):
        _raise_blocked(h4, f"{series}: scorer record lacks the verified cache digest/byte count")
    cache_blob: Mapping[str, Any] | None = None

    def load_cache_once() -> Mapping[str, Any]:
        nonlocal cache_blob
        if cache_blob is not None:
            return cache_blob
        h4._check_deadline(deadline)
        try:
            actual_bytes = cache_path.stat().st_size
        except OSError as exc:
            _raise_blocked(h4, f"{series}: validated cache is unavailable ({type(exc).__name__})")
        if actual_bytes != expected_bytes:
            _raise_blocked(h4, f"{series}: validated cache byte count changed before scoring")
        if _sha256(cache_path, deadline, h4) != expected_hash:
            _raise_blocked(h4, f"{series}: validated cache hash changed before scoring")
        try:
            loaded = torch.load(cache_path, map_location="cpu", weights_only=True)
        except Exception as exc:
            _raise_blocked(h4, f"{series}: safe CPU cache reload failed ({type(exc).__name__})")
        if not isinstance(loaded, Mapping) or set(loaded) != {"cache", "lm", "mm"}:
            _raise_blocked(h4, f"{series}: reloaded token cache differs from the fixed P0 contract")
        if not isinstance(loaded["cache"], Mapping) or set(loaded["cache"]) != {"large", "mid", "patch"}:
            _raise_blocked(h4, f"{series}: reloaded token keys differ from the fixed P0 contract")
        cache_blob = loaded
        return loaded

    def scorer(view: int) -> dict[str, Any]:
        parity: dict[str, Any] = {"view": view, "pass": False, "checks": {}}
        try:
            h4._check_deadline(deadline)
            if isinstance(view, (bool, np.bool_)) or not isinstance(view, (int, np.integer)):
                _raise_blocked(h4, f"{series}: requested view must be an integer")
            view_index = int(view)
            if not 0 <= view_index < n_windows:
                _raise_blocked(h4, f"{series}: requested view is outside the fixed grid")
            parity["view"] = view_index
            blob = load_cache_once()
            masks = {"lm": blob["lm"], "mm": blob["mm"]}

            # Original source execution remains the reference. Proxies capture
            # per-call intermediates only; no torch/model_utils globals change.
            mu_capture = _ModelUtilsCapture(model_utils)
            torch_capture = _TorchCapture(torch)
            try:
                source_maps = p0.score_windows(
                    blob["cache"],
                    masks["lm"],
                    masks["mm"],
                    list(memory),
                    [view_index],
                    torch_capture,
                    mu_capture,
                    cls=series,
                )
                source_vectors = p0.window_vectors(source_maps, model_utils)
            except Exception as exc:
                _raise_blocked(h4, f"{series}: pinned P0 map-first scorer failed ({type(exc).__name__})")
            if len(mu_capture.harmonic_outputs) != 2 or len(mu_capture.few_shot_outputs) != 3:
                _raise_blocked(h4, f"{series}: P0 branch intermediate capture is incomplete")
            if len(torch_capture.functional.before_resize) != 1 or len(torch_capture.functional.after_resize) != 1:
                _raise_blocked(h4, f"{series}: P0 bilinear intermediate capture is incomplete")

            explicit_branches, explicit_before_resize, explicit_maps = _explicit_p0_path(
                blob["cache"], masks, memory, view_index, series, torch, model_utils
            )
            source_branches = {
                "large": mu_capture.harmonic_outputs[0],
                "mid": mu_capture.harmonic_outputs[1],
                "patch": mu_capture.few_shot_outputs[2].reshape(
                    1, h4.PIXEL_WIDTH // 16, h4.PIXEL_WIDTH // 16
                ),
            }
            numerics = _get_recovery_numerics()
            expected_support: dict[str, np.ndarray] = {}
            for branch, mask_name in (("large", "lm"), ("mid", "mm")):
                expected_support[branch], _match_counts = numerics.mask_support(masks[mask_name])
            expected_support["patch"] = np.ones((15, 15), dtype=bool)
            for branch in ("large", "mid", "patch"):
                check = numerics.compare_raw_branch(
                    source_branches[branch],
                    explicit_branches[branch],
                    expected_support[branch],
                    f"{branch} branch map",
                    h4.PARITY_TOLERANCE,
                )
                parity["checks"][f"branch_{branch}_before_fusion"] = check
                if not check["pass"]:
                    _raise_blocked(h4, f"{series}/{view_index}: P0 {branch} raw map parity/support failed")

            source_before_resize = torch_capture.functional.before_resize[0]
            check_before = _compare_arrays(
                source_before_resize,
                explicit_before_resize,
                "fused pre-resize map",
                h4.PARITY_TOLERANCE,
            )
            parity["checks"]["fused_before_resize"] = check_before
            if not check_before["pass"]:
                _raise_blocked(h4, f"{series}/{view_index}: P0 fused pre-resize map parity failed")

            source_resized = torch_capture.functional.after_resize[0]
            if source_resized.ndim != 4 or source_resized.shape[1] != 1:
                _raise_blocked(h4, f"{series}/{view_index}: captured P0 resize output has an invalid shape")
            source_resized = np.squeeze(source_resized, axis=1)
            check_resized = _compare_arrays(
                source_resized,
                explicit_maps,
                "fused post-resize map",
                h4.PARITY_TOLERANCE,
            )
            parity["checks"]["fused_after_resize"] = check_resized
            if not check_resized["pass"]:
                _raise_blocked(h4, f"{series}/{view_index}: P0 post-resize map parity failed")

            explicit_vectors = p0.window_vectors(explicit_maps, model_utils)
            source_vector_check = _compare_arrays(
                source_vectors,
                explicit_vectors,
                "official P0 window vector",
                h4.PARITY_TOLERANCE,
            )
            parity["checks"]["official_window_vector"] = source_vector_check
            source_vectors = np.asarray(source_vectors)
            if (
                not source_vector_check["pass"]
                or source_vectors.shape != (1, h4.PIXEL_WIDTH)
                or not np.isfinite(source_vectors).all()
            ):
                _raise_blocked(h4, f"{series}/{view_index}: official P0 vector parity/finite check failed")

            # Per-branch diagnostics are a declared extension, not official
            # source parity. Sanitize each branch before interpolation, while
            # conservatively tracking every source pixel that can affect each
            # resized column and its top-quarter row aggregate.
            branch_vectors: dict[str, np.ndarray] = {}
            branch_pixel_support: dict[str, np.ndarray] = {}
            for branch, branch_map in explicit_branches.items():
                branch_support = expected_support[branch]
                if np.isinf(branch_map).any() or not np.array_equal(np.isfinite(branch_map[0]), branch_support):
                    _raise_blocked(h4, f"{series}/{view_index}: diagnostic {branch} raw support is invalid")
                safe_map = np.nan_to_num(branch_map, nan=0.0, posinf=0.0, neginf=0.0)
                branch_tensor = torch.from_numpy(safe_map).unsqueeze(1)
                branch_resized = torch.nn.functional.interpolate(
                    branch_tensor,
                    size=(h4.PIXEL_WIDTH, h4.PIXEL_WIDTH),
                    mode="bilinear",
                ).squeeze(1).cpu()
                branch_vectors[branch] = np.asarray(p0.window_vectors(branch_resized, model_utils))
                resized_support = numerics.bilinear_valid_support(branch_support, (h4.PIXEL_WIDTH, h4.PIXEL_WIDTH))
                # aggregate_anomaly_map takes the top 25% of rows, so any
                # unsupported row could be selected and invalidates the column.
                branch_pixel_support[branch] = numerics.top_fraction_column_support(resized_support, 0.25)
                if branch_vectors[branch].shape != (1, h4.PIXEL_WIDTH) or not np.isfinite(branch_vectors[branch]).all():
                    _raise_blocked(h4, f"{series}/{view_index}: diagnostic {branch} vector is invalid")
                branch_vectors[branch][0, ~branch_pixel_support[branch]] = np.nan

            fine, mask = _project_vector(h4, source_vectors, view_index, n_windows, T)
            p0_projected = np.asarray(
                p0.local_stitch_align(source_vectors, [view_index], n_windows, T, evaluation)
            )
            p0_mask = np.isfinite(p0_projected)
            projection_finite_exact = np.array_equal(mask, p0_mask)
            projection_delta = (
                float(np.max(np.abs(fine[mask] - p0_projected[p0_mask])))
                if projection_finite_exact and mask.any()
                else math.inf
            )
            projection_check = {
                "shape_exact": fine.shape == (T,) and p0_projected.shape == (T,),
                "dtype_exact": fine.dtype == p0_projected.dtype,
                "mask_exact": projection_finite_exact,
                "finite_exact": projection_finite_exact,
                "max_abs": projection_delta if math.isfinite(projection_delta) else None,
                "pass": bool(
                    fine.shape == (T,)
                    and p0_projected.shape == (T,)
                    and fine.dtype == p0_projected.dtype
                    and projection_finite_exact
                    and mask.any()
                    and math.isfinite(projection_delta)
                    and projection_delta <= h4.PARITY_TOLERANCE
                ),
            }
            parity["checks"]["pixel_to_time_projection"] = projection_check
            if not projection_check["pass"]:
                _raise_blocked(h4, f"{series}/{view_index}: H4/P0 projection parity failed")
            if np.isinf(fine[mask]).any() or not np.isfinite(fine[mask]).all():
                _raise_blocked(h4, f"{series}/{view_index}: official projection has invalid observed scores")

            branch_time: dict[str, np.ndarray] = {}
            branch_time_support: dict[str, np.ndarray] = {}
            for branch, vector in branch_vectors.items():
                aligned = np.asarray(p0.local_stitch_align(vector, [view_index], n_windows, T, evaluation))
                local_support = numerics.diagnostic_time_support(
                    branch_pixel_support[branch], view_index, n_windows, T,
                )
                if aligned.shape != (T,) or np.isinf(aligned).any() or not np.array_equal(np.isfinite(aligned), local_support):
                    _raise_blocked(h4, f"{series}/{view_index}: diagnostic {branch} projection support differs")
                branch_time[branch] = aligned
                branch_time_support[branch] = local_support
            diagnostic_mask = mask & np.logical_and.reduce(list(branch_time_support.values()))
            if np.any(diagnostic_mask & ~mask):
                _raise_blocked(h4, f"{series}/{view_index}: diagnostic support exceeds official P0 mask")
            # Ranks use one common valid support. Missing positions remain NaN
            # in every diagnostic and cannot synthesize branch disagreement.
            for branch in branch_time:
                branch_time[branch] = np.asarray(branch_time[branch], dtype=np.float64).copy()
                branch_time[branch][~diagnostic_mask] = np.nan
            edge = _edge_by_time(h4, view_index, n_windows, T, mask)
            if not np.array_equal(np.isfinite(edge), mask):
                _raise_blocked(h4, f"{series}/{view_index}: exact pixel-edge geometry mask differs")

            parity["diagnostic_support"] = {
                "common_time": _support_summary(diagnostic_mask),
                "branch_valid_columns": {
                    branch: _support_summary(support)
                    for branch, support in branch_pixel_support.items()
                },
            }
            parity["pass"] = all(item.get("pass") is True for item in parity["checks"].values())
            parity["source"] = {
                "p0_harness_sha256": h4.P0_SHA256,
                "map_function": "score_windows",
                "vector_function": "window_vectors",
                "projection_function": "local_stitch_align",
                "branch_diagnostics_are_official": False,
            }
            parity_records.append(dict(parity))
            return {
                # Policy-level MEAN controls must merge the original native
                # 240-pixel vectors before the nonlinear time projection.
                # This vector is process-local scoring input, never metadata.
                "vector": np.asarray(source_vectors[0]).copy(),
                "fine": fine,
                "branches": branch_time,
                "mask": mask,
                "diagnostic_mask": diagnostic_mask,
                "edge": edge,
                "parity": dict(parity),
            }
        except Exception as exc:
            if not any(item.get("view") == view and item.get("pass") is False for item in parity_records):
                parity["error"] = f"{type(exc).__name__}: {exc}"
                parity_records.append(dict(parity))
            raise

    parity_records: list[dict[str, Any]] = []
    scorer.parity_records = parity_records
    return scorer
