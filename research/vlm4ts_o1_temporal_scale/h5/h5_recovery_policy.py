"""Separately versioned label-free H5 policy with explicit diagnostic support.

This module owns only deterministic window geometry, paid-view access,
sequential policy traces, component admission, and pre-label score bundles.
Scoring, labels, authorization, and persistence belong to the sibling runner.
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import pathlib
import time
from functools import lru_cache
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np


HERE = pathlib.Path(__file__).resolve().parent
H4_PATH = HERE.parent / "h4" / "h4_cpu_harness.py"
CONTRACTS_PATH = HERE / "h5_cpu_contracts.py"

SERIES = (
    "A3Benchmark-TS2", "A3Benchmark-TS4", "A3Benchmark-TS5",
    "A3Benchmark-TS13", "A3Benchmark-TS23",
)
SERIES_SET = frozenset(SERIES)
BRANCHES = ("large", "mid", "patch")
ALPHAS = (0.01, 0.1, 0.001)
Z_ALPHA = {0.01: 2.3263478740408408, 0.1: 1.2815515655446004, 0.001: 3.0902323061678132}
E16_SENTINEL = "EWMA16"
SCAN_WINDOWS = (1, 7, 29, 61, 241)
ARM_NAMES = (
    "COARSE", "B", "G3", "G3m", "G4", "GATE_OPEN", "BRANCH_ONLY",
    "S10", "P5", "UNIFORM10", "RANDOM10", "GREEDY", "OR", "MAX_E16",
    "REP_RAW", "REP_E7", "REP_E16", "CON_E16", "REP_SCAN", "CON_SCAN",
    "HYSTERESIS", "HARD_NMS", "SOFT_NMS",
)


class PolicyBlocked(RuntimeError):
    """Raised when a frozen no-label policy precondition fails."""


def _load_module(path: pathlib.Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise PolicyBlocked(f"cannot load fixed policy utility: {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def _h4() -> Any:
    """Load pinned H4 utilities by path without editing their module globals."""
    before = {key: os.environ.get(key) for key in (
        "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    )}
    try:
        return _load_module(H4_PATH, "h5_readonly_h4_policy_utils")
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@lru_cache(maxsize=1)
def _contracts() -> Any:
    return _load_module(CONTRACTS_PATH, "h5_readonly_contract_helpers")


@lru_cache(maxsize=1)
def _p0_stitch() -> Any:
    h4 = _h4()
    return h4._load_module(h4.P0_PATH, "h5_readonly_p0_stitch_helper")


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= float(deadline):
        raise PolicyBlocked("H5 policy deadline expired")


class PaidViewBroker:
    """Per-policy unique-view accounting that charges before calling scorer.

    A whole-cache scorer may exist behind ``scorer``. Its return value is
    reachable only through ``acquire`` after the view has been charged, or
    ``read`` after that same broker has already paid for the view.
    """

    def __init__(
        self,
        policy_name: str,
        scorer: Callable[[int], Mapping[str, Any]],
        *,
        max_views: int = 10,
        allowed_views: Iterable[int] | None = None,
        series_id: str | None = None,
        on_progress: Callable[[Mapping[str, Any]], None] | None = None,
        progress_context: Callable[[], Mapping[str, Any]] | None = None,
    ) -> None:
        if not policy_name or not callable(scorer):
            raise ValueError("a named policy and scorer callback are required")
        if isinstance(max_views, bool) or not isinstance(max_views, int) or max_views < 0:
            raise ValueError("view budget must be a nonnegative integer")
        self.policy_name = str(policy_name)
        self._scorer = scorer
        self.max_views = max_views
        self.series_id = str(series_id or "")
        self._on_progress = on_progress
        self._progress_context = progress_context
        self._allowed = None if allowed_views is None else frozenset(int(v) for v in allowed_views)
        self._paid: set[int] = set()
        self._scores: dict[int, Mapping[str, Any]] = {}
        self._failed: set[int] = set()

    @property
    def paid_views(self) -> set[int]:
        return set(self._paid)

    @property
    def score_failures(self) -> set[int]:
        return set(self._failed)

    def emit_progress(
        self,
        event: str,
        view: int | None,
        decision: Mapping[str, Any] | None = None,
    ) -> None:
        if self._on_progress is None:
            return
        if event not in {"paid_view_charged", "action_decided"}:
            raise ValueError("unsupported H5 progress event")
        context = dict(self._progress_context() if self._progress_context is not None else {})
        raw_roles = context.get("view_roles", {})
        roles = {str(key): value for key, value in raw_roles.items()}
        if event == "paid_view_charged":
            roles = {key: role for key, role in roles.items() if int(key) in self._paid}
        payload = {
            "series_id": self.series_id,
            "policy": self.policy_name,
            "event": event,
            "view": None if view is None else int(view),
            "paid_views": sorted(int(item) for item in self._paid),
            "actions": _json_safe(context.get("actions", [])),
            "view_roles": roles,
        }
        if decision is not None:
            payload["decision"] = _json_safe(decision)
        self._on_progress(payload)

    def acquire(self, view: int) -> Mapping[str, Any]:
        if isinstance(view, bool) or not isinstance(view, (int, np.integer)):
            raise ValueError("paid view index must be an integer")
        view = int(view)
        if self._allowed is not None and view not in self._allowed:
            raise ValueError("view is outside this policy's declared geometry")
        if view in self._paid:
            raise ValueError("view was already paid")
        if len(self._paid) >= self.max_views:
            raise ValueError("unique-view budget is exhausted")
        # The payment is visible before the scoring callback can inspect data.
        self._paid.add(view)
        self.emit_progress("paid_view_charged", view)
        try:
            result = self._scorer(view)
        except BaseException:
            self._failed.add(view)
            raise
        if not isinstance(result, Mapping):
            self._failed.add(view)
            raise PolicyBlocked("scorer must return a per-view mapping")
        self._scores[view] = result
        return result

    def read(self, view: int) -> Mapping[str, Any]:
        view = int(view)
        if view not in self._paid:
            raise ValueError(f"view {view} is not paid by policy {self.policy_name}")
        if view in self._failed or view not in self._scores:
            raise PolicyBlocked(f"paid view {view} has no successful score")
        return self._scores[view]


def _finite_vector(values: Any, name: str, length: int | None = None) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise PolicyBlocked(f"{name} must be a finite one-dimensional vector")
    if length is not None and result.shape != (length,):
        raise PolicyBlocked(f"{name} length does not match the fixed sequence")
    return result


def _time_masks(n_windows: int, T: int) -> dict[int, np.ndarray]:
    h4 = _h4()
    masks: dict[int, np.ndarray] = {}
    ones = np.ones(h4.PIXEL_WIDTH, dtype=np.float64)
    for view in range(n_windows):
        pixels, observed = h4.merge_pixel_maps([ones], [view], n_windows, "MEAN")[:2]
        _values, time_mask = h4.align_global_to_time(pixels, observed, n_windows, T)
        masks[view] = np.asarray(time_mask, dtype=bool)
    return masks


def _greedy_coverage(
    weights: np.ndarray,
    masks: Mapping[int, np.ndarray],
    n_windows: int,
    count: int = 10,
) -> list[int]:
    selected: list[int] = []
    covered = np.zeros_like(weights, dtype=bool)
    for _ in range(count):
        candidates = [
            view for view in range(n_windows)
            if view not in selected and all(abs(view - prior) >= 4 for prior in selected)
        ]
        if not candidates:
            raise PolicyBlocked("GREEDY cannot select ten views with the fixed spacing")
        gains = {
            view: float(weights[masks[view] & ~covered].sum())
            for view in candidates
        }
        # Fixed tie rule: smaller legal index.
        chosen = min(candidates, key=lambda view: (-gains[view], view))
        selected.append(chosen)
        covered |= masks[chosen]
    return selected


def build_geometry(coarse: Sequence[float], nB: int, series: str, T: int) -> dict[str, Any]:
    """Build fixed H4/P0 geometry, H5 allocations, and the shared M12 pool."""
    if series not in SERIES_SET:
        raise PolicyBlocked("series is outside the fixed five-series allowlist")
    if isinstance(nB, bool) or not isinstance(nB, (int, np.integer)) or nB < 10:
        raise PolicyBlocked("nB must be a legal positive window count")
    if isinstance(T, bool) or not isinstance(T, (int, np.integer)) or T <= 0:
        raise PolicyBlocked("T must be a positive integer")
    values = _finite_vector(coarse, "coarse score", int(T))
    h4 = _h4()
    contracts = _contracts()
    nB = int(nB)
    expected_nB = (len(values) - contracts.WINDOW_WIDTH) // contracts.WINDOW_STRIDE + 1
    if nB != expected_nB:
        raise PolicyBlocked("coarse length does not match the fixed w28/stride7 grid")

    candidates, maxima = h4._top_candidates(values, nB)
    k10 = sorted(candidates, key=lambda view: (-float(maxima[view]), int(view)))
    anchors = sorted(candidates, key=lambda view: (-float(maxima[view]), int(view)))[:5]
    view_sets = h4._view_sets_from_selection(candidates, anchors, nB, series)
    weights_raw = np.maximum(values - float(np.median(values)), 0.0)
    weight_total = float(weights_raw.sum())
    weights = weights_raw / weight_total if weight_total > 0.0 else np.full(T, 1.0 / T, dtype=np.float64)

    # Exact P0 global pixel overlap and interpolation-endpoint mask for every
    # legal w28 view; retain only this small legal geometry set in the result.
    all_masks = _time_masks(nB, T)
    view_sets["GREEDY"] = _greedy_coverage(weights, all_masks, nB, 10)
    possible = set(view for config in view_sets.values() for view in config)
    for anchor in k10:
        possible.update(view for view in (anchor - 1, anchor + 1) if 0 <= view < nB)
    possible_views = sorted(int(view) for view in possible)

    h4_excluded = h4._near_exclusion(possible_views, nB)
    eligible_pool = sorted(set(range(nB)) - h4_excluded)
    if len(eligible_pool) < 12:
        raise PolicyBlocked(f"common candidate-excluded M12 pool has {len(eligible_pool)} < 12")
    memory_positions = h4.memory_positions(
        nB, {"H5_REFERENCE_UNION": possible_views}, series, count=12,
    )
    memory_exclusion = {
        "reference_union": possible_views,
        "excluded_indices": sorted(int(view) for view in h4_excluded),
        "eligible_pool": eligible_pool,
        "memory_positions": [int(view) for view in memory_positions],
        "seed": int(h4.MEMORY_SEED),
        "exclusion_radius": int(h4.CANDIDATE_EXCLUSION),
    }
    return {
        "n_windows": nB,
        "T": int(T),
        "k10": [int(view) for view in k10],
        "k10_priority": [int(view) for view in k10],
        "view_sets": {name: [int(view) for view in views] for name, views in view_sets.items()},
        "possible_views": possible_views,
        "masks": {view: all_masks[view] for view in possible_views},
        "memory_exclusion": memory_exclusion,
        "coarse_window_maxima": {int(view): float(maxima[view]) for view in candidates},
        "coarse_weights": weights,
    }


def _json_safe(value: Any) -> Any:
    """Convert diagnostics to metadata without serializing raw score arrays."""
    if isinstance(value, np.ndarray):
        finite = np.isfinite(value) if np.issubdtype(value.dtype, np.number) else None
        return {
            "array_metadata_only": True,
            "shape": [int(x) for x in value.shape],
            "dtype": str(value.dtype),
            "finite_count": int(finite.sum()) if finite is not None else None,
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        if isinstance(value, (set, frozenset)):
            items = sorted(items, key=lambda item: str(item))
        return [_json_safe(item) for item in items]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _mask_digest(mask: Sequence[bool]) -> str:
    values = np.asarray(mask, dtype=bool)
    return hashlib.sha256(values.tobytes()).hexdigest()


def _mask_summary(mask: Sequence[bool]) -> dict[str, Any]:
    values = np.asarray(mask, dtype=bool)
    return {
        "count": int(values.sum()),
        "sha256": _mask_digest(values),
    }


def _union_mask(view_indices: Iterable[int], masks: Mapping[int, np.ndarray], T: int) -> np.ndarray:
    result = np.zeros(T, dtype=bool)
    for view in view_indices:
        result |= masks[int(view)]
    return result


def _validate_payload(
    result: Mapping[str, Any], view: int, geometry: Mapping[str, Any], T: int,
) -> dict[str, Any]:
    required = {"fine", "branches", "mask", "diagnostic_mask", "edge", "parity", "vector"}
    if set(result) != required:
        raise PolicyBlocked(f"view {view} scorer payload differs from the fixed score contract")
    mask = np.asarray(result["mask"], dtype=bool)
    expected_mask = np.asarray(geometry["masks"][int(view)], dtype=bool)
    if mask.shape != (T,) or not np.array_equal(mask, expected_mask):
        raise PolicyBlocked(f"view {view} scorer mask differs from P0 projected geometry")
    fine = np.asarray(result["fine"], dtype=np.float64)
    if fine.shape != (T,) or np.isinf(fine).any() or not np.isfinite(fine[mask]).all() or np.isfinite(fine[~mask]).any():
        raise PolicyBlocked(f"view {view} fine score/mask has invalid finite support")
    diagnostic_mask = np.asarray(result["diagnostic_mask"], dtype=bool)
    if diagnostic_mask.shape != (T,) or np.any(diagnostic_mask & ~mask):
        raise PolicyBlocked(f"view {view} diagnostic support is outside official P0 support")
    branches_raw = result["branches"]
    if not isinstance(branches_raw, Mapping) or set(branches_raw) != set(BRANCHES):
        raise PolicyBlocked(f"view {view} must return the three fixed branch diagnostics")
    branches: dict[str, np.ndarray] = {}
    for name in BRANCHES:
        values = np.asarray(branches_raw[name], dtype=np.float64)
        if (
            values.shape != (T,)
            or np.isinf(values).any()
            or not np.isfinite(values[diagnostic_mask]).all()
            or np.isfinite(values[~diagnostic_mask]).any()
        ):
            raise PolicyBlocked(f"view {view} branch {name} has invalid diagnostic finite support")
        branches[name] = values
    edge = np.asarray(result["edge"], dtype=np.float64)
    if edge.shape != (T,) or np.isinf(edge).any() or not np.isfinite(edge[mask]).all() or np.isfinite(edge[~mask]).any():
        raise PolicyBlocked(f"view {view} edge diagnostics have invalid finite support")
    if np.any((edge[mask] < 0.0) | (edge[mask] > 1.0)):
        raise PolicyBlocked(f"view {view} edge exposure must be in [0,1]")
    vector = np.asarray(result["vector"], dtype=np.float64)
    if vector.shape != (240,) or not np.isfinite(vector).all():
        raise PolicyBlocked(f"view {view} native P0 vector must be finite with width 240")
    projected = _p0_stitch().local_stitch_align(
        vector[None, :], [int(view)], int(geometry["n_windows"]), T, None,
    )
    projected_mask = np.isfinite(projected)
    if not np.array_equal(projected_mask, mask):
        raise PolicyBlocked(f"view {view} fine mask differs from its native P0 vector projection")
    if not np.allclose(projected[mask], fine[mask], rtol=0.0, atol=1e-6):
        raise PolicyBlocked(f"view {view} fine vector differs from its native P0 vector projection")
    return {
        "fine": fine,
        "branches": branches,
        "mask": mask,
        "diagnostic_mask": diagnostic_mask,
        "edge": edge,
        "vector": vector,
        "parity": _json_safe(result["parity"]),
    }


def _paid_score(
    broker: PaidViewBroker,
    view: int,
    geometry: Mapping[str, Any],
    T: int,
    deadline: float,
) -> Mapping[str, Any]:
    _check_deadline(deadline)
    if int(view) not in geometry["masks"]:
        raise PolicyBlocked(f"policy requested view {view} outside predeclared geometry")
    return _validate_payload(broker.acquire(int(view)), int(view), geometry, T)


def _cached_paid_score(broker: PaidViewBroker, view: int) -> Mapping[str, Any]:
    return broker.read(int(view))


def _mean_view_scores(
    scores: Mapping[int, Mapping[str, Any]], view_indices: Iterable[int], T: int,
) -> tuple[np.ndarray, np.ndarray]:
    views = [int(view) for view in view_indices]
    if len(views) != len(set(views)):
        raise PolicyBlocked("MEAN comparator cannot receive duplicate view vectors")
    if not views:
        return np.full(T, np.nan, dtype=np.float64), np.zeros(T, dtype=bool)
    vectors = np.stack([np.asarray(scores[view]["vector"], dtype=np.float64) for view in views])
    h4 = _h4()
    n_windows = (T - h4.TIME_WIDTH) // h4.TIME_STEP + 1
    global_values, observed_pixels, _multiplicity = h4.merge_pixel_maps(vectors, views, n_windows, "MEAN")
    result, observed = h4.align_global_to_time(global_values, observed_pixels, n_windows, T)
    p0 = _p0_stitch().local_stitch_align(vectors, views, n_windows, T, None)
    p0_mask = np.isfinite(p0)
    if not np.array_equal(p0_mask, observed):
        raise PolicyBlocked("H4 MEAN and unchanged P0 MEAN pixel-to-time masks differ")
    if not np.allclose(p0[observed], result[observed], rtol=0.0, atol=1e-6):
        raise PolicyBlocked("H4 MEAN and unchanged P0 MEAN pixel-to-time scores differ")
    return np.asarray(result, dtype=np.float64), np.asarray(observed, dtype=bool)


def _average_rank(values: Sequence[float]) -> np.ndarray:
    """One-based average-tie ranks divided by N; constants map to 0.5."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise PolicyBlocked("branch ranking requires a finite nonempty vector")
    if np.all(array == array[0]):
        return np.full(len(array), 0.5, dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and array[order[end]] == array[order[start]]:
            end += 1
        average_one_based_rank = ((start + 1) + end) / 2.0
        ranks[order[start:end]] = average_one_based_rank / len(array)
        start = end
    return ranks


def _rank_data(record: Mapping[str, Any]) -> dict[str, np.ndarray]:
    mask = np.asarray(record["mask"], dtype=bool)
    result: dict[str, np.ndarray] = {}
    common = mask & np.asarray(record["diagnostic_mask"], dtype=bool)
    for name in BRANCHES:
        values = np.asarray(record["branches"][name], dtype=np.float64)
        ranks = np.full(mask.shape, np.nan, dtype=np.float64)
        # Empty common support is a valid fail-closed diagnostic state: keep
        # all ranks missing so gains are empty/zero and branch admission stops.
        if common.any():
            ranks[common] = _average_rank(values[common])
        result[name] = ranks
    return result


def _view_peak(view: int, score: Mapping[str, Any]) -> int:
    h4 = _h4()
    start = int(view) * h4.TIME_STEP
    end = start + h4.TIME_WIDTH
    mask = np.asarray(score["mask"], dtype=bool)
    eligible = mask & (np.arange(len(mask)) >= start) & (np.arange(len(mask)) < end)
    indices = np.flatnonzero(eligible)
    if not len(indices):
        raise PolicyBlocked(f"paid anchor {view} has no projected points inside its frozen w28 support")
    values = np.asarray(score["fine"], dtype=np.float64)[indices]
    return int(indices[int(np.argmax(values))])


def _view_metric(
    view: int,
    score: Mapping[str, Any],
) -> dict[str, Any]:
    rank_data = _rank_data(score)
    d = np.maximum.reduce([rank_data[name] for name in BRANCHES]) - np.minimum.reduce([rank_data[name] for name in BRANCHES])
    common = np.asarray(score["mask"], dtype=bool) & np.asarray(score["diagnostic_mask"], dtype=bool)
    # A neutral zero outside common support is metadata/math-safe; callers must
    # still use the explicit diagnostic mask for any gain or admission.
    d[~common] = 0.0
    return {
        "peak_time": _view_peak(view, score),
        "rank_data": rank_data,
        "disagreement": d,
    }


def _coverage_can_pass(
    current_views: Iterable[int],
    candidate_views: Iterable[int],
    remaining_slots: int,
    k10: Sequence[int],
    masks: Mapping[int, np.ndarray],
    s10_mask: np.ndarray,
) -> bool:
    current = _union_mask(current_views, masks, len(s10_mask))
    candidate = _union_mask(candidate_views, masks, len(s10_mask))
    possible = current | candidate
    used = set(int(v) for v in current_views) | set(int(v) for v in candidate_views)
    next_new = [int(v) for v in k10 if int(v) not in used]
    for view in next_new[: max(0, int(remaining_slots))]:
        possible |= masks[view]
    denominator = int(np.count_nonzero(s10_mask))
    return denominator > 0 and int(np.count_nonzero(possible)) >= math.ceil(0.8 * denominator)


def _next_new_anchor(ledger: Mapping[str, Any]) -> int | None:
    paid = set(int(v) for v in ledger["paid_views"])
    return next((int(view) for view in ledger["original_k10"] if int(view) not in paid), None)


def _paid_peaks(
    ledger: Mapping[str, Any], scores: Mapping[int, Mapping[str, Any]],
) -> dict[int, int]:
    roles = ledger["view_roles"]
    return {
        int(view): _view_peak(int(view), scores[int(view)])
        for view in ledger["original_k10"]
        if int(view) in ledger["paid_views"]
        and roles.get(str(int(view))) == "new_anchor"
        and int(view) in scores
    }


def _verification_candidates(
    ledger: Mapping[str, Any],
    scores: Mapping[int, Mapping[str, Any]],
    weights: np.ndarray,
    tau_raw: float,
    masks: Mapping[int, np.ndarray],
    s10_mask: np.ndarray,
    remaining_slots: int,
) -> list[dict[str, Any]]:
    h5 = _contracts()
    paid = set(int(v) for v in ledger["paid_views"])
    roles = ledger["view_roles"]
    peaks = _paid_peaks(ledger, scores)
    verified = set(int(v) for v in ledger["verified_anchors"])
    result = []
    for anchor in ledger["original_k10"]:
        anchor = int(anchor)
        if anchor not in paid or roles.get(str(anchor)) != "new_anchor" or anchor in verified:
            continue
        q = h5.verification_view(anchor, peaks[anchor], paid, int(ledger["n_windows"]))
        if q is None:
            continue
        if not _coverage_can_pass(paid, [q], remaining_slots, ledger["original_k10"], masks, s10_mask):
            continue
        metric = _view_metric(anchor, scores[anchor])
        anchor_score = scores[anchor]
        verification_support = (
            np.asarray(anchor_score["mask"], dtype=bool)
            & np.asarray(anchor_score["diagnostic_mask"], dtype=bool)
            & np.asarray(masks[int(q)], dtype=bool)
            & (np.asarray(anchor_score["fine"], dtype=np.float64) > tau_raw)
        )
        gain_terms = (
            weights
            * np.asarray(metric["disagreement"], dtype=np.float64)
            * np.asarray(anchor_score["edge"], dtype=np.float64)
        )
        verification_gain = float(gain_terms[verification_support].sum())
        result.append({
            "type": "verify", "anchor": anchor, "view": int(q),
            "gain": verification_gain,
            "threshold_exceedance_count": int(np.count_nonzero(verification_support)),
        })
    return result


def _new_candidate(
    ledger: Mapping[str, Any],
    weights: np.ndarray,
    masks: Mapping[int, np.ndarray],
    s10_mask: np.ndarray,
    remaining_slots: int,
) -> dict[str, Any] | None:
    view = _next_new_anchor(ledger)
    if view is None or not _coverage_can_pass(ledger["paid_views"], [view], remaining_slots, ledger["original_k10"], masks, s10_mask):
        return None
    current = _union_mask(ledger["paid_views"], masks, len(weights))
    gain = float(weights[masks[view] & ~current].sum())
    return {"type": "new", "view": int(view), "gain": gain}


def _select_b_actions(
    record: Mapping[str, Any],
    scorer: Callable[[int], Mapping[str, Any]],
    tau_raw: float,
    deadline: float,
    on_progress: Callable[[Mapping[str, Any]], None] | None = None,
    series: str | None = None,
) -> tuple[dict[str, Any], dict[int, Mapping[str, Any]], dict[str, Any]]:
    geometry = record["geometry"]
    T = int(record["T"])
    k10 = [int(v) for v in geometry["k10"]]
    n_windows = int(record["nB"])
    h5 = _contracts()
    masks = geometry["masks"]
    s10_mask = _union_mask(geometry["view_sets"]["S10"], masks, T)
    weights = np.asarray(geometry["coarse_weights"], dtype=np.float64)
    ledger = h5.initial_action_ledger(k10, n_windows)
    scores: dict[int, Mapping[str, Any]] = {}
    decisions: list[dict[str, Any]] = []
    broker = PaidViewBroker(
        "B", scorer, max_views=10, allowed_views=geometry["possible_views"],
        series_id=series or record.get("series"), on_progress=on_progress,
        progress_context=lambda: {"view_roles": ledger["view_roles"], "actions": ledger["actions"]},
    )
    for view in k10[:8]:
        scores[int(view)] = _paid_score(broker, int(view), geometry, T, deadline)

    for round_index in range(9, 11):
        _check_deadline(deadline)
        remaining_after = 10 - round_index
        candidates: list[dict[str, Any]] = []
        new = _new_candidate(ledger, weights, masks, s10_mask, remaining_after)
        if new is not None:
            candidates.append(new)
        candidates.extend(_verification_candidates(
            ledger, scores, weights, tau_raw, masks, s10_mask, remaining_after,
        ))
        if not candidates:
            raise PolicyBlocked("B has no legal next action that can retain the fixed coverage floor")
        chosen = min(candidates, key=lambda item: (
            -float(item["gain"]), 0 if item["type"] == "new" else 1,
            int(item.get("view", item.get("anchor", -1))),
        ))
        decisions.append({
            "round": int(round_index),
            "eligible": [{key: value for key, value in item.items()} for item in candidates],
            "chosen_type": chosen["type"],
            "chosen_view": int(chosen["view"]),
            "chosen_anchor": int(chosen["anchor"]) if chosen["type"] == "verify" else None,
            "chosen_gain": float(chosen["gain"]),
            "paid_views_before": sorted(int(view) for view in ledger["paid_views"]),
        })
        peaks = _paid_peaks(ledger, scores)
        action = {"type": chosen["type"], "view": int(chosen["view"])}
        if chosen["type"] == "verify":
            action["anchor"] = int(chosen["anchor"])
        ledger = h5.action_ledger_step(ledger, action, peaks)
        broker.emit_progress("action_decided", int(chosen["view"]), {
            "round": int(round_index),
            "chosen_type": chosen["type"],
            "chosen_view": int(chosen["view"]),
            "chosen_anchor": int(chosen["anchor"]) if chosen["type"] == "verify" else None,
            "chosen_gain": float(chosen["gain"]),
            "eligible": [
                {key: item.get(key) for key in ("type", "view", "anchor", "gain")}
                for item in candidates
            ],
        })
        scores[int(chosen["view"])] = _paid_score(broker, int(chosen["view"]), geometry, T, deadline)

    final_mask = _union_mask(ledger["paid_views"], masks, T)
    if int(final_mask.sum()) < math.ceil(0.8 * int(s10_mask.sum())):
        raise PolicyBlocked("B final acquired geometry fails the frozen .8 S10 coverage floor")
    verify_count = sum(item["type"] == "verify" for item in ledger["actions"])
    meta = {
        "name": "B",
        "status": "H5_NO_ACTION_FOR_SERIES" if verify_count == 0 else "COMPLETE",
        "ledger": ledger,
        "decisions": decisions,
        "scores": scores,
        "broker": broker,
        "coverage_mask": final_mask,
        "anchor_eligible_mask": _union_mask(
            [int(view) for view, role in ledger["view_roles"].items() if role == "new_anchor"], masks, T,
        ),
    }
    return ledger, scores, meta


def _run_fixed_priority_policy(
    name: str,
    series: str,
    record: Mapping[str, Any],
    scorer: Callable[[int], Mapping[str, Any]],
    deadline: float,
    schedule: Sequence[str] | None = None,
    on_progress: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run independent G3 or sequential own-state G3m."""
    h5 = _contracts()
    geometry = record["geometry"]
    T, n_windows = int(record["T"]), int(record["nB"])
    k10 = [int(v) for v in geometry["k10"]]
    masks = geometry["masks"]
    s10_mask = _union_mask(geometry["view_sets"]["S10"], masks, T)
    ledger = h5.initial_action_ledger(k10, n_windows)
    scores: dict[int, Mapping[str, Any]] = {}
    traces: list[dict[str, Any]] = []
    broker = PaidViewBroker(
        name, scorer, max_views=10, allowed_views=geometry["possible_views"],
        series_id=series, on_progress=on_progress,
        progress_context=lambda: {"view_roles": ledger["view_roles"], "actions": ledger["actions"]},
    )
    for view in k10[:8]:
        scores[int(view)] = _paid_score(broker, int(view), geometry, T, deadline)
    actions = list(schedule or ("verify", "verify"))
    if len(actions) != 2 or any(kind not in {"new", "verify"} for kind in actions):
        raise PolicyBlocked(f"{name} requires the two fixed round-9/10 actions")
    used_g3_anchors: set[int] = set()
    for round_index, kind in enumerate(actions, start=9):
        _check_deadline(deadline)
        remaining_after = 10 - round_index
        selected: dict[str, Any] | None = None
        if name == "G3" and kind == "verify":
            eligible_origins = [int(view) for view in k10[:8] if int(view) not in used_g3_anchors]
            priority = sorted(eligible_origins, key=lambda view: (
                hashlib.sha256(f"20261025:{series}:G3:{view}".encode("utf-8")).digest(), view,
            ))
            if priority:
                anchor = priority[0]
                peak = _view_peak(anchor, scores[anchor])
                q = h5.verification_view(anchor, peak, ledger["paid_views"], n_windows)
                if q is not None and _coverage_can_pass(ledger["paid_views"], [q], remaining_after, k10, masks, s10_mask):
                    selected = {"type": "verify", "anchor": anchor, "view": int(q), "priority": "SHA256_G3"}
                used_g3_anchors.add(anchor)
        elif name == "G3m" and kind == "verify":
            peaks = _paid_peaks(ledger, scores)
            eligible_origins = []
            for anchor, peak in peaks.items():
                if anchor in ledger["verified_anchors"]:
                    continue
                q = h5.verification_view(anchor, peak, ledger["paid_views"], n_windows)
                if q is not None and _coverage_can_pass(ledger["paid_views"], [q], remaining_after, k10, masks, s10_mask):
                    eligible_origins.append(anchor)
            priority = sorted(eligible_origins, key=lambda view: (
                hashlib.sha256(f"20261025:{series}:G3m:{round_index}:{view}".encode("utf-8")).digest(), view,
            ))
            if priority:
                anchor = priority[0]
                q = h5.verification_view(anchor, peaks[anchor], ledger["paid_views"], n_windows)
                assert q is not None
                selected = {"type": "verify", "anchor": anchor, "view": int(q), "priority": "SHA256_G3M"}
        if kind == "new":
            view = _next_new_anchor(ledger)
            if view is not None and _coverage_can_pass(ledger["paid_views"], [view], remaining_after, k10, masks, s10_mask):
                selected = {"type": "new", "view": int(view), "priority": "K10_NEXT"}
            elif name == "G3m":
                ledger["status"] = "NOT_COMPARABLE"
        elif selected is None and name == "G3":
            # G3 fixes an invalid randomized verify slot as the next K10 new view.
            view = _next_new_anchor(ledger)
            if view is not None and _coverage_can_pass(ledger["paid_views"], [view], remaining_after, k10, masks, s10_mask):
                selected = {"type": "new", "view": int(view), "priority": "VERIFY_FALLBACK_NEXT_NEW"}

        if selected is None:
            ledger["status"] = "NOT_COMPARABLE"
            failed_action = {"round": int(round_index), "type": kind, "status": "NOT_COMPARABLE"}
            ledger["actions"].append(failed_action)
            traces.append({"round": int(round_index), "type": kind, "status": "NOT_COMPARABLE", "eligible_origins": sorted(eligible_origins) if kind == "verify" else []})
            broker.emit_progress("action_decided", None, {
                "round": int(round_index), "requested_type": kind,
                "status": "NOT_COMPARABLE",
                "eligible_origins": sorted(eligible_origins) if kind == "verify" else [],
            })
            break
        peaks = _paid_peaks(ledger, scores)
        action = {"type": selected["type"], "view": int(selected["view"])}
        if selected["type"] == "verify":
            action["anchor"] = int(selected["anchor"])
        ledger = h5.action_ledger_step(ledger, action, peaks)
        broker.emit_progress("action_decided", int(selected["view"]), {
            "round": int(round_index),
            "requested_type": kind,
            "chosen_type": selected["type"],
            "chosen_view": int(selected["view"]),
            "chosen_anchor": selected.get("anchor"),
            "priority": selected["priority"],
            "eligible_origins": sorted(eligible_origins) if kind == "verify" else [],
        })
        scores[int(selected["view"])] = _paid_score(broker, int(selected["view"]), geometry, T, deadline)
        traces.append({
            "round": int(round_index), "type": selected["type"],
            "view": int(selected["view"]), "anchor": selected.get("anchor"),
            "priority": selected["priority"],
            "eligible_origins": sorted(eligible_origins) if kind == "verify" else [],
        })

    if ledger["status"] != "NOT_COMPARABLE":
        ledger["status"] = "COMPLETE"
    ledger["verify_count"] = int(sum(
        item.get("type") == "verify" and item.get("status") != "NOT_COMPARABLE"
        for item in ledger["actions"]
    ))
    ledger["query_mechanism_exercised"] = bool(ledger["verify_count"] > 0)
    views = set(int(v) for v in ledger["paid_views"])
    coverage = _union_mask(views, masks, T)
    anchor_views = [
        int(view) for view, role in ledger["view_roles"].items()
        if role == "new_anchor"
    ]
    return {
        "name": name,
        "status": "NOT_COMPARABLE" if ledger["status"] == "NOT_COMPARABLE" else (
            "H5_NO_ACTION" if ledger["verify_count"] == 0 else "COMPLETE"
        ),
        "ledger": ledger,
        "decisions": traces,
        "scores": scores,
        "broker": broker,
        "coverage_mask": coverage,
        "anchor_eligible_mask": _union_mask(anchor_views, masks, T),
        "schedule": list(actions),
    }


def _thresholds(coarse: np.ndarray) -> dict[str, Any]:
    h4 = _h4()
    T = len(coarse)
    ewma = h4.ewma_adjust_true(coarse, max(1, math.floor(0.01 * T)))
    raw_std = float(np.std(coarse, ddof=0))
    ewma_std = float(np.std(ewma, ddof=0))
    if not math.isfinite(raw_std) or raw_std <= 0.0 or not math.isfinite(ewma_std) or ewma_std <= 0.0:
        raise PolicyBlocked("coarse raw/EWMA standard deviation is zero or invalid")
    raw_tau = {alpha: h4.coarse_phase_threshold(coarse, alpha) for alpha in ALPHAS}
    ewma_tau = {alpha: h4.coarse_phase_threshold(ewma, alpha) for alpha in ALPHAS}
    return {
        "coarse_ewma": ewma,
        "raw_mean": float(np.mean(coarse)),
        "raw_std": raw_std,
        "ewma_mean": float(np.mean(ewma)),
        "ewma_std": ewma_std,
        "raw_tau": raw_tau,
        "ewma_tau": ewma_tau,
        "ewma_span": int(max(1, math.floor(0.01 * T))),
    }


def _alert_key(phase: str, alpha: float) -> str:
    return f"{phase}_{alpha:g}"


def _raw_post_arm(
    name: str,
    raw: Sequence[float],
    post: Sequence[float],
    thresholds: Mapping[str, Any],
    *,
    observed_mask: Sequence[bool] | None = None,
    fine: Sequence[float] | None = None,
    alerts_override: Mapping[str, np.ndarray] | None = None,
    fine_added_override: Mapping[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    h4 = _h4()
    raw_values = _finite_vector(raw, f"{name} raw arm")
    post_values = _finite_vector(post, f"{name} post arm", len(raw_values))
    T = len(raw_values)
    observed = np.zeros(T, dtype=bool) if observed_mask is None else np.asarray(observed_mask, dtype=bool)
    if observed.shape != (T,):
        raise PolicyBlocked(f"{name} observed mask length is invalid")
    fine_values = np.full(T, np.nan, dtype=np.float64) if fine is None else np.asarray(fine, dtype=np.float64)
    if fine_values.shape != (T,) or np.isinf(fine_values).any() or np.isfinite(fine_values[~observed]).any():
        raise PolicyBlocked(f"{name} fine vector must be masked to its observed support")
    alerts: dict[str, np.ndarray] = {}
    for alpha in ALPHAS:
        alerts[_alert_key("raw", alpha)] = (
            np.asarray(alerts_override[_alert_key("raw", alpha)], dtype=bool)
            if alerts_override is not None and _alert_key("raw", alpha) in alerts_override
            else h4.alerts_strict(raw_values, thresholds["raw_tau"][alpha])
        )
        alerts[_alert_key("ewma", alpha)] = (
            np.asarray(alerts_override[_alert_key("ewma", alpha)], dtype=bool)
            if alerts_override is not None and _alert_key("ewma", alpha) in alerts_override
            else h4.alerts_strict(post_values, thresholds["ewma_tau"][alpha])
        )
        for phase in ("raw", "ewma"):
            if alerts[_alert_key(phase, alpha)].shape != (T,):
                raise PolicyBlocked(f"{name} {phase} alert mask has invalid length")
    result = {
        "name": name,
        "raw": raw_values,
        "post": post_values,
        "alerts": alerts,
        "observed_mask": observed,
        "fine": fine_values,
    }
    if fine_added_override is not None:
        result["fine_added_alerts"] = {
            key: np.asarray(value, dtype=bool) for key, value in fine_added_override.items()
        }
    return result


def _coarse_arm(coarse: np.ndarray, thresholds: Mapping[str, Any]) -> dict[str, Any]:
    return _raw_post_arm(
        "COARSE", coarse, thresholds["coarse_ewma"], thresholds,
        observed_mask=np.zeros(len(coarse), dtype=bool),
    )


def _identity_replacement_arm(
    name: str,
    coarse: np.ndarray,
    fine: np.ndarray,
    observed: np.ndarray,
    thresholds: Mapping[str, Any],
) -> dict[str, Any]:
    raw = coarse.copy()
    raw[observed] = fine[observed]
    post = _h4().ewma_adjust_true(raw, thresholds["ewma_span"])
    return _raw_post_arm(name, raw, post, thresholds, observed_mask=observed, fine=fine)


def _standardized_controls(
    coarse: np.ndarray,
    fine: np.ndarray,
    observed: np.ndarray,
    thresholds: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return shared-mean fine, matched fine, and fine-U standardization stats."""
    mask = np.asarray(observed, dtype=bool)
    if not mask.any():
        return np.full(len(coarse), np.nan), np.full(len(coarse), np.nan), 0.0, 0.0
    raw = np.asarray(fine, dtype=np.float64)
    if not np.isfinite(raw[mask]).all() or np.isfinite(raw[~mask]).any():
        raise PolicyBlocked("comparator fine score is not exactly masked to union support")
    mean_fine = float(np.mean(raw[mask]))
    std_fine = float(np.std(raw[mask], ddof=0))
    mean_coarse = float(np.mean(coarse[mask]))
    std_coarse = float(np.std(coarse[mask], ddof=0))
    matched = np.full(len(coarse), np.nan, dtype=np.float64)
    if std_fine > 0.0:
        matched[mask] = (raw[mask] - mean_fine) / std_fine * std_coarse + mean_coarse
    else:
        matched[mask] = coarse[mask]
    return raw.copy(), matched, mean_fine, std_fine


def _replace_and_max_arms(
    coarse: np.ndarray,
    fine: np.ndarray,
    observed: np.ndarray,
    thresholds: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    rawfine, matched, _mean, _std = _standardized_controls(coarse, fine, observed, thresholds)
    rep = coarse.copy()
    maximum = coarse.copy()
    if np.any(observed):
        rep[observed] = matched[observed]
        maximum[observed] = np.maximum(coarse[observed], matched[observed])
    return rep, maximum


def _conserve(
    coarse: np.ndarray,
    scores: Mapping[int, Mapping[str, Any]],
    view_indices: Sequence[int],
    thresholds: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Legacy S1 evidence-conserving comparator, applied in ascending index."""
    h4 = _h4()
    result = coarse.copy()
    covered = np.zeros(len(coarse), dtype=bool)
    baseline = float(np.median(coarse))
    positive_mass = np.maximum(coarse - baseline, 0.0)
    for view in sorted(int(v) for v in view_indices):
        score = scores[view]
        mask = np.asarray(score["mask"], dtype=bool)
        values = np.asarray(score["fine"], dtype=np.float64)
        indices = np.flatnonzero(mask)
        if not len(indices):
            continue
        mass = float(positive_mass[indices].sum())
        shifted = values[indices] - float(np.min(values[indices]))
        if float(shifted.sum()) <= 0.0:
            shifted = np.ones_like(shifted)
        result[indices] = baseline + mass * shifted / float(shifted.sum())
        covered[indices] = True
    return result, covered


def _scan(values: Sequence[float]) -> np.ndarray:
    """Pinned S1 scan: standardized centered rolling means, max across widths."""
    data = _finite_vector(values, "SCAN input")
    T = len(data)
    prefix = np.r_[0.0, np.cumsum(data, dtype=np.float64)]
    best = np.full(T, -np.inf, dtype=np.float64)
    for width in SCAN_WINDOWS:
        half = width // 2
        starts = np.maximum(0, np.arange(T) - half)
        ends = np.minimum(T, np.arange(T) + half + 1)
        rolling = (prefix[ends] - prefix[starts]) / (ends - starts)
        std = float(np.std(rolling, ddof=1)) if T > 1 else 0.0
        if std > 0.0:
            best = np.maximum(best, (rolling - float(np.mean(rolling))) / std)
    if not np.isfinite(best).all():
        raise PolicyBlocked("all fixed SCAN windows are constant; comparator is undefined")
    return best


def _interval_iou(left: tuple[int, int], right: tuple[int, int]) -> float:
    # Half-open support; equivalent to inclusive point IoU after end-1 conversion.
    intersection = max(0, min(left[1], right[1]) - max(left[0], right[0]))
    if intersection <= 0:
        return 0.0
    union = (left[1] - left[0]) + (right[1] - right[0]) - intersection
    return float(intersection / union) if union else 0.0


def _proposal_components(
    scores: Mapping[int, Mapping[str, Any]],
    view_indices: Iterable[int],
    tau: float,
) -> list[dict[str, Any]]:
    h4 = _h4()
    result: list[dict[str, Any]] = []
    for view in sorted(int(v) for v in view_indices):
        score = scores[view]
        active = np.asarray(score["mask"], dtype=bool) & (np.asarray(score["fine"], dtype=np.float64) > tau)
        for start, end_inclusive in h4.intervals_from_mask(active):
            end = int(end_inclusive) + 1
            support = np.arange(int(start), end, dtype=np.int64)
            vals = np.asarray(score["fine"], dtype=np.float64)[support]
            peak = int(support[int(np.argmax(vals))])
            result.append({
                "view": int(view), "interval": (int(start), end), "peak_time": peak,
                "peak_score": float(score["fine"][peak]),
                "score": np.asarray(score["fine"], dtype=np.float64),
            })
    return result


def _hysteresis_mask(
    scores: Mapping[int, Mapping[str, Any]],
    view_indices: Iterable[int],
    tau_high: float,
    tau_low: float,
    T: int,
) -> np.ndarray:
    h4 = _h4()
    result = np.zeros(T, dtype=bool)
    for view in view_indices:
        values = np.asarray(scores[int(view)]["fine"], dtype=np.float64)
        observed = np.asarray(scores[int(view)]["mask"], dtype=bool)
        low = observed & (values > tau_low)
        high = observed & (values > tau_high)
        for start, end_inclusive in h4.intervals_from_mask(low):
            end = int(end_inclusive) + 1
            if high[int(start):end].any():
                result[int(start):end] = True
    return result


def _nms_mask(
    scores: Mapping[int, Mapping[str, Any]],
    view_indices: Iterable[int],
    tau: float,
    T: int,
    *,
    soft: bool,
) -> np.ndarray:
    components = _proposal_components(scores, view_indices, tau)
    components.sort(key=lambda item: (-float(item["peak_score"]), int(item["interval"][0]), int(item["view"])))
    mask = np.zeros(T, dtype=bool)
    if not soft:
        accepted: list[tuple[int, int]] = []
        for component in components:
            interval = tuple(int(v) for v in component["interval"])
            if any(_interval_iou(interval, prior) >= 0.5 for prior in accepted):
                continue
            accepted.append(interval)
        for start, end in accepted:
            mask[start:end] = True
        return mask

    remaining = [dict(component, current_peak=float(component["peak_score"])) for component in components]
    accepted = []
    while remaining:
        remaining.sort(key=lambda item: (-float(item["current_peak"]), int(item["interval"][0]), int(item["view"])))
        chosen = remaining.pop(0)
        if float(chosen["current_peak"]) <= tau:
            continue
        interval = tuple(int(v) for v in chosen["interval"])
        accepted.append(interval)
        updated = []
        for item in remaining:
            overlap = _interval_iou(interval, tuple(int(v) for v in item["interval"]))
            if overlap > 0.5:
                item["current_peak"] = float(item["current_peak"]) * (1.0 - overlap)
            if float(item["current_peak"]) > tau:
                updated.append(item)
        remaining = updated
    for start, end in accepted:
        mask[start:end] = True
    return mask


def admit_components(
    components: Sequence[Mapping[str, Any]],
    view_roles: Mapping[int, str],
    verification_pairs: Mapping[int, int],
    length: int,
) -> dict[str, Any]:
    """Expose the frozen H5 role-aware component admission helper."""
    result = _contracts().admit_fine_components(components, view_roles, verification_pairs, length)
    return {
        "fine": result["score"],
        "observed_mask": result["observed_mask"],
        "accepted": result["accepted"],
        "stats": result["stats"],
        "status": result["status"],
        "verification_attempted": result["verification_attempted"],
        "missing_status": result["missing_status"],
    }


def _components_for_policy(
    scores: Mapping[int, Mapping[str, Any]],
    view_roles: Mapping[str, str],
    tau_raw: float,
    *,
    branch_gate: bool = True,
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for raw_view, role in view_roles.items():
        view = int(raw_view)
        if role not in {"new_anchor", "verification_q"}:
            raise PolicyBlocked(f"view {view} has no frozen H5 role")
        score = scores.get(view)
        if score is None:
            continue
        mask = np.asarray(score["mask"], dtype=bool)
        active = mask & (np.asarray(score["fine"], dtype=np.float64) > tau_raw)
        if branch_gate:
            active &= np.asarray(score["diagnostic_mask"], dtype=bool)
        ranks = _rank_data(score)
        for start, end_inclusive in _h4().intervals_from_mask(active):
            start, end = int(start), int(end_inclusive) + 1
            support = np.arange(start, end, dtype=np.int64)
            vals = np.asarray(score["fine"], dtype=np.float64)[support]
            peak = int(support[int(np.argmax(vals))])
            result.append({
                "view": view,
                "interval": (start, end),
                "peak_time": peak,
                "score": np.asarray(score["fine"], dtype=np.float64),
                "branch_ranks": tuple(float(ranks[name][peak]) for name in BRANCHES),
                "edge_exposure": float(score["edge"][peak]),
            })
    result.sort(key=lambda item: (int(item["view"]), int(item["interval"][0]), int(item["interval"][1])))
    return result


def _verification_pairs(ledger: Mapping[str, Any]) -> dict[int, int]:
    return {
        int(action["anchor"]): int(action["view"])
        for action in ledger["actions"] if action.get("type") == "verify"
    }


def _admit_policy_scores(
    scores: Mapping[int, Mapping[str, Any]],
    ledger: Mapping[str, Any],
    tau_raw: float,
    *,
    tuple_overrides: Mapping[tuple[int, int, int], tuple[Sequence[float], float]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    components = _components_for_policy(scores, ledger["view_roles"], tau_raw)
    if tuple_overrides is not None:
        for component in components:
            key = (int(component["view"]), int(component["interval"][0]), int(component["interval"][1]))
            if key in tuple_overrides:
                component["branch_ranks"], component["edge_exposure"] = tuple_overrides[key]
    result = admit_components(
        components,
        {int(view): role for view, role in ledger["view_roles"].items()},
        _verification_pairs(ledger),
        len(next(iter(scores.values()))["fine"]) if scores else 0,
    )
    return result, components


def _gate_open_admission(
    scores: Mapping[int, Mapping[str, Any]],
    ledger: Mapping[str, Any],
    tau_raw: float,
    T: int,
) -> dict[str, Any]:
    # GATE_OPEN is the untouched official P0 score control and does not use
    # branch diagnostic support or branch ranks.
    all_components = _components_for_policy(scores, ledger["view_roles"], tau_raw, branch_gate=False)
    result, observed = _component_union_score(all_components, T)
    q_count = sum(ledger["view_roles"].get(str(component["view"])) == "verification_q" for component in all_components)
    return {
        "fine": result,
        "observed_mask": observed,
        "accepted": [
            {"source": "GATE_OPEN", "view": int(component["view"]), "score": np.asarray(component["score"], dtype=np.float64)}
            for component in all_components
        ],
        "stats": {
            "anchor_components": sum(ledger["view_roles"].get(str(component["view"])) == "new_anchor" for component in all_components), "stable_single_view": 0,
            "unverified": len(all_components), "verify_attempts": len(_verification_pairs(ledger)),
            "verify_success": 0, "verify_failure": 0,
            "q_only_components_ignored": 0,
            "q_only_admitted": int(q_count),
        },
        "status": "GATE_OPEN",
        "verification_attempted": bool(_verification_pairs(ledger)),
        "missing_status": "NOT_OBSERVED",
    }


def _g4_tuple_permutation(
    series: str,
    components: Sequence[Mapping[str, Any]],
) -> dict[tuple[int, int, int], tuple[Sequence[float], float]]:
    if not components:
        return {}
    ordered = sorted(components, key=lambda item: (
        int(item["view"]), int(item["interval"][0]), int(item["interval"][1]),
    ))
    tuples = [
        (tuple(float(value) for value in item["branch_ranks"]), float(item["edge_exposure"]))
        for item in ordered
    ]
    priority = sorted(range(len(ordered)), key=lambda index: (
        hashlib.sha256((
            f"20261025:{series}:G4:{ordered[index]['view']}:"
            f"{ordered[index]['interval'][0]}:{ordered[index]['interval'][1]}"
        ).encode("utf-8")).digest(), index,
    ))
    return {
        (
            int(ordered[index]["view"]), int(ordered[index]["interval"][0]),
            int(ordered[index]["interval"][1]),
        ): tuples[priority[index]]
        for index in range(len(ordered))
    }


def _view_summary(
    scores: Mapping[int, Mapping[str, Any]],
    roles: Mapping[str, str],
    tau_raw: float,
) -> dict[str, Any]:
    result = {}
    for raw_view, role in roles.items():
        view = int(raw_view)
        score = scores.get(view)
        if score is None:
            continue
        values = np.asarray(score["fine"], dtype=np.float64)[np.asarray(score["mask"], dtype=bool)]
        components = _proposal_components({view: score}, [view], tau_raw)
        result[str(view)] = {
            "role": role,
            "raw_min": float(np.min(values)),
            "raw_median": float(np.median(values)),
            "raw_max": float(np.max(values)),
            "J_count": int(len(components)),
            "parity": _json_safe(score.get("parity", {})),
        }
    return result


def _policy_metadata(
    name: str,
    state: Mapping[str, Any],
    nA: int,
    memory_count: int,
    tau_raw: float,
) -> dict[str, Any]:
    ledger = state.get("ledger", {})
    scores = state.get("scores", {})
    roles = ledger.get("view_roles", state.get("view_roles", {}))
    paid = sorted(int(view) for view in state.get("broker").paid_views) if state.get("broker") is not None else sorted(int(view) for view in state.get("paid_views", []))
    roles = {str(key): value for key, value in roles.items()}
    if ledger:
        actions = [_json_safe(item) for item in ledger.get("actions", [])]
        action_types = [item["type"] for item in actions if item.get("type") in {"new", "verify"}]
    else:
        actions = []
        action_types = []
    cost = _h4().deployment_cost(nA, memory_count, {name: len(paid)})[name]
    summary = _view_summary(scores, roles, tau_raw) if scores and roles else {}
    output = {
        "name": name,
        "status": state.get("status", "COMPLETE"),
        "paid_views": paid,
        "view_roles": roles,
        "actions": actions,
        "action_types": action_types,
        "decisions": _json_safe(state.get("decisions", [])),
        "view_summary": summary,
        "deployment_cost": _json_safe(cost),
        "unique_view_count": len(paid),
    }
    if "verify_count" in ledger:
        output["verify_count"] = int(ledger["verify_count"])
    if "schedule" in state:
        output["sealed_schedule_types_only"] = list(state["schedule"])
    return output


def _run_static_policy(
    name: str,
    views: Sequence[int],
    record: Mapping[str, Any],
    scorer: Callable[[int], Mapping[str, Any]],
    deadline: float,
    on_progress: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    geometry = record["geometry"]
    T = int(record["T"])
    fixed_views = sorted(set(int(v) for v in views))
    roles = {str(view): "new_anchor" for view in fixed_views}
    broker = PaidViewBroker(
        name, scorer, max_views=10, allowed_views=geometry["possible_views"],
        series_id=record.get("series"), on_progress=on_progress,
        progress_context=lambda: {"view_roles": roles, "actions": []},
    )
    scores: dict[int, Mapping[str, Any]] = {}
    for view in fixed_views:
        scores[view] = _paid_score(broker, view, geometry, T, deadline)
    fixed_views = sorted(scores)
    roles = {str(view): "new_anchor" for view in fixed_views}
    return {
        "name": name, "status": "COMPLETE", "scores": scores,
        "broker": broker, "paid_views": fixed_views, "view_roles": roles,
        "coverage_mask": _union_mask(fixed_views, geometry["masks"], T),
        "anchor_eligible_mask": _union_mask(fixed_views, geometry["masks"], T),
        "fixed_views": fixed_views,
    }


def _coarse_or_fine_alerts(
    coarse: np.ndarray,
    fine: np.ndarray,
    observed: np.ndarray,
    thresholds: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    result = {}
    fine_values = np.asarray(fine, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    for alpha in ALPHAS:
        fine_raw = mask & (fine_values > thresholds["raw_tau"][alpha])
        result[_alert_key("raw", alpha)] = (coarse > thresholds["raw_tau"][alpha]) | fine_raw
        result[_alert_key("ewma", alpha)] = (
            (thresholds["coarse_ewma"] > thresholds["ewma_tau"][alpha]) | fine_raw
        )
    return result


def _dual_channel_arm(
    name: str,
    coarse: np.ndarray,
    fine: np.ndarray,
    observed: np.ndarray,
    thresholds: Mapping[str, Any],
    *,
    alerts_override: Mapping[str, np.ndarray] | None = None,
    fine_added_override: Mapping[str, np.ndarray] | None = None,
    raw_fine: np.ndarray | None = None,
    raw_observed_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Frozen B ranking: standardized raw/EWMA coarse max standardized fine."""
    fine_values = np.asarray(fine, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    if fine_values.shape != coarse.shape or mask.shape != coarse.shape or np.isfinite(fine_values[~mask]).any():
        raise PolicyBlocked(f"{name} fine ranking has support outside its paid/admitted mask")
    z_coarse_raw = (coarse - thresholds["raw_mean"]) / thresholds["raw_std"]
    z_coarse_ewma = (thresholds["coarse_ewma"] - thresholds["ewma_mean"]) / thresholds["ewma_std"]
    z_fine = np.full(len(coarse), -np.inf, dtype=np.float64)
    z_fine[mask] = (fine_values[mask] - thresholds["raw_mean"]) / thresholds["raw_std"]
    raw = np.maximum(z_coarse_raw, z_fine)
    post = np.maximum(z_coarse_ewma, z_fine)
    alerts = _coarse_or_fine_alerts(coarse, fine_values, mask, thresholds)
    arm = _raw_post_arm(
        name, raw, post, thresholds, observed_mask=mask, fine=fine_values,
        alerts_override=alerts_override or alerts,
        fine_added_override=fine_added_override,
    )
    arm["post_role"] = "dual-channel/unsmoothed-fine"
    arm["admission_alpha"] = 0.01
    arm["ap_conditional_on_admission"] = name in {"B", "G3", "G3m", "G4", "GATE_OPEN", "BRANCH_ONLY"}
    if raw_fine is not None or raw_observed_mask is not None:
        raw_support = mask.copy() if raw_observed_mask is None else np.asarray(raw_observed_mask, dtype=bool)
        raw_values = np.asarray(raw_fine, dtype=np.float64)
        if raw_values.shape != coarse.shape or raw_support.shape != coarse.shape or np.isfinite(raw_values[~raw_support]).any() or np.isinf(raw_values).any():
            raise PolicyBlocked(f"{name} pre-admission fine vector is invalid")
        arm["raw_fine"] = raw_values
        arm["raw_observed_mask"] = raw_support
    return arm


def _legacy_control_arm(
    name: str,
    raw: np.ndarray,
    observed: np.ndarray,
    fine: np.ndarray,
    post_kind: str,
    thresholds: Mapping[str, Any],
) -> dict[str, Any]:
    h4 = _h4()
    if post_kind == "RAW":
        post = raw.copy()
    elif post_kind == "E7":
        post = h4.ewma_adjust_true(raw, 7)
    elif post_kind == "E16":
        post = h4.ewma_adjust_true(raw, thresholds["ewma_span"])
    elif post_kind == "SCAN":
        post = _scan(raw)
    else:
        raise PolicyBlocked(f"unknown fixed legacy post operator {post_kind}")
    return _raw_post_arm(name, raw, post, thresholds, observed_mask=observed, fine=fine)


def _component_union_score(
    components: Sequence[Mapping[str, Any]], T: int,
) -> tuple[np.ndarray, np.ndarray]:
    result = np.full(T, np.nan, dtype=np.float64)
    for component in components:
        start, end = (int(v) for v in component["interval"])
        source = np.asarray(component["score"], dtype=np.float64)[start:end]
        target = result[start:end]
        valid = np.isfinite(source)
        unset = valid & ~np.isfinite(target)
        target[unset] = source[unset]
        both = valid & np.isfinite(target)
        target[both] = np.maximum(target[both], source[both])
    return result, np.isfinite(result)


def _fine_added_alerts(
    fine: np.ndarray,
    observed: np.ndarray,
    coarse: np.ndarray,
    thresholds: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    fine_values = np.asarray(fine, dtype=np.float64)
    support = np.asarray(observed, dtype=bool)
    result = {}
    for alpha in ALPHAS:
        component_alert = support & (fine_values > thresholds["raw_tau"][alpha])
        result[_alert_key("raw", alpha)] = component_alert & ~(coarse > thresholds["raw_tau"][alpha])
        result[_alert_key("ewma", alpha)] = component_alert & ~(
            thresholds["coarse_ewma"] > thresholds["ewma_tau"][alpha]
        )
    return result


def _fine_added_interval_count(
    fine: np.ndarray,
    observed: np.ndarray,
    coarse_alert: np.ndarray,
    tau_raw: float,
) -> tuple[int, np.ndarray]:
    h4 = _h4()
    fine_alert = np.asarray(observed, dtype=bool) & (np.asarray(fine, dtype=np.float64) > tau_raw)
    added = fine_alert & ~np.asarray(coarse_alert, dtype=bool)
    return len(h4.intervals_from_mask(added)), added


def _static_arm_pair(
    static: Mapping[str, Any],
    name: str,
    coarse: np.ndarray,
    thresholds: Mapping[str, Any],
) -> dict[str, Any]:
    fine, mask = _mean_view_scores(static["scores"], static["paid_views"], len(coarse))
    return _identity_replacement_arm(name, coarse, fine, mask, thresholds)


def _g4_placebo(
    series: str,
    b_ledger: Mapping[str, Any],
    b_scores: Mapping[int, Mapping[str, Any]],
    tau_raw: float,
    T: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    components = _components_for_policy(b_scores, b_ledger["view_roles"], tau_raw)
    overrides = _g4_tuple_permutation(series, components)
    admitted, _components = _admit_policy_scores(
        b_scores, b_ledger, tau_raw, tuple_overrides=overrides,
    )
    mapping = admitted["fine"]
    coverage = np.zeros(T, dtype=bool)
    for view in b_ledger["paid_views"]:
        coverage |= np.asarray(b_scores[int(view)]["mask"], dtype=bool)
    permutation_payload = "\n".join(
        f"{key[0]}:{key[1]}:{key[2]}:{','.join(f'{float(rank):.17g}' for rank in value[0])}:{float(value[1]):.17g}"
        for key, value in sorted(overrides.items())
    ).encode("utf-8")
    return admitted, {
        "permuted_component_count": int(len(overrides)),
        "permutation_sha256": hashlib.sha256(permutation_payload).hexdigest(),
        "component_unit": "thresholded interval component ordinal",
        "fixed_views": sorted(int(view) for view in b_ledger["paid_views"]),
        "coverage_mask_sha256": _mask_digest(coverage),
    }


def _nms_alert_overrides(
    coarse: np.ndarray,
    thresholds: Mapping[str, Any],
    fine_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    result = {}
    for alpha in ALPHAS:
        result[_alert_key("raw", alpha)] = (coarse > thresholds["raw_tau"][alpha]) | fine_mask
        result[_alert_key("ewma", alpha)] = (thresholds["coarse_ewma"] > thresholds["ewma_tau"][alpha]) | fine_mask
    return result


def _prelabel_outputs(
    coarse: np.ndarray,
    thresholds: Mapping[str, Any],
    b_state: Mapping[str, Any],
    b_admission: Mapping[str, Any],
    b_components: Sequence[Mapping[str, Any]],
    g3_state: Mapping[str, Any],
    g3_admission: Mapping[str, Any],
    g3m_state: Mapping[str, Any],
    g3m_admission: Mapping[str, Any],
    g4_admission: Mapping[str, Any],
    g4_meta: Mapping[str, Any],
    static_states: Mapping[str, Mapping[str, Any]],
    scorer: Callable[[int], Mapping[str, Any]],
    record: Mapping[str, Any],
    deadline: float,
) -> dict[str, Any]:
    """Assemble all policy and fixed G1/G2/G4/G5 control arms."""
    geometry = record["geometry"]
    T = len(coarse)
    tau_raw = float(thresholds["raw_tau"][0.01])
    tau_low = float(thresholds["raw_tau"][0.1])
    h4 = _h4()
    masks = geometry["masks"]
    b_ledger = b_state["ledger"]
    b_scores = b_state["scores"]
    arms: dict[str, dict[str, Any]] = {"COARSE": _coarse_arm(coarse, thresholds)}
    coverage_masks: dict[str, np.ndarray] = {}

    def method_arm(name: str, state: Mapping[str, Any], admission: Mapping[str, Any]) -> dict[str, Any]:
        fine = np.asarray(admission["fine"], dtype=np.float64)
        observed = np.asarray(admission["observed_mask"], dtype=bool)
        arm = _dual_channel_arm(name, coarse, fine, observed, thresholds)
        return arm

    b_fine = np.asarray(b_admission["fine"], dtype=np.float64)
    b_mask = np.asarray(b_admission["observed_mask"], dtype=bool)
    b_anchors = [
        int(view) for view, role in b_ledger["view_roles"].items() if role == "new_anchor"
    ]
    b_anchor_scores = {view: b_scores[view] for view in b_anchors}
    b_anchor_fine, b_anchor_mask = _mean_view_scores(b_anchor_scores, b_anchors, T)
    b_all_fine, b_all_mask = _mean_view_scores(b_scores, b_ledger["paid_views"], T)
    coarse_post_mask = h4.alerts_strict(thresholds["coarse_ewma"], thresholds["ewma_tau"][0.01])
    count, b_added = _fine_added_interval_count(b_fine, b_mask, coarse_post_mask, tau_raw)
    b_fine_added = _fine_added_alerts(b_fine, b_mask, coarse, thresholds)
    arms["B"] = _dual_channel_arm(
        "B", coarse, b_fine, b_mask, thresholds, fine_added_override=b_fine_added,
        raw_fine=b_all_fine, raw_observed_mask=b_all_mask,
    )
    coverage_masks["B"] = np.asarray(b_state["coverage_mask"], dtype=bool)
    coverage_masks["B_ACQUIRED"] = np.asarray(b_state["coverage_mask"], dtype=bool)
    coverage_masks["B_ANCHOR_ELIGIBLE"] = np.asarray(b_state["anchor_eligible_mask"], dtype=bool)
    coverage_masks["B_ADMITTED"] = b_mask.copy()

    g3_fine = np.asarray(g3_admission["fine"], dtype=np.float64)
    g3_mask = np.asarray(g3_admission["observed_mask"], dtype=bool)
    g3_all_fine, g3_all_mask = _mean_view_scores(g3_state["scores"], g3_state["ledger"]["paid_views"], T)
    arms["G3"] = _dual_channel_arm(
        "G3", coarse, g3_fine, g3_mask, thresholds,
        raw_fine=g3_all_fine, raw_observed_mask=g3_all_mask,
    )
    coverage_masks["G3"] = np.asarray(g3_state["coverage_mask"], dtype=bool)
    coverage_masks["G3_ANCHOR_ELIGIBLE"] = np.asarray(g3_state["anchor_eligible_mask"], dtype=bool)
    coverage_masks["G3_ADMITTED"] = g3_mask.copy()

    g3m_fine = np.asarray(g3m_admission["fine"], dtype=np.float64)
    g3m_mask = np.asarray(g3m_admission["observed_mask"], dtype=bool)
    g3m_all_fine, g3m_all_mask = _mean_view_scores(g3m_state["scores"], g3m_state["ledger"]["paid_views"], T)
    arms["G3m"] = _dual_channel_arm(
        "G3m", coarse, g3m_fine, g3m_mask, thresholds,
        raw_fine=g3m_all_fine, raw_observed_mask=g3m_all_mask,
    )
    coverage_masks["G3m"] = np.asarray(g3m_state["coverage_mask"], dtype=bool)
    coverage_masks["G3m_ANCHOR_ELIGIBLE"] = np.asarray(g3m_state["anchor_eligible_mask"], dtype=bool)
    coverage_masks["G3m_ADMITTED"] = g3m_mask.copy()

    g4_fine = np.asarray(g4_admission["fine"], dtype=np.float64)
    g4_mask = np.asarray(g4_admission["observed_mask"], dtype=bool)
    arms["G4"] = _dual_channel_arm(
        "G4", coarse, g4_fine, g4_mask, thresholds,
        raw_fine=b_all_fine, raw_observed_mask=b_all_mask,
    )
    coverage_masks["G4"] = np.asarray(b_state["coverage_mask"], dtype=bool)

    gate_open = _gate_open_admission(b_scores, b_ledger, tau_raw, T)
    gate_open_fine = np.asarray(gate_open["fine"], dtype=np.float64)
    gate_open_mask = np.asarray(gate_open["observed_mask"], dtype=bool)
    arms["GATE_OPEN"] = _dual_channel_arm("GATE_OPEN", coarse, gate_open_fine, gate_open_mask, thresholds)
    coverage_masks["GATE_OPEN"] = np.asarray(b_state["coverage_mask"], dtype=bool)

    s10_state = static_states["S10"]
    s10_ledger = {
        "view_roles": s10_state["view_roles"], "actions": [], "verified_anchors": [],
    }
    branch_admission, _branch_components = _admit_policy_scores(
        s10_state["scores"], s10_ledger, tau_raw,
    )
    branch_fine = np.asarray(branch_admission["fine"], dtype=np.float64)
    branch_mask = np.asarray(branch_admission["observed_mask"], dtype=bool)
    arms["BRANCH_ONLY"] = _dual_channel_arm("BRANCH_ONLY", coarse, branch_fine, branch_mask, thresholds)
    coverage_masks["BRANCH_ONLY"] = np.asarray(s10_state["coverage_mask"], dtype=bool)

    for config in ("S10", "P5", "UNIFORM10", "RANDOM10", "GREEDY"):
        static = static_states[config]
        arms[config] = _static_arm_pair(static, config, coarse, thresholds)
        coverage_masks[config] = np.asarray(static["coverage_mask"], dtype=bool)

    # G2 uses the actual paid B view set and shared maps; these are pure replay
    # operators and intentionally make no new broker/scorer request.
    arms["OR"] = _dual_channel_arm(
        "OR", coarse, b_all_fine, b_all_mask, thresholds,
        alerts_override=_coarse_or_fine_alerts(coarse, b_all_fine, b_all_mask, thresholds),
    )
    rep, maximum = _replace_and_max_arms(coarse, b_all_fine, b_all_mask, thresholds)
    arms["MAX_E16"] = _legacy_control_arm("MAX_E16", maximum, b_all_mask, b_all_fine, "E16", thresholds)
    arms["REP_RAW"] = _legacy_control_arm("REP_RAW", rep, b_all_mask, b_all_fine, "RAW", thresholds)
    arms["REP_E7"] = _legacy_control_arm("REP_E7", rep, b_all_mask, b_all_fine, "E7", thresholds)
    arms["REP_E16"] = _legacy_control_arm("REP_E16", rep, b_all_mask, b_all_fine, "E16", thresholds)
    con, con_mask = _conserve(coarse, b_scores, list(b_ledger["paid_views"]), thresholds)
    arms["CON_E16"] = _legacy_control_arm("CON_E16", con, con_mask, b_all_fine, "E16", thresholds)
    arms["REP_SCAN"] = _legacy_control_arm("REP_SCAN", rep, b_all_mask, b_all_fine, "SCAN", thresholds)
    arms["CON_SCAN"] = _legacy_control_arm("CON_SCAN", con, con_mask, b_all_fine, "SCAN", thresholds)
    coverage_masks["OR"] = b_all_mask.copy()

    # G5 is three independent interval controls on the actual B paid views.
    # These mature interval controls intentionally relax anchor/q roles; the
    # role rule remains enforced for B/G3/G3m admission and G4.
    b_paid_views = sorted(int(view) for view in b_ledger["paid_views"])
    hyst_mask = _hysteresis_mask(b_scores, b_paid_views, tau_raw, tau_low, T)
    hyst_alerts = _nms_alert_overrides(coarse, thresholds, hyst_mask)
    arms["HYSTERESIS"] = _dual_channel_arm(
        "HYSTERESIS", coarse, b_all_fine, b_all_mask, thresholds,
        alerts_override=hyst_alerts,
    )
    hard_mask = _nms_mask(b_scores, b_paid_views, tau_raw, T, soft=False)
    arms["HARD_NMS"] = _dual_channel_arm(
        "HARD_NMS", coarse, b_all_fine, b_all_mask, thresholds,
        alerts_override=_nms_alert_overrides(coarse, thresholds, hard_mask),
    )
    soft_mask = _nms_mask(b_scores, b_paid_views, tau_raw, T, soft=True)
    arms["SOFT_NMS"] = _dual_channel_arm(
        "SOFT_NMS", coarse, b_all_fine, b_all_mask, thresholds,
        alerts_override=_nms_alert_overrides(coarse, thresholds, soft_mask),
    )
    for name in ("HYSTERESIS", "HARD_NMS", "SOFT_NMS"):
        coverage_masks[name] = np.asarray(b_state["coverage_mask"], dtype=bool)

    if set(arms) != set(ARM_NAMES):
        raise PolicyBlocked("internal comparator roster does not match the frozen H5 arm list")
    for name, arm in arms.items():
        for key in ("raw", "post", "fine", "observed_mask", "alerts"):
            if key not in arm:
                raise PolicyBlocked(f"{name} arm is missing required field {key}")
        if np.asarray(arm["raw"]).shape != (T,) or np.asarray(arm["post"]).shape != (T,):
            raise PolicyBlocked(f"{name} arm has a non-full-length output")
        if not np.isfinite(arm["raw"]).all() or not np.isfinite(arm["post"]).all():
            raise PolicyBlocked(f"{name} raw/post score output must be finite")
    selected_verify_anchors = set(_verification_pairs(b_ledger))
    proposed_mask = np.zeros(T, dtype=bool)
    for component in b_components:
        if int(component["view"]) not in selected_verify_anchors:
            continue
        start, end = (int(value) for value in component["interval"])
        proposed_mask[start:end] |= np.isfinite(np.asarray(component["score"], dtype=np.float64)[start:end])
    retained_mask = np.zeros(T, dtype=bool)
    stable_single_mask = np.zeros(T, dtype=bool)
    for component in b_admission["accepted"]:
        if int(component.get("anchor", -1)) not in selected_verify_anchors:
            continue
        support = np.isfinite(np.asarray(component["score"], dtype=np.float64))
        if component.get("source") == "VERIFIED_PAIR_INTERSECTION":
            retained_mask |= support
        elif component.get("source") == "STABLE_SINGLE_VIEW":
            stable_single_mask |= support
    verification_diagnostics = {
        "proposed": proposed_mask,
        "retained": retained_mask,
        "retained_pair": retained_mask.copy(),
        "stable_single": stable_single_mask,
        "rejected": proposed_mask & ~(retained_mask | stable_single_mask),
    }
    return {
        "arms": arms,
        "coverage_masks": coverage_masks,
        "verification_diagnostics": verification_diagnostics,
        "b_added_intervals": int(count),
        "b_added_alert_mask": b_added,
        "b_view_stats": _view_summary(b_scores, b_ledger["view_roles"], tau_raw),
        "g4_metadata": _json_safe(g4_meta),
        "gate_open_stats": _json_safe(gate_open["stats"]),
        "branch_only_stats": _json_safe(branch_admission["stats"]),
    }


def _budget_ineligible_series(
    record: Mapping[str, Any],
    thresholds: Mapping[str, Any],
) -> dict[str, Any]:
    coarse = np.asarray(record["coarse"], dtype=np.float64)
    T = len(coarse)
    coarse_arm = _coarse_arm(coarse, thresholds)
    arms = {"COARSE": coarse_arm}
    empty = np.full(T, np.nan, dtype=np.float64)
    empty_mask = np.zeros(T, dtype=bool)
    for name in ARM_NAMES:
        if name == "COARSE":
            continue
        if name in {"B", "G3", "G3m", "G4"}:
            arm = _dual_channel_arm(
                name, coarse, empty, empty_mask, thresholds,
                raw_fine=empty.copy(), raw_observed_mask=empty_mask.copy(),
            )
        else:
            arm = _dual_channel_arm(name, coarse, empty, empty_mask, thresholds)
        arms[name] = arm
    return {
        "T": T,
        "coarse": coarse,
        "arms": arms,
        "coverage_masks": {name: empty_mask.copy() for name in ("B", "G3", "G3m", "S10", "P5", "UNIFORM10", "RANDOM10", "GREEDY")},
        "verification_diagnostics": {
            name: empty_mask.copy() for name in ("proposed", "retained", "retained_pair", "stable_single", "rejected")
        },
        "prelabel_status": "FINE_BUDGET_INELIGIBLE",
        "prelabel_summary": {
            "verify_actions": 0, "anchor_j_count": 0,
            "pair_verified_components": 0, "fine_added_intervals": 0,
            "verify_count": 0, "anchor_J_count": 0,
            "verified_pair_count": 0, "fine_added_interval_count": 0,
            "reason": "nA+12+10 exceeds the frozen 2x deployment budget",
        },
        "policies": {name: {"name": name, "status": "FINE_BUDGET_INELIGIBLE", "paid_views": [], "actions": []} for name in ARM_NAMES},
    }


def run_series(
    record: Mapping[str, Any],
    scorer: Callable[[int], Mapping[str, Any]],
    deadline: float,
    on_progress: Callable[[Mapping[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Execute B, independent G3/G3m, G4/G5 replays, and all fixed controls."""
    _check_deadline(deadline)
    required = {"series", "T", "nA", "nB", "coarse", "geometry"}
    if not required.issubset(record):
        raise PolicyBlocked(f"series record missing fixed inputs: {sorted(required - set(record))}")
    series = str(record["series"])
    if series not in SERIES_SET:
        raise PolicyBlocked("series is outside the fixed five-series allowlist")
    T = int(record["T"])
    coarse = _finite_vector(record["coarse"], "coarse score", T)
    geometry = record["geometry"]
    if geometry.get("T") != T or geometry.get("n_windows") != int(record["nB"]):
        raise PolicyBlocked("precomputed geometry differs from the fixed series dimensions")
    thresholds = _thresholds(coarse)
    nA = int(record["nA"])
    if nA <= 0:
        raise PolicyBlocked("cached coarse count must be positive")
    if nA < 22:
        return _budget_ineligible_series(record, thresholds)

    # All dynamic selectors use one label-free scorer callback, but each has an
    # independent broker and can only inspect its own paid views.
    tau_raw = float(thresholds["raw_tau"][0.01])
    b_ledger, b_scores, b_state = _select_b_actions(record, scorer, tau_raw, deadline, on_progress, series)
    g3_state = _run_fixed_priority_policy("G3", series, record, scorer, deadline, on_progress=on_progress)
    b_schedule = [item["type"] for item in b_ledger["actions"]]
    g3m_state = _run_fixed_priority_policy("G3m", series, record, scorer, deadline, b_schedule, on_progress)
    b_admission, b_components = _admit_policy_scores(b_scores, b_ledger, tau_raw)
    g3_admission, g3_components = _admit_policy_scores(g3_state["scores"], g3_state["ledger"], tau_raw)
    g3m_admission, g3m_components = _admit_policy_scores(g3m_state["scores"], g3m_state["ledger"], tau_raw)
    g4_admission, g4_meta = _g4_placebo(series, b_ledger, b_scores, tau_raw, T)

    static_states = {}
    for config in ("S10", "P5", "UNIFORM10", "RANDOM10", "GREEDY"):
        _check_deadline(deadline)
        static_states[config] = _run_static_policy(
            config, geometry["view_sets"][config], record, scorer, deadline, on_progress,
        )

    assembled = _prelabel_outputs(
        coarse, thresholds, b_state, b_admission, b_components,
        g3_state, g3_admission, g3m_state, g3m_admission,
        g4_admission, g4_meta, static_states, scorer, record, deadline,
    )
    arms = assembled["arms"]
    verify_actions = int(sum(item.get("type") == "verify" for item in b_ledger["actions"]))
    anchor_j_count = int(b_admission["stats"]["anchor_components"])
    pair_verified_components = int(b_admission["stats"]["verify_success"])
    fine_added_intervals = int(assembled["b_added_intervals"])
    memory_count = len(geometry["memory_exclusion"]["memory_positions"])

    policy_states: dict[str, Any] = {
        "B": b_state,
        "G3": g3_state,
        "G3m": g3m_state,
        "G4": {
            "name": "G4", "status": "COMPLETE", "paid_views": list(b_ledger["paid_views"]),
            "view_roles": dict(b_ledger["view_roles"]), "actions": list(b_ledger["actions"]),
            "scores": b_scores, "decisions": [], "broker": None,
        },
        "GATE_OPEN": {
            "name": "GATE_OPEN", "status": "COMPLETE", "paid_views": list(b_ledger["paid_views"]),
            "view_roles": dict(b_ledger["view_roles"]), "actions": [], "scores": b_scores, "broker": None,
        },
        "BRANCH_ONLY": static_states["S10"],
        **static_states,
    }
    policies = {
        name: _policy_metadata(name, state, nA, memory_count, tau_raw)
        for name, state in policy_states.items()
    }
    # All G2 and interval controls replay already-paid B maps; they have no
    # separate acquisition schedule and cannot open additional score views.
    for name in ("OR", "MAX_E16", "REP_RAW", "REP_E7", "REP_E16", "CON_E16", "REP_SCAN", "CON_SCAN", "HYSTERESIS", "HARD_NMS", "SOFT_NMS"):
        replay_view_summary = policies["B"].get("view_summary", {})
        policies[name] = {
            "name": name, "status": "REPLAY_OF_B", "view_source": "B",
            "paid_views": sorted(int(view) for view in b_ledger["paid_views"]),
            "view_roles": {str(key): value for key, value in b_ledger["view_roles"].items()},
            "actions": [], "unique_view_count": len(b_ledger["paid_views"]),
            "view_summary": replay_view_summary,
            "deployment_cost": _json_safe(_h4().deployment_cost(nA, memory_count, {name: len(b_ledger["paid_views"])}))[name],
        }
    policies["COARSE"] = {"name": "COARSE", "status": "COMPLETE", "paid_views": [], "actions": [], "unique_view_count": 0}

    b_status = "H5_NO_ACTION_FOR_SERIES" if verify_actions == 0 else "COMPLETE"
    status = (
        "H5_IDENTIFICATION_BLOCKED" if g3m_state["status"] == "NOT_COMPARABLE"
        else b_status if verify_actions == 0
        else "PASS"
    )
    prelabel_summary = {
        "prelabel_status": status,
        "B_status": b_status,
        "verify_actions": verify_actions,
        "anchor_j_count": anchor_j_count,
        "pair_verified_components": pair_verified_components,
        "fine_added_intervals": fine_added_intervals,
        "verify_count": verify_actions,
        "anchor_J_count": anchor_j_count,
        "verified_pair_count": pair_verified_components,
        "fine_added_interval_count": fine_added_intervals,
        "G3_verify_actions": int(g3_state["ledger"]["verify_count"]),
        "G3m_verify_actions": int(g3m_state["ledger"]["verify_count"]),
        "G3m_status": str(g3m_state["status"]),
        "B_anchor_components": _json_safe(b_admission["stats"]),
        "G3_anchor_components": _json_safe(g3_admission["stats"]),
        "G3m_anchor_components": _json_safe(g3m_admission["stats"]),
        "coarse_thresholds": {
            "raw": {str(alpha): float(value) for alpha, value in thresholds["raw_tau"].items()},
            "ewma": {str(alpha): float(value) for alpha, value in thresholds["ewma_tau"].items()},
            "ewma_span": int(thresholds["ewma_span"]),
            "proposal_alpha": 0.01,
        },
        "B_mask_summary": {
            "acquired": _mask_summary(assembled["coverage_masks"]["B_ACQUIRED"]),
            "anchor_eligible": _mask_summary(assembled["coverage_masks"]["B_ANCHOR_ELIGIBLE"]),
            "admitted": _mask_summary(assembled["coverage_masks"]["B_ADMITTED"]),
            "acquired_count": int(assembled["coverage_masks"]["B_ACQUIRED"].sum()),
            "acquired_sha256": _mask_digest(assembled["coverage_masks"]["B_ACQUIRED"]),
            "anchor_eligible_count": int(assembled["coverage_masks"]["B_ANCHOR_ELIGIBLE"].sum()),
            "anchor_eligible_sha256": _mask_digest(assembled["coverage_masks"]["B_ANCHOR_ELIGIBLE"]),
            "admitted_count": int(assembled["coverage_masks"]["B_ADMITTED"].sum()),
            "admitted_sha256": _mask_digest(assembled["coverage_masks"]["B_ADMITTED"]),
        },
        "G3_mask_summary": {
            label: _mask_summary(assembled["coverage_masks"][key])
            for key, label in {
                "G3": "acquired", "G3_ANCHOR_ELIGIBLE": "anchor_eligible",
                "G3_ADMITTED": "admitted",
            }.items()
        },
        "G3m_mask_summary": {
            label: _mask_summary(assembled["coverage_masks"][key])
            for key, label in {
                "G3m": "acquired", "G3m_ANCHOR_ELIGIBLE": "anchor_eligible",
                "G3m_ADMITTED": "admitted",
            }.items()
        },
        "G3m_schedule_types": list(b_schedule),
        "G3m_not_comparable_trace": [
            _json_safe(item) for item in g3m_state["decisions"] if item.get("status") == "NOT_COMPARABLE"
        ],
        "view_stats": assembled["b_view_stats"],
        "G4": _json_safe(assembled["g4_metadata"]),
        "GATE_OPEN_stats": assembled["gate_open_stats"],
        "BRANCH_ONLY_stats": assembled["branch_only_stats"],
        "B_action_trace": _json_safe(b_state["decisions"]),
        "B_paid_roles": {str(key): value for key, value in b_ledger["view_roles"].items()},
        "B_verification_pairs": {str(key): value for key, value in _verification_pairs(b_ledger).items()},
        "B_verification_pair_units": int(len(_verification_pairs(b_ledger))),
        "B_q_only_admitted": 0,
        "G2_replay_view_count": len(b_ledger["paid_views"]),
        "new_encodes": 0,
        "labels_read": 0,
        "scorer_calls": int(sum(
            len(state["broker"].paid_views)
            for state in [b_state, g3_state, g3m_state, *static_states.values()]
            if state.get("broker") is not None
        )),
        "global_unique_view_count": int(len(set().union(*(
            set(int(view) for view in state.get("paid_views", state.get("ledger", {}).get("paid_views", [])))
            for state in [b_state, g3_state, g3m_state, *static_states.values()]
        )))),
        # This is a metadata-only copy of each policy's paid ledger, raw view
        # summaries, fixed trace/status, and deployment cost for guard recovery.
        "policy_summaries": _json_safe(policies),
    }
    result = {
        "T": T,
        "coarse": coarse,
        "arms": arms,
        "coverage_masks": assembled["coverage_masks"],
        "verification_diagnostics": assembled["verification_diagnostics"],
        "prelabel_status": status,
        "prelabel_summary": _json_safe(prelabel_summary),
        "policies": _json_safe(policies),
        "score_semantics": {
            "B_raw": "dual_channel_unsmoothed_fine",
            "B_post": "max(z_EWMA_coarse,z_admitted_fine_raw); fine channel is not smoothed",
            "G1_controls": "identity replacement; post EWMA uses whole hybrid vector",
            "legacy_control_operator_names": "literal raw/E7/E16/SCAN operators",
        },
    }
    return result
