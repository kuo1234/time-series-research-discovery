"""Label-informed intervention arms for PREREG_HEADROOM and HEADROOM-A1.

The PCW transform and E21 distance contract are unchanged.  H-R only masks
anomaly-overlapping members of the standard reference pool; H-Q only changes
which already-computed window readouts are stitched into normal points.
"""
from __future__ import annotations

import hashlib

import numpy as np

WINDOW = 240
STRIDE = 60
ARMS = ("H0", "H-R", "H-Q", "H-RQ")
SHAM_ARMS = ("H-R-sham", "H-Q-sham")
SCORE_ARMS = ARMS + SHAM_ARMS
STATS = ("x30", "k3")


def anomalous_windows(labels: np.ndarray, starts: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """True when a raw 240-point view overlaps at least one labeled anomaly point."""
    y = np.asarray(labels, dtype=bool).reshape(-1)
    starts = np.asarray(starts, dtype=np.int64)
    if np.any(starts < 0) or np.any(starts + window > len(y)):
        raise ValueError("window starts fall outside the label vector")
    return np.asarray([bool(y[s : s + window].any()) for s in starts], dtype=bool)


def grids_from_distances(
    distances: np.ndarray,
    starts: np.ndarray,
    reference_indices: np.ndarray,
    anomalous: np.ndarray,
    *,
    window: int = WINDOW,
    baseline_grids: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """Apply H0/H-R reference masks to [query, patch, reference] distances.

    If ``baseline_grids`` is supplied, H-R query rows with fewer than three
    legal references are copied from H0 as preregistered.
    """
    d = np.asarray(distances, dtype=np.float32)
    starts = np.asarray(starts, dtype=np.int64)
    refs = np.asarray(reference_indices, dtype=np.int64)
    bad = np.asarray(anomalous, dtype=bool)
    if d.ndim != 3 or d.shape[0] != len(starts) or d.shape[2] != len(refs):
        raise ValueError("distance tensor dimensions do not match starts/references")
    if bad.shape != starts.shape or np.any(refs < 0) or np.any(refs >= len(starts)):
        raise ValueError("invalid anomaly mask or reference indices")

    result = {
        "x30": np.zeros((len(starts), d.shape[1]), dtype=np.float32),
        "k3": np.full((len(starts), d.shape[1]), np.inf, dtype=np.float32),
    }
    if baseline_grids is not None:
        for stat in STATS:
            arr = np.asarray(baseline_grids[stat], dtype=np.float32)
            if arr.shape != result[stat].shape:
                raise ValueError(f"baseline {stat} grid shape mismatch")
            result[stat][:] = arr

    baseline_counts = np.zeros(len(starts), dtype=np.int64)
    removed_counts = np.zeros(len(starts), dtype=np.int64)
    retained_counts = np.zeros(len(starts), dtype=np.int64)
    x30_aggregation_counts = np.zeros(len(starts), dtype=np.int64)
    fallback = np.zeros(len(starts), dtype=bool)
    removed_fraction = np.zeros(len(starts), dtype=np.float64)
    for i, start in enumerate(starts):
        local_allowed = np.abs(start - starts[refs]) >= int(window)
        baseline_counts[i] = int(local_allowed.sum())
        retained = local_allowed & ~bad[refs]
        retained_counts[i] = int(retained.sum())
        removed_counts[i] = int((local_allowed & bad[refs]).sum())
        removed_fraction[i] = (
            float((local_allowed & bad[refs]).sum() / baseline_counts[i])
            if baseline_counts[i]
            else 0.0
        )
        if retained_counts[i] < 3:
            fallback[i] = True
            count = int(baseline_counts[i])
            x30_aggregation_counts[i] = (
                max(1, (3 * count + 9) // 10) if count else 0
            )
            continue

        count = int(retained_counts[i])
        selected_distances = d[i][:, retained]
        if selected_distances.shape != (d.shape[1], count):
            raise AssertionError(
                "H-R distance slice must be [patch, retained_reference]; "
                f"got {selected_distances.shape}, expected {(d.shape[1], count)}"
            )
        ordered = np.sort(selected_distances, axis=-1, kind="stable")
        result["k3"][i] = ordered[:, min(3, count) - 1]
        n_low = max(1, (3 * count + 9) // 10)
        x30_aggregation_counts[i] = n_low
        result["x30"][i] = np.mean(ordered[:, :n_low], axis=-1, dtype=np.float32)

    return result, {
        "reference_pool_size": int(len(refs)),
        "anomalous_reference_fraction": float(bad[refs].mean()) if len(refs) else 0.0,
        "mean_query_removed_reference_fraction": float(removed_fraction.mean()) if len(starts) else 0.0,
        "fallback_query_windows": int(fallback.sum()),
        "fallback_query_fraction": float(fallback.mean()) if len(starts) else 0.0,
        "mean_h0_locally_allowed_references": float(baseline_counts.mean()) if len(starts) else 0.0,
        "mean_hr_retained_references": float(retained_counts.mean()) if len(starts) else 0.0,
        "query_reference_support": [
            {
                "original_legal": int(original),
                "removed": int(removed),
                "remaining": int(remaining),
                "x30_aggregation_count": int(aggregate),
                "fallback_to_h0": bool(use_fallback),
            }
            for original, removed, remaining, aggregate, use_fallback in zip(
                baseline_counts,
                removed_counts,
                retained_counts,
                x30_aggregation_counts,
                fallback,
            )
        ],
        "affected_query_windows": int(np.count_nonzero(removed_counts)),
    }


def compute_h0_hr_grids(
    pcw_tokens: np.ndarray,
    starts: np.ndarray,
    labels: np.ndarray,
    rr,
    *,
    device: str,
    batch_windows: int = 2,
    window: int = WINDOW,
    sham_seed: int = 20261211,
    series_key: str = "",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Compute H0 and H-R grids from one shared E21 distance tensor."""
    tokens = np.asarray(pcw_tokens, dtype=np.float32)
    starts = np.asarray(starts, dtype=np.int64)
    if tokens.ndim != 3 or len(tokens) != len(starts):
        raise ValueError("PCW tokens and starts must have matching window counts")

    refs = rr.reference_pool_indices(len(tokens))
    distances = rr.pairwise_best_patch_distances(
        tokens, tokens[refs], device=device, batch_windows=batch_windows, clip=False
    )
    allowed = rr.allowed_reference_mask(starts, refs, min_start_distance=window)
    baseline = {
        "x30": np.zeros((len(tokens), distances.shape[1]), dtype=np.float32),
        "k3": np.full((len(tokens), distances.shape[1]), np.inf, dtype=np.float32),
    }
    for i, count_value in enumerate(allowed.sum(axis=1)):
        count = int(count_value)
        if count == 0:
            continue
        row = distances[i].copy()
        row[:, ~allowed[i]] = np.inf
        ordered = np.sort(row, axis=-1, kind="stable")
        baseline["k3"][i] = ordered[:, min(3, count) - 1]
        n_low = max(1, (3 * count + 9) // 10)
        baseline["x30"][i] = np.mean(ordered[:, :n_low], axis=-1, dtype=np.float32)

    bad = anomalous_windows(labels, starts, window)
    hr, receipt = grids_from_distances(
        distances,
        starts,
        refs,
        bad,
        window=window,
        baseline_grids=baseline,
    )
    series_seed = int.from_bytes(
        hashlib.sha256(str(series_key).encode("utf-8")).digest()[:4], "little"
    )
    rng = np.random.default_rng(np.random.SeedSequence([int(sham_seed), series_seed]))
    bad_refs = bad[refs]
    sham_keep, sham_not_applicable = hr_sham_keep_mask(allowed, bad_refs, rng)
    hr_sham, sham_receipt = _grids_from_keep_mask(
        distances,
        allowed,
        sham_keep,
        baseline,
    )
    sham_receipt["not_applicable_query_windows"] = int(sham_not_applicable.sum())
    sham_receipt["not_applicable_mask"] = sham_not_applicable.tolist()
    receipt["H-R-sham"] = sham_receipt
    receipt["sham_seed"] = int(sham_seed)
    receipt["series_seed"] = int(series_seed)
    receipt["effective_series_seed"] = int(
        np.random.SeedSequence([int(sham_seed), series_seed]).generate_state(1)[0]
    )
    return baseline, hr, hr_sham, receipt


def hr_sham_keep_mask(
    local_allowed: np.ndarray, anomalous_reference_mask: np.ndarray, rng
) -> tuple[np.ndarray, np.ndarray]:
    """Remove a matched random count of clean refs; retain H0 on N/A queries."""
    allowed = np.asarray(local_allowed, dtype=bool)
    bad_refs = np.asarray(anomalous_reference_mask, dtype=bool)
    if allowed.ndim != 2 or bad_refs.shape != (allowed.shape[1],):
        raise ValueError("invalid H-R sham reference mask shapes")
    keep = allowed.copy()
    not_applicable = np.zeros(allowed.shape[0], dtype=bool)
    for i in range(len(allowed)):
        contaminated = np.flatnonzero(allowed[i] & bad_refs)
        clean = np.flatnonzero(allowed[i] & ~bad_refs)
        n_remove = len(contaminated)
        if len(clean) < n_remove:
            not_applicable[i] = True
            continue
        if n_remove:
            keep[i, rng.choice(clean, size=n_remove, replace=False)] = False
    return keep, not_applicable


def _grids_from_keep_mask(
    distances: np.ndarray,
    local_allowed: np.ndarray,
    retained_mask: np.ndarray,
    baseline_grids: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict]:
    """Aggregate a query-specific reference mask, retaining H0 on <3 refs."""
    d = np.asarray(distances, dtype=np.float32)
    result = {stat: np.asarray(baseline_grids[stat], dtype=np.float32).copy() for stat in STATS}
    original_counts = local_allowed.sum(axis=1).astype(np.int64)
    retained_counts = (local_allowed & retained_mask).sum(axis=1).astype(np.int64)
    removed_counts = (local_allowed & ~retained_mask).sum(axis=1).astype(np.int64)
    fallback = retained_counts < 3
    aggregate_counts = np.zeros(len(local_allowed), dtype=np.int64)
    for i in range(len(local_allowed)):
        if fallback[i]:
            count = int(original_counts[i])
            aggregate_counts[i] = max(1, (3 * count + 9) // 10) if count else 0
            continue
        selected_distances = d[i][:, local_allowed[i] & retained_mask[i]]
        count = int(retained_counts[i])
        if selected_distances.shape != (d.shape[1], count):
            raise AssertionError("reference mask changed distance patch/reference axes")
        ordered = np.sort(selected_distances, axis=-1, kind="stable")
        result["k3"][i] = ordered[:, min(3, count) - 1]
        aggregate_counts[i] = max(1, (3 * count + 9) // 10)
        result["x30"][i] = np.mean(
            ordered[:, : aggregate_counts[i]], axis=-1, dtype=np.float32
        )
    return result, {
        "query_reference_support": [
            {
                "original_legal": int(original),
                "removed": int(removed),
                "remaining": int(remaining),
                "x30_aggregation_count": int(aggregate),
                "fallback_to_h0": bool(use_fallback),
            }
            for original, removed, remaining, aggregate, use_fallback in zip(
                original_counts, removed_counts, retained_counts, aggregate_counts, fallback
            )
        ],
        "fallback_query_windows": int(fallback.sum()),
        "fallback_query_fraction": float(fallback.mean()) if len(fallback) else 0.0,
    }


def window_readout_vectors(lab, grid: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """The per-view vector used by lab.readout, before point-space stitching."""
    import torch
    import i96_core as core

    values = np.asarray(grid, dtype=float).reshape(-1, 15, 15)
    values = np.nan_to_num(values, posinf=0.0)
    tensor = torch.from_numpy(values)
    vectors = core.grid_to_window_vectors(tensor, core.coarse_centres()).cpu().numpy()
    return np.asarray([lab.resample(v, window) for v in vectors], dtype=np.float64)


def hq_stitch(
    h0_scores: np.ndarray,
    view_vectors: np.ndarray,
    starts: np.ndarray,
    labels: np.ndarray,
    *,
    window: int = WINDOW,
    view_eligible: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Replace only normal points covered by eligible views; retain H0 otherwise."""
    baseline = np.asarray(h0_scores, dtype=np.float64).reshape(-1)
    vectors = np.asarray(view_vectors, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.int64)
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    if vectors.shape != (len(starts), window) or len(baseline) != len(labels):
        raise ValueError("incompatible point scores, labels, starts, or view vectors")
    eligible = (
        ~anomalous_windows(labels, starts, window)
        if view_eligible is None
        else np.asarray(view_eligible, dtype=bool)
    )
    if eligible.shape != starts.shape:
        raise ValueError("view eligibility mask shape mismatch")

    total = np.zeros(len(baseline), dtype=np.float64)
    count = np.zeros(len(baseline), dtype=np.int64)
    for vector, start, use in zip(vectors, starts, eligible):
        if not use:
            continue
        total[start : start + window] += vector
        count[start : start + window] += 1

    normal = ~labels
    has_clean_view = normal & (count > 0)
    scores = baseline.copy()
    scores[has_clean_view] = total[has_clean_view] / count[has_clean_view]
    changed = normal & (scores != baseline)
    normal_count = int(normal.sum())
    near_event = points_near_events(labels, radius=WINDOW)
    without_clean = normal & (count == 0)
    return scores, {
        "normal_points": normal_count,
        "normal_points_with_eligible_view": int(has_clean_view.sum()),
        "normal_points_rewritten": int(changed.sum()),
        "normal_points_without_eligible_view": int(without_clean.sum()),
        "normal_points_rewritten_fraction": (
            float(changed.sum() / normal_count) if normal_count else 0.0
        ),
        "normal_points_without_eligible_view_fraction": (
            float(without_clean.sum() / normal_count) if normal_count else 0.0
        ),
        "normal_points_with_eligible_view_fraction": (
            float(has_clean_view.sum() / normal_count) if normal_count else 0.0
        ),
        "near_event_240_normal_points": int(np.count_nonzero(normal & near_event)),
        "near_event_240_normal_points_rewritten": int(
            np.count_nonzero(changed & near_event)
        ),
        "near_event_240_normal_points_without_eligible_view": int(
            np.count_nonzero(without_clean & near_event)
        ),
        "anomalous_points_changed": int(np.count_nonzero(scores[labels] != baseline[labels])),
    }


def points_near_events(labels: np.ndarray, radius: int = WINDOW) -> np.ndarray:
    """Mark points within ``radius`` points of any labeled event interval."""
    y = np.asarray(labels, dtype=bool).reshape(-1)
    near = np.zeros(len(y), dtype=bool)
    edges = np.diff(np.r_[False, y, False].astype(np.int8))
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        near[max(0, int(start) - radius) : min(len(y), int(end) + radius)] = True
    return near


def reference_affected_support(starts: np.ndarray, labels: np.ndarray, receipt: dict) -> dict:
    """Summarize points/events covered by query views whose reference set changed."""
    starts = np.asarray(starts, dtype=np.int64)
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    support = receipt["query_reference_support"]
    if len(starts) != len(support):
        raise ValueError("reference support does not match query starts")
    affected_views = np.asarray([int(item["removed"]) > 0 for item in support])
    affected_points = np.zeros(len(labels), dtype=bool)
    for start, affected in zip(starts, affected_views):
        if affected:
            affected_points[start : start + WINDOW] = True
    edges = np.diff(np.r_[False, labels, False].astype(np.int8))
    events = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
    affected_events = sum(bool(affected_points[start:end].any()) for start, end in events)
    return {
        "affected_query_windows": int(affected_views.sum()),
        "affected_events": int(affected_events),
        "total_events": int(len(events)),
        "affected_normal_points": int(np.count_nonzero(affected_points & ~labels)),
        "normal_points": int(np.count_nonzero(~labels)),
    }


def hq_sham_stitch(
    h0_scores: np.ndarray,
    hq_scores: np.ndarray,
    view_vectors: np.ndarray,
    starts: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    window: int = WINDOW,
) -> tuple[np.ndarray, dict]:
    """Randomly drop as many covering views as H-Q drops for H-Q-changed points."""
    baseline = np.asarray(h0_scores, dtype=np.float64).reshape(-1)
    hq = np.asarray(hq_scores, dtype=np.float64).reshape(-1)
    vectors = np.asarray(view_vectors, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.int64)
    labels = np.asarray(labels, dtype=bool).reshape(-1)
    if hq.shape != baseline.shape or vectors.shape != (len(starts), window):
        raise ValueError("incompatible H-Q sham input shapes")
    eligible = ~anomalous_windows(labels, starts, window)
    changed = (~labels) & (hq != baseline)
    sham = baseline.copy()
    rng = np.random.default_rng(int(seed))
    changed_points = np.flatnonzero(changed)
    for point in changed_points:
        left = int(np.searchsorted(starts, point - window + 1, side="left"))
        right = int(np.searchsorted(starts, point, side="right"))
        covering = np.arange(left, right, dtype=np.int64)
        clean_covering = covering[eligible[covering]]
        n_removed_by_hq = len(covering) - len(clean_covering)
        if len(clean_covering) == 0:
            raise AssertionError("H-Q-changed point has no eligible view")
        if n_removed_by_hq:
            removed = set(
                rng.choice(covering, size=n_removed_by_hq, replace=False).tolist()
            )
            retained = [int(idx) for idx in covering if int(idx) not in removed]
        else:
            retained = covering.tolist()
        if not retained:
            raise AssertionError("H-Q sham must retain at least one covering view")
        sham[point] = float(vectors[retained, point - starts[retained]].mean())
    return sham, {
        "normal_points_rewritten_by_hq": int(changed.sum()),
        "normal_points_sampled_by_sham": int(changed_points.size),
        "normal_points_sham_changed": int(np.count_nonzero(sham != baseline)),
        "seed": int(seed),
    }


def standard_readout(lab, grid: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    """Call the frozen lab.readout implementation (not a reimplementation)."""
    return np.asarray(lab.readout(grid, starts, length, WINDOW), dtype=np.float64)


def make_headroom_scores(
    lab,
    grids_h0: dict,
    grids_hr: dict,
    starts: np.ndarray,
    labels: np.ndarray,
    length: int,
    *,
    grids_hr_sham: dict | None = None,
    sham_seed: int = 20261211,
):
    """Build all four arms from H0/H-R grids using lab.readout's view mapping."""
    scores: dict[str, np.ndarray] = {}
    receipts: dict[str, dict] = {}
    for stat in STATS:
        h0 = standard_readout(lab, grids_h0[stat], starts, length)
        hr = standard_readout(lab, grids_hr[stat], starts, length)
        h0_views = window_readout_vectors(lab, grids_h0[stat])
        hr_views = window_readout_vectors(lab, grids_hr[stat])
        hq, q_receipt = hq_stitch(h0, h0_views, starts, labels)
        hrq, rq_receipt = hq_stitch(hr, hr_views, starts, labels)
        if grids_hr_sham is not None:
            hr_sham = standard_readout(lab, grids_hr_sham[stat], starts, length)
            hq_sham, hq_sham_receipt = hq_sham_stitch(
                h0,
                hq,
                h0_views,
                starts,
                labels,
                seed=int(sham_seed),
            )
        else:
            hr_sham = hq_sham = None
            hq_sham_receipt = {}
        for arm, values in (("H0", h0), ("H-R", hr), ("H-Q", hq), ("H-RQ", hrq)):
            if values.shape != (length,) or not np.isfinite(values).all():
                raise RuntimeError(f"{arm}_{stat}: invalid point score")
            scores[f"{arm}_{stat}"] = values
        for arm, values in (("H-R-sham", hr_sham), ("H-Q-sham", hq_sham)):
            if values is None:
                continue
            if values.shape != (length,) or not np.isfinite(values).all():
                raise RuntimeError(f"{arm}_{stat}: invalid point score")
            scores[f"{arm}_{stat}"] = values
        receipts[stat] = {
            "H-Q": q_receipt,
            "H-RQ": rq_receipt,
            "H-Q-sham": hq_sham_receipt,
        }
    return scores, receipts
