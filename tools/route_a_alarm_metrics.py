"""Fixed-threshold, pointwise alarm metrics for Route A window scores."""

from __future__ import annotations

import numpy as np


def _integer_vector(values, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer array")
    return raw.astype(np.int64, copy=False)


def evaluate(scores, calibration_scores, starts, labels, window: int = 224, stride: int = 56):
    """Evaluate one score and decision per window, with fixed calibration rank.

    The alarm threshold is the 286th sorted calibration score (index 285),
    and alarms use strict ``>``. Event credit depends only on the decision
    endpoint, never on overlap between the input window and an event.
    """
    scores = np.asarray(scores, dtype=np.float64)
    calibration = np.asarray(calibration_scores, dtype=np.float64)
    starts = _integer_vector(starts, "starts")
    labels = _integer_vector(labels, "labels")
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("scores must be a finite one-dimensional array")
    if calibration.ndim != 1 or len(calibration) != 300 or not np.isfinite(calibration).all():
        raise ValueError("calibration_scores must contain exactly 300 finite values")
    if labels.size < 1 or not np.isin(labels, (0, 1)).all():
        raise ValueError("labels must be a nonempty per-second array containing only 0 or 1")
    if len(scores) != len(starts) or not len(scores):
        raise ValueError("scores and starts must have the same nonzero length")
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("window must be a positive integer")
    if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if np.any(starts < 0) or np.any(starts + window > len(labels)):
        raise ValueError("every window support must lie within labels")
    if np.any(np.diff(starts) <= 0):
        raise ValueError("starts must be strictly increasing")

    threshold = float(np.sort(calibration)[285])
    alarms = scores > threshold
    endpoints = starts + window - 1
    supports_normal = np.array([not labels[s : s + window].any() for s in starts])
    normal_alarms = alarms & supports_normal
    eligible_count = int(supports_normal.sum())
    exposure_hours = eligible_count * stride / 3600.0
    normal_alarm_count = int(normal_alarms.sum())

    # Merge normal alarm decisions only when consecutive windows are adjacent
    # in the declared stride grid.
    alarm_starts = starts[normal_alarms]
    episodes = int(len(alarm_starts) > 0)
    if len(alarm_starts) > 1:
        episodes += int(np.count_nonzero(np.diff(alarm_starts) != stride))

    events = []
    transitions = np.diff(np.r_[0, labels, 0])
    for begin, finish in zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)):
        hit_indices = np.flatnonzero(alarms & (endpoints >= begin) & (endpoints <= finish - 1))
        first_hit = int(endpoints[hit_indices[0]]) if len(hit_indices) else None
        events.append({
            "start": int(begin),
            "end": int(finish - 1),
            "hit": first_hit is not None,
            "delay_seconds": int(first_hit - begin) if first_hit is not None else None,
        })

    full_duration = int(len(labels))
    evaluated_duration = int(min(full_duration, max(0, int(endpoints.max()) + 1)))
    return {
        "threshold_rank_1based": 286,
        "threshold": threshold,
        "alarm_decisions": int(alarms.sum()),
        "decision_endpoints": endpoints.tolist(),
        "events": events,
        "event_count": len(events),
        "event_hits": sum(event["hit"] for event in events),
        "event_recall": (sum(event["hit"] for event in events) / len(events)) if events else None,
        "normal_eligible_decisions": eligible_count,
        "normal_alarm_decisions": normal_alarm_count,
        "normal_alarm_decisions_per_hour": normal_alarm_count / exposure_hours if exposure_hours else None,
        "merged_normal_alarm_episodes": episodes,
        "merged_normal_alarm_episodes_per_hour": episodes / exposure_hours if exposure_hours else None,
        "normal_decision_fraction": normal_alarm_count / eligible_count if eligible_count else None,
        "normal_exposure_hours": exposure_hours,
        "full_test_duration_seconds": full_duration,
        "evaluated_duration_seconds": evaluated_duration,
        "tail_omission_seconds": full_duration - evaluated_duration,
    }


def paired_event_bootstrap_recall_contrast(left_hits, right_hits, *, seed: int = 20261024, resamples: int = 2000):
    """Descriptive paired event bootstrap for left-minus-right recall."""
    left = np.asarray(left_hits)
    right = np.asarray(right_hits)
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape or not left.size:
        raise ValueError("paired event hit vectors must be nonempty and have equal length")
    if not np.isin(left, (0, 1, False, True)).all() or not np.isin(right, (0, 1, False, True)).all():
        raise ValueError("event hit vectors must contain only 0 or 1")
    if isinstance(resamples, bool) or not isinstance(resamples, (int, np.integer)) or resamples < 1:
        raise ValueError("resamples must be a positive integer")
    delta = left.astype(float) - right.astype(float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(resamples, len(delta)))
    sampled = delta[indices].mean(axis=1)
    return {
        "recall_contrast_left_minus_right": float(delta.mean()),
        "descriptive_iid_event_bootstrap_95ci": [float(x) for x in np.quantile(sampled, [0.025, 0.975])],
        "resamples": int(resamples),
        "seed": int(seed),
        "interpretation": "descriptive IID event bootstrap; events are not independent episodes",
    }
