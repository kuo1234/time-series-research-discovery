"""CPU-only contracts shared by the online-prefix preflight and later runner."""

import math

import numpy as np

WINDOW, STRIDE = 240, 60


def release_times(starts):
    return np.asarray(starts, dtype=np.int64) + WINDOW - 1


def nms_decision_times(starts, suppression_distance=120):
    """Latest release needed to finalize strict-distance NMS on the 60-point grid."""
    distance = int(suppression_distance)
    if distance < 0:
        raise ValueError("suppression distance must be nonnegative")
    lookahead = 0 if distance == 0 else ((distance - 1) // STRIDE) * STRIDE
    return release_times(starts) + lookahead


def cross_source_status(self_only, donor_counts):
    if self_only:
        return "not_piloted_self_only"
    return "unavailable_balanced_capacity" if donor_counts is None else "tested"


def window_layout(length, train_end):
    starts = np.arange(0, int(length) - WINDOW + 1, STRIDE, dtype=np.int64)
    prefix = np.flatnonzero(starts + WINDOW <= int(train_end))
    test = np.flatnonzero(starts >= int(train_end))
    return starts, prefix, prefix, test


def eligible_reference_counts(query_starts, reference_starts):
    queries = np.asarray(query_starts, dtype=np.int64)
    refs = np.asarray(reference_starts, dtype=np.int64)
    return (np.abs(queries[:, None] - refs[None, :]) >= WINDOW).sum(axis=1)


def source_balanced_counts(group_ids, available, k, target_group=None):
    groups = sorted(set(group_ids) - ({target_group} if target_group is not None else set()))
    k = int(k)
    if not groups or k < 1:
        return None
    for n_groups in range(min(k, len(groups)), 0, -1):
        q, r = divmod(k, n_groups)
        eligible = [
            group for group in groups
            if max(0, int(available.get(group, 0))) >= q
        ]
        extra = [
            group for group in eligible
            if max(0, int(available.get(group, 0))) >= q + 1
        ]
        if len(eligible) < n_groups or len(extra) < r:
            continue
        selected_extra = set(extra[:r])
        selected = sorted(selected_extra) + [
            group for group in eligible
            if group not in selected_extra
        ][:n_groups - r]
        if len(selected) == n_groups:
            return {
                group: q + int(group in selected_extra)
                for group in sorted(selected)
            }
    return None


def calibration(prefix_scores):
    values = np.asarray(prefix_scores, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return None
    median = float(np.median(values))
    q1, q3 = np.quantile(values, [0.25, 0.75])
    scale = float(q3 - q1)
    if not scale > 0:
        scale = float(values.std())
    if not scale > 0:
        scale = 1.0
    z = (values - median) / scale
    return {
        "median": median,
        "scale": scale,
        "threshold": float(np.quantile(z, 0.99)),
        "n": int(len(values)),
    }


def alerts_and_event_delays(test_releases, test_scores, threshold, events):
    releases = np.asarray(test_releases, dtype=np.int64)
    scores = np.asarray(test_scores, dtype=np.float64)
    if len(releases) != len(scores):
        raise ValueError("release times and scores must align")
    alert = np.isfinite(scores) & (scores > threshold)
    starts = releases - WINDOW + 1
    delays = []
    event_overlap = np.zeros(len(releases), dtype=bool)
    for start, end in np.asarray(events, dtype=np.int64).reshape(-1, 2):
        overlaps = (starts < end) & (releases >= start)
        event_overlap |= overlaps
        event_alerts = releases[alert & overlaps]
        delays.append(None if not len(event_alerts) else int(event_alerts.min() - start))
    normal_alerts = int((alert & ~event_overlap).sum())
    segments = int(alert[0]) + int(np.sum(alert[1:] & ~alert[:-1])) if len(alert) else 0
    return alert, delays, normal_alerts, segments


def top_fraction_indices(scores, fraction=0.01):
    values = np.asarray(scores, dtype=np.float64)
    valid = np.flatnonzero(np.isfinite(values))
    if not len(valid):
        return np.empty(0, dtype=np.int64)
    k = max(1, math.ceil(len(valid) * fraction))
    order = np.lexsort((valid, -values[valid]))
    return valid[order[:k]]
