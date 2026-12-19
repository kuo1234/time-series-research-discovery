"""CPU-only contracts shared by the online-prefix preflight and later runner."""

import math

import numpy as np

WINDOW, STRIDE = 240, 60


def release_times(starts):
    return np.asarray(starts, dtype=np.int64) + WINDOW - 1


def nms_decision_times(starts, suppression_distance=120):
    """Release + one look-ahead window: a LOWER BOUND only.

    Valid only for a local pairwise rule (``s`` kept unless an adjacent window
    within the strict distance outscores it). It is NOT a finalization time for
    the global greedy NMS budget used by B0: a later score can flip an earlier
    selection (Review 6 §4.2 counterexample). Global NMS stays retrospective;
    the primary online p99 policy does not use this function.
    """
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


def segment_layout(segments):
    """Offsets of concatenated segments from their *actual* lengths.

    ``segments`` is an ordered list of ``(name, length)``. Returns
    ``{name: (offset, length)}`` and the total length.
    """
    offsets, offset = {}, 0
    for name, length in segments:
        length = int(length)
        if name in offsets or length < 0:
            raise ValueError(f"invalid segment {name!r}")
        offsets[name] = (offset, length)
        offset += length
    return offsets, offset


def joint_reference_layout(fit_length, available_banks):
    """Reference ids and target offset for ``[fit | self? | cross? | target]``.

    ``available_banks`` maps bank name to ``(tokens, starts)``; offsets follow the
    actual bank lengths, never an assumed K (Review 5 §4.1: a missing self bank
    must not shift cross to 2K and target to 3K).
    """
    segments = [("fit", int(fit_length))]
    for name in ("self", "cross"):
        if name in available_banks:
            segments.append((name, len(available_banks[name][1])))
    offsets, total = segment_layout(segments)
    ids = {
        name: np.arange(offsets[name][0], offsets[name][0] + offsets[name][1], dtype=np.int64)
        for name in ("self", "cross") if name in offsets
    }
    return ids, total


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


EVENT_STATUS = ("in_event", "late", "miss")
ALERT_CLASS = ("in_event", "late_overlap", "normal")


def online_event_outcomes(query_starts, calibrated_scores, threshold, events,
                          emitted_at=None):
    """Causal event accounting for window alerts (Review 5 §4.1).

    A window with start ``s`` covers ``[s, s+240)``; its score is ready at
    ``s+239`` and, in the main threshold policy, emitted then. ``emitted_at``
    may only delay that time, never advance it.

    Per event ``[a, b)`` (half-open, absolute samples):
      * ``in_event`` - some alert window overlaps the event and is emitted at a
        time ``a <= t < b``;
      * ``late``     - no in-event alert, but some alert window overlaps the
        event and is emitted at ``t >= b`` (retrospective overlap only);
      * ``miss``     - no alert window overlaps the event.
    Each event is judged independently, so one alert may credit several events
    (e.g. in-event for the event containing its emission time and late for an
    earlier event it also overlaps). Alert-level accounting counts every alert
    once with priority ``in_event > late_overlap > normal``; ``normal`` alerts
    overlap no event and are the false alarms.
    """
    starts = np.asarray(query_starts, dtype=np.int64).reshape(-1)
    scores = np.asarray(calibrated_scores, dtype=np.float64).reshape(-1)
    if len(starts) != len(scores):
        raise ValueError("query starts and scores must align")
    ready = release_times(starts)
    emitted = ready if emitted_at is None else np.asarray(emitted_at, dtype=np.int64)
    if emitted.shape != ready.shape or np.any(emitted < ready):
        raise ValueError("emission may not precede the complete-window ready time")
    ev = np.asarray(events, dtype=np.int64).reshape(-1, 2)
    finite = np.isfinite(scores)
    alert = finite & (scores > float(threshold))
    overlap = (starts[:, None] < ev[None, :, 1]) & (starts[:, None] + WINDOW > ev[None, :, 0])
    inside = (emitted[:, None] >= ev[None, :, 0]) & (emitted[:, None] < ev[None, :, 1])
    after = emitted[:, None] >= ev[None, :, 1]
    in_event = alert[:, None] & overlap & inside
    late = alert[:, None] & overlap & after
    if np.any(alert[:, None] & overlap & ~inside & ~after):
        raise AssertionError("an overlapping alert was emitted before its event start")
    per_event = []
    for j, (a, b) in enumerate(ev):
        first_in = emitted[in_event[:, j]]
        first_late = emitted[late[:, j]]
        if len(first_in):
            status, t = "in_event", int(first_in.min())
        elif len(first_late):
            status, t = "late", int(first_late.min())
        else:
            status, t = "miss", None
        per_event.append({
            "event_start": int(a),
            "event_stop": int(b),
            "status": status,
            "first_emitted_at": t,
            "delay": None if t is None else int(t - a),
            "after_end": None if status != "late" else int(t - (b - 1)),
            "overlap_windows": int(overlap[:, j].sum()),
            "scoreable_overlap_windows": int((overlap[:, j] & finite).sum()),
            "in_event_feasible_windows": int((overlap[:, j] & inside[:, j]).sum()),
            "in_event_feasible_scoreable": int((overlap[:, j] & inside[:, j] & finite).sum()),
        })
    alert_class = np.full(len(starts), -1, dtype=np.int8)
    alert_class[alert] = 2
    alert_class[alert & late.any(axis=1)] = 1
    alert_class[alert & in_event.any(axis=1)] = 0
    credited = (in_event | late).sum(axis=1)
    normal_alert = alert & ~overlap.any(axis=1)
    normal_valid = finite & ~overlap.any(axis=1)
    runs = int(normal_alert[0]) + int(np.sum(normal_alert[1:] & ~normal_alert[:-1])) \
        if len(normal_alert) else 0
    segments = int(alert[0]) + int(np.sum(alert[1:] & ~alert[:-1])) if len(alert) else 0
    return {
        "alert": alert,
        "alert_class": alert_class,
        "ready_at": ready,
        "emitted_at": emitted,
        "events": per_event,
        "alerts": int(alert.sum()),
        "alert_segments": segments,
        "alerts_in_event": int((alert_class == 0).sum()),
        "alerts_late_overlap": int((alert_class == 1).sum()),
        "alerts_normal": int(normal_alert.sum()),
        "normal_alert_runs": runs,
        "normal_windows": int(normal_valid.sum()),
        "alerts_crediting_multiple_events": int((credited > 1).sum()),
    }


def nms_top_budget(starts, scores, fraction=0.01, distance=120):
    """B0-style greedy budget on window scores: ceil(fraction*N) picks, ties earlier."""
    starts = np.asarray(starts, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64)
    valid = np.flatnonzero(np.isfinite(values))
    if not len(valid):
        return np.empty(0, dtype=np.int64)
    budget = max(1, math.ceil(len(valid) * fraction))
    order = valid[np.lexsort((starts[valid], -values[valid]))]
    chosen = []
    for index in order:
        if any(abs(int(starts[index]) - int(starts[old])) < distance for old in chosen):
            continue
        chosen.append(int(index))
        if len(chosen) >= budget:
            break
    return np.asarray(chosen, dtype=np.int64)


def alerts_and_event_delays(test_releases, test_scores, threshold, events):
    """Legacy any-overlap accounting kept for v2 comparison (NOT an online recall):
    a window that overlaps the event counts even when released after event end."""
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
