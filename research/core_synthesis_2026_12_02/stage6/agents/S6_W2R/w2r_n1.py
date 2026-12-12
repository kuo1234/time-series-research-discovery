"""Descriptive N1 natural-reference deletion replay with frozen PCW state."""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np

from w2r_preflight import N1_EVENT_SEED, N1_EVENTS_PER_SEQUENCE
from w2r_selection import PairSelection, WINDOW
from w2r_preflight import event_intervals


def _event_score(scores: Sequence[float], event_span: tuple[int, int]) -> float:
    values = np.asarray(scores, dtype=np.float64)
    begin, end = map(int, event_span)
    if (
        values.ndim != 1
        or not (0 <= begin < end <= len(values))
        or not np.isfinite(values[begin:end]).all()
    ):
        raise ValueError("N1 replay requires finite point scores covering the event")
    return float(values[begin:end].mean())


def _selected_start_set(selection: PairSelection) -> set[int]:
    selection.validate()
    return set(selection.reference_starts[selection.mask].astype(int).tolist())


def n1_replay_event(
    *,
    labels: Sequence[int],
    event_span: tuple[int, int],
    reference_starts: Sequence[int],
    query_starts: Sequence[int],
    event_reference_indices: Sequence[int],
    random_reference_pool_indices: Sequence[int],
    sequence_index: int,
    event_index: int,
    score_with_removed_references: Callable[[np.ndarray], Sequence[float]],
    full_scores: Sequence[float],
    covering_selection: PairSelection,
    n_random: int = 5,
) -> dict:
    """Run one label-defined event deletion and five matched random deletions.

    `score_with_removed_references` must hold the full-sequence PCW state fixed
    and return point scores for the same frozen outer-fold model. This function
    does not read checkpoints, labels beyond the event mask, or metrics.
    """
    y = np.asarray(labels)
    starts = np.asarray(reference_starts, dtype=np.int64)
    qstarts = np.asarray(query_starts, dtype=np.int64)
    event_refs = np.unique(np.asarray(event_reference_indices, dtype=np.int64))
    random_pool = np.unique(np.asarray(random_reference_pool_indices, dtype=np.int64))
    if (
        y.ndim != 1
        or not len(y)
        or not np.isin(y, (0, 1)).all()
        or starts.ndim != 1
        or not len(starts)
        or np.any(starts < 0)
        or np.any(starts + WINDOW > len(y))
        or qstarts.ndim != 1
        or not len(qstarts)
        or np.any(qstarts < 0)
        or np.any(qstarts + WINDOW > len(y))
        or np.any(np.diff(qstarts) < 0)
        or event_refs.ndim != 1
        or len(event_refs) < 3
        or random_pool.ndim != 1
        or len(random_pool) < len(event_refs)
        or np.any(event_refs < 0)
        or np.any(event_refs >= len(starts))
        or np.any(random_pool < 0)
        or np.any(random_pool >= len(starts))
        or np.intersect1d(event_refs, random_pool).size
    ):
        raise ValueError("N1 event/random reference sets are empty or malformed")
    if n_random != 5:
        raise ValueError("N1 fixes five matched random removals")
    begin, end = map(int, event_span)
    if not (0 <= begin < end <= len(y)) or not y[begin:end].all():
        raise ValueError("N1 target span must be fully labeled anomalous")
    events = event_intervals(y)
    if (begin, end) not in events or len(events) < 2:
        raise ValueError("N1 target must be one event among at least two labeled events")
    target_event_index = events.index((begin, end))
    if (
        int(event_index) != target_event_index
        or int(sequence_index) < 0
        or target_event_index >= N1_EVENTS_PER_SEQUENCE
    ):
        raise ValueError("N1 seed indices must match the frozen sequence/event order")
    covering = qstarts[(qstarts < end) & (qstarts + WINDOW > begin)]
    if not len(covering):
        raise ValueError("N1 target event has no covering query windows")
    other_event_overlap = np.asarray(
        [
            any(
                event_index != target_event_index
                and max(int(start), other_begin)
                < min(int(start) + WINDOW, other_end)
                for event_index, (other_begin, other_end) in enumerate(events)
            )
            for start in starts
        ],
        dtype=bool,
    )
    any_event_overlap = np.asarray(
        [
            any(
                max(int(start), other_begin) < min(int(start) + WINDOW, other_end)
                for other_begin, other_end in events
            )
            for start in starts
        ],
        dtype=bool,
    )
    legal_union = np.zeros(len(starts), dtype=bool)
    legal_all = np.ones(len(starts), dtype=bool)
    for query_start in covering:
        legal = np.abs(starts - int(query_start)) >= WINDOW
        legal_union |= legal
        legal_all &= legal
    expected_event_refs = np.flatnonzero(other_event_overlap & legal_union)
    expected_random_pool = np.flatnonzero((~any_event_overlap) & legal_all)
    if not np.array_equal(event_refs, expected_event_refs):
        raise ValueError("N1 event reference set disagrees with label-defined eligibility")
    if not np.array_equal(random_pool, expected_random_pool):
        raise ValueError("N1 random pool disagrees with label-defined eligibility")
    full = np.asarray(full_scores, dtype=np.float64)
    if full.shape != y.shape or not np.isfinite(full[begin:end]).all():
        raise ValueError("N1 full scores must be finite over the event and match labels")
    baseline = _event_score(full, event_span)
    event_score = _event_score(
        score_with_removed_references(event_refs), event_span
    )

    rng = np.random.default_rng(
        N1_EVENT_SEED + 1000 * int(sequence_index) + int(event_index)
    )
    random_sets = [
        np.sort(rng.choice(random_pool, size=len(event_refs), replace=False))
        for _ in range(n_random)
    ]
    random_scores = [
        _event_score(score_with_removed_references(indices), event_span)
        for indices in random_sets
    ]
    selection_refs = _selected_start_set(covering_selection)
    event_ref_starts = set(starts[event_refs].astype(int).tolist())
    random_ref_starts = [
        set(starts[indices].astype(int).tolist()) for indices in random_sets
    ]
    event_neighbor_fraction = (
        len(event_ref_starts & selection_refs) / len(event_ref_starts)
    )
    random_neighbor_fractions = [
        len(ref_set & selection_refs) / len(ref_set) for ref_set in random_ref_starts
    ]
    random_mean = float(np.mean(random_scores))
    return {
        "event_span": [begin, end],
        "event_reference_count": int(len(event_refs)),
        "matched_random_reference_count": int(len(event_refs)),
        "random_repeats": n_random,
        "seed": N1_EVENT_SEED + 1000 * int(sequence_index) + int(event_index),
        "s_full": baseline,
        "s_remove_event_references": event_score,
        "s_remove_random_mean": random_mean,
        "N1": event_score - random_mean,
        "event_removal_minus_full": event_score - baseline,
        "random_removal_minus_full": [score - baseline for score in random_scores],
        "removed_event_reference_fraction_in_union_of_top_K": event_neighbor_fraction,
        "removed_random_reference_fraction_in_union_of_top_K": random_neighbor_fractions,
        "pcw_state_reestimated": False,
    }


def aggregate_n1_by_group(event_rows: Sequence[Mapping]) -> dict:
    if not event_rows:
        return {
            "status": "COUNTS_ONLY_LT_8_GROUPS",
            "applicable_events": 0,
            "applicable_groups": 0,
            "group_means": {},
        }
    by_group: dict[str, list[float]] = {}
    for row in event_rows:
        group = str(row["group"])
        value = float(row["N1"])
        if not np.isfinite(value):
            raise ValueError("N1 event values must be finite")
        by_group.setdefault(group, []).append(value)
    group_means = {group: float(np.mean(values)) for group, values in by_group.items()}
    if len(group_means) < 8:
        return {
            "status": "COUNTS_ONLY_LT_8_GROUPS",
            "applicable_events": len(event_rows),
            "applicable_groups": len(group_means),
            "group_means": group_means,
        }
    return {
        "status": "READY_FOR_GROUP_BOOTSTRAP",
        "applicable_events": len(event_rows),
        "applicable_groups": len(group_means),
        "group_means": group_means,
    }


__all__ = ["aggregate_n1_by_group", "n1_replay_event"]
