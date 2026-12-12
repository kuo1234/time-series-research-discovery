"""Label-free candidate selection and post-selection G0 error ledger.

This module is intentionally synthetic-testable and does not load project data,
model outputs, labels from disk, or VLM packages. Labels enter only after the
candidate windows have been selected, for event bridging and diagnosis.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Mapping, Sequence

import numpy as np

WINDOW = 240
STRIDE = 60
NMS_DISTANCE = 120
CANDIDATE_FRACTION_PERCENT = 1.0
NEAR_EVENT_RADIUS = 240


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    start: int
    end: int
    score: float


@dataclass(frozen=True)
class ImageObservation:
    """Time support and horizontal resolution of the image actually shown."""

    start: int
    end: int
    width_px: int

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start or self.width_px < 1:
            raise ValueError("image observation needs a positive span and width")

    @property
    def points_per_pixel(self) -> float:
        return (self.end - self.start) / self.width_px


@dataclass(frozen=True)
class CandidateAnnotation:
    """Post-hoc, independently produced G0 tags; never passed to a selector."""

    rare_normal_mode: bool = False
    reference_contamination: bool = False
    cheap_numeric_reject: bool | None = None
    numeric_context: tuple[int, int] | None = None


def _finite_vector(values: Sequence[float], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return array


def event_spans(labels: Sequence[int | bool]) -> list[tuple[int, int]]:
    """Return contiguous positive spans as half-open [start, end) intervals."""
    values = np.asarray(labels)
    if values.ndim != 1 or not np.isin(values, (0, 1, False, True)).all():
        raise ValueError("labels must be a one-dimensional binary vector")
    mask = values.astype(bool)
    padded = np.r_[False, mask, False].astype(np.int8)
    edges = np.diff(padded)
    return list(
        zip(
            np.flatnonzero(edges == 1).astype(int).tolist(),
            np.flatnonzero(edges == -1).astype(int).tolist(),
        )
    )


def _window_starts(length: int, window: int, stride: int) -> np.ndarray:
    if window < 1 or stride < 1 or length < window:
        raise ValueError("series must contain at least one complete candidate window")
    starts = np.arange(0, length - window + 1, stride, dtype=np.int64)
    terminal = length - window
    if not len(starts) or int(starts[-1]) != terminal:
        starts = np.r_[starts, terminal]
    return starts


def select_fixed_candidates(
    scores: Sequence[float],
    *,
    window: int = WINDOW,
    stride: int = STRIDE,
    fraction_percent: float = CANDIDATE_FRACTION_PERCENT,
    nms_distance: int = NMS_DISTANCE,
) -> list[Candidate]:
    """Select fixed-budget windows using only scores, never labels.

    The ranking, final-window handling, budget rounding, stable start tie-break,
    and greedy start-distance NMS match Stage 6's frozen
    ``fixed_candidate_budget`` selector. The score-only adapter deliberately
    omits that function's label-dependent event-recall calculation and therefore
    also works on all-normal sequences (which otherwise early-return).
    """
    score = _finite_vector(scores, "scores")
    if not math.isfinite(fraction_percent) or not 0 < fraction_percent <= 100:
        raise ValueError("fraction_percent must be in (0, 100]")
    if nms_distance < 1:
        raise ValueError("nms_distance must be positive")

    starts = _window_starts(len(score), window, stride)
    window_scores = np.asarray(
        [score[int(start) : int(start) + window].mean() for start in starts],
        dtype=np.float64,
    )
    budget = max(1, int(math.ceil(fraction_percent / 100.0 * len(starts))))
    # lexsort's last key is primary: descending score, then ascending start.
    order = np.lexsort((starts, -window_scores))
    selected: list[int] = []
    for index in order:
        start = int(starts[index])
        if all(abs(start - previous) >= nms_distance for previous in selected):
            selected.append(start)
            if len(selected) >= budget:
                break

    return [
        Candidate(
            candidate_id=f"C{rank:04d}",
            start=start,
            end=start + window,
            score=float(score[start : start + window].mean()),
        )
        for rank, start in enumerate(selected, start=1)
    ]


def point_budget_threshold(
    scores: Sequence[float], *, fraction: float = 0.01
) -> float:
    """Minimum score in the stable top ceil(fraction * T) points."""
    score = _finite_vector(scores, "scores")
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    budget = max(1, int(math.ceil(fraction * len(score))))
    return float(np.sort(score)[-budget])


def _overlap_length(
    start: int, end: int, spans: Sequence[tuple[int, int]]
) -> int:
    return sum(max(0, min(end, event_end) - max(start, event_start)) for event_start, event_end in spans)


def _event_distance(
    start: int, end: int, spans: Sequence[tuple[int, int]]
) -> int | None:
    if not spans:
        return None
    distances = []
    for event_start, event_end in spans:
        if start < event_end and end > event_start:
            distances.append(0)
        elif end <= event_start:
            distances.append(event_start - end)
        else:
            distances.append(start - event_end)
    return min(distances)


def candidate_ledger(
    candidates: Sequence[Candidate],
    events: Sequence[tuple[int, int]],
    *,
    annotations: Mapping[str, CandidateAnnotation] | None = None,
    image: ImageObservation | None = None,
    near_event_radius: int = NEAR_EVENT_RADIUS,
) -> list[dict]:
    """Attach label-informed diagnostics after candidate selection.

    The diagnostic tags are allowed to overlap; they are not a mutually
    exclusive causal taxonomy. ``boundary_excess_fraction`` is descriptive and
    must not be read as a deployable boundary-refinement result.
    """
    if near_event_radius < 0:
        raise ValueError("near_event_radius must be nonnegative")
    annotations = annotations or {}
    rows: list[dict] = []
    for candidate in candidates:
        if candidate.start < 0 or candidate.end <= candidate.start:
            raise ValueError(f"{candidate.candidate_id}: invalid candidate interval")
        overlaps = [
            (index, max(0, min(candidate.end, end) - max(candidate.start, start)))
            for index, (start, end) in enumerate(events, start=1)
        ]
        matched = [(index, amount) for index, amount in overlaps if amount > 0]
        best_event, best_overlap = (
            max(matched, key=lambda pair: (pair[1], -pair[0]))
            if matched
            else (None, 0)
        )
        distance = _event_distance(candidate.start, candidate.end, events)
        annotation = annotations.get(candidate.candidate_id, CandidateAnnotation())

        image_coverage = None
        image_pixels = None
        event_pixels = None
        if image is not None:
            visible_points = max(
                0,
                min(candidate.end, image.end) - max(candidate.start, image.start),
            )
            image_coverage = visible_points / (candidate.end - candidate.start)
            image_pixels = visible_points / image.points_per_pixel
            if best_event is not None:
                event_start, event_end = events[best_event - 1]
                event_visible = max(
                    0,
                    min(event_end, image.end) - max(event_start, image.start),
                )
                event_pixels = event_visible / image.points_per_pixel

        context_comparable = None
        if annotation.numeric_context is not None and image is not None:
            context_comparable = annotation.numeric_context == (image.start, image.end)

        rows.append(
            {
                **asdict(candidate),
                "role": "event_supporting" if best_event is not None else "unmatched_candidate",
                "matched_event_indices": [index for index, _ in matched],
                "best_event_index": best_event,
                "overlap_points_best_event": int(best_overlap),
                "boundary_excess_fraction": (
                    float(1.0 - best_overlap / (candidate.end - candidate.start))
                    if best_event is not None
                    else None
                ),
                "wide_boundary_candidate": (
                    bool(1.0 - best_overlap / (candidate.end - candidate.start) >= 0.5)
                    if best_event is not None
                    else False
                ),
                "distance_to_nearest_event_points": distance,
                "near_event": (
                    bool(distance is not None and distance <= near_event_radius)
                ),
                "rare_normal_mode": bool(annotation.rare_normal_mode),
                "reference_contamination": bool(annotation.reference_contamination),
                "cheap_numeric_reject": annotation.cheap_numeric_reject,
                "numeric_context_matches_image": context_comparable,
                "image_visible_candidate_fraction": image_coverage,
                "image_candidate_width_pixels": image_pixels,
                "image_matched_event_width_pixels": event_pixels,
                "event_below_2_rendered_pixels": (
                    bool(event_pixels < 2.0) if event_pixels is not None else None
                ),
            }
        )
    return rows


def _event_hits(
    candidates: Sequence[Candidate],
    events: Sequence[tuple[int, int]],
) -> list[bool]:
    return [
        any(candidate.start < end and candidate.end > start for candidate in candidates)
        for start, end in events
    ]


def classify_h0_missed_events(
    events: Sequence[tuple[int, int]],
    candidates_by_arm: Mapping[str, Sequence[Candidate]],
    h0_scores: Sequence[float],
) -> list[dict]:
    """Apply the mutually exclusive HEADROOM-A1 H0-miss bridge in fixed order."""
    required = ("H0", "H-R", "H-Q", "H-RQ")
    missing = [arm for arm in required if arm not in candidates_by_arm]
    if missing:
        raise ValueError(f"candidate sets missing required arms: {missing}")
    score = _finite_vector(h0_scores, "h0_scores")
    threshold = point_budget_threshold(score)
    hit_by_arm = {
        arm: _event_hits(candidates_by_arm[arm], events) for arm in required
    }
    rows = []
    for event_index, (start, end) in enumerate(events, start=1):
        h0_hit = hit_by_arm["H0"][event_index - 1]
        family = None
        if not h0_hit:
            if hit_by_arm["H-R"][event_index - 1]:
                family = "R_can_rescue"
            elif hit_by_arm["H-Q"][event_index - 1]:
                family = "Q_can_rescue"
            elif hit_by_arm["H-RQ"][event_index - 1]:
                family = "only_RQ_can_rescue"
            elif bool(np.any(score[start:end] >= threshold)):
                family = "budget_or_NMS_failure"
            else:
                family = "no_local_separable_signal"
        rows.append(
            {
                "event_index": event_index,
                "start": int(start),
                "end": int(end),
                "h0_hit": bool(h0_hit),
                "hit_by_arm": {
                    arm: bool(hit_by_arm[arm][event_index - 1]) for arm in required
                },
                "h0_miss_error_family": family,
                "h0_point_threshold_1pct": threshold,
                "event_max_h0_score": float(np.max(score[start:end])),
            }
        )
    return rows


def build_sequence_ledger(
    scores_by_arm: Mapping[str, Sequence[float]],
    labels: Sequence[int | bool],
    *,
    candidate_overrides: Mapping[str, Sequence[Candidate]] | None = None,
    image: ImageObservation | None = None,
    annotations: Mapping[str, CandidateAnnotation] | None = None,
    reference_available: bool | None = None,
    metadata_available: bool | None = None,
) -> dict:
    """Build a synthetic-testable event/candidate ledger for one sequence."""
    required = ("H0", "H-R", "H-Q", "H-RQ")
    missing = [arm for arm in required if arm not in scores_by_arm]
    if missing:
        raise ValueError(f"scores missing required arms: {missing}")

    label = np.asarray(labels)
    if label.ndim != 1 or not np.isin(label, (0, 1, False, True)).all():
        raise ValueError("labels must be a one-dimensional binary vector")
    scores = {arm: _finite_vector(scores_by_arm[arm], arm) for arm in required}
    if any(values.shape != label.shape for values in scores.values()):
        raise ValueError("all score vectors and labels must have the same length")

    # This is the information boundary: selectors see only their arm's scores.
    # Explicit overrides permit auditing an upstream detector that emitted no
    # candidates; they do not alter the fixed-budget selector's behavior.
    candidate_overrides = candidate_overrides or {}
    unknown_overrides = set(candidate_overrides) - set(required)
    if unknown_overrides:
        raise ValueError(f"candidate overrides contain unknown arms: {sorted(unknown_overrides)}")
    candidates_by_arm = {}
    for arm, values in scores.items():
        if arm not in candidate_overrides:
            selected = select_fixed_candidates(values)
        else:
            selected = list(candidate_overrides[arm])
            ids = [candidate.candidate_id for candidate in selected]
            if len(ids) != len(set(ids)):
                raise ValueError(f"{arm}: candidate IDs must be unique")
            if any(
                candidate.start < 0
                or candidate.end <= candidate.start
                or candidate.end > len(label)
                or not math.isfinite(candidate.score)
                for candidate in selected
            ):
                raise ValueError(f"{arm}: candidate interval/score is invalid")
        candidates_by_arm[arm] = selected
    events = event_spans(label)
    baseline_rows = candidate_ledger(
        candidates_by_arm["H0"],
        events,
        annotations=annotations,
        image=image,
    )
    missed_events = classify_h0_missed_events(
        events, candidates_by_arm, scores["H0"]
    )
    for row in missed_events:
        if image is None:
            row["image_event_time_coverage_fraction"] = None
            row["image_event_width_pixels"] = None
            row["event_in_image_time_range"] = None
            row["event_below_2_rendered_pixels"] = None
        else:
            visible = max(
                0,
                min(row["end"], image.end) - max(row["start"], image.start),
            )
            coverage = visible / (row["end"] - row["start"])
            width_pixels = visible / image.points_per_pixel
            row["image_event_time_coverage_fraction"] = float(coverage)
            row["image_event_width_pixels"] = float(width_pixels)
            row["event_in_image_time_range"] = bool(coverage == 1.0)
            row["event_below_2_rendered_pixels"] = bool(
                coverage == 1.0 and width_pixels < 2.0
            )

    baseline_false_candidates = [
        row for row in baseline_rows if row["role"] == "unmatched_candidate"
    ]
    numeric_decisions = [
        row["cheap_numeric_reject"]
        for row in baseline_rows
        if row["cheap_numeric_reject"] is not None
    ]
    summary = {
        "length": int(len(label)),
        "event_count": int(len(events)),
        "baseline_candidate_count": int(len(baseline_rows)),
        "baseline_no_candidate_sequence": bool(not baseline_rows),
        "baseline_captured_events": int(sum(row["h0_hit"] for row in missed_events)),
        "baseline_event_recall": (
            float(np.mean([row["h0_hit"] for row in missed_events]))
            if missed_events
            else None
        ),
        "baseline_event_supporting_candidates": int(
            sum(row["role"] == "event_supporting" for row in baseline_rows)
        ),
        "wide_boundary_supporting_candidates": int(
            sum(row["wide_boundary_candidate"] for row in baseline_rows)
        ),
        "baseline_unmatched_candidates": int(len(baseline_false_candidates)),
        "unmatched_near_event": int(
            sum(row["near_event"] for row in baseline_false_candidates)
        ),
        "unmatched_rare_normal_mode": int(
            sum(row["rare_normal_mode"] for row in baseline_false_candidates)
        ),
        "unmatched_reference_contamination": int(
            sum(row["reference_contamination"] for row in baseline_false_candidates)
        ),
        "unmatched_rejected_by_cheap_numeric": int(
            sum(row["cheap_numeric_reject"] is True for row in baseline_false_candidates)
        ),
        "event_supporting_rejected_by_cheap_numeric": int(
            sum(
                row["role"] == "event_supporting"
                and row["cheap_numeric_reject"] is True
                for row in baseline_rows
            )
        ),
        "cheap_numeric_decisions_available": int(len(numeric_decisions)),
        "h0_missed_events": int(sum(not row["h0_hit"] for row in missed_events)),
        "h0_missed_events_in_image_time_range": (
            int(
                sum(
                    not row["h0_hit"] and row["event_in_image_time_range"]
                    for row in missed_events
                )
            )
            if image is not None
            else None
        ),
        "reference_available": reference_available,
        "metadata_available": metadata_available,
        "image_time_support": (
            [image.start, image.end] if image is not None else None
        ),
        "image_width_px": image.width_px if image is not None else None,
    }
    return {
        "diagnostic_only": True,
        "selector": {
            "window": WINDOW,
            "stride": STRIDE,
            "nms_start_distance": NMS_DISTANCE,
            "candidate_budget": "ceil(1% of candidate windows)",
            "ranking": "mean point score; descending score; stable ascending start ties",
            "label_access_during_selection": False,
        },
        "summary": summary,
        "candidates_by_arm": {
            arm: [asdict(candidate) for candidate in candidates]
            for arm, candidates in candidates_by_arm.items()
        },
        "baseline_candidate_ledger": baseline_rows,
        "event_bridge": missed_events,
    }
