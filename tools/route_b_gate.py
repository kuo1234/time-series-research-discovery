"""Small, CPU-only primitives for a frozen causal second-encoding gate.

This module does not train a gate or read archived labels. The retrospective
diagnostic is deliberately separate from the prospective routing primitives.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Mapping, Sequence


FEATURES = ("joint_score", "cross_channel_residual")


@dataclass(frozen=True)
class Normalizer:
    center: tuple[float, float]
    scale: tuple[float, float]
    fit_episode_ids: frozenset[str]

    def score(self, joint_score: float, cross_channel_residual: float) -> float:
        values = (joint_score, cross_channel_residual)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("gate features must be finite")
        # Both inputs are anomaly-oriented nonnegative scores. The max is a
        # predeclared OR rule; no learned coefficient is fitted on test data.
        return max(
            (value - center) / scale
            for value, center, scale in zip(values, self.center, self.scale)
        )


@dataclass(frozen=True)
class CalibratedGate:
    normalizer: Normalizer
    threshold: float
    alpha: float
    calibration_episode_ids: frozenset[str]


@dataclass(frozen=True)
class RouteDecision:
    episode_id: str
    window_id: str
    route: str
    statistic: float
    extra_image_equivalents: int
    fine_score: float | None = None


def _finite(value: float) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _check_episode_map(episodes: Mapping[str, Sequence[tuple[float, float]]]) -> None:
    if not episodes:
        raise ValueError("at least one episode is required")
    if any(not episode_id for episode_id in episodes):
        raise ValueError("episode IDs must be nonempty")
    for episode_id, rows in episodes.items():
        if not rows:
            raise ValueError(f"episode {episode_id!r} has no windows")
        for row in rows:
            if len(row) != 2 or not all(_finite(value) for value in row):
                raise ValueError("each window must have two finite gate features")


def fit_normalizer(
    fit_episodes: Mapping[str, Sequence[tuple[float, float]]],
) -> Normalizer:
    """Fit robust feature centers/scales on normal-fit episodes only."""
    _check_episode_map(fit_episodes)
    columns = list(zip(*(row for rows in fit_episodes.values() for row in rows)))
    centers = tuple(float(statistics.median(column)) for column in columns)
    scales = tuple(
        float(statistics.median(abs(value - center) for value in column))
        for column, center in zip(columns, centers)
    )
    if any(scale <= 0 for scale in scales):
        raise ValueError("normal-fit feature scale is zero; gate is not identifiable")
    return Normalizer(centers, scales, frozenset(fit_episodes))


def _conformal_order_statistic(scores: Sequence[float], alpha: float) -> float:
    """Finite-sample split-conformal upper order statistic; +inf if unresolved."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if not scores or not all(_finite(score) for score in scores):
        raise ValueError("calibration scores must be a nonempty finite sequence")
    rank = math.ceil((len(scores) + 1) * (1.0 - alpha))  # one-based
    if rank > len(scores):
        return math.inf
    return float(sorted(scores)[rank - 1])


def calibrate_gate(
    normalizer: Normalizer,
    calibration_episodes: Mapping[str, Sequence[tuple[float, float]]],
    *,
    alpha: float = 0.05,
) -> CalibratedGate:
    """Calibrate the max-window statistic on disjoint normal episodes.

    A future deployment block is one fixed-duration normal hour, and the gate
    permits at most one escalation per block. The target is therefore a
    probability of any escalation per normal-hour block, not a pointwise FAR.
    """
    _check_episode_map(calibration_episodes)
    overlap = normalizer.fit_episode_ids & frozenset(calibration_episodes)
    if overlap:
        raise ValueError(f"fit/calibration episodes overlap: {sorted(overlap)}")
    block_scores = [
        max(normalizer.score(*row) for row in rows)
        for rows in calibration_episodes.values()
    ]
    return CalibratedGate(
        normalizer=normalizer,
        threshold=_conformal_order_statistic(block_scores, alpha),
        alpha=alpha,
        calibration_episode_ids=frozenset(calibration_episodes),
    )


class CausalBudgetedRouter:
    """Online first-crossing router with one escalation per episode/hour."""

    def __init__(
        self,
        gate: CalibratedGate,
        *,
        test_episode_ids: Sequence[str],
        total_windows: int,
        total_image_budget: int,
        reserve_image_equivalents: int = 0,
    ) -> None:
        if total_windows <= 0 or total_image_budget < 0 or reserve_image_equivalents < 0:
            raise ValueError("window count and image budget must be nonnegative")
        if total_image_budget < total_windows + reserve_image_equivalents:
            raise ValueError("image budget must cover the first-stage images and reserve")
        test_ids = frozenset(test_episode_ids)
        if not test_ids or not all(test_ids):
            raise ValueError("test episode IDs must be nonempty")
        overlap = test_ids & (gate.normalizer.fit_episode_ids | gate.calibration_episode_ids)
        if overlap:
            raise ValueError(f"test episodes overlap fit/calibration: {sorted(overlap)}")
        self.gate = gate
        self.test_episode_ids = test_ids
        self.total_windows = total_windows
        self.total_image_budget = total_image_budget
        self.reserve_image_equivalents = reserve_image_equivalents
        self.max_escalations = max(
            0,
            (total_image_budget - total_windows - reserve_image_equivalents) // 2,
        )
        self.windows_seen = 0
        self.image_equivalents_spent = 0
        self.escalations_used = 0
        self._last_window_end: datetime | None = None
        self._episode_escalated: set[str] = set()

    def route(
        self,
        *,
        episode_id: str,
        window_id: str,
        window_end: datetime,
        features_available_at: datetime,
        joint_score: float,
        cross_channel_residual: float,
    ) -> RouteDecision:
        if episode_id not in self.test_episode_ids:
            raise ValueError("window episode is outside the frozen test episode set")
        if features_available_at > window_end:
            raise ValueError("lookahead: a gate feature arrived after the window end")
        if self._last_window_end is not None and window_end <= self._last_window_end:
            raise ValueError("test windows must arrive in strictly increasing time order")
        if self.windows_seen >= self.total_windows:
            raise ValueError("more windows supplied than the frozen horizon")
        self.windows_seen += 1
        self._last_window_end = window_end
        self.image_equivalents_spent += 1  # the cheap joint image is always run
        statistic = self.gate.normalizer.score(joint_score, cross_channel_residual)
        if episode_id in self._episode_escalated or statistic <= self.gate.threshold:
            return RouteDecision(episode_id, window_id, "JOINT_ONLY", statistic, 0)
        self._episode_escalated.add(episode_id)
        if self.escalations_used >= self.max_escalations:
            return RouteDecision(episode_id, window_id, "SKIPPED_BUDGET", statistic, 0)
        self.escalations_used += 1
        self.image_equivalents_spent += 2  # two full-resolution channel views
        return RouteDecision(episode_id, window_id, "ESCALATE", statistic, 2)

    def record_fine_score(self, decision: RouteDecision, score: float | None) -> RouteDecision:
        if decision.route != "ESCALATE":
            raise ValueError("a fine score can only resolve an escalated decision")
        if score is None:
            return RouteDecision(
                decision.episode_id,
                decision.window_id,
                "FINE_UNAVAILABLE",
                decision.statistic,
                decision.extra_image_equivalents,
                None,
            )
        if not _finite(score):
            raise ValueError("fine score must be finite or explicitly unavailable")
        return RouteDecision(
            decision.episode_id,
            decision.window_id,
            "FINE_SCORED",
            decision.statistic,
            decision.extra_image_equivalents,
            float(score),
        )


def retrospective_diagnostic(
    metrics_path: Path,
    vision_path: Path,
) -> dict[str, object]:
    """Describe saved J-joint threshold behavior without fitting a gate."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    vision = json.loads(vision_path.read_text(encoding="utf-8"))
    scores = vision["scores"]
    calibration = scores["calibration_scores"]["J-joint"]
    cases = scores["case_scores"]["J-joint"]
    threshold = float(metrics["arms"]["J-joint"]["calibration_threshold_99"])
    losses = metrics["paired_gain_loss"]["I-full"]["joint_loss_event_ids"]
    event_to_case = {
        int(row["event_id"]): row["positive_case"]
        for row in metrics["arms"]["J-joint"]["paired_cases"]
    }
    loss_rows = []
    for event_id in losses:
        case_id = event_to_case[int(event_id)]
        value = float(cases[case_id])
        loss_rows.append({"event_id": event_id, "case_id": case_id, "joint_score": value, "crosses_normal_q99": value > threshold})
    positive = [(key, float(value)) for key, value in cases.items() if key.startswith("P")]
    normal = [(key, float(value)) for key, value in cases.items() if key.startswith("N")]
    return {
        "status": "RETROSPECTIVE_DESCRIPTIVE_ONLY",
        "normal_calibration_window_count": len(calibration),
        "saved_normal_q99": threshold,
        "positive_case_count": len(positive),
        "positive_q99_exceedances": sum(value > threshold for _, value in positive),
        "normal_case_count": len(normal),
        "normal_q99_exceedances": sum(value > threshold for _, value in normal),
        "archived_i_full_joint_loss_cases": loss_rows,
        "candidate_gate_fitted": False,
        "test_labels_used_for_threshold_selection": False,
        "interpretation": "A single saved joint score cannot identify full-vs-joint ranking losses; no causal cross-channel feature exists in this artifact.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(retrospective_diagnostic(args.metrics, args.vision), indent=2))


if __name__ == "__main__":
    main()
