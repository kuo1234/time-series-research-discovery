"""Whole-sequence W3 metrics and W1c descriptive summaries."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

from s6_analysis import (
    average_precision,
    fixed_candidate_budget,
    paired_w3_comparisons,
)

W3_PRIMARY_CONTRACTS = (
    "zero_shot_common_pipeline",
    "native_reference_pipeline",
)
W3_PRIMARY_METHODS = ("clip", "dino", "random_vit", "raw")
W3_SENSITIVITY_METHODS = (
    "dino_v2",
    "clear",
    "denoise",
    "left",
    "hydra",
)


def _binary_labels(labels: Sequence[int]) -> np.ndarray:
    result = np.asarray(labels)
    if result.ndim != 1 or not np.isin(result, (0, 1)).all():
        raise ValueError("evaluation labels must be a binary vector")
    return result.astype(np.uint8, copy=False)


def _random_seed_mean(score_values, expected_shape: tuple[int, ...]) -> np.ndarray:
    if isinstance(score_values, Mapping):
        if set(score_values) != {"seed20261213", "seed20261214"}:
            raise ValueError("random ViT requires both frozen seed outputs")
        arrays = [
            np.asarray(score_values[name], dtype=np.float64)
            for name in ("seed20261213", "seed20261214")
        ]
    elif isinstance(score_values, (tuple, list)) and len(score_values) == 2:
        arrays = [np.asarray(value, dtype=np.float64) for value in score_values]
    else:
        raise ValueError("random ViT scores must contain its two fixed seeds")
    if any(array.shape != expected_shape for array in arrays):
        raise ValueError("random ViT seed arrays must match the full series")
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError("random ViT scores must be finite")
    return np.mean(np.stack(arrays), axis=0)


def evaluate_w3_group(
    group_id: str,
    labels: Sequence[int],
    point_scores_by_contract: Mapping[str, Mapping[str, object]],
    *,
    vus_pr: Callable[[np.ndarray, np.ndarray], float],
) -> dict:
    """Evaluate one whole DEV series under both fixed W3 comparison contracts."""
    y = _binary_labels(labels)
    if len(y) == 0:
        raise ValueError("W3 series cannot be empty")
    if not y.any() or y.all():
        reason = "no_positive_labels" if not y.any() else "no_negative_labels"
        return {
            "group_id": str(group_id),
            "status": "EXCLUDED",
            "exclusion_reason": reason,
            "point_count": int(len(y)),
            "positive_count": int(y.sum()),
            "negative_count": int(len(y) - y.sum()),
        }
    outputs = {}
    group_rows = {}
    for contract in W3_PRIMARY_CONTRACTS:
        if contract not in point_scores_by_contract:
            raise ValueError(f"{group_id}: missing W3 contract {contract}")
        outputs[contract] = {}
        group_rows[contract] = {}
        methods = point_scores_by_contract[contract]
        if not set(W3_PRIMARY_METHODS).issubset(methods):
            missing = sorted(set(W3_PRIMARY_METHODS) - set(methods))
            raise ValueError(f"{group_id}/{contract}: missing methods {missing}")
        for method, supplied in methods.items():
            scores = (
                _random_seed_mean(supplied, y.shape)
                if method == "random_vit"
                else np.asarray(supplied, dtype=np.float64)
            )
            if scores.shape != y.shape or not np.isfinite(scores).all():
                raise ValueError(f"{group_id}/{contract}/{method}: invalid point scores")
            ap = average_precision(scores, y)
            vus = float(vus_pr(scores, y))
            if not np.isfinite(vus):
                raise ValueError(f"{group_id}/{contract}/{method}: VUS-PR is nonfinite")
            candidates = fixed_candidate_budget(scores, y)
            recall = candidates["fractions"]["1%"]["event_recall"]
            metrics = {
                "vus_pr": vus,
                "average_precision": ap,
                "candidate_recall_1pct": float(recall),
                "candidate_budget_curve": candidates["fractions"],
                "candidate_window_count": candidates["window_count"],
                "event_count": candidates["event_count"],
            }
            outputs[contract][str(method)] = metrics
            if method in W3_PRIMARY_METHODS:
                group_rows[contract].setdefault(str(method), []).append(
                    {
                        "group_id": str(group_id),
                        "vus_pr": vus,
                        "average_precision": ap,
                        "candidate_recall_1pct": float(recall),
                    }
                )
    return {
        "group_id": str(group_id),
        "status": "SCORED",
        "point_count": int(len(y)),
        "positive_count": int(y.sum()),
        "negative_count": int(len(y) - y.sum()),
        "contracts": outputs,
        "_paired_rows": group_rows,
    }


def evaluate_w3_collection(
    groups: Sequence[Mapping],
    *,
    vus_pr: Callable[[np.ndarray, np.ndarray], float],
    bootstrap_replicates: int = 10_000,
) -> dict:
    """Exclude label-degenerate full sequences and compare on paired groups."""
    scored = []
    excluded = []
    paired = {contract: {method: [] for method in W3_PRIMARY_METHODS} for contract in W3_PRIMARY_CONTRACTS}
    for group in groups:
        result = evaluate_w3_group(
            str(group["group_id"]),
            group["labels"],
            group["point_scores_by_contract"],
            vus_pr=vus_pr,
        )
        if result["status"] == "EXCLUDED":
            excluded.append(result)
            continue
        scored.append(result)
        for contract, methods in result["_paired_rows"].items():
            for method, rows in methods.items():
                paired[contract][method].extend(rows)
        del result["_paired_rows"]
    comparisons = (
        paired_w3_comparisons(
            paired,
            replicates=bootstrap_replicates,
        )
        if scored
        else {}
    )
    return {
        "status": "SCORED" if scored else "NO_ELIGIBLE_GROUPS",
        "contract": {
            "sequence_scope": "entire selected DEV series",
            "degenerate_sequences": "exclude and count if labels lack positives or negatives",
            "random_vit": "two fixed seed point scores averaged within each group",
            "primary_methods": list(W3_PRIMARY_METHODS),
            "sensitivity_methods": list(W3_SENSITIVITY_METHODS),
            "primary_comparisons": [
                "CLIP minus DINO",
                "CLIP minus random ViT",
                "CLIP minus raw",
            ],
            "bootstrap_unit": "source group",
        },
        "eligible_group_count": len(scored),
        "excluded_group_count": len(excluded),
        "excluded_groups": excluded,
        "groups": scored,
        "paired_primary_comparisons": comparisons,
    }


def summarize_w1c(
    group_records: Sequence[Mapping],
) -> dict:
    """Descriptive W1c event/view and fixed-five-reference replay summaries."""
    covering = []
    unavailable_views = []
    replay = []
    for group in group_records:
        group_id = str(group["group_id"])
        for event in group["events"]:
            event_id = f"{group_id}/{event['event_index']}"
            views = event["covering_view_scores"]
            for view in views:
                row = {
                    "group_id": group_id,
                    "event_id": event_id,
                    "event_point": int(event["event_point"]),
                    "view_start": int(view["start"]),
                    "contains_other_event": bool(view["contains_other_event"]),
                    "score": (
                        float(view["score"])
                        if view.get("score") is not None
                        else None
                    ),
                    "method": str(view["method"]),
                    "status": str(view.get("status", "SCORED")),
                    "reason": view.get("reason"),
                }
                if row["score"] is None:
                    unavailable_views.append(row)
                else:
                    covering.append(row)
            for method, arms in event.get("replay_scores", {}).items():
                replay.append(
                    {
                        "group_id": group_id,
                        "event_id": event_id,
                        "method": str(method),
                        "baseline": arms.get("baseline"),
                        "random_normal": arms.get("random_normal"),
                        "other_event": arms.get("other_event"),
                        "normal_delta": (
                            float(arms["random_normal"]) - float(arms["baseline"])
                            if arms.get("random_normal") is not None
                            and arms.get("baseline") is not None
                            else None
                        ),
                        "other_event_delta": (
                            float(arms["other_event"]) - float(arms["baseline"])
                            if arms.get("other_event") is not None
                            and arms.get("baseline") is not None
                            else None
                        ),
                        "normal_replay_available": bool(
                            arms.get("normal_replay_available", False)
                        ),
                        "other_event_replay_available": bool(
                            arms.get("other_event_replay_available", False)
                        ),
                    }
                )
    view_groups = {}
    for row in covering:
        key = (row["method"], row["contains_other_event"])
        view_groups.setdefault(key, []).append(row["score"])
    covering_summary = {
        f"{method}/contains_other_event={contains_other}": {
            "view_count": len(scores),
            "mean_score": float(np.mean(scores)),
            "median_score": float(np.median(scores)),
        }
        for (method, contains_other), scores in view_groups.items()
    }
    return {
        "status": "DESCRIPTIVE_ONLY",
        "operation_i": {
            "grouping": "same event center in every covering window, grouped by other-event presence",
            "view_count": len(covering),
            "unavailable_view_count": len(unavailable_views),
            "views": covering,
            "unavailable_views": unavailable_views,
            "summary": covering_summary,
        },
        "operation_ii": {
            "reference_count_policy": (
                "up to 22 per method; each replay retains that event/method's baseline count"
            ),
            "replaced_nearest_count": 5,
            "seed": 20261215,
            "event_count": len({row["event_id"] for row in replay}),
            "event_method_row_count": len(replay),
            "events": replay,
        },
    }


__all__ = [
    "W3_PRIMARY_CONTRACTS",
    "W3_PRIMARY_METHODS",
    "W3_SENSITIVITY_METHODS",
    "evaluate_w3_collection",
    "evaluate_w3_group",
    "summarize_w1c",
]
