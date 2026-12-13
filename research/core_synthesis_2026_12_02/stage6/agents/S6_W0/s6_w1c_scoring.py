"""Fixed-reference scoring helpers for the frozen W1c descriptive material."""
from __future__ import annotations

from typing import Callable, Mapping, Sequence

import numpy as np

from s6_scoring import (
    apply_pcw_state,
    fit_pcw_state,
    k3_patch_grid,
    readout_point_scores,
    state_sha256,
)
from w1_probes import (
    WINDOW,
    denoise_reference_patch_mask,
    filter_empty_denoise_references,
)

REFERENCE_COUNT = 22
REPLAY_COUNT = 5
MIN_REFERENCE_COUNT = 1


def fixed_reference_starts(
    query_start: int,
    candidate_starts: Sequence[int],
    *,
    left_only: bool = False,
    window: int = WINDOW,
    count: int = REFERENCE_COUNT,
) -> list[int]:
    """Return up to 22 nearest legal references; LEFT uses only prior windows."""
    candidates = np.asarray(candidate_starts, dtype=np.int64)
    if candidates.ndim != 1 or np.any(candidates < 0):
        raise ValueError("candidate_starts must be a nonnegative vector")
    if len(np.unique(candidates)) != len(candidates):
        raise ValueError("candidate starts must be unique")
    if left_only:
        legal = candidates[
            (candidates < int(query_start))
            & (candidates + int(window) <= int(query_start))
        ]
        ordered = sorted(map(int, legal), key=lambda start: (-start, start))
    else:
        legal = candidates[
            np.abs(candidates - int(query_start)) >= int(window)
        ]
        ordered = sorted(
            map(int, legal),
            key=lambda start: (abs(start - int(query_start)), start),
        )
    return ordered[: int(count)]


def score_w1c_view(
    *,
    tokens_by_start: Mapping[int, np.ndarray],
    clean_reference_tokens: np.ndarray,
    query_start: int,
    event_point: int,
    candidate_starts: Sequence[int],
    readout: Callable,
    method: str,
    replacement_starts: Sequence[int] | None = None,
    replacement_slot_count: int = REPLAY_COUNT,
    device: str = "cpu",
) -> dict:
    """Score one event-centered view using one fixed 22-reference bank.

    ``tokens_by_start`` contains one method's patch tokens.  CLEAR callers
    provide CLEAR tokens and therefore obtain a separate clean-fitted PCW
    state.  DENOISE receives the same PCW-transformed token space as PCW-k3.
    """
    if method not in ("pcw", "left", "denoise", "clear"):
        raise ValueError(f"unknown W1c token method {method}")
    if replacement_slot_count != REPLAY_COUNT:
        raise ValueError("W1c fixes exactly five replaced reference slots")
    query_start = int(query_start)
    event_point = int(event_point)
    point_offset = event_point - query_start
    if not 0 <= point_offset < WINDOW:
        raise ValueError("event point must lie inside its query window")
    if query_start not in tokens_by_start:
        raise KeyError(f"missing W1c query tokens at {query_start}")
    state = fit_pcw_state(clean_reference_tokens)
    base_starts = fixed_reference_starts(
        query_start,
        candidate_starts,
        left_only=(method == "left"),
    )
    if not base_starts:
        return {
            "status": "NOT_APPLICABLE",
            "reason": "no_legal_reference",
            "method": method,
            "query_start": query_start,
        }
    if len(base_starts) < MIN_REFERENCE_COUNT:
        raise AssertionError("reference fallback did not retain one legal reference")
    if replacement_starts is not None:
        replacement = list(map(int, replacement_starts))
        if len(replacement) != REPLAY_COUNT:
            raise ValueError("available replay must provide exactly five references")
        if len(base_starts) < REPLAY_COUNT:
            return {
                "status": "NOT_APPLICABLE",
                "reason": "fewer_than_five_base_references",
                "method": method,
                "query_start": query_start,
                "reference_count": len(base_starts),
            }
        if any(start not in tokens_by_start for start in replacement):
            raise KeyError("a frozen W1c replay replacement lacks encoded tokens")
        ref_starts = base_starts.copy()
        ref_starts[:REPLAY_COUNT] = replacement
    else:
        ref_starts = base_starts
    if any(start not in tokens_by_start for start in ref_starts):
        raise KeyError("a fixed W1c reference lacks encoded tokens")

    query = np.asarray(tokens_by_start[query_start], dtype=np.float32)[None, ...]
    references = np.stack(
        [np.asarray(tokens_by_start[start], dtype=np.float32) for start in ref_starts]
    )
    query_pcw = apply_pcw_state(query, state)
    refs_pcw = apply_pcw_state(references, state)
    keep = None
    denoise_filter = None
    if method == "denoise":
        keep, _scores = denoise_reference_patch_mask(
            refs_pcw, device=device
        )
        refs_pcw, keep, ref_starts, denoise_filter = (
            filter_empty_denoise_references(refs_pcw, keep, ref_starts)
        )
        if not len(refs_pcw):
            return {
                "status": "NOT_APPLICABLE",
                "reason": "no_denoise_references_after_filter",
                "method": method,
                "query_start": query_start,
                "reference_count": 0,
                "denoise_reference_filter": denoise_filter,
            }
    grid = k3_patch_grid(
        query_pcw[0], refs_pcw, keep_mask=keep, device=device
    )[0]
    points = readout_point_scores(grid, readout)
    return {
        "status": "SCORED",
        "method": method,
        "query_start": query_start,
        "event_point": event_point,
        "event_point_offset": point_offset,
        "score": float(points[point_offset]),
        "reference_count": len(ref_starts),
        "k_reduced": bool(method == "denoise" and len(ref_starts) < 3),
        "reference_starts": ref_starts,
        "replacement_count": (
            REPLAY_COUNT if replacement_starts is not None else 0
        ),
        "pcw_state_sha256": state_sha256(state),
        "denoise_kept_patch_count": int(keep.sum()) if keep is not None else None,
        "denoise_reference_filter": denoise_filter,
    }


def score_w1c_replays(
    *,
    tokens_by_method: Mapping[str, Mapping[int, np.ndarray]],
    clean_reference_tokens_by_method: Mapping[str, np.ndarray],
    query_start: int,
    event_point: int,
    candidate_starts: Sequence[int],
    readout: Callable,
    normal_replacements: Sequence[int] | Mapping[str, Sequence[int] | None] | None,
    other_event_replacements: Sequence[int] | Mapping[str, Sequence[int] | None] | None,
    device: str = "cpu",
) -> dict:
    """Score baseline and the two frozen five-reference replacement arms."""
    output = {}
    for method in ("pcw", "left", "denoise", "clear"):
        method_normal = (
            normal_replacements.get(method)
            if isinstance(normal_replacements, Mapping)
            else normal_replacements
        )
        method_other = (
            other_event_replacements.get(method)
            if isinstance(other_event_replacements, Mapping)
            else other_event_replacements
        )
        token_map = tokens_by_method[method]
        clean_tokens = clean_reference_tokens_by_method[method]
        baseline = score_w1c_view(
            tokens_by_start=token_map,
            clean_reference_tokens=clean_tokens,
            query_start=query_start,
            event_point=event_point,
            candidate_starts=candidate_starts,
            readout=readout,
            method=method,
            device=device,
        )
        row = {
            "baseline": baseline.get("score")
            if baseline["status"] == "SCORED"
            else None,
            "baseline_details": baseline,
            "normal_replay_available": method_normal is not None,
            "other_event_replay_available": method_other is not None,
        }
        for name, replacements in (
            ("random_normal", method_normal),
            ("other_event", method_other),
        ):
            if replacements is None or baseline["status"] != "SCORED":
                row[name] = None
                row[f"{name}_details"] = {
                    "status": "NOT_AVAILABLE",
                    "reason": (
                        baseline.get("reason")
                        if baseline["status"] != "SCORED"
                        else "frozen material lacks five eligible replacements"
                    ),
                }
                continue
            scored = score_w1c_view(
                tokens_by_start=token_map,
                clean_reference_tokens=clean_tokens,
                query_start=query_start,
                event_point=event_point,
                candidate_starts=candidate_starts,
                readout=readout,
                method=method,
                replacement_starts=replacements,
                device=device,
            )
            row[name] = scored.get("score") if scored["status"] == "SCORED" else None
            row[f"{name}_details"] = scored
        output[method] = row
    return output


__all__ = [
    "REFERENCE_COUNT",
    "REPLAY_COUNT",
    "fixed_reference_starts",
    "score_w1c_replays",
    "score_w1c_view",
]
