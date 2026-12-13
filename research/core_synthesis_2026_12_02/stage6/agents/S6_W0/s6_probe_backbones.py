"""Representation-agnostic S6-A3 scoring for descriptive W1 probes."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from s6_analysis import W1_COMMON_ANCHOR_SLOTS, fit_method_scale_floor
from s6_scoring import apply_pcw_state, fit_pcw_state, k3_patch_grid, readout_point_scores
from w1_probes import QUERY_START, REFERENCE_STARTS, WINDOW

RAW_PATCH_COUNT = 15
VISUAL_PATCH_COUNT = 225
TARGET_ZONES = {"w1a": (105, 135), "w1b": (108, 132)}


def _validate_token_bank(tokens: np.ndarray, *, name: str) -> np.ndarray:
    values = np.asarray(tokens, dtype=np.float32)
    if (
        values.ndim != 3
        or values.shape[1] not in (RAW_PATCH_COUNT, VISUAL_PATCH_COUNT)
        or values.shape[2] < 1
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            f"{name} must be finite [N,15|225,D] representation tokens"
        )
    return values


def token_grid_point_scores(grid: np.ndarray, readout: Callable) -> np.ndarray:
    """Apply visual P-only readout or the fixed raw 16-point column expansion."""
    values = np.asarray(grid, dtype=np.float32)
    if values.shape == (VISUAL_PATCH_COUNT,):
        return readout_point_scores(values, readout)
    if values.shape == (RAW_PATCH_COUNT,):
        points = np.repeat(values, 16)
        if points.shape != (WINDOW,):
            raise AssertionError("raw column expansion must produce W240 points")
        return points.astype(np.float64)
    raise ValueError("W1 probe scoring accepts visual 225-patch or raw 15-column grids")


def score_probe_tokens(
    query_tokens: np.ndarray,
    reference_tokens: np.ndarray,
    reference_starts: Sequence[int],
    *,
    query_start: int,
    state: tuple[np.ndarray, np.ndarray, np.ndarray],
    readout: Callable,
    zone: tuple[int, int],
    device: str = "cpu",
) -> dict:
    """Score one query with PCW-k3, fixed temporal support, and legal references."""
    query = _validate_token_bank(np.asarray(query_tokens)[None, ...], name="query")
    references = _validate_token_bank(reference_tokens, name="references")
    starts = np.asarray(reference_starts, dtype=np.int64)
    if len(starts) != len(references) or query.shape[1:] != references.shape[1:]:
        raise ValueError("query, references, and reference starts must share geometry")
    allowed = np.abs(starts - int(query_start)) >= WINDOW
    if not allowed.any():
        raise ValueError("W1 probe query has no legal nonoverlapping references")
    transformed_query = apply_pcw_state(query, state)
    transformed_references = apply_pcw_state(references, state)
    grid = k3_patch_grid(
        transformed_query,
        transformed_references,
        allowed_references=allowed[None, :],
        device=device,
    )[0]
    points = token_grid_point_scores(grid, readout)
    begin, end = map(int, zone)
    if not 0 <= begin < end <= WINDOW:
        raise ValueError("W1 score zone must fit inside the 240-point query")
    return {
        "score": float(points[begin:end].mean()),
        "point_scores": points,
        "patch_grid": grid,
        "legal_reference_count": int(allowed.sum()),
    }


def score_common_anchor_bank(
    clean_reference_tokens: np.ndarray,
    reference_starts: Sequence[int] = REFERENCE_STARTS,
    *,
    readout: Callable,
    device: str = "cpu",
) -> tuple[dict, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Fit method-specific PCW and score the frozen 11 common A-arm anchors."""
    references = _validate_token_bank(clean_reference_tokens, name="clean references")
    starts = np.asarray(reference_starts, dtype=np.int64)
    if references.shape[0] != len(starts):
        raise ValueError("clean reference tokens and starts must match")
    state = fit_pcw_state(references)
    scores = []
    details = []
    for slot in W1_COMMON_ANCHOR_SLOTS:
        if slot >= len(starts):
            raise ValueError("common W1 anchor slot exceeds clean reference bank")
        result = score_probe_tokens(
            references[slot],
            references,
            starts,
            query_start=int(starts[slot]),
            state=state,
            readout=readout,
            zone=TARGET_ZONES["w1a"],
            device=device,
        )
        scores.append(result["score"])
        details.append(
            {
                "slot": int(slot),
                "start": int(starts[slot]),
                "legal_reference_count": result["legal_reference_count"],
                "score": result["score"],
            }
        )
    return {
        "scores": scores,
        "details": details,
        "anchor_slots": list(W1_COMMON_ANCHOR_SLOTS),
    }, state


def fit_probe_epsilon(
    anchor_scores_by_group: dict[str, Sequence[float]], *, method: str
) -> dict:
    """S6-A2 method-specific ε_M calibration over all 40 W1 groups."""
    return fit_method_scale_floor(
        anchor_scores_by_group,
        method=method,
        expected_groups=40,
    )


def w1a_effects_from_scores(
    group_id: str,
    target: str,
    arm_scores: dict[str, float],
    *,
    epsilon_m: float,
    anchor_iqr: float,
) -> dict:
    required = {"A", "B", "C", "D"}
    if not required.issubset(arm_scores):
        raise ValueError("W1a cross-backbone scoring requires A/B/C/D")
    denominator = max(float(anchor_iqr), float(epsilon_m))
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("W1a representation-specific denominator must be positive")
    a, b, c, d = (float(arm_scores[name]) for name in ("A", "B", "C", "D"))
    return {
        "group_id": str(group_id),
        "target": str(target),
        "a_score": a,
        "arm_scores": {key: float(value) for key, value in arm_scores.items()},
        "anchor_iqr": float(anchor_iqr),
        "epsilon_m": float(epsilon_m),
        "denominator": denominator,
        "delta_q": (c - a) / denominator,
        "delta_r": (b - a) / denominator,
        "interaction": (d - c - b + a) / denominator,
    }


def w1b_context_effects(
    group_id: str,
    cells: dict[str, float],
    masked_cells: dict[str, float],
    *,
    anchor_mean: float,
    anchor_iqr: float,
    epsilon_m: float,
) -> dict:
    expected = {"u0_c0", "u0_c1", "u1_c0", "u1_c1"}
    if not expected.issubset(cells) or not expected.issubset(masked_cells):
        raise ValueError("W1b requires all four unmasked and masked cells")
    denominator = max(float(anchor_iqr), float(epsilon_m))
    if denominator <= 0 or not np.isfinite(denominator):
        raise ValueError("W1b representation-specific denominator must be positive")
    z = {key: (float(cells[key]) - anchor_mean) / denominator for key in expected}
    z_masked = {
        key: (float(masked_cells[key]) - anchor_mean) / denominator
        for key in expected
    }

    def contrast(values: dict[str, float]) -> float:
        return (
            values["u0_c1"]
            - values["u0_c0"]
            + values["u1_c0"]
            - values["u1_c1"]
        ) / 2.0

    c_ctx = contrast(z)
    c_ctx_mask = contrast(z_masked)
    return {
        "group_id": str(group_id),
        "anchor_mean": float(anchor_mean),
        "anchor_iqr": float(anchor_iqr),
        "epsilon_m": float(epsilon_m),
        "denominator": denominator,
        "z_cells": z,
        "z_masked_cells": z_masked,
        "c_ctx": c_ctx,
        "c_ctx_mask": c_ctx_mask,
        "c_ctx_minus_mask": c_ctx - c_ctx_mask,
        "raw_cells": {key: float(cells[key]) for key in expected},
        "raw_masked_cells": {key: float(masked_cells[key]) for key in expected},
    }


__all__ = [
    "RAW_PATCH_COUNT",
    "TARGET_ZONES",
    "VISUAL_PATCH_COUNT",
    "fit_probe_epsilon",
    "score_common_anchor_bank",
    "score_probe_tokens",
    "token_grid_point_scores",
    "w1a_effects_from_scores",
    "w1b_context_effects",
]
