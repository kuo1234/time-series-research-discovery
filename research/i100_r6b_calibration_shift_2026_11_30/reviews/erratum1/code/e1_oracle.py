"""R6-B Review Erratum 1 — per-series matched realised FP-budget scalar oracle (Reviewer 6115017674, P0 Phase C).

The original `oracle_frontier` is renamed the EQUAL PER-SERIES FAR ORACLE CURVE: every series gets the same nominal bg8 FAR.
It is not the envelope of all scalar thresholds (budgets can be re-allocated across series).

Here, for each (base, condition, arm) series, B = the number of bg8 false-positive points of the comparison method (VLM_SLIDE),
using the same bg8 mask (outside +-8 of every event) and the strict '>' alarm rule. The scalar oracle threshold is the LOWEST
scalar tau with #(bg8 scores > tau) <= B:  tau = (B+1)-th largest bg8 score (0-indexed v[B]); ties at v[B] are then NOT alarms,
so the achieved count can be < B (reported, never claimed equal). B = 0 -> tau = max bg8 score. B >= #bg8 -> tau = -inf.
Label-defined; oracle diagnostic only, not deployable.
"""
from __future__ import annotations

import numpy as np


def budget_tau(scores: np.ndarray, bg: np.ndarray, budget: int) -> float:
    v = np.sort(np.asarray(scores, float)[bg])[::-1]
    if budget < 0:
        raise ValueError("budget must be >= 0")
    if budget >= len(v):
        return float("-inf")
    return float(v[budget])


def fp_count(alarm: np.ndarray, bg: np.ndarray) -> int:
    return int(np.sum(alarm & bg))
