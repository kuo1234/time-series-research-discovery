"""Torch-free statistical contracts for the S6_ALIGN analysis."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from align_contract import ALIGNMENT_ARMS

PREF_CONDITIONS = ("A", "B1", "C5", "D5", "F5", "DF5", "F8", "E5", "A0")


def calculate_pref_z(
    scores: Mapping[str, Mapping[str, Mapping[str, float]]],
    anchors: Mapping[str, Mapping[str, Sequence[float]]],
) -> dict:
    """Calculate P-REF z values with arm-specific and fixed-B denominators."""
    if set(scores) != set(ALIGNMENT_ARMS) or set(anchors) != set(ALIGNMENT_ARMS):
        raise ValueError("P-REF arm inventory must match the four S6_ALIGN arms")
    groups_by_arm = {}
    iqr_by_arm: dict[str, dict[str, float]] = {}
    for arm in ALIGNMENT_ARMS:
        if set(scores[arm]) != set(PREF_CONDITIONS):
            raise ValueError(f"{arm}: P-REF condition inventory mismatch")
        groups = set(scores[arm]["A"])
        if len(groups) != 16 or set(anchors[arm]) != groups:
            raise ValueError(f"{arm}: P-REF requires the same 16 groups for anchors")
        if any(
            set(scores[arm][condition]) != groups for condition in PREF_CONDITIONS
        ):
            raise ValueError(f"{arm}: P-REF condition group coverage differs")
        iqr_by_arm[arm] = {}
        for group in sorted(groups):
            values = np.asarray(anchors[arm][group], dtype=np.float64)
            if values.shape != (11,) or not np.isfinite(values).all():
                raise ValueError(f"{arm}/{group}: 11 finite A anchors required")
            iqr_by_arm[arm][group] = float(
                np.percentile(values, 75) - np.percentile(values, 25)
            )
        groups_by_arm[arm] = groups
    if len({frozenset(groups) for groups in groups_by_arm.values()}) != 1:
        raise ValueError("P-REF arms do not share an identical group set")
    epsilon = {
        arm: float(np.percentile(list(iqr_by_arm[arm].values()), 10))
        for arm in ALIGNMENT_ARMS
    }
    if any(not np.isfinite(value) or value <= 0 for value in epsilon.values()):
        raise ValueError("P-REF arm epsilon_M must be positive and finite")

    primary = {arm: {condition: {} for condition in PREF_CONDITIONS} for arm in ALIGNMENT_ARMS}
    fixed = {arm: {condition: {} for condition in PREF_CONDITIONS} for arm in ALIGNMENT_ARMS}
    for arm in ALIGNMENT_ARMS:
        for condition in PREF_CONDITIONS:
            for group, score in scores[arm][condition].items():
                score = float(score)
                baseline = float(scores[arm]["A"][group])
                if not np.isfinite([score, baseline]).all():
                    raise ValueError(f"{arm}/{condition}/{group}: nonfinite P-REF score")
                primary[arm][condition][group] = (
                    score - baseline
                ) / max(iqr_by_arm[arm][group], epsilon[arm])
                fixed[arm][condition][group] = (
                    score - baseline
                ) / max(iqr_by_arm["B"][group], epsilon["B"])
    return {
        "primary": primary,
        "fixed_B_denominator": fixed,
        "anchor_iqr_by_arm_group": iqr_by_arm,
        "epsilon_m_by_arm": epsilon,
        "fixed_B_epsilon_m": epsilon["B"],
        "anchor_count": 11,
        "seed_average_before_s": True,
        "s_definition": "mean probability over the 60-point target zone",
    }
