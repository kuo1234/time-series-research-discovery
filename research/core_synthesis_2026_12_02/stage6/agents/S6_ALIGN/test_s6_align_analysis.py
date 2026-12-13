from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
W2R_DIR = HERE.parent / "S6_W2R"
for path in (HERE, W2R_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from align_contract import ALIGNMENT_ARMS  # noqa: E402
from align_analysis_utils import PREF_CONDITIONS, calculate_pref_z  # noqa: E402


def test_pref_z_matches_registered_own_arm_and_fixed_b_scales():
    groups = [f"g{index:02d}" for index in range(16)]
    raw_scores = {
        arm: {
            condition: {
                group: (
                    0.2
                    + 0.03 * arm_index
                    + 0.02 * condition_index
                    + 0.001 * group_index
                )
                for group_index, group in enumerate(groups)
            }
            for condition_index, condition in enumerate(PREF_CONDITIONS)
        }
        for arm_index, arm in enumerate(ALIGNMENT_ARMS)
    }
    anchors = {
        arm: {
            group: (
                np.arange(11, dtype=np.float64) * (0.01 + 0.002 * arm_index)
                + 0.0001 * group_index
            ).tolist()
            for group_index, group in enumerate(groups)
        }
        for arm_index, arm in enumerate(ALIGNMENT_ARMS)
    }

    result = calculate_pref_z(raw_scores, anchors)
    iqrs = {
        arm: {
            group: float(np.percentile(values, 75) - np.percentile(values, 25))
            for group, values in anchors[arm].items()
        }
        for arm in ALIGNMENT_ARMS
    }
    epsilons = {
        arm: float(np.percentile(list(iqrs[arm].values()), 10))
        for arm in ALIGNMENT_ARMS
    }
    assert result["epsilon_m_by_arm"] == epsilons

    for arm in ALIGNMENT_ARMS:
        for condition in PREF_CONDITIONS:
            for group in groups:
                delta = raw_scores[arm][condition][group] - raw_scores[arm]["A"][group]
                expected_primary = delta / max(iqrs[arm][group], epsilons[arm])
                expected_fixed = delta / max(iqrs["B"][group], epsilons["B"])
                assert np.isclose(
                    result["primary"][arm][condition][group], expected_primary
                )
                assert np.isclose(
                    result["fixed_B_denominator"][arm][condition][group],
                    expected_fixed,
                )
                if condition == "A":
                    assert result["primary"][arm][condition][group] == 0.0
                    assert result["fixed_B_denominator"][arm][condition][group] == 0.0
