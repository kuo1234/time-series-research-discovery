import numpy as np
import pytest

from tools.route_a_alarm_metrics import evaluate, paired_event_bootstrap_recall_contrast


def calibration():
    return np.arange(300, dtype=float)


def test_strict_threshold_ties_do_not_alarm():
    result = evaluate([285, 286], calibration(), [0, 1], [0] * 8, window=4, stride=1)
    assert result["threshold"] == 285
    assert result["alarm_decisions"] == 1
    assert result["decision_endpoints"] == [3, 4]


def test_window_overlap_after_event_is_not_a_hit_and_miss_delay_is_null():
    labels = [0] * 8
    labels[1:3] = [1, 1]
    result = evaluate([999], calibration(), [0], labels, window=4, stride=1)
    assert result["events"] == [{"start": 1, "end": 2, "hit": False, "delay_seconds": None}]


def test_endpoint_at_event_boundary_gets_hit_with_zero_delay():
    labels = [0, 1, 1, 0, 0, 0]
    result = evaluate([999, 999], calibration(), [0, 1], labels, window=2, stride=1)
    assert result["events"] == [{"start": 1, "end": 2, "hit": True, "delay_seconds": 0}]


def test_normal_exposure_excludes_windows_touching_attack():
    labels = [0] * 20
    labels[5] = 1
    result = evaluate([999] * 3, calibration(), [0, 4, 8], labels, window=4, stride=4)
    assert result["normal_eligible_decisions"] == 2
    assert result["normal_alarm_decisions"] == 2
    assert result["normal_exposure_hours"] == pytest.approx(8 / 3600)
    assert result["normal_decision_fraction"] == 1
    assert result["merged_normal_alarm_episodes"] == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scores": [[1]], "calibration_scores": calibration(), "starts": [0], "labels": [0] * 4, "window": 4},
        {"scores": [1], "calibration_scores": [1] * 299, "starts": [0], "labels": [0] * 4, "window": 4},
        {"scores": [np.nan], "calibration_scores": calibration(), "starts": [0], "labels": [0] * 4, "window": 4},
        {"scores": [1], "calibration_scores": calibration(), "starts": [0], "labels": [0, 2, 0, 0], "window": 4},
    ],
)
def test_invalid_inputs_rejected(kwargs):
    with pytest.raises(ValueError):
        evaluate(**kwargs)


def test_paired_bootstrap_is_seeded_and_keeps_descriptive_label():
    result = paired_event_bootstrap_recall_contrast([1, 0, 1], [0, 0, 1])
    again = paired_event_bootstrap_recall_contrast([1, 0, 1], [0, 0, 1])
    assert result == again
    assert result["recall_contrast_left_minus_right"] == pytest.approx(1 / 3)
    assert "not independent episodes" in result["interpretation"]
