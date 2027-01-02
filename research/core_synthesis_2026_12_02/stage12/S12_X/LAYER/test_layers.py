#!/usr/bin/env python3
"""Small CPU self-checks for calibration and fusion fallback."""
import numpy as np

from run_layers import (
    SYSTEMS, count_segments, make_system_scores, robust_test_segment,
    select_candidates,
)


def demo():
    constant, reason = robust_test_segment(np.ones(8), 4)
    assert constant is None and reason == "constant_or_empty"
    signal = np.array([0, 1, 2, 3, 100, 101, 102, 103], dtype=np.float64)
    z, info = robust_test_segment(signal, 4)
    assert info["reason"] == "ok" and info["median"] == 101.5 and info["iqr"] == 1.5
    assert np.allclose(z[4:], [-1, -1 / 3, 1 / 3, 1])
    scores = {name: np.arange(8, dtype=np.float32) for name in SYSTEMS}
    scores["L4"] = np.ones(8, dtype=np.float32)
    scores["L6"] = np.arange(8, dtype=np.float32) ** 2
    usable = {name: True for name in SYSTEMS}
    fused, calibration = make_system_scores(scores, 4, usable)
    assert np.array_equal(fused["B0+L4/mean"], scores["B0"])
    assert calibration["B0+L4"]["fallback"]
    expected = (robust_test_segment(scores["B0"], 4)[0]
                + robust_test_segment(scores["L6"], 4)[0]) / 2
    assert np.allclose(fused["B0+L6/mean"], expected)
    usable["L6"] = False
    fallback, _ = make_system_scores(scores, 4, usable)
    assert all(np.array_equal(fallback[f"B0+L6/{mode}"], scores["B0"])
               for mode in ("mean", "max"))
    assert not np.array_equal(fallback["B0+L8/mean"], scores["B0"])
    assert count_segments([0, 1, 1, 0, 1, 0]) == 2
    assert select_candidates(np.zeros(240 + 100 * 60)) == [0, 120]
    print("layer calibration/fusion self-check passed")


if __name__ == "__main__":
    demo()
