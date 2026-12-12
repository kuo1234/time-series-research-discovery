import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_state as state


class StateReplayTest(unittest.TestCase):
    def test_segment_membership_detects_persistent_step(self):
        x = np.r_[np.zeros(96), np.full(64, 8.0), np.zeros(96)]
        segments, score = state.cp_segments(x)
        self.assertGreaterEqual(len(segments), 2)
        self.assertEqual(score.shape, x.shape)
        self.assertTrue(np.isfinite(score).all())

    def test_causal_innovation_shape_and_warmup(self):
        x = np.sin(np.arange(400, dtype=float) * 0.1)
        fixed, adaptive = state.forecast_innovations(x)
        self.assertEqual(fixed.shape, x.shape)
        self.assertEqual(adaptive.shape, x.shape)
        self.assertTrue(np.isfinite(fixed).all())
        self.assertTrue(np.isfinite(adaptive).all())
        self.assertTrue(np.all(fixed[:state.FIT_WINDOW] == 0))

    def test_identical_raw_trace_has_identical_scores(self):
        # Semantic labels are unavailable to all candidate score functions.
        x = np.r_[np.zeros(80), np.full(64, 2.0), np.zeros(80)]
        a = state.cp_segments(x)[1]
        b = state.cp_segments(x.copy())[1]
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
