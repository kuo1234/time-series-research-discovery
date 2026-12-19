import unittest
import numpy as np

from run_part_v import (
    fuse_scores,
    memory_requirements,
    metadata_rows,
    robust_prefix,
    select_windows,
    window_event_hits,
)


class PartVRunnerTests(unittest.TestCase):
    def test_cohort_is_450_and_sorted_short_to_long(self):
        rows = metadata_rows()
        self.assertEqual(len(rows), 450)
        self.assertEqual(rows[0]["T"], 1000)
        self.assertEqual(
            rows,
            sorted(rows, key=lambda row: (row["T"], row["id"])),
        )

    def test_memory_estimate_includes_scratch_and_six_gib_reserve(self):
        host, scratch, tokens = memory_requirements(10, 32)
        self.assertEqual(tokens, 10 * 2 * 225 * 896 * 4)
        self.assertEqual(scratch, int(10 * 225 * 896 * 4 * 2.2))
        self.assertEqual(host, tokens + scratch + 32 + 6 * 2**30)

    def test_prefix_calibration_rejects_constant_and_uses_iqr(self):
        self.assertIsNone(robust_prefix(np.ones(10), 5))
        got = robust_prefix(np.arange(8, dtype=float), 4)
        np.testing.assert_allclose(got[:4], [-1, -1 / 3, 1 / 3, 1])

    def test_fusion_uses_the_available_branch_at_missing_points(self):
        got = fuse_scores([1, np.nan, 3], [3, 4, np.nan], "mean")
        np.testing.assert_allclose(got, [2, 4, 3])

    def test_window_selection_respects_test_start_and_nms(self):
        signal = np.zeros(12000, dtype=float)
        signal[1200:1440] = 5
        signal[1260:1500] = 8
        signal[6000:6240] = 7
        selected = select_windows(signal, cut=120, length=len(signal))
        self.assertEqual(len(selected), 2)
        self.assertEqual(selected[0], 1260)
        self.assertEqual(selected[1], 6000)
        self.assertTrue(np.all(selected >= 120))

    def test_event_coordinates_are_relative_to_train_end(self):
        hits = window_event_hits([600, 900], cut=500, events=[(100, 340), (700, 800)])
        np.testing.assert_array_equal(hits, [True, False])


if __name__ == "__main__":
    unittest.main()
