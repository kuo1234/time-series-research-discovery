import unittest

import numpy as np

from logic import (
    alerts_and_event_delays,
    calibration,
    eligible_reference_counts,
    release_times,
    source_balanced_counts,
    top_fraction_indices,
    window_layout,
)


class OnlinePrefixContractTests(unittest.TestCase):
    def test_window_scores_publish_only_at_complete_window_end(self):
        np.testing.assert_array_equal(release_times([0, 60, 120]), [239, 299, 359])
        starts, refs, prefix_queries, test_queries = window_layout(1000, 600)
        np.testing.assert_array_equal(starts[refs], [0, 60, 120, 180, 240, 300, 360])
        np.testing.assert_array_equal(starts[prefix_queries], starts[refs])
        np.testing.assert_array_equal(starts[test_queries], [600, 660, 720])

    def test_donor_groups_are_excluded_by_caller_and_allocated_equally(self):
        counts = source_balanced_counts(
            ["g1", "g2", "g3", "target"],
            {"g1": 10, "g2": 10, "g3": 10, "target": 10},
            8,
            target_group="target",
        )
        self.assertEqual(counts, {"g1": 3, "g2": 3, "g3": 2})
        self.assertIsNone(source_balanced_counts(["g1", "g2"], {"g1": 3, "g2": 9}, 8))

    def test_prefix_calibration_queries_require_three_nonoverlapping_references(self):
        counts = eligible_reference_counts(
            query_starts=[0, 60, 120, 180],
            reference_starts=[0, 240, 480],
        )
        np.testing.assert_array_equal(counts, [2, 1, 1, 1])

    def test_prefix_calibration_uses_only_finite_prefix_scores(self):
        cal = calibration([0.0, 1.0, 2.0, 3.0, np.nan])
        self.assertEqual(cal["n"], 4)
        self.assertAlmostEqual(cal["median"], 1.5)
        self.assertAlmostEqual(cal["scale"], 1.5)
        constant = calibration([2.0, 2.0, 2.0])
        self.assertEqual(constant["scale"], 1.0)
        self.assertEqual(constant["threshold"], 0.0)
        self.assertIsNone(calibration([]))

    def test_alert_release_and_event_delay_use_release_clock(self):
        alert, delays, count, segments = alerts_and_event_delays(
            [239, 299, 359, 419], [0.0, 3.0, 3.0, 0.0], 2.0, [(300, 350)]
        )
        np.testing.assert_array_equal(alert, [False, True, True, False])
        self.assertEqual(delays, [59])
        self.assertEqual((count, segments), (1, 1))

    def test_top_fraction_keeps_earlier_tie(self):
        idx = top_fraction_indices([0.2, 0.9, 0.9, 0.1], 0.5)
        np.testing.assert_array_equal(idx, [1, 2])


if __name__ == "__main__":
    unittest.main()
