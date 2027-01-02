import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cells as K
from logic import (
    alerts_and_event_delays,
    calibration,
    cross_source_status,
    eligible_reference_counts,
    nms_decision_times,
    release_times,
    source_balanced_counts,
    top_fraction_indices,
    window_layout,
)
from run_preflight import combine_token_batches, reference_bank_ids


class OnlinePrefixContractTests(unittest.TestCase):
    def test_token_batches_are_concatenated_by_window_and_allow_no_donors(self):
        first = np.ones((2, 3, 4))
        second = np.zeros((1, 3, 4))
        combined = combine_token_batches([first, second])
        self.assertEqual(combined.shape, (3, 3, 4))
        np.testing.assert_array_equal(combined[:2], first)
        np.testing.assert_array_equal(combined[2:], second)
        self.assertIsNone(combine_token_batches([]))

    def test_self_and_cross_reference_banks_have_distinct_joint_indices(self):
        banks, target_offset = reference_bank_ids(3, include_cross=True)
        np.testing.assert_array_equal(banks["self"], [3, 4, 5])
        np.testing.assert_array_equal(banks["cross"], [6, 7, 8])
        self.assertEqual(target_offset, 9)
        self_only, self_target_offset = reference_bank_ids(3, include_cross=False)
        self.assertEqual(set(self_only), {"self"})
        np.testing.assert_array_equal(self_only["self"], [3, 4, 5])
        self.assertEqual(self_target_offset, 6)

    def test_window_scores_publish_only_at_complete_window_end(self):
        np.testing.assert_array_equal(release_times([0, 60, 120]), [239, 299, 359])
        np.testing.assert_array_equal(
            nms_decision_times([0, 60, 120]), [299, 359, 419]
        )
        starts, refs, prefix_queries, test_queries = window_layout(1000, 600)
        np.testing.assert_array_equal(starts[refs], [0, 60, 120, 180, 240, 300, 360])
        np.testing.assert_array_equal(starts[prefix_queries], starts[refs])
        np.testing.assert_array_equal(starts[test_queries], [600, 660, 720])

    def test_replacing_future_points_does_not_change_already_released_windows(self):
        values = np.sin(np.arange(1200, dtype=float) / 23)
        changed = values.copy()
        changed[840:] = 1000 + np.arange(len(changed) - 840)
        preprocess = lambda window: window - window.mean()
        starts, prefix_ids, _, test_ids = window_layout(len(values), 600)

        def score_as_of(raw):
            windows = K.window_normalize(raw, starts, preprocess)
            features = np.asarray([
                [w.mean(), w.std(), w.min(), w.max()] for w in windows
            ])
            prefix_starts = starts[prefix_ids]
            prefix_counts = eligible_reference_counts(prefix_starts, prefix_starts)
            valid_prefix = prefix_ids[prefix_counts >= 3]

            def nearest(query_id):
                refs = prefix_ids[
                    np.abs(starts[prefix_ids] - starts[query_id]) >= 240
                ]
                return float(np.min(np.linalg.norm(
                    features[refs] - features[query_id], axis=1
                )))

            prefix_scores = [nearest(i) for i in valid_prefix]
            test_published = [
                i for i in test_ids if release_times([starts[i]])[0] <= 839
            ]
            return calibration(prefix_scores), [nearest(i) for i in test_published]

        before = score_as_of(values)
        after = score_as_of(changed)
        self.assertEqual(before, after)
        self.assertEqual(len(before[1]), 1)

    def test_donor_groups_are_excluded_by_caller_and_allocated_equally(self):
        counts = source_balanced_counts(
            ["g1", "g2", "g3", "target"],
            {"g1": 10, "g2": 10, "g3": 10, "target": 10},
            8,
            target_group="target",
        )
        self.assertEqual(counts, {"g1": 3, "g2": 3, "g3": 2})

    def test_donor_allocation_uses_largest_feasible_balanced_group_subset(self):
        counts = source_balanced_counts(
            ["small", "g1", "g2", "target"],
            {"small": 1, "g1": 4, "g2": 4, "target": 500},
            8,
            target_group="target",
        )
        self.assertEqual(counts, {"g1": 4, "g2": 4})
        self.assertIsNone(
            source_balanced_counts(["g1", "g2"], {"g1": 3, "g2": 7}, 8)
        )

    def test_review4_donor_quotas_match_metadata_capacity_and_flag_k1500(self):
        available = {
            "G01575ecc7273": 5, "G224b0aa2bc68": 352,
            "G53177fc76136": 5, "G5fbce1e339da": 580,
            "G79bab158ebeb": 55, "G7f61bb3c10e6": 63,
            "G8453500139c8": 5, "Gc69199e74fe7": 80,
        }
        self.assertEqual(
            source_balanced_counts(available, available, 3),
            {"G01575ecc7273": 1, "G224b0aa2bc68": 1, "G53177fc76136": 1},
        )
        self.assertEqual(
            source_balanced_counts(available, available, 16),
            {group: 2 for group in available},
        )
        self.assertEqual(
            source_balanced_counts(available, available, 64),
            {
                "G224b0aa2bc68": 13, "G5fbce1e339da": 13,
                "G79bab158ebeb": 13, "G7f61bb3c10e6": 13,
                "Gc69199e74fe7": 12,
            },
        )
        self.assertEqual(
            source_balanced_counts(available, available, 256),
            {
                "G224b0aa2bc68": 52, "G5fbce1e339da": 51,
                "G79bab158ebeb": 51, "G7f61bb3c10e6": 51,
                "Gc69199e74fe7": 51,
            },
        )
        self.assertIsNone(source_balanced_counts(available, available, 1500))

    def test_self_only_cost_gate_does_not_misreport_unavailable_cross_donors(self):
        self.assertEqual(cross_source_status(True, None), "not_piloted_self_only")
        self.assertEqual(
            cross_source_status(False, None), "unavailable_balanced_capacity"
        )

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
