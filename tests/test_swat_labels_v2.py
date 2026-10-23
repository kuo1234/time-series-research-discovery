import unittest

import numpy as np

from tools.swat_labels_v2 import map_labels, component_events, summarize_policy, alias_ranges


class LabelTests(unittest.TestCase):
    def test_normal_attack_and_exact_alias(self):
        raw = [" Normal ", "ATTACK", "A ttack"]
        self.assertEqual(map_labels(raw, "main").tolist(), [0, 1, 1])
        self.assertEqual(map_labels(raw, "conservative").tolist(), [0, 1, -1])
        for malformed in ["a ttack", "A  ttack", "A\ttack"]:
            with self.assertRaises(ValueError):
                map_labels([malformed], "main")
            with self.assertRaises(ValueError):
                map_labels([malformed], "conservative")
        self.assertEqual(map_labels(["A ttack"], "conservative").tolist(), [-1])
        with self.assertRaises(ValueError):
            map_labels(["mystery"], "main")

    def test_components_keep_unknown_inside_event_and_split_at_gap(self):
        labels = np.array([1, -1, 1, 0, 1, -1, 0], dtype=np.int8)
        ts = np.array([10, 11, 12, 13, 15, 16, 17])
        events = component_events(labels, ts)
        self.assertEqual([(e["start"], e["end"]) for e in events], [(0, 3), (4, 6)])
        self.assertEqual([e["censored"] for e in events], [True, True])

    def test_normal_neighbors_and_edge_unknown_remain_distinct_components(self):
        events = component_events(np.array([-1, 0, 1, 0, -1]), np.arange(5))
        self.assertEqual([(e["start"], e["end"]) for e in events], [(0, 1), (2, 3), (4, 5)])
        self.assertTrue(all(e["censored"] for e in [events[0], events[2]]))

    def test_alias_ranges_require_exact_token_and_report_adjacency(self):
        raw = ["normal", "A ttack", "A ttack", "attack", "A  ttack"]
        got = alias_ranges(raw, np.arange(20, 25))
        self.assertEqual(got, [{"start": 1, "end": 3, "timestamp_start": 21,
                                "timestamp_end_exclusive": 23, "before": "normal", "after": "attack"}])

    def test_summary_censors_unknown_and_event_context_and_uses_full_event_span(self):
        labels = np.r_[np.zeros(30, dtype=np.int8), np.ones(300, dtype=np.int8),
                       np.zeros(30, dtype=np.int8)]
        labels[40] = -1
        ts = np.arange(len(labels))
        got = summarize_policy(labels, ts, [0, 28, 100], [[0, 28, 100]])
        self.assertIn(0, got["censored_event_ids"])
        self.assertGreater(got["sampled"]["rejected_context_windows"], 0)
        self.assertGreater(got["sampled"]["rejected_unknown_windows"], 0)
        self.assertGreater(got["sampled"]["fixed_union_points"],
                           got["sampled"]["valid_union_points"])
        self.assertEqual(got["sampled"]["valid_union_unknown_points"], 0)
        self.assertEqual(got["event_counts"]["censored"], 1)

    def test_unknown_only_component_is_censored_not_normal(self):
        e = component_events(np.array([0, -1, 0]), np.arange(3))
        self.assertEqual(len(e), 1)
        self.assertTrue(e[0]["censored"])

    def test_iou_uses_uncropped_long_event_and_grid_support_denominators(self):
        labels = np.r_[np.ones(3000, dtype=np.int8), np.zeros(224, dtype=np.int8)]
        ts = np.arange(len(labels))
        blocks = [{"all_starts": [0, 100], "sampled_starts": [0]}]
        got = summarize_policy(labels, ts, [0, 100], blocks)
        self.assertEqual(got["full"]["valid_attack_windows"], 0)
        self.assertEqual(got["full"]["iou_ambiguous_windows"], 2)
        self.assertGreater(got["full"]["fixed_union_points"],
                           got["sampled"]["fixed_union_points"])
        self.assertEqual(got["sampled_half_horizon_denominators"], [2])


if __name__ == "__main__":
    unittest.main()
