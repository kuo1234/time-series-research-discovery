from __future__ import annotations

import unittest

import numpy as np

from prepare_w1c_materials import (
    fixed_view_starts,
    freeze_group_w1c,
)


class W1CMaterialSyntheticTests(unittest.TestCase):
    def test_whole_sequence_events_and_replay_material_are_frozen(self):
        length = 10000
        t = np.arange(length, dtype=np.float64)
        values = np.sin(t / 11.0) + 0.1 * np.cos(t / 37.0)
        labels = np.zeros(length, dtype=np.uint8)
        labels[900:920] = 1
        labels[1050:1060] = 1
        labels[1300:1340] = 1
        labels[6000:6300] = 1
        labels[1600:1620] = 1

        first = freeze_group_w1c(
            group_id="multi-source-1",
            series_id="sequence.csv",
            values=values,
            labels=labels,
            group_index=3,
        )
        second = freeze_group_w1c(
            group_id="multi-source-1",
            series_id="sequence.csv",
            values=values,
            labels=labels,
            group_index=3,
        )
        self.assertEqual(first, second)
        self.assertEqual(first["sequence_length"], length)
        self.assertEqual(first["event_count"], 5)
        self.assertEqual(first["window_starts"][-1], length - 240)
        self.assertEqual(len(first["events"]), 5)

        event = first["events"][0]
        self.assertEqual(event["reference_count"], 5)
        self.assertEqual(len(event["nearest_reference_starts"]), 5)
        self.assertEqual(len(event["random_normal_replacement_starts"]), 5)
        self.assertEqual(len(event["other_event_replacement_starts"]), 5)
        query_start = event["query_start"]
        self.assertTrue(
            all(abs(start - query_start) >= 240 for start in event["nearest_reference_starts"])
        )
        self.assertTrue(
            all(
                not labels[start : start + 240].any()
                for start in event["random_normal_replacement_starts"]
            )
        )
        self.assertTrue(
            all(
                labels[start : start + 240].any()
                for start in event["other_event_replacement_starts"]
            )
        )
        self.assertTrue(any(view["contains_other_event"] for view in event["covering_views"]))

    def test_window_starts_include_terminal_view_without_duplicates(self):
        starts = fixed_view_starts(1001)
        self.assertEqual(starts[-1], 761)
        self.assertEqual(len(starts), len(np.unique(starts)))
        self.assertTrue(np.all(starts[1:] > starts[:-1]))


if __name__ == "__main__":
    unittest.main()
