from __future__ import annotations

import unittest

from wfdb_st_episode_labels import Annotation, episode_labels


class EpisodeLabelTests(unittest.TestCase):
    def test_pairs_st_and_t_markers_on_channel_zero(self) -> None:
        labels, diag = episode_labels(
            10,
            [
                Annotation(2, '"', 0, "ST_EPISODE_START"),
                Annotation(4, '"', 0, "ST_EPISODE_END"),
                Annotation(6, '"', 0, "T_EPISODE_START"),
                Annotation(7, '"', 0, "T_EPISODE_END"),
            ],
        )
        self.assertEqual(labels, [0, 0, 1, 1, 0, 0, 1, 0, 0, 0])
        self.assertEqual(diag.paired_episodes, 2)
        self.assertEqual(diag.tail_closed_starts, 0)

    def test_channel_one_episode_is_ignored(self) -> None:
        labels, diag = episode_labels(
            8,
            [
                Annotation(1, '"', 1, "ST_EPISODE_START"),
                Annotation(5, '"', 1, "ST_EPISODE_END"),
            ],
        )
        self.assertEqual(labels, [0] * 8)
        self.assertEqual(diag.ignored_non_target_channel, 2)

    def test_beat_symbol_never_counts_as_episode(self) -> None:
        labels, diag = episode_labels(
            8,
            [
                Annotation(1, "N", 0, "ST_EPISODE_START"),
                Annotation(5, "N", 0, "ST_EPISODE_END"),
            ],
        )
        self.assertEqual(labels, [0] * 8)
        self.assertEqual(diag.ignored_non_note_symbol, 2)

    def test_unpaired_start_closes_at_record_tail(self) -> None:
        labels, diag = episode_labels(
            6,
            [Annotation(3, '"', 0, "T_EPISODE_START")],
        )
        self.assertEqual(labels, [0, 0, 0, 1, 1, 1])
        self.assertEqual(diag.tail_closed_starts, 1)

    def test_episode_state_does_not_cross_record_boundary(self) -> None:
        record_a, diag_a = episode_labels(
            10,
            [Annotation(8, '"', 0, "ST_EPISODE_START")],
        )
        record_b, diag_b = episode_labels(
            7,
            [Annotation(2, '"', 0, "ST_EPISODE_END")],
        )
        self.assertEqual(record_a, [0] * 8 + [1, 1])
        self.assertEqual(diag_a.tail_closed_starts, 1)
        self.assertEqual(record_b, [0] * 7)
        self.assertEqual(diag_b.unmatched_ends, 1)

    def test_non_episode_aux_text_and_out_of_range_are_ignored(self) -> None:
        labels, diag = episode_labels(
            5,
            [
                Annotation(1, '"', 0, "review note"),
                Annotation(5, '"', 0, "ST_EPISODE_START"),
            ],
        )
        self.assertEqual(labels, [0] * 5)
        self.assertEqual(diag.ignored_non_episode_note, 1)
        self.assertEqual(diag.out_of_range_markers, 1)


if __name__ == "__main__":
    unittest.main()
