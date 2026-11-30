import numpy as np

from e1_integrity import label_audit


def test_unsorted_labels_follow_original_score_order():
    counts, spans = label_audit([(2, 4)], np.array([1, 2, 4, 5, 3, 6]), 6)
    assert spans == [(1, 3), (4, 5)]
    assert counts["changed_scored_event_map"] == 1
    assert counts["changed_scored_points"] > 0


def test_timestamp_gap_does_not_create_a_point_and_tail_is_counted():
    counts, spans = label_audit([(20, 20), (30, 50)], np.array([10, 30, 40, 50]), 3)
    assert spans == [(1, 4)]
    assert counts["empty_event"] == counts["artificial_scored_point"] == 1
    assert counts["clip_event"] == counts["tail_label_points"] == 1
