import numpy as np

from replay import group_events, length_masks


def test_scored_length_uses_row_positions_and_excludes_tail():
    timestamps = np.r_[100, 100, 0, np.arange(101, 164)]
    annotation = [(100, 163), (163, 163)]
    scored = timestamps[:-1]
    groups = group_events(scored, annotation)
    assert groups == [[(0, 2), (3, 65)], []]
    masks = length_masks(groups, len(scored))
    assert masks["ap_mid_5_64"][0].sum() == 64
    assert not masks["ap_long_gt64"][0].any()
    assert length_masks(group_events(timestamps, annotation), len(timestamps))["ap_long_gt64"][0].sum() == 65


def test_overlap_unions_within_bucket_and_can_be_positive_in_multiple_buckets():
    groups = [[(20, 90)], [(87, 90)], [(88, 91)]]
    masks = length_masks(groups, 120)
    short, short_selected = masks["ap_short_le4"]
    long, long_selected = masks["ap_long_gt64"]
    assert np.flatnonzero(short).tolist() == list(range(87, 91))
    assert np.flatnonzero(short & long).tolist() == [87, 88, 89]
    assert not short_selected[20] and not long_selected[90]
    assert short_selected[3] and not short_selected[4]
    assert not long_selected[106] and long_selected[107]


def test_buffer_is_applied_to_fragments_and_does_not_fill_a_large_gap():
    masks = length_masks([[(0, 2), (62, 64)]], 65)
    pos, sel = masks["ap_short_le4"]
    assert np.flatnonzero(pos).tolist() == [0, 1, 62, 63]
    assert np.flatnonzero(sel & ~pos).tolist() == list(range(18, 46))
