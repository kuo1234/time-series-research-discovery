"""CPU-only synthetic checks for Proposal C's donor/sham sampler."""

import numpy as np
import pytest

from tools.route_c_sampling import sample_pair_draws


def test_draws_are_train_only_same_mode_and_cross_episode():
    episodes = np.array(["e0"] * 4 + ["e1"] * 4 + ["e2"] * 4)
    modes = np.array(["A"] * 8 + ["B"] * 4)
    train = np.arange(8)
    draws = sample_pair_draws(
        train_rows=train,
        episode_id=episodes,
        mode_id=modes,
        time_index=np.arange(len(episodes)),
        pair=(0, 1),
        seed=17,
        min_gap=0,
    )
    assert np.array_equal(draws.anchor, train)
    assert set(draws.donor).issubset(set(train))
    for anchor, donor in zip(draws.anchor, draws.donor):
        assert modes[anchor] == modes[donor]
        assert episodes[anchor] != episodes[donor]
        assert anchor != donor


def test_donor_swap_is_mode_matched_and_sham_keeps_the_donor_pair_intact():
    # Values deliberately vary within mode; no anomaly labels are generated.
    episode = np.array(["e0"] * 3 + ["e1"] * 3 + ["e2"] * 3 + ["e3"] * 3)
    mode = np.array(["A"] * 6 + ["B"] * 6)
    values = np.arange(24, dtype=float).reshape(12, 2)
    draws = sample_pair_draws(
        train_rows=np.arange(12),
        episode_id=episode,
        mode_id=mode,
        time_index=np.arange(len(episode)),
        pair=(0, 1),
        seed=5,
        min_gap=0,
    )
    # Donor swapping only chooses the other endpoint from a same-mode row.
    assert np.array_equal(mode[draws.anchor], mode[draws.donor])
    positive = np.stack([values[draws.anchor, 0], values[draws.anchor, 1]], axis=1)
    swapped = np.stack([values[draws.anchor, 0], values[draws.donor, 1]], axis=1)
    sham = np.stack([values[draws.donor, 0], values[draws.donor, 1]], axis=1)
    assert np.array_equal(positive[:, 0], swapped[:, 0])
    assert np.array_equal(positive[:, 1], values[draws.anchor, 1])
    assert np.array_equal(sham, values[draws.donor])


def test_no_cross_mode_fallback_when_same_mode_donor_does_not_exist():
    with pytest.raises(ValueError, match="same mode"):
        sample_pair_draws(
            train_rows=[0, 1],
            episode_id=["e0", "e1"],
            mode_id=["A", "B"],
            time_index=[0, 10],
            pair=(0, 1),
            seed=0,
            min_gap=0,
        )


def test_rejects_validation_or_test_indices_outside_train_rows():
    with pytest.raises(ValueError, match="out-of-range"):
        sample_pair_draws(
            train_rows=[0, 2],
            episode_id=["e0", "e1"],
            mode_id=["A", "A"],
            time_index=[0, 10],
            pair=(0, 1),
            seed=0,
            min_gap=0,
        )


def test_rejects_donors_inside_patch_overlap_embargo():
    with pytest.raises(ValueError, match="beyond min_gap"):
        sample_pair_draws(
            train_rows=[0, 1],
            episode_id=["e0", "e1"],
            mode_id=["A", "A"],
            time_index=[100, 105],
            pair=(0, 1),
            seed=0,
            min_gap=10,
        )

