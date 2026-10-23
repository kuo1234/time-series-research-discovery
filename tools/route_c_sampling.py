"""Leakage-safe normal pair / donor-sham indices for Proposal C Phase 0.

This module only indexes caller-provided synthetic or already-loaded arrays. It
does not load data, infer anomalies, train a model, or label donor swaps as
anomalous. A donor swap is a deliberately corrupted-pair contrast only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class PairDraws:
    """Rows for positive pairs, one-endpoint donor swaps, and intact shams."""

    anchor: np.ndarray
    donor: np.ndarray
    pair: tuple[int, int]


def sample_pair_draws(
    *,
    train_rows: Sequence[int],
    episode_id: Sequence[str],
    mode_id: Sequence[str],
    time_index: Sequence[int],
    pair: tuple[int, int],
    seed: int,
    min_gap: int,
) -> PairDraws:
    """Sample normal co-occurrence positives and mode-matched donor/sham rows.

    Every row index must belong to the caller's train-only split. Donors must
    come from another episode in the same mode, preventing direct row leakage
    and reducing mode-identity shortcuts. A missing eligible donor is an
    invalid-design condition and raises ``ValueError``; it is never relaxed to
    a cross-mode negative.

    For a channel pair ``(i, j)`` the caller forms:
      positive: (x[anchor, i], x[anchor, j])
      donor swap: (x[anchor, i], x[donor, j])
      sham: (x[donor, i], x[donor, j])

    The donor swap is not a certified anomaly. The intact sham checks whether
    merely replacing a whole pair with a same-mode donor changes the response.
    """

    episodes = np.asarray(episode_id)
    modes = np.asarray(mode_id)
    times = np.asarray(time_index)
    rows = np.asarray(train_rows, dtype=np.int64)
    if (
        episodes.ndim != 1
        or modes.ndim != 1
        or times.ndim != 1
        or len(episodes) != len(modes)
        or len(episodes) != len(times)
    ):
        raise ValueError("episode_id, mode_id, and time_index must be equal-length vectors")
    if rows.ndim != 1 or rows.size == 0:
        raise ValueError("train_rows must be a non-empty vector")
    if np.any(rows < 0) or np.any(rows >= len(episodes)):
        raise ValueError("train_rows contains an out-of-range index")
    if len(np.unique(rows)) != len(rows):
        raise ValueError("train_rows must not contain duplicates")
    if pair[0] == pair[1] or min(pair) < 0:
        raise ValueError("pair must contain two distinct non-negative channels")
    if min_gap < 0:
        raise ValueError("min_gap must be non-negative")

    rng = np.random.default_rng(seed)
    anchors: list[int] = []
    donors: list[int] = []
    train_set = set(rows.tolist())
    for row in rows:
        candidates = [
            other
            for other in rows
            if other != row
            and episodes[other] != episodes[row]
            and modes[other] == modes[row]
            and abs(times[other] - times[row]) > min_gap
        ]
        if not candidates:
            raise ValueError(
                f"no cross-episode donor in the same mode and beyond min_gap for train row {row}"
            )
        donor = int(rng.choice(candidates))
        if row not in train_set or donor not in train_set:  # defensive contract
            raise AssertionError("sampler emitted a non-training row")
        anchors.append(int(row))
        donors.append(donor)

    return PairDraws(
        anchor=np.asarray(anchors, dtype=np.int64),
        donor=np.asarray(donors, dtype=np.int64),
        pair=pair,
    )
