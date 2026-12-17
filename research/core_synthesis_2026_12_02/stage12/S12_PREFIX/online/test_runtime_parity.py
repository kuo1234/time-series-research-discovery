"""Label-free CPU parity for online C-self/R-self versus existing ppp scoring."""

import tempfile
from pathlib import Path

import numpy as np

import cells as K
import prefix as P
import visual as v


def test_self_prefix_parity():
    P.DEVICE = "cpu"
    rng = np.random.default_rng(20271217)
    n, cut = 1800, 720
    starts = np.arange(0, n - K.W + 1, K.STEP)
    first = int(np.searchsorted(starts + K.W, cut, side="right"))
    tokens = rng.normal(size=(len(starts), 9, 8)).astype(np.float32)
    test_start = int(np.searchsorted(starts, cut, side="left"))
    with tempfile.TemporaryDirectory() as temp:
        baseline = v.prefix_pcw(tokens, first, Path(temp) / "baseline.npy", "cpu")
        baseline_grid = P.grid(
            baseline,
            starts,
            np.arange(first, dtype=np.int64),
            first,
            len(starts),
        )

        prefix_tokens = tokens[:first]
        online_tokens = np.concatenate([prefix_tokens, prefix_tokens, tokens])
        online = v.prefix_pcw(
            online_tokens, first, Path(temp) / "online.npy", "cpu"
        )
        online_starts = np.concatenate([starts[:first], starts[:first], starts])
        online_grid = P.grid(
            online,
            online_starts,
            np.arange(first, 2 * first, dtype=np.int64),
            2 * first + first,
            2 * first + len(starts),
        )

    assert np.array_equal(online_grid, baseline_grid)
    assert np.array_equal(
        online_grid[test_start - first:],
        baseline_grid[test_start - first:],
    )


if __name__ == "__main__":
    test_self_prefix_parity()
    print("ONLINE_PPP_PARITY_PASS")
