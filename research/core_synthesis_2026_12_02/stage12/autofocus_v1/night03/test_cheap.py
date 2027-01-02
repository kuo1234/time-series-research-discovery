"""Synthetic tests only. Run with python -I test_cheap.py."""

import importlib.util
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
import numpy as np

spec = importlib.util.spec_from_file_location('cheap', Path(__file__).with_name('cheap.py'))
cheap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cheap)


def sample(drop, n=240):
    starts = np.unique([*range(0, n - 59, 60), n - 60])
    return dict(d=np.zeros(n), fine=np.zeros(n), local=np.zeros(n),
                starts=starts, dual=np.zeros((len(starts), 60)),
                pts=np.array(drop, dtype=int), p0=np.array([], dtype=int),
                boxes=np.empty((0, 2), dtype=int))


class CheapTests(unittest.TestCase):
    def check(self, x, drop, take, stroke, cache):
        got = cheap.select(x, drop, take)
        self.assertEqual(got, {'STROKE': stroke, 'CACHE': cache,
                               'HYBRID': sorted(set(stroke) & set(cache))})
        for indices in got.values():
            self.assertTrue(all(type(i) is int for i in indices))

    def test_empty_and_flat(self):
        self.check(sample([]), [], [], [], [])
        self.check(sample([20]), [20], [80], [], [])

    def test_four_pairs_in_proposal_order(self):
        drop = [190, 10, 130, 70]
        take = [210, 30, 150, 90]
        x = sample(drop)
        x['dual'].reshape(-1)[[210, 150]] = 1
        x['d'][[210, 150]] = 1000
        x['fine'][[30, 150]] = 0.001
        x['local'][30] = 1
        for a in x.values():
            a.flags.writeable = False
        self.check(x, drop, take, [0, 2], [1, 2])

    def test_same_channel_must_win_both_comparisons(self):
        x = sample([10])
        for a in (x['dual'].reshape(-1), x['d'], x['fine'], x['local']):
            a[10] = 1
            a[90] = 2
        x['fine'][90] = 1  # Tied center; higher prominence alone cannot vote.
        x['fine'][11] = 1
        x['d'][92] = 2     # Higher center but prominence falls from 4 to 3.
        x['dual'][1, 28] = 3
        self.check(x, [10], [90], [], [])
        x['d'][8] = 1      # Now both prominences are 3.
        x['dual'][0, 11] = 3
        self.check(x, [10], [90], [0], [0])

    def test_repeat_series_endpoints(self):
        for edge in (0, 239):
            x = sample([edge])
            for a in (x['dual'].reshape(-1), x['fine'], x['local']):
                a[edge] = 1  # Repeating the edge yields prominence 2, not 4.
                a[88:91] = 2
            self.check(x, [edge], [90], [0], [0])
            self.check(dict(x, pts=np.array([90])), [90], [edge], [], [])

    def test_cross_row_and_overlapping_tail(self):
        x = sample([59], n=135)  # starts: 0, 60, 75
        ink = x['dual']
        ink[0, 59] = 1
        ink[2, 45] = 2  # Position 120 first belongs to the tail.
        ink[2, 44] = 9  # Position 119 still belongs to row 1.
        self.check(x, [59], [120], [0], [])
        ink[1, 59] = 2
        self.check(x, [59], [120], [], [])
        ink[1, 0] = 1   # Position 60 is a neighbor of 59, not row padding.
        self.check(x, [59], [120], [0], [])

    def test_two_pairs_and_invalid_inputs(self):
        x = sample([1, 40])
        x['dual'][1, 20] = 1
        self.check(x, [1, 40], [20, 80], [1], [])
        for drop, take in [([1], []), ([-1], [2]), ([1], [240]),
                           (list(range(5)), list(range(10, 15)))]:
            with self.assertRaises(ValueError):
                cheap.select(x, drop, take)
        with self.assertRaises(ValueError):
            cheap.select(dict(x, starts=np.array([0, 61, 120, 180])), [1], [60])


if __name__ == '__main__':
    unittest.main()
