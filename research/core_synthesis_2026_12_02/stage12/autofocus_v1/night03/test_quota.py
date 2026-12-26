"""Synthetic NIGHT03 checks. Run with python -I test_quota.py."""

import site
import sys
import unittest
from pathlib import Path

if __name__ == '__main__':
    sys.dont_write_bytecode = True

try:
    import numpy as np
except ModuleNotFoundError as error:
    if error.name != 'numpy' or not sys.flags.isolated:
        raise
    # Some hosts install NumPy only with pip --user. Do not process .pth files.
    sys.path.append(site.getusersitepackages())
    try:
        import numpy as np
    finally:
        sys.path.pop()

# Isolated mode omits the script directory from the module search path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from quota import rank_pairs
finally:
    sys.path.pop(0)


ARMS = ('PIX', 'L4', 'L8', 'L12')


def window(centers, flank=0):
    return {arm: np.array([flank, flank, c, flank, flank], dtype=float)
            for arm, c in zip(ARMS, centers)}


def pair(*centers):
    return window([1] * 4), window(centers)


class TestQuota(unittest.TestCase):
    def test_all_prefixes_including_empty_and_no_votes(self):
        pairs = [pair(1, 1, 1, 1), pair(3, 1, 2, 3),
                 pair(2, 2, 2, 2), pair(0, 0, 0, 0)]
        for n in range(5):
            orders = rank_pairs(pairs[:n])
            self.assertEqual(set(orders), {'PIX', 'NET', 'FIRST'})
            self.assertEqual(orders['FIRST'], list(range(n)))
            for order in orders.values():
                self.assertIsInstance(order, list)
                self.assertTrue(all(type(i) is int for i in order))
                self.assertEqual(sorted(order), list(range(n)))
                for k in range(n + 1):
                    self.assertEqual(len(set(order[:k])), k)
        self.assertEqual(orders['PIX'], [1, 2, 0, 3])
        self.assertEqual(orders['NET'], [2, 1, 0, 3])

    def test_vote_fraction_precedes_magnitude(self):
        pairs = [pair(1, 100, 1, 1), pair(1, 1, 1, 1),
                 pair(1, 100, 100, 1), pair(1, 2, 2, 2)]
        self.assertEqual(rank_pairs(pairs)['NET'], [3, 2, 0, 1])

    def test_center_ties_and_prominence(self):
        # Higher center but lower midrank: no vote, even for a huge rise.
        lost = window([1] * 4), window([100] * 4, flank=100)
        # All entries tied on each side: equal midrank permits a strict rise.
        tied = window([1] * 4, flank=1), window([2] * 4, flank=2)
        flat = window([1] * 4, flank=2), window([1] * 4)
        # One real vote among three must beat a larger zero-vote median.
        one = pair(1, 2, 0, 0)
        orders = rank_pairs([lost, flat, tied, one])
        self.assertEqual(orders['PIX'], [2, 0, 1, 3])
        self.assertEqual(orders['NET'], [2, 3, 0, 1])

    def test_relative_median_and_duplicate_pairs(self):
        # Absolute differences and an outlier-sensitive mean both favor big.
        big = window([100] * 4), window([110, 110, 110, 1e30])
        small = pair(2, 2, 2, 2)
        orders = rank_pairs([big, small, small, big])
        for name in ('PIX', 'NET'):
            self.assertEqual(orders[name], [1, 2, 0, 3])

    def test_independent_scales_flank_and_layer_permutations(self):
        pairs = [pair(1, 2, 1, 4), pair(3, 1, 1, 1), pair(2, 3, 5, 1)]
        pairs[0][1]['L4'][0] = 3
        for p in pairs:
            for side in p:
                for row in side.values():
                    row.flags.writeable = False
        expected = rank_pairs(pairs)

        def transform(side):
            return {k: side[src][[3, 4, 2, 0, 1]] * scale
                    for k, src, scale in zip(ARMS, ('PIX', 'L12', 'L4', 'L8'),
                                             (8, 0.125, 1024, 0.5))}

        self.assertEqual(rank_pairs([(transform(a), transform(b)) for a, b in pairs]),
                         expected)

    def test_separate_sources(self):
        pairs = [pair(1, 3, 3, 3), pair(3, 1, 1, 1)]
        same_net = [pair(4, 3, 3, 3), pair(1, 1, 1, 1)]
        same_pix = [pair(1, 1, 1, 1), pair(3, 4, 4, 4)]
        self.assertEqual(rank_pairs(pairs)['NET'], rank_pairs(same_net)['NET'])
        self.assertEqual(rank_pairs(pairs)['PIX'], rank_pairs(same_pix)['PIX'])

    def test_zero_and_extreme_centers(self):
        top = np.finfo(float).max
        zero = window([0] * 4)
        with np.errstate(all='raise'):
            orders = rank_pairs([(zero, zero), (window([-top] * 4), window([top] * 4)),
                                 (window([top] * 4), window([-top] * 4))])
        for name in ('PIX', 'NET'):
            self.assertEqual(orders[name], [1, 0, 2])

    def test_reject_bad_inputs(self):
        with self.assertRaises(ValueError):
            rank_pairs([pair(1, 2, 3, 4)] * 5)
        for row in (np.ones(4), np.full(5, np.nan), np.ones(5, dtype=complex)):
            old, new = pair(2, 2, 2, 2)
            old['L4'] = row
            with self.assertRaises(ValueError):
                rank_pairs([(old, new)])


if __name__ == '__main__':
    unittest.main()
