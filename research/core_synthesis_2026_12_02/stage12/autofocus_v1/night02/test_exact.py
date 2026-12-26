"""Run with python -I test_exact.py in a NumPy environment."""

from itertools import groupby, product
from pathlib import Path
from random import Random
from runpy import run_path
import unittest

import numpy as np

# Isolated mode does not put this file's directory on sys.path.
verify = run_path(str(Path(__file__).with_name('exact.py')))['verify']


def reference(y, old, final):
    """Brute force all windows, then score each event as a set of positions."""
    for a in range(len(y) - 60):
        window = range(a, a + 61)
        if not old.isdisjoint(window) and final.isdisjoint(window):
            return None
    normal = sum(1 for p in final if not y[p])
    result = dict(K=len(final), normal=normal, dup=0,
                  normal_up=int(normal > sum(1 for p in old if not y[p])))
    for name in ('hit', 'gain', 'lost'):
        for kind in 'sli':
            result[name + '_' + kind] = 0
    for label, positions in groupby(range(len(y)), y.__getitem__):
        if not label:
            continue
        event = set(positions)
        was, now = len(old & event), len(final & event)
        result['dup'] += max(now - 1, 0)
        kinds = 'si' if len(event) == 1 else ('s' if len(event) < 61 else 'l')
        for kind in kinds:
            result['hit_' + kind] += int(now > 0)
            result['gain_' + kind] += int(was == 0 < now)
            result['lost_' + kind] += int(now == 0 < was)
    return result


class ExactTests(unittest.TestCase):
    def compare(self, y, old, final, add, p0=()):
        expected = reference(y, old, final)
        args = (y, list(old), list(p0), list(old - final), list(final - old), add)
        if expected is None:
            with self.assertRaisesRegex(ValueError, '61-point'):
                verify(*args)
        else:
            got = verify(*args)
            self.assertEqual(got, expected)
            self.assertTrue(all(type(v) is int for v in got.values()))

    def test_exhaustive_small(self):
        for n in range(5):
            subsets = [{i for i in range(n) if mask >> i & 1} for mask in range(1 << n)]
            for bits in product((0, 1), repeat=n):
                y = np.array(bits, dtype=np.uint8)
                for old, final in product(subsets, repeat=2):
                    if len(old) == len(final):
                        self.compare(y, old, final, False)
                    if old <= final:
                        self.compare(y, old, final, True)

    def test_identity_and_length_cutoffs(self):
        y = np.array([1, 0, 1, 0] + [1]*60 + [0] + [1]*61 + [0] + [1]*62)
        self.compare(y, {0, 4, 64, 65, 125}, {2, 4, 64, 125, 127}, False, [64])
        self.compare(y, {0, 64, 126}, {0, 64, 126, 4, 65, 125, 127}, True)
        self.compare(np.array([0] + [1]*60 + [0, 1]), {0, 30, 61}, {0, 61, 62}, False)
        self.compare(np.array([1, 0] * 8), {0, 2, 4, 6}, {8, 10, 12, 14}, False)
        self.compare(np.ones(61, bool), {0}, {60}, False)
        self.compare(np.zeros(1), set(), {0}, True)

    def test_window_boundaries(self):
        # Distinguish checking the final set from checking surviving anchors.
        for n in (60, 61, 62, 121, 122):
            y = np.zeros(n)
            self.compare(y, {0}, {n-1}, False)
            self.compare(y, {n-1}, {0}, False)
        y = np.ones(150)
        for right in (61, 62):
            self.compare(y, {0, 30, right}, {0, right, 149}, False, [0, right])
        # Two individually safe removals can fail jointly.
        self.compare(y, {0, 30, 60, 90}, {0, 90, 130, 140}, False)

    def test_random(self):
        rng = Random(9102)
        for _ in range(1000):
            n = rng.randrange(1, 301)
            y = []
            while len(y) < n:
                y += [rng.randrange(2)] * rng.choice([1, 2, 10, 60, 61, 72])
            old = set(rng.sample(range(n), rng.randrange(min(n, 15) + 1)))
            add = rng.choice([True, False])
            k = rng.randint(0, min(4, n - len(old), 4 if add else len(old)))
            keep = old if add else old - set(rng.sample(sorted(old), k))
            final = keep | set(rng.sample(sorted(set(range(n)) - old), k))
            self.compare(np.array(y[:n]), old, final, add, sorted(keep)[::2])

    def test_reject_faults(self):
        y = np.zeros(12, bool)
        for args in [
            ([0], [0], [0], [1], False),  # locked peak
            ([0], [1], [], [1], True),    # invented peak
            ([0], [], [2], [1], False),   # unknown drop
            ([0], [], [], [1], False),    # wrong K
            ([0], [], [0], [1], True),    # exchange in add mode
            ([0], [], [0], [0], False),   # add back removed point
            ([0, 1], [], [0], [1], False),
            ([0], [], [], [0], True),
            ([0, 0], [], [], [], False),
            ([0], [0, 0], [], [], False),
            ([0], [], [0, 0], [1, 2], False),
            ([], [], [], [1, 1], True),
            ([], [], [], [0, 1, 2, 3, 4], True),
            ([0, 1, 2, 3, 4], [], [0, 1, 2, 3, 4], [5, 6, 7, 8, 9], False),
            ([-1], [], [], [], False), ([], [], [], [12], True),
            ([True], [], [], [], False), ([0.0], [], [], [], False),
            ([], [], [], [], 1), ((), [], [], [], False),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                verify(y, *args)
        for bad in ([1], np.array([[0]]), np.array([2]), np.array([np.nan])):
            with self.assertRaises(ValueError):
                verify(bad, [], [], [], [], False)


if __name__ == '__main__':
    unittest.main()
