"""Run with python -I test_accounting.py. No project imports or data files."""

from itertools import product
from pathlib import Path
from runpy import run_path
import unittest

import numpy as np

score = run_path(str(Path(__file__).with_name('accounting.py')))['score']
NO_BOX = np.empty((0, 2), dtype=int)


def reference(y, boxes, seeds, centers):
    """Point sets and exhaustive center choices, independent of interval arithmetic."""
    pos = {i for i, bit in enumerate(y) if bit}
    blocked = {i for a, b in boxes for i in range(a, b)}
    runs = []
    for i in sorted(pos):
        if i - 1 not in pos:
            runs.append(set())
        runs[-1].add(i)
    runs = [r for r in runs if r.isdisjoint(blocked)]
    short = [r for r in runs if len(r) <= 60]
    single = [r for r in runs if len(r) == 1]
    long = [r for r in runs if len(r) > 60]
    windows = [set(range(s - 2, s + 3)) for s in seeds]
    union = set().union(*windows)

    def hits(events, points):
        return sum(not r.isdisjoint(points) for r in events)

    def capacity(events):
        return max(hits(events, choice) for choice in product(*windows))

    hs, hi = hits(short, centers), hits(single, centers)
    normal = len(set(centers) - pos)
    return dict(sent=len(centers), active=int(bool(centers)), short=hs, single=hi,
                long=hits(long, centers), normal=normal,
                empty=sum(w.isdisjoint(pos) for w in windows), normal5=len(union - pos),
                cap_s=capacity(short), cap_i=capacity(single), touch_s=hits(short, union),
                touch_i=hits(single, union), files_s=int(hs > 0), files_i=int(hi > 0),
                files_fp=int(normal > 0))


class Accounting(unittest.TestCase):
    def check(self, y, boxes, seeds, centers):
        result = score(y, boxes, seeds, centers)
        self.assertEqual(result, reference(y, boxes, seeds, centers))
        self.assertTrue(all(type(v) is int for v in result.values()))
        return result

    def test_small_domain(self):
        # Every labeling of adjacent windows across the 59/60 cell boundary.
        y = np.zeros(66, dtype=np.uint8)
        for bits in product((0, 1), repeat=10):
            y[55:65] = bits
            self.check(y, NO_BOX, [57, 62], [59, 60])
            self.check(y, NO_BOX, [62, 57], [64, 55])
            # Both boxes abut but do not overlap the windows; they may cover runs.
            y[54] = y[65] = 1
            self.check(y, np.array([[65, 66], [54, 55]]), [57, 62], [56, 63])
            y[54] = y[65] = 0

    def test_budget_and_normal_points(self):
        self.check(np.array([], dtype=bool), NO_BOX, [], [])
        self.check(np.ones(3), np.array([[0, 3]]), [], [])
        self.check(np.zeros(65), NO_BOX, [2, 62], [0, 64])
        y = np.array([1, 0, 1, 0, 1], dtype=bool)
        out = self.check(y, NO_BOX, [2], [1])
        self.assertEqual((out['touch_i'], out['cap_i'], out['files_fp']), (3, 1, 1))

    def test_distinct_runs_and_lengths(self):
        for length in (1, 2, 59, 60, 61, 62):
            y = np.zeros(125)
            y[59:59 + length] = 1
            self.check(y, NO_BOX, [57, 62], [59, 60])
        y = np.ones(125)
        out = self.check(y, np.array([[100, 110], [0, 2], [1, 3]]), [57, 62], [55, 64])
        self.assertFalse(any(out[k] for k in ('long', 'short', 'normal', 'normal5', 'empty')))

    def test_invalid(self):
        y = np.zeros(125, dtype=int)
        for bad in ([], np.array(1), y[:, None], np.array(['1']), np.array([1j]),
                    np.array([0.1]), np.array([np.nan]), np.array([-1]), np.array([2])):
            with self.subTest(y=bad), self.assertRaises(ValueError):
                score(bad, NO_BOX, [], [])
        for bad in ([], np.array([]), np.zeros((1, 3), int), np.zeros((0, 2)),
                    np.array([[False, True]]), np.array([[0., 1.]]), np.array([[-1, 1]]),
                    np.array([[2, 2]]), np.array([[3, 2]]), np.array([[124, 126]])):
            with self.subTest(boxes=bad), self.assertRaises(ValueError):
                score(y, bad, [], [])
        for bad in ((2,), np.array([2]), [2.0], [True], [np.bool_(True)], ['2'], [None]):
            with self.subTest(value=bad):
                self.assertRaises(ValueError, score, y, NO_BOX, bad, [2])
                self.assertRaises(ValueError, score, y, NO_BOX, [2], bad)
        for seeds, centers in (([], [2]), ([2], []), ([2, 62, 122], [2, 62, 122]),
                               ([2, 2], [1, 3]), ([2, 57], [2, 57]), ([1], [1]),
                               ([123], [123]), ([58], [58]), ([61], [61]),
                               ([7], [4]), ([7], [10]), ([2, 62], [62, 2])):
            with self.subTest(seeds=seeds, centers=centers), self.assertRaises(ValueError):
                score(y, NO_BOX, seeds, centers)
        for box in ([0, 6], [9, 10], [7, 8], [0, 125]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                score(y, np.array([box]), [7], [7])


if __name__ == '__main__':
    unittest.main()
