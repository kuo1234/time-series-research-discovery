import unittest
import numpy as np
from box61 import safe, move, plan, covered, evaluate


class Box61(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(safe(160, [[0, 2], [60, 100], [158, 160]]), [0, 2])
        self.assertEqual(safe(160, [[0, 2], [61, 99], [158, 160]]), [])
        self.assertEqual(safe(100, [[20, 21]]), [])

    def test_left_middle_and_clearance(self):
        d = np.zeros(140)
        d[[3, 5, 40, 80, 120]] = [9, 6, 6, 5, 6]
        self.assertEqual(move(d, [[0, 2], [60, 64]], 1), [4, 8])
        self.assertIsNone(move(d, [[0, 100], [101, 140]], 1))
        self.assertIsNone(plan(d, [])["SAFE"])

    def test_safety_equivalence(self):
        rng = np.random.default_rng(61)
        for _ in range(500):
            n = int(rng.integers(61, 351))
            x = rng.random(n) < .06
            boxes = np.flatnonzero(np.diff(np.r_[0, x, 0])).reshape(-1, 2).tolist()
            seen = lambda y: np.convolve(y.astype(int), np.ones(61), "valid") > 0
            initial = seen(x)
            for i, (a, b) in enumerate(boxes):
                y = x.copy()
                y[a:b] = False
                self.assertEqual(i in safe(n, boxes), np.array_equal(initial, seen(y)))
            for tag, change in plan(rng.random(n), boxes).items():
                if change is None:
                    continue
                i, (a, b) = change
                y = x.copy()
                l, r = boxes[i]
                y[l:r] = False
                y[a:b] = True
                self.assertEqual(x.sum(), y.sum())
                self.assertEqual(len(boxes), np.count_nonzero(np.diff(np.r_[0, y, 0]) == 1))
                if tag != "FREE":
                    self.assertFalse(np.any(initial & ~seen(y)))

    def test_hits(self):
        self.assertEqual(covered([[1, 3], [5, 8]], [(0, 1), (2, 6), (8, 9)]), {1})

    def test_new_event_vs_double_count(self):
        d = np.zeros(210)
        d[[8, 100, 125]] = [1, 3, 2]
        boxes = [[8, 9], [28, 30], [125, 126]]
        row = dict(n=len(d), boxes=boxes, actions=plan(d, boxes))
        y = np.zeros_like(d)
        y[100] = 1
        r = evaluate(row, y)
        self.assertEqual(r["base"]["oracle_new_files"], 1)
        self.assertEqual(r["SAFE"]["single_gain"], 1)
        y[100:180] = 1
        r = evaluate(row, y)
        self.assertEqual(r["base"]["oracle_new_files"], 0)
        self.assertEqual(r["SAFE"]["old_only"], 1)
        self.assertEqual(r["SAFE"]["long_gain"], 0)
