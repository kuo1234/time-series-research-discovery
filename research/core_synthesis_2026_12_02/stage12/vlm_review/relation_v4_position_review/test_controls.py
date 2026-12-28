"""Geometry and parser tests only. No series, anomaly labels or model requests."""
import json
import unittest
from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controls as c


class Controls(unittest.TestCase):
    starts = tuple(range(0, 305, 61))
    anchors = tuple(a + j for a in starts for j in (3, 16, 28, 42, 57))

    def test_reversibility(self):
        for i in range(61):
            f = ("stop", json.dumps({"kind": "points", "ids": [i]}))
            r = ("stop", json.dumps({"kind": "points", "ids": [60 - i]}))
            self.assertEqual(c.consensus(181, f, r), ("points", "points", (181 + i,)))
        a = ("stop", '{"kind":"points","ids":[5,9]}')
        b = ("stop", '{"kind":"points","ids":[51,22]}')
        self.assertEqual(c.consensus(61, a, b)[2], (70,))
        self.assertEqual(c.consensus(61, a, ("length", a[1]))[2], ())

    def test_invalid(self):
        for ids in ([], [True], [1.0], ["7"], [1, 1], [2, 3, 4], [-1], [61]):
            text = json.dumps({"kind": "points", "ids": ids})
            self.assertEqual(c.decode(0, False, "stop", text), ("invalid", ()))
        for text in ('{"kind":"none","ids":[1]}', '{"kind":"points","ids":[1],"ids":[2]}',
                     '{"kind":"points","ids":[2],"other":[]}', '{}', '[]', 'bad'):
            self.assertEqual(c.decode(0, False, "stop", text), ("invalid", ()))
        self.assertEqual(c.decode(0, False, "stop", '{"kind":"none","ids":[]}'), ("none", ()))

    def test_width(self):
        for x in range(61):
            for a, b in combinations(range(61), 2):
                if b - a < 3 or x in (a, b):
                    continue
                close = [p for p in (a, b) if abs(p - x) < 3]
                found = c.flanks([x], [a, b])
                self.assertEqual(bool(found), len(close) == 2)
                if found:
                    self.assertEqual(b - a == 3, min(x - a, b - x) == 1)

    def test_file(self):
        new = tuple(sorted(set(self.anchors) - {16, 28} | {15, 18}))
        self.assertEqual(c.rollback(self.starts, self.anchors, new), (self.anchors, (0,), "ok"))
        new = tuple(sorted(set(self.anchors) - {16, 28} | {14, 18}))
        self.assertEqual(c.rollback(self.starts, self.anchors, new)[0], new)
        self.assertEqual(c.rollback(self.starts, self.anchors, new, "both")[0], self.anchors)
        with self.assertRaises(ValueError):
            c.rollback(self.starts, self.anchors, new[1:])
        self.assertEqual(c.separated(61, [1] * 61), (61, 64))

    def test_one_swap(self):
        ranks = dict.fromkeys(self.anchors, 1)
        proposals = [[a + 15, a + 22] for a in self.starts]
        for far in (False, True):
            points, swaps, status = c.shadow(self.starts, self.anchors, proposals, (), 305, ranks, far)
            self.assertEqual(status, "ok")
            self.assertEqual(len(swaps), 5)
            self.assertTrue(all(p - a == (22 if far else 15) for a, d, p in swaps))
            self.assertTrue(c.spaced(points))
            for a, d, p in swaps:
                self.assertTrue(c.covered61(d, [q for q in points if a <= q < a + 61], (), 305))
        self.assertEqual(c.shadow(self.starts, self.anchors, [[]] * 5, (), 305, ranks)[0], self.anchors)
        self.assertFalse(c.covered61(30, [61], (), 305))


if __name__ == "__main__":
    unittest.main()
