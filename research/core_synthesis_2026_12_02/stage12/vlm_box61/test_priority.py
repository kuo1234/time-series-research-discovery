import unittest

import numpy as np

from priority import first, stats
from window import measure, windows


class Priority(unittest.TestCase):
    def test_ties_and_expectation(self):
        boxes = [[0, 3], [8, 13], [20, 25]]
        d = np.zeros(30)
        d[[2, 21, 22]] = 1
        c = first(d, boxes)
        self.assertEqual(c, dict(PEAK=0, WIDTH=1, EARLY=0, peaks=[2, 8, 21]))
        y = np.zeros(30, dtype=int)
        y[[1, 8, 12]] = 1
        r = stats(boxes, c, y)
        self.assertEqual(r["RANDOM"]["hit"], 2/3)
        self.assertEqual(r["RANDOM"]["exact"], 1/3)
        self.assertEqual(r["RANDOM"]["normal"], 10/3)
        self.assertEqual(r["WIDTH"]["short"], 2)

    def test_long_at_edge(self):
        boxes = [[0, 10], [71, 75]]
        y = np.zeros(80, dtype=int)
        y[9:70] = 1
        r = stats(boxes, first(np.arange(80), boxes), y)
        self.assertEqual(r["WIDTH"]["long"], 1)
        self.assertEqual(r["PEAK"]["long"], 0)

    def test_equal_points_at_edges_and_outside(self):
        boxes = [[0, 2], [80, 84]]
        c = first(np.arange(84), boxes)
        views = windows(dict(n=84, boxes=boxes), c)
        self.assertEqual(views, [[0, 1], [23, 83], [23, 81]])
        y = np.zeros(84, dtype=int)
        y[1:3] = 1
        y[72] = 1
        r = measure(boxes, c, views, y)
        self.assertEqual(r["PEAK"]["outside_only"], 1)
        self.assertEqual(r["RANDOM"]["normal"], 59.5)
        self.assertEqual(r["RANDOM"]["exact"], .5)
