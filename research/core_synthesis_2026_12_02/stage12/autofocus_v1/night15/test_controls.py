import unittest
import numpy as np
import controls15 as c


class Control(unittest.TestCase):
    def test_shuffle_only(self):
        shifts = [-4, 6, 2, 0, 1, 1]
        self.assertEqual(sorted(c.shuffle(shifts)), sorted(shifts))
        self.assertNotEqual(shifts, c.shuffle(shifts))
        self.assertEqual(c.shuffle([2]*6), [2]*6)

    def test_frozen_slots(self):
        self.assertEqual(c.order([0, 2, 1, 3], [2, 3, None, 3]), [1, 2, 3, 0])

    def test_matched(self):
        v = np.tile(np.eye(15), (140, 1, 1))
        st = np.arange(len(v))*60
        p = 60*70+25
        main = c.b.query(st, v, st[-1]+60, p, [])
        row = c.audit(st, v, dict(main, p=p), [], [(0, 1000)])
        self.assertEqual(row["shuffle"], 0)
        self.assertEqual(row["changed"], 0)
        self.assertEqual(row["audit"], 1)
        self.assertEqual(row["clean"], 0)
        self.assertEqual(row["h"][7][1], 6)

    def test_marks(self):
        ink = np.zeros(800)
        opts = [{"start": 10}, {"start": 80}]
        self.assertEqual(c.marks(opts, [1, 0], ink, 1)["marks"], [80,83,86,89,92])
