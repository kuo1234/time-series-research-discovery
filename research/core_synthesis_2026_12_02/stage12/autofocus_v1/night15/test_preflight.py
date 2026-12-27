import tempfile
import unittest
from pathlib import Path

import numpy as np
import bank15
from bank15 import io
import boxes15 as b


class Inputs(unittest.TestCase):
    def test_disjoint(self):
        a = {"x": {"sha": "a"}}
        with self.assertRaises(ValueError):
            bank15.merge(a, {"x": {"sha": "a"}})
        bank15.merge(a, {"y": {"sha": "b"}})
        self.assertEqual(len(a), 2)

    def test_wrong_key_and_bit(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "blind").mkdir()
            f = d / "blind/a.npz"
            f.write_bytes(b"A")
            pin = io.sha(f)
            with self.assertRaises(FileNotFoundError):
                io.load(d, "b", pin)
            f.write_bytes(b"@")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                io.load(d, "a", pin)

    def test_last_overlap(self):
        st = np.array([0, 60, 120, 121])
        x = np.ones((4, 15, 896))
        v = b.prepare(st, x, 181)
        self.assertEqual(b.query(st, v, 181, 122, [])["reason"], "no_two_sides")
        self.assertEqual(b.query(st, v, 181, 60, [])["view"], 1)

    def test_ambiguous_sides(self):
        t = np.eye(15)
        for v, w in [(np.roll(t, 1, axis=0), np.roll(t, -1, axis=0)),
                     (np.ones_like(t), np.ones_like(t))]:
            self.assertFalse(b.flank(t, t, v[None], w[None], 7)[2].any())
        v = np.zeros((80, 15, 4))
        self.assertEqual(b.pick(v, [[2, 5, 8, 11]] * 3, 50, 5)[1], "zero_flank")

    def test_empty_single_and_dense(self):
        from score15 import reviews
        d = np.zeros(1500)
        d[95:170] = 1
        d[100] = 4
        d[103] = 3
        x = dict.fromkeys(("w2", "c", "c2", "deep", "fine", "local", "ink"), np.zeros_like(d))
        x.update(d=d, boxes=np.empty((0, 2), int))
        y = d > 0
        y[92] = True
        self.assertTrue(reviews(y, b.select(x), x)["empty_file"])
        x["boxes"] = np.array([[95, 170]])
        plan = b.select(x)
        self.assertEqual(plan["rows"][0]["reason"], "dense")
        self.assertEqual(reviews(y, plan, x)["arms"]["CROSS"]["events"], [1, 0, 1])
