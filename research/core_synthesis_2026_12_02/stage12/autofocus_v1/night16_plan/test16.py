"""Run on the lab host before smoke. Fixtures require no private data or GPU."""
import unittest
import numpy as np
from base16 import old
from rank16 import LIBRARY, NAMES, predict, route, shoulders
from supply16 import alternate, marks, propose
from local16 import cautious, covered61, extend, preserves
from stats16 import paired, holm
from rel16 import handoff
from gpu16 import project


class Checks(unittest.TestCase):
    def test_shoulders(self):
        x = np.ones(61)
        x[30] = 40.
        band = np.ones(61, bool)
        target, legal = shoulders(x, np.ones(61), band, 30)
        self.assertEqual(np.flatnonzero(legal).tolist(), [30])
        self.assertEqual(target[30], 1.)
        band[3] = False
        self.assertFalse(shoulders(x, np.ones(61), band, 30)[1].any())

    def test_rank(self):
        a = np.ones(100)
        x = {t:a for t in ("d","w2","fine","local","c","c2","deep")}
        prev = {t:a for t in old.BASE}
        prev["CAP240"] = old.smooth(a, True)
        result, info = predict(x, prev)
        self.assertEqual(tuple(result), NAMES)
        self.assertEqual(info["picked"], "J14")
        self.assertTrue(np.array_equal(result["R16"], a))
        self.assertEqual(route({t:a for t in LIBRARY}, a)[0], "J14")

    def test_windows(self):
        self.assertEqual(alternate([[0,1,61,151],[30,62,123]],3), [0,62,151])
        pts = marks(np.ones(122), [61,0])
        self.assertEqual(pts, list(range(0,30,3)))
        self.assertRaises(ValueError, marks, np.ones(122), [0,60])

    def test_guard(self):
        for n in (61,62,119,180):
            for a in (0, 15, 60, n-1):
                for b in (0, 12, 59, n-1):
                    exact = all(not (l<=a<l+61) or l<=b<l+61 for l in range(n-60))
                    self.assertEqual(preserves([a], [b], n), exact)
        self.assertEqual(covered61([0,61], 122), [[0,62]])
        self.assertFalse(preserves([90], [91], 200))
        self.assertTrue(preserves([90,93], cautious([90,93], [15,100], 200), 200))

    def test_outside(self):
        x = {k:np.zeros(1500) for k in ("d","w2","fine","local","ink")}
        x["boxes"] = np.array([[0,20]], dtype=int)
        h = handoff(x)
        base = extend(x, propose(x))
        self.assertEqual(handoff(x), h)
        self.assertEqual(base["pools"]["B16"], base["pools"]["CTX"])
        for key, row in base["output"].items():
            k = int(key.split("/")[1])
            self.assertEqual(len(row["marks"]), 5*k)
            self.assertTrue(all(s >= 61 for s in row["starts"]))
            self.assertTrue(np.all(np.diff(sorted(row["marks"])) >= 3))
        x["boxes"] = np.empty((0,2), dtype=int)
        self.assertFalse(propose(x)["output"])

    def test_union(self):
        from evidence16 import union_audit
        row = union_audit([1,1,0,1,1,0,1], [0], [1,3], [4,6], [1,3], [2,5])
        self.assertEqual(row["after"]["duplicate"], 2)
        self.assertEqual(row["after"]["shared_events"], 1)
        self.assertEqual(row["gain"], [1,0,0])
        self.assertEqual(row["loss"], [0,0,0])

    def test_capacity(self):
        from capacity16 import upper
        y = np.zeros(244, int)
        y[61:122] = 1
        y[[125,127,135]] = 1
        ref = dict(starts=[61], marks=[61,65,69,73,77])
        args = (y, [], 0, [61,122], ref)
        self.assertEqual(upper(*args, keep="none")["exact"], 2)
        self.assertEqual(upper(*args, keep="long")["exact"], 0)
        self.assertEqual(upper(y, [], 0, [122], ref)["status"], "INFEASIBLE")

    def test_project(self):
        x = project(np.array([1]), np.arange(15)[None,:], 62)
        self.assertEqual((x[1], x[60]), (0, 14))
        self.assertTrue(np.isnan(x[0]) and np.isnan(x[61]))

    def test_stats(self):
        self.assertEqual(paired([1,2], ["a","a"])["status"], "INSUFFICIENT")
        self.assertTrue(np.allclose(holm([.01,.04,.03]), [.03,.06,.06]))
        self.assertIsNone(paired([1,2], ["a","b"], draws=10)["trim"])


if __name__ == "__main__":
    unittest.main()
