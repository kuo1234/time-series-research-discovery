"""Run with python -B -m unittest test_gpu (beside the original plans)."""
import unittest
import numpy as np


class Tests(unittest.TestCase):
    def test_near(self):
        from legacy import near
        self.assertEqual(near([.001]*6), (.001, .001, .0001, [False]*6))
        self.assertEqual(near([.1, .1, 1., 1., 1., 1.])[-1], [True]*2+[False]*4)
        self.assertEqual(near([0.]*6)[2], 1e-12)

    def test_veto(self):
        from audit import veto
        def check(x):
            return veto(dict(reason="matched", central=dict(CROSS=x, MISPAIR=[1.]*6)))
        self.assertFalse(veto(dict(reason="phase_or_quality")))
        self.assertTrue(check([.5, 1.]*3))
        self.assertFalse(check([.5, 1.]*2+[1., 1.]))
        self.assertFalse(check([.51, 1.]*3))

    def test_pair(self):
        from audit import pair, interval
        self.assertEqual(pair([1, 3, None, 4], [2, 3, 0, 2]), ["loss", "tie", "abstain", "win"])
        self.assertEqual(interval([1, 0]*20), (.5, .5))

    def test_stop(self):
        from audit import stop, POOL
        for col in range(15):
            hs = [h for h in range(-7, 8) if 0 <= col+h < 15]
            for i in range(3):
                calls = sum(map(len, POOL[:i+1]))*16*len(hs)
                self.assertEqual(stop(dict(reason="phase_or_quality", col=col, flank_pairs=calls)), i+1)
            self.assertEqual(stop(dict(reason="matched", col=col, flank_pairs=calls)), 0)

    def test_prototype_crosscheck(self):
        from audit import inspect, POOL, DIST
        plan = [dict(j=g[i], miss=g[i+2], random=[g[i], 0], early=[g[i], 0], h=0)
                for g in POOL for i in range(2)]
        scores = {k: .5 if k == "CROSS" else 1. for k in DIST}
        d = dict(reason="matched", view=48, col=0, plan=plan, scores=scores, flank_pairs=3200,
                 central={k: [x]*6 for k, x in scores.items()})
        inspect(d, 2880, None, None)
        d["scores"]["CROSS"] = .49
        with self.assertRaises(AssertionError):
            inspect(d, 2880, None, None)

    def test_visibility(self):
        from audit import visibility
        mask = np.zeros(5760, bool)
        mask[4] = True
        d = dict(col=0, reason="matched", plan=[dict(j=k, miss=10+k, h=1,
                 early=[k, 0], random=[k, 0]) for k in range(6)])
        seen = visibility(d, mask)
        self.assertEqual(seen["CROSS"], [True]+[False]*5)
        self.assertFalse(any(seen["SAME"]+seen["MISPAIR"]))

    def test_sides(self):
        from controls import select, compare
        import boxes15
        v = np.tile(np.eye(15), (96, 1, 1))
        groups = boxes15.candidates(np.arange(96)*60, 48, 5760, [])
        before = select(v, groups, False)
        v[48, 4] = v[48, 7]
        after = select(v, groups, False)
        self.assertEqual(len(before["qualified"]), 6)
        self.assertGreater(compare(before, after)["left"], 0)
        self.assertEqual(compare(before, after)["right"], 0)
        self.assertEqual(compare(before, select(v, groups, True))["flips"], 0)
        tied = select(np.ones_like(v)/np.sqrt(15), groups, True)
        self.assertEqual(len(tied["qualified"]), 0)
        self.assertEqual(len(tied["top"]), 6)


if __name__ == "__main__":
    unittest.main()
