import unittest
import numpy as np
import controls as c


class Controls(unittest.TestCase):
    def test_tiles(self):
        a = np.arange(130.)
        curves = {name:a for name in c.r.LIBRARY}
        self.assertEqual(c.pick(curves,a,c.r.LIBRARY,0),"J14")
        self.assertEqual(c.tiles(130,30).tolist(),[0,30,91])
        self.assertEqual(c.tiles(61,30).tolist(),[0,30])

    def test_slots(self):
        self.assertEqual(c.splice(list(range(6)),[10,11,12]),[10,0,1,2,11,3])
        self.assertEqual(c.splice(list(range(4)),[10],(4,)),list(range(4)))
        self.assertEqual(c.splice([],[]),[])

    def test_ends_and_gap(self):
        for h in c.r.SCALES:
            a = np.ones(2*h+1)
            for pos in [0,h,-1]:
                b = a.astype(bool)
                b[pos] = False
                self.assertFalse(c.r.shoulders(a,a,b,h)[1].any())
            self.assertFalse(c.r.shoulders(a[:-1],a[:-1],a[:-1].astype(bool),h)[1].any())

    def test_new_windows(self):
        for n in (122,2400):
            rng = np.random.default_rng(123)
            x = {k:rng.random(n) for k in c.shared.KEYS}
            x["boxes"] = np.array([[0,40]])
            plan = c.s.propose(x)
            rows = c.outside(x,plan)
            for key,spec in rows["output"].items():
                self.assertEqual(len(spec["marks"]),len(plan["output"]["CTX/"+key.split("/")[1]]["marks"]))
                self.assertTrue(np.all(np.diff(sorted(spec["marks"]))>=3))
                self.assertTrue(np.all(np.diff(sorted(spec["starts"]))>=61))
            if n==122:
                self.assertEqual(plan["novel"],0)
            for suffix in ("SHIFT","RANDOM"):
                self.assertEqual([p in plan["pools"]["CTX"] for p in rows["pools"]["MATCH_"+suffix]],
                                 [p in plan["pools"]["CTX"] for p in rows["pools"]["CTRL_"+suffix]])

    def test_extreme_pair(self):
        a = np.zeros(122)
        a[[60,61,63]] = [10,9,8]
        self.assertEqual(c.s.marks(a,[0,61])[:2],[60,63])

    def test_roster(self):
        for keys in (["x","x"],["x"],["x","z"]):
            with self.assertRaises(ValueError):
                c.roster(keys,["x","y"])

    def test_bad_pin(self):
        with self.assertRaises(ValueError):
            c.io.check(c.HERE/"controls.py","0"*64)
