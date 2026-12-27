"""Lab-side tests. Artificial fixtures only."""
import itertools
import unittest
import numpy as np
import rank15 as r
import boxes15 as b
from score15 import reviews
from summary15 import paired


class Contract(unittest.TestCase):
    def test_all_short_interval_analogues(self):
        # Enumerate all original and proposed masks on six unequal runs; expand to samples.
        for a, c in itertools.product(range(64), repeat=2):
            def bits(k):
                return np.repeat([(k >> j) & 1 for j in range(6)], [1,30,30,1,2,1]).astype(bool)
            old, new = bits(a), bits(c)
            explicit = any(old[i:i+61].any() and not new[i:i+61].any() for i in range(len(old)-60))
            self.assertEqual(bool(r.lost_possible(old,new)), explicit)

    def test_edge(self):
        self.assertTrue(r.lost_possible(np.ones(61,bool),np.zeros(61,bool)))
        self.assertFalse(r.lost_possible(np.ones(60,bool),np.zeros(60,bool)))
        v = np.zeros(2000)
        v[100:300] = 1
        out, _ = r.protect(v, v[::-1])
        for cap in (True,False):
            self.assertFalse(r.lost_possible(r.alarm(v,cap),r.alarm(out,cap)))

    def test_bank(self):
        with self.assertRaises(ValueError):
            b.prepare(np.array([0,60]),np.zeros((2,15,896)),121)

    def test_no_center_and_shift(self):
        rng = np.random.default_rng(43)
        v = np.eye(15)
        y = np.zeros_like(v)
        y[6:] = v[:9]
        h, _, legal, _ = b.flank(v,v,y[None],y[None],7)
        self.assertTrue(legal[0])
        self.assertEqual(int(h[0]),6)
        # Disjoint centers. Leave all queried flanks unchanged.
        groups = [[3,6,9,12],[21,24,27,30],[54,57,60,63]]
        q = rng.normal(size=(15,32))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        z = np.tile(q,(75,1,1))
        first = b.pick(z,groups,39,6)
        self.assertEqual(len(first[0]),6)
        z[[39]+sum(groups,[])] *= -1
        self.assertEqual(first,b.pick(z,groups,39,6))
        self.assertEqual(b.pick(z,[[],[],[]],39,6)[1],"too_few")

    def test_separate_copies(self):
        self.assertEqual(b.cross_stat([0,1,0,1,1,1]),0)
        self.assertEqual(b.cross_stat([0,0,1,1,1,1]),1)

    def test_preserve_slot(self):
        rows = [dict(p=k,height=3-k,reason="matched",context=1,
                     scores=dict.fromkeys(b.ARMS,k)) for k in range(3)]
        rows[1]["reason"] = "long_band"
        self.assertEqual(b.rerank(rows)["CROSS"],[2,1,0])
        self.assertEqual(b.rerank(rows)["PEAK"],[0,1,2])

    def test_no_embed_and_outside(self):
        rng = np.random.default_rng(13)
        n = 3200
        z = {k:rng.random(n) for k in ("c","c2","deep","d","w2","fine","local","ink")}
        z["d"][0] = z["d"][1000] = 2.
        z["boxes"] = np.array([[0,8],[982,1001]])
        plan = b.select(z)
        self.assertEqual(plan["orders"]["PEAK"],plan["orders"]["CROSS"])
        self.assertEqual(plan["drops"],{})
        self.assertEqual(len(plan["outside"]["output"]["CTX/5"]["marks"]),25)
        y = np.zeros(n,bool)
        y[30] = True
        first = reviews(y,plan,z)["arms"]["PEAK"]
        self.assertTrue(first["outside_only"])
        self.assertFalse(first["box"])

    def test_freeze_and_unmodified(self):
        u = np.zeros(300)
        x = dict.fromkeys(("c","c2","deep","w2","fine","local","d"), u)
        z, info = r.rank(x,dict.fromkeys(r.BASE,u))
        self.assertEqual(info["gate"],0.)
        self.assertTrue(all(np.array_equal(t,u) for t in z.values()))
        self.assertEqual(paired([2,1],[3,2],np.array([[1,1],[0,2]]))["mean"],.6)


if __name__ == "__main__":
    unittest.main()
