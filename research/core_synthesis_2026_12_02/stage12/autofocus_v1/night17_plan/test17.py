"""Lab-side T0 tests. No data, model or network required."""
import unittest
from itertools import combinations
import numpy as np
from rank17 import contrast, transport, predict, covers, views, NEW
from locate17 import swap, plateau
from attest17 import trace, ceiling
from seal17 import project
from probe17 import residual, fixtures
from post17 import opportunity, rank_audit
from stats17 import summarize, holm3


class T0(unittest.TestCase):
    def test_contrast(self):
        x=np.zeros(500)
        x[200:261]=1
        self.assertEqual(contrast(x,30)[230],1.)
        self.assertEqual(contrast(x,30)[0],0.)
        self.assertFalse(contrast(np.ones(10),1).any())

    def test_transport(self):
        x=np.array([.2,.5,.1,.5])
        lock=np.array([0,1,0,0],bool)
        y=transport(x,-x,lock)
        self.assertEqual(y[1],.5)
        np.testing.assert_array_equal(np.sort(x),np.sort(y))
        np.testing.assert_array_equal(transport(x,x,lock),x)

    def test_guard(self):
        n=142
        old=np.zeros(n,bool)
        old[[0,61,141]]=True
        for i,j in combinations(range(0,n,7),2):
            new=np.zeros(n,bool)
            new[[i,j]]=True
            truth=all(not old[t:t+61].any() or new[t:t+61].any() for t in range(n-60))
            self.assertEqual(covers(old,new),truth)

    def test_all(self):
        for n in (250,2650):
            rng=np.random.default_rng(n)
            maps={k:rng.random(n) for k in ("d","fine","local","c","c2","deep")}
            old=dict(M2=maps["d"],J14=rng.random(n),R_TAPER=rng.random(n))
            result,_=predict(maps,old)
            self.assertEqual(tuple(result),NEW)
            for name in NEW[:-1]:
                np.testing.assert_array_equal(np.sort(result[name]),np.sort(old["J14"]))
            y=np.zeros(n,bool)
            y[:61]=True
            y[90:175]=True
            led=trace(y,old["M2"],result["A17"])
            self.assertTrue(all(r[k]["guard"] for r in led.values() for k in ("contact","smooth","raw")))
            for cap in (False,True):
                self.assertLessEqual(views(result["A17"],cap)[0].sum(),views(old["M2"],cap)[0].sum())
            base=trace(y,old["M2"],old["M2"])
            best=ceiling({"M2":.3,"A17":.4},dict(M2=base,A17=led),["M2","A17"])
            self.assertEqual(best["raw"]["score"],.4)

    def test_nested(self):
        names = ("M2 J14 R_FLOOR R15 R_IN R_OUT R_TAPER R_ALL L8 L30 L60 "
                 "R16 R_NOF R_SHIFT R_PICK R_PICK16 R_SAFE16").split()+list(NEW)
        a=np.arange(125,dtype=float)
        values={k:float(k=="M2") for k in names}
        _,tables=rank_audit(a>60,dict.fromkeys(names,a),values)
        for mode in tables.values():
            for pool in mode.values():
                self.assertTrue(all(r["winner"]=="M2" for r in pool.values()))

    def test_window(self):
        v=np.arange(200,dtype=float)
        v[32]=500
        x=dict(ink=v,fine=v,local=v)
        old=[0,6,15,24,60]
        marks,step=swap(x,[0],old,"dual")
        self.assertTrue({0,60,32}<=set(marks))
        self.assertEqual(len(marks),5)
        self.assertIsNotNone(step)
        self.assertEqual(swap(x,[],[],"dual"),([],None))
        for i in range(140):
            self.assertTrue(not any(i<=t<i+61 for t in old) or any(i<=t<i+61 for t in marks))

    def test_ties(self):
        raw=np.ones((1,4,1,61))
        self.assertEqual(plateau(raw,3,2,"early"),[3,6])
        self.assertEqual(plateau(raw,3,2,"pair"),[3,6])
        raw[0,:,0,20:23]=2
        raw[0,0,0,21]=3
        self.assertEqual(plateau(raw,3,1,"pair"),[24])

    def test_capacity(self):
        class Fake:
            y=np.zeros(61,bool)
            y[[0,14,24,31,60]]=True
            ids=np.cumsum(y)*y
            size=np.bincount(ids)
            seen=set()
            targets=set(np.flatnonzero(y))

            def hit(self,pts):
                return set(self.ids[pts])-{0}
        ref=dict(starts=[0],marks=[0,6,14,24,60])
        self.assertEqual(opportunity(Fake(),ref)["keep_all_from_normal"],1)
        ref["marks"][1]=31
        self.assertEqual(sum(opportunity(Fake(),ref).values()),0)

    def test_probe(self):
        self.assertEqual(len(list(fixtures(17000))),32)
        z=np.random.default_rng(0).normal(size=(48,15,4))
        a=residual(z)
        self.assertEqual(a["match"].shape,(48,15))
        self.assertTrue(np.all(a["leaky"]<=a["match"]+1e-12))
        np.testing.assert_allclose(residual(3*z)["match"],a["match"],atol=1e-12)

    def test_bootstrap(self):
        rows=[dict(group=j,n=j+1,total=float(j)) for j in range(2)]
        self.assertEqual(summarize(rows[:1])["status"],"INSUFFICIENT")
        self.assertAlmostEqual(summarize(rows)["estimate"],1/3)
        v=dict(R17=dict(p=.04),A17=dict(p=.01),C17=dict(p=.04))
        holm3(v)
        self.assertEqual(v["R17"]["holm3"],.08)
        self.assertEqual(v["A17"]["holm3"],.03)

    def test_projection(self):
        np.testing.assert_array_equal(project(241,240,np.ones((2,15))),np.ones(241))


if __name__=="__main__":
    unittest.main()
