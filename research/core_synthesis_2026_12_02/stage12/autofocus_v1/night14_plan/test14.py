"""Lab-side preflight only. Synthetic fixtures, no model or labels from the study."""
import json
import unittest
import numpy as np
from curves14 import (predict, weak, by_window, alarm_views, greedy, merge_orders,
                      vetoes, RANK, old, r)
from batch14 import allocate
from gpu14 import references


def fixture():
    rng = np.random.default_rng(14)
    x = {k:rng.random(3200) for k in old.MAPS+["R6","R7"]}
    for k in ("c","c2","deep"):
        x[k][400:760] += 10
    for k in ("fine","local"):
        x[k].fill(0.)
        x[k][510] = 10.
    x["ink"][[143,145]] = 100.
    x["boxes"] = np.array([[400,760]])
    return x


class Prototype(unittest.TestCase):
    def test_reject_metadata(self):
        with self.assertRaises(ValueError):
            predict(dict(fixture(),y=None))

    def test_replay(self):
        x = fixture()
        for v in x.values():
            v.setflags(write=False)
        z,m = predict(x)
        baseline = old.predict(x)
        cached,meta = predict(x,baseline)
        self.assertEqual(json.loads(json.dumps(m,allow_nan=False)),meta)
        self.assertEqual(tuple(z),RANK)
        self.assertGreater(m["smooth"]["core"],0)
        for arm,v in z.items():
            np.testing.assert_array_equal(v,cached[arm])
        np.testing.assert_array_equal(z["M2"],x["d"])
        self.assertEqual(z["P1_CORE"][510],x["w2"][510])
        band = r.eligible(np.minimum.reduce([r.midrank(x[k]) for k in ("c","c2","deep")]))
        np.testing.assert_array_equal(z["P1_CORE"][~band],x["w2"][~band])
        self.assertIn(143,m["short"]["low_mix"])
        self.assertIn(145,m["short"]["low_mix"])
        for mode in ("Bi","CAP240"):
            a = alarm_views(z,mode)
            np.testing.assert_allclose(a["P0_KEEP"]-a["C_LONG"],z["C_JOINT"]-z["C_LONG"],atol=1e-12)

    def test_isolated_and_near(self):
        ink = np.zeros(100)
        ink[[0,40,42,99]] = 1
        u,v = weak(ink)
        self.assertTrue(np.isfinite(u).all())
        self.assertTrue(v[[40,42]].all())
        self.assertFalse(weak(np.zeros(100))[1].any())
        self.assertEqual(greedy(merge_orders([1,5],[1,3,8]),2,4),[1,5,3,8])

    def test_windows(self):
        v = np.zeros(400)
        v[60:62] = 9
        starts = [61,0,122,183,244]
        for reserve in (0,2,5):
            for gap in (2,3):
                out = by_window(v,starts,gap,reserve)
                self.assertEqual(len(out),25)
                self.assertTrue((np.diff(sorted(out))>=gap).all())
                self.assertTrue(all(sum(l<=p<l+61 for p in out)>=reserve for l in starts))
        with self.assertRaises(ValueError):
            by_window(v,[0,60],3,0)

    def test_budget(self):
        cap = dict(a=10,b=2,c=100)
        w = dict(a=1,b=500,c=1)
        out = allocate(cap,w,23,3)
        self.assertEqual(sum(out.values()),23)
        self.assertEqual(out["b"],2)
        self.assertEqual(out,allocate(dict(reversed(list(cap.items()))),w,23,3))
        self.assertEqual(allocate(cap,w,300),cap)

    def test_veto_protection(self):
        x = np.r_[np.zeros(90),np.ones(4),np.zeros(200),np.ones(61),np.zeros(100)]
        result = vetoes(dict(M2=x,J14=x),x,x,x>0,x>0)
        self.assertFalse(result["P0_VETO"])

    def test_donors(self):
        images = np.zeros((21,240,240),np.float32)
        st = np.arange(21)*60
        images[10,:,32:48] = 1
        images[[2,9,16],:,32:48] = 1
        arms,dc,_ = references(images,st,10,2,60,[])
        for ids in arms.values():
            self.assertNotIn(10,ids)
            self.assertEqual(len(set(ids)),6)
        self.assertTrue(any(dc[j]==0 for j in arms["recall"]))
        self.assertIsNone(references(images,st,10,2,60,[[0,1200]]))


if __name__=="__main__":
    unittest.main()
