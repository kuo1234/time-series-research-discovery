import unittest
import numpy as np
from rank13 import predict,eligible,local_reorder,runs
NAMES='d w2 c c2 deep fine local'.split()


class Test(unittest.TestCase):
    def test_flat(self):
        for n in (1,60,61,12000):
            x={k:np.ones(n) for k in NAMES}
            a,b=predict(x)
            self.assertEqual(b['eligible'],0)
            self.assertFalse(b['file90'])
            self.assertTrue(all(np.array_equal(y,x['d']) for y in a.values()))

    def test_valley(self):
        z=np.r_[np.ones(60),np.zeros(1),np.ones(61),np.zeros(4),np.ones(92)]
        self.assertEqual(runs(eligible(z)).tolist(),[[61,122],[126,218]])

    def test_identity(self):
        rng=np.random.default_rng(13)
        x={k:rng.standard_normal(12000) for k in NAMES}
        for k in ('deep','c','c2'):
            x[k][2000:3200]+=20
        for k in ('fine','local'):
            x[k][2450]+=40
        for y in x.values():
            y.flags.writeable=False
        a,b=predict(x)
        self.assertGreater(b['changed'],0)
        self.assertEqual(a['W2'][2450],a['PERM'][2450])
        self.assertTrue(np.array_equal(np.sort(a['PERM']),np.sort(x['w2'])))
        self.assertTrue(np.array_equal(a['PERM'],predict(x)[0]['PERM']))

    def test_no_bridge(self):
        r=np.random.default_rng(38).normal(size=3000)
        use=np.zeros(len(r),bool)
        use[:1300]=use[1304:]=True
        lock=np.zeros(len(r),bool)
        a=local_reorder(r,use,lock)
        r[1304:]+=200.
        b=local_reorder(r,use,lock)
        for x,y in zip(a,b):
            self.assertTrue(np.array_equal(x[:1304],y[:1304]))

    def test_bad(self):
        with self.assertRaises(ValueError):
            predict({k:np.array([np.nan]) for k in NAMES})


if __name__=="__main__":
    unittest.main()
