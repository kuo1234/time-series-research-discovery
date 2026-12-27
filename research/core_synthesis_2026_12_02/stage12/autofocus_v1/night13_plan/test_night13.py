"""Synthetic fixtures only. Run on the lab host before opening any labels."""
import json
import unittest
import numpy as np
from branches13 import predict, top, MAPS
from judge13 import paired, event_table, reviews, native, reads, source_ci
import cf13


def fake():
    n = 3200
    rng = np.random.default_rng(13)
    x = {k:rng.random(n) for k in MAPS+['R6','R7']}
    for k in ['c','c2','deep']:
        x[k][450:750] += 10
    for k in ['ink','fine','local']:
        x[k][[211,213,532]] = 20
    x['boxes'] = np.array([[450,750]])
    return x


class TestCPU(unittest.TestCase):
    def test_protected(self):
        x = fake()
        x['y'] = np.zeros(3200)
        with self.assertRaises(ValueError):
            predict(x)
        del x['y']
        for a in x.values():
            a.setflags(write=False)
        out,meta = predict(x)
        json.dumps(meta,allow_nan=False)
        self.assertTrue(np.array_equal(x['d'],out['M2']))
        self.assertTrue(np.array_equal(x['w2'],out['W2']))
        self.assertTrue(np.allclose(out['C_JOINT']-out['C_LONG'],out['C_SHORT']-out['PERM']))
        self.assertTrue(np.all(out['C_LONG']>=out['PERM']))
        for name in ['PERM','PLACEBO','SHUFFLE']:
            np.testing.assert_array_equal(np.sort(out[name]),np.sort(x['w2']))
        y = dict(x,ink=np.zeros_like(x['ink']))
        clean,_ = predict(y)
        np.testing.assert_array_equal(clean['C_FONLY'],out['C_FONLY'])
        self.assertIn(211,meta['targets']['short'])
        self.assertIn(213,meta['targets']['short'])
        for w in meta['review']['windows'].values():
            self.assertEqual(len(w['starts']),5)
            for name,v in w['marks'].items():
                if name=='reject' or name.startswith('budget_'):
                    self.assertEqual(len(v),len(w['marks']['reject']))
                else:
                    self.assertEqual(len(v),25)
                self.assertEqual(len(set(v)),len(v))

    def test_gaps(self):
        x = np.array([0.,3.,0.,3.,0.])
        self.assertEqual(top(x,x>0,2,2),[1,3])
        self.assertEqual(top(x,x>0,2,3),[1])
        self.assertEqual(top(x,x>0,0),[])

    def test_long_loss_despite_net_zero(self):
        y = np.zeros(240,bool)
        y[0:61] = y[76:137] = True
        y[[201,203]] = True
        a = event_table(y,np.arange(len(y))<15,[4])
        b = event_table(y,np.arange(len(y))>=120,[201,203])
        rows = paired(a,b)
        self.assertEqual(rows['long']['covered'],dict(hit=1,gain=1,lost=1))
        self.assertEqual(rows['single']['exact']['gain'],2)

    def test_inside_outside(self):
        y = np.zeros(140,int)
        y[[1,3,100]] = 1
        review = dict(first=[0,1],direct={},windows={},joint=dict(all_s=[1,3,100]))
        r = reviews(y,np.arange(len(y))<8,review,[1])['joint']['all_s']
        self.assertEqual((r['single'],r['inside']['single'],r['outside']['single']),(2,1,1))
        self.assertEqual(r['repeated_center'],1)

    def test_fixed_budget_and_native(self):
        curves = dict(M2=np.arange(300.), S=np.ones(300))
        m,_ = reads(curves,'Bi',equal=True)
        self.assertEqual(m['M2'].sum(),m['S'].sum())
        def stub(y,z,w,kind,k):
            self.assertEqual((w,kind,k),(3,'opt',250))
            self.assertFalse(z.any())
            return [None,.2]
        self.assertEqual(native(m['M2'],curves['S'],3,stub),.2)
        ci = source_ci(['a','b','b'],[1.,0.,0.])
        self.assertAlmostEqual(ci['delta'],1/3)
        self.assertAlmostEqual(ci['equal_source'],.5)


class TestCF(unittest.TestCase):
    def test_views(self):
        self.assertEqual([cf13.column(i,60) for i in (0,59)],[0,14])
        im = np.zeros((4,240,240),np.float32)
        self.assertEqual(cf13.donors(im,[0,60,120,180],0,2,60,[[60,70]]),[2,3])
        self.assertEqual(cf13.donors(im,[0,60,120,180],0,2,60,[[60,121]]),[])
        pair = dict(passed=np.array([[True,False,True],[True,True,True]]))
        self.assertTrue(cf13.accept(pair,'short'))
        self.assertFalse(cf13.accept(pair,'long'))

    def test_veto(self):
        curves = dict(PERM=np.zeros(5),C_SHORT=np.array([1,0,1,0,0]),C_LONG=np.ones(5))
        z = cf13.apply(curves,dict(short=[0,2],long=[4]),[True,False],[True],[[3,5]])
        np.testing.assert_array_equal(z,[1,0,0,1,1])

    def test_self_paste(self):
        try:
            import torch
        except ImportError:
            self.skipTest('torch required for CF only')
        t = torch.zeros((1,240,240))
        def encode(a):
            return [torch.ones((len(a),15,15,896))]*3
        result = cf13.paired(t,t,0,encode)
        self.assertFalse(result['passed'].any())
        self.assertFalse(result['net'].any())


if __name__=='__main__':
    unittest.main()
