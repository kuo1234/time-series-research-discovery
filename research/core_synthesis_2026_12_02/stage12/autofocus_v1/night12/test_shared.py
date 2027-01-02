import unittest
import numpy as np
from shared import predict, outside, context, shared_score


def maps(n):
    return {k:np.zeros(n) for k in ('d','w2','fine','local','ink')}


class SharedTest(unittest.TestCase):
    def test_cluster(self):
        x = maps(610)
        for a in x.values():
            a[[126,145,162,401]] = [7,7,7,10]
        x['d'][2] = 15
        r = predict(x,[[0,15]])
        self.assertEqual(r['first']['peak'],[0,2])
        self.assertEqual(r['arms']['single'][0][1],401)
        l,p = r['arms']['group'][0]
        self.assertTrue(l <= 126 and 162 < l+61 and l <= p < l+61)
        self.assertGreaterEqual(r['gate'],1)

    def test_context_and_gaps(self):
        a = np.zeros(2000)
        a[233] = 9
        self.assertTrue(context(a)[233] > context(a)[70])
        for n,want in [(60,0),(61,1),(122,1),(182,1),(183,2)]:
            legal,cap = outside(n,[],None)
            self.assertEqual(len(legal),max(n-60,0))
            self.assertEqual(cap,want)
        self.assertEqual(outside(200,[[60,140]],None)[1],0)
        mass,_ = shared_score(a)
        self.assertEqual(np.count_nonzero(mass),61)

    def test_no_overlap_or_companions(self):
        for n in (61,182,601,2000,10001):
            x = maps(n)
            for j,v in enumerate(x.values()):
                v[:] = np.random.default_rng(j).normal(size=n)
                v.flags.writeable = False
            boxes = [[10,19],[n-21,n-1]]
            r = predict(x,boxes)
            predict(maps(400),[[0,1]])
            self.assertEqual(r,predict(x,boxes))
            for windows in r['arms'].values():
                self.assertEqual(len(windows),r['limit'])
                taken = np.zeros(n,bool)
                for i,j in boxes:
                    taken[i:j] = True
                i = r['first']['peak'][0]
                taken[i:i+61] = True
                for l,p in windows:
                    self.assertTrue(l <= p < l+61 <= n)
                    self.assertFalse(taken[l:l+61].any())
                    taken[l:l+61] = True

    def test_refuse(self):
        x = maps(500)
        self.assertEqual(predict(x,[[0,10]])['gate'],0)
        with self.assertRaises(ValueError):
            predict(dict(x,y=x['d']),[[0,10]])
