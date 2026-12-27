import unittest
import numpy as np
from rank11 import new_curves, decisions, peaks, top, ranges


class TestRank(unittest.TestCase):
    def test_stable(self):
        b = np.array([3.,1.,2.,3.,1.,1.])
        for n in range(len(b)+1):
            m = top(b,n)
            self.assertEqual(m.sum(),n)
            self.assertEqual(set(np.where(m)[0]),set(np.argsort(-b,kind='stable')[:n]))
        np.testing.assert_array_equal(peaks(b,b>0), [0])

    def test_budget(self):
        rng = np.random.default_rng(42)
        for n in (1,100,4096):
            c = {a:rng.normal(size=n) for a in ('M2','R1','U2')}
            c['R6'] = c['R1'] + rng.random(n)
            c['R7'] = c['R1'] + rng.random(n)
            z = new_curves(c)
            self.assertEqual(set(z), {'N1','N2','N3'})
            self.assertTrue(np.all(z['N1'] >= c['R1']))
            self.assertTrue(np.all(z['N1'] <= c['R7']))
            masks, points = decisions(dict(c,**z))
            for a,m in masks.items():
                r = ranges(m)
                self.assertEqual(len(points[a]),len(r))
                if a.startswith(('P_','Y')):
                    self.assertEqual(m.sum(),masks['M2'].sum())
                if a.startswith('Y'):
                    self.assertEqual(len(r),len(ranges(masks['M2'])))

    def test_no_change(self):
        v = np.zeros(10)
        c = {a:v for a in ('M2','R1','R6','R7','U2')}
        for q in new_curves(c).values():
            np.testing.assert_array_equal(q,v)
        self.assertTrue(all(not a.any() for a in decisions(c)[0].values()))


if __name__ == '__main__':
    unittest.main()
