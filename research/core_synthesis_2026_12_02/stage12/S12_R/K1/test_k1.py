import itertools
import unittest

import numpy as np

from diagnose import order, peaks, windows, details
from relocate import alternatives, proposals


class K1(unittest.TestCase):
    def test_grid_and_mask(self):
        x = np.arange(550,dtype=float)
        x[78] = np.nan
        st = np.array([37,97,157,217,277])
        self.assertEqual(windows(x,st).tolist(),[-np.inf,216.5,276.5,336.5,396.5])

    def test_exhaustive_ties(self):
        starts = np.arange(6)*60
        s = np.array([4,4,4,3,3,3])
        idx = order(s)
        for forced in (None, 4):
            expected = set()
            for a,b in itertools.product(itertools.permutations(idx[:3]), itertools.permutations(idx[3:])):
                seq = ([] if forced is None else [forced])+list(a+b)
                expected.add(tuple(peaks(starts,s,seq,2)))
            self.assertEqual(expected,set(map(tuple,alternatives(s,idx,2,[forced]))))

    def test_peak_limits(self):
        starts = np.arange(100,401,60)
        x = np.arange(640,dtype=float)
        z = np.zeros_like(x)
        z[[101,638]]=1
        s = np.array([1.,2.,3.,4.,5.,6.])
        self.assertEqual(proposals(x,z,starts,s,order(s),{}),[0,5])
        self.assertEqual(proposals(x*0,z,starts,s,order(s),{}),[None,5])

    def test_other_event_is_not_normal(self):
        starts = np.arange(100,401,60)
        x = np.arange(640,dtype=float)
        ev = np.array([[100,101],[639,640],[640,641]])
        r = {'id':'toy'}
        diag = list(details(r,starts,ev,[x]*4,100))
        self.assertEqual((r['hits'],r['first_rank'],diag[0]['rank']),(1,1,6))
        self.assertEqual((diag[0]['normal_windows'],diag[0]['normal_peaks']),(4,2))
        self.assertIsNone(diag[2]['rank'])


if __name__=='__main__':
    unittest.main()
