import unittest
import numpy as np
from more import marks, supplement


class MoreTest(unittest.TestCase):
    def test_marks(self):
        v = np.zeros(61)
        v[[2,3,26,59]] = [7,6,5,4]
        pts = marks(v)
        self.assertEqual(pts[:3],[2,26,59])
        self.assertEqual(len(pts),10)
        self.assertTrue(min(np.diff(sorted(pts)))>=3)

    def test_lock(self):
        x = {k:np.zeros(1500) for k in ('ink','local','fine')}
        m = [[i*61,i*61+30] for i in range(10)]
        g = [[1,31],[740,770],[900,930]]
        for v in x.values():
            v[[750,760,771]] = 3
        out = supplement(x,dict(m2=m,group=g,context=g))
        self.assertEqual(out['group'],m[:5]+g[1:])
        self.assertEqual(out['strict'],m[:5]+g[1:2])
