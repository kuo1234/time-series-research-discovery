import unittest
import numpy as np
from strata13 import geometry, masks


class Strata(unittest.TestCase):
    def test_bounds(self):
        w = np.arange(100.)
        q = geometry(w,w+4,w+3,w+7)
        self.assertAlmostEqual(q['joint_max'],7/99)
        self.assertAlmostEqual(q['upper_tail'],.01)
        with self.assertRaises(AssertionError):
            geometry(w,w+4,w+3,w+9)

    def test_deterministic_quarters(self):
        rr = [dict(n=1000 if i<2 else 3000) for i in range(8)]
        g = masks(rr,[.01,.3,.01,.01,.9,.1,.8,.6])
        self.assertEqual(sum(g['substitute']),2)
        self.assertEqual(sum(g['two_scales']),6)
        self.assertEqual(sum(g['tail_q4']),2)
        np.testing.assert_array_equal(sum(g['tail_q'+str(i)] for i in range(1,5)),np.ones(8))
