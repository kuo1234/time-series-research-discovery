import unittest
import numpy as np
from opening14 import baseline, validate_alias


class Opening(unittest.TestCase):
    def test_distinct_event(self):
        y=np.array([0,1,1,1,0,1,0,0],bool)
        v=baseline(y,[[0,4],[6,8]],[1,2,6])
        self.assertEqual((v['empty'],v['covered_short'],v['d0_short'],v['d0_single']),(1,1,1,0))
        self.assertEqual(v['normal'],3)

    def test_alias(self):
        a={'X':np.array([1.,2.])}
        validate_alias(a,a)
        with self.assertRaises(AssertionError):
            validate_alias(a,{'X':a['X'][::-1]})
        with self.assertRaises(AssertionError):
            validate_alias(a,{'X':a['X'].astype('f')})
