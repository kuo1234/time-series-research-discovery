import unittest
import numpy as np
from generator import pairs
class WaveformContract(unittest.TestCase):
    def test_shared_base_locality_amplitude(self):
        base,variants=pairs(9901)
        self.assertEqual(base.shape,(240,))
        for width,x in variants.items():
            delta=x-base
            self.assertEqual(np.count_nonzero(delta),width)
            self.assertAlmostEqual(float(delta.max()),.5)
            self.assertTrue(np.all(delta>=0))
            self.assertLessEqual(float(abs(x).max()),2.)
    def test_repeat_and_independent_phase(self):
        a,_=pairs(9901); b,_=pairs(9901); c,_=pairs(9902)
        np.testing.assert_array_equal(a,b)
        self.assertFalse(np.array_equal(a,c))
