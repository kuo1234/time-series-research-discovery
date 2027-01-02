import unittest
import numpy as np
from attrition14 import audit


class Attrition(unittest.TestCase):
    def test_spacing_and_exhaustion(self):
        ink = np.zeros(123)
        ink[[1,3,5,9,13,17]] = 1
        out = audit(ink, {3,5,19,100}, [0], [1,5,9,13,17])
        self.assertEqual((out['hidden'],out['selected'],out['blocked'],out['exhausted']),
                         (1,1,1,1))
        self.assertEqual(out['blocked_normal'],1)
        self.assertEqual(out['blocked_single'],0)

    def test_drift(self):
        with self.assertRaises(AssertionError):
            audit(np.zeros(61), {3}, [0], [0,4,6,9,12])
