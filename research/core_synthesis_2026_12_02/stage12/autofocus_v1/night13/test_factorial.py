import unittest
import numpy as np
from factorial import effects, top_loss


class Factorial(unittest.TestCase):
    def test_interaction(self):
        v = {a:np.array([x]) for a,x in [('PERM',.2),('C_LONG',.4),('C_SHORT',.3),('C_JOINT',.6)]}
        self.assertAlmostEqual(effects(v)['interaction'][0],.1)
        self.assertAlmostEqual(effects(v)['joint'][0],.4)

    def test_extremes(self):
        d = top_loss(np.arange(12.)-6)
        self.assertEqual(d['worst_1'],-6)
        self.assertEqual(d['worst_10'],3)
