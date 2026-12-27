import unittest
import numpy as np
from attrition15 import collisions


class Attribution(unittest.TestCase):
    def test_partition(self):
        old = np.array([1,1,1,1,0,1],bool)
        a = np.array([0,1,0,1,0,0],bool)
        b = np.array([1,0,0,1,0,0],bool)
        both = np.array([0,0,0,0,0,1],bool)
        d = collisions(old,a,b,both)
        self.assertEqual(d["inner_only"],1)
        self.assertEqual(d["outer_only"],1)
        self.assertEqual(d["either"],1)
        self.assertEqual(d["joint_only"],1)
        self.assertEqual(d["rescued"],1)
        self.assertEqual(d["lost"],4)
