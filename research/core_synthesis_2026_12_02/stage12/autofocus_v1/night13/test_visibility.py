import unittest
import numpy as np
from visibility import examples


class Visibility(unittest.TestCase):
    def test_identical_target_different_recurrence(self):
        data = list(examples())
        self.assertEqual(len(data),30)
        self.assertEqual({p%60*15//59 for p,_,_ in data},set(range(15)))
        for p,solo,periodic in data:
            left = p//60*60
            np.testing.assert_array_equal(solo[left:left+60],periodic[left:left+60])
            self.assertGreater(np.count_nonzero(solo!=periodic),5)
            self.assertTrue(np.all((periodic>=0)&(periodic<=1)))
