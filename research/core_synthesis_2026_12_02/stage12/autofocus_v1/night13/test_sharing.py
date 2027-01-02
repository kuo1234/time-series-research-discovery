import unittest
from sharing13 import summarize, exchanges
import numpy as np


class Sharing(unittest.TestCase):
    def test_shared_success(self):
        r = summarize([0,61,139],[1,3,6,120],[1,3,120])
        self.assertEqual((r['exact'],r['windows_hit'],r['extra_exact']),(3,2,1))
        self.assertEqual((r['multi'],r['multi_exact'],r['full_dense']),(1,2,0))
        self.assertEqual(r['visible'],4)

    def test_repeat(self):
        with self.assertRaises(ValueError):
            summarize([0,60],[60],[60])

    def test_tie_exchange(self):
        a = np.array([2.,2.,1.,0.])
        b = np.array([1.,2.,2.,0.])
        z = exchanges(a,b,np.array([1,2,3,4]),1)
        self.assertEqual(z['entered_edge'],1)
        self.assertEqual(z['left_gap'],1)
        self.assertEqual(z['tie_boundary'],1)
