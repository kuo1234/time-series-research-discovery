import unittest
import numpy as np
from concordance14 import tally


class Concordance(unittest.TestCase):
    def test_common_files_and_ties(self):
        d = np.array([[1e-12,1,1],[1,-1,1],[-1,-1,-1],[0,0,0],[2,1,2.]]*2)
        strict = tally(d,0.)
        limited = tally(d,1e-9)
        self.assertEqual(strict['all_up'],4)
        self.assertEqual(limited['all_up'],2)
        self.assertEqual(limited['all_down'],2)
        self.assertEqual(limited['no_drop'],6)
        self.assertEqual(strict['up_but_hurt'],2)
        self.assertEqual(limited['vus_positive'],4)
        self.assertAlmostEqual(limited['top_decile'],.2)
        self.assertAlmostEqual(limited['bottom_decile'],-.1)
