import unittest
import numpy as np
from reserve11 import reserve


class ReserveTest(unittest.TestCase):
    def test_gap_and_lock(self):
        y = np.zeros(1000)
        y[100:161] = 4
        y[166:227] = 3
        y[500] = 12
        x = dict(c=y,c2=y,deep=y)
        old = dict(S6=[130],L6=[])
        pool = [dict(center=196,area=2.)]
        self.assertEqual(reserve(x,old,pool,[])['neighbor'],[196,130])
        y[161:166] = 3
        self.assertEqual(reserve(x,old,pool,[])['neighbor'],[130])
        self.assertEqual(reserve(x,old,pool,[])['fill'],[196,130])
        old['L6'] = [340]
        self.assertTrue(all(v == [340,130] for v in reserve(x,old,pool,[]).values()))
