import unittest
import numpy as np
from match13 import compare


class Matching(unittest.TestCase):
    def test_shared_quota(self):
        y = np.zeros(240,int)
        y[[1,8,16]] = 1
        y[31:116] = 1
        counts = compare(y,{'C_FONLY':[1,16,4,55,60],'C_IONLY':[1,8,31],'C_JOINT':[1,4,6,7]})
        a = counts['common','C_FONLY']
        self.assertEqual((a['sent'],a['single'],a['normal'],a['lost_single']),(3,2,1,0))
        self.assertEqual(counts['own','C_FONLY']['long'],1)
        self.assertEqual(counts['own','C_FONLY']['duplicates'],1)
        self.assertEqual(counts['common','C_IONLY']['gain_long'],1)
