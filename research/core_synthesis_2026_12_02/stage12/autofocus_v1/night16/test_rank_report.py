import unittest
import numpy as np
from movement import compare
from report_rank import inference


class RankReport(unittest.TestCase):
    def test_pair(self):
        v = np.array([.2,.3,-.25,.4])
        result = inference(v,["A","A","B","C"],1)
        self.assertAlmostEqual(result["delta"],.1625)
        self.assertAlmostEqual(result["trim"],-.25)
        self.assertAlmostEqual(result["drop_file"],.25/3)
        self.assertEqual(result["wins"],3)

    def test_displaced(self):
        a = np.array([1.,0.,.9,0.])
        b = np.array([1.,2.,.9,0.])
        ids = np.array([1,0,2,0])
        row = compare(ids>0,ids,(ids>0)*4,ids*0,a,b,2,b,a)
        self.assertEqual([row[k] for k in ("lost","enter","unchanged_peak","gain")],[1,1,1,0])
