import unittest
import numpy as np
from visibility14 import classify, close_pairs, interiors


class Visibility(unittest.TestCase):
    def test_first_exclusion(self):
        y = np.ones(160, bool)
        lock = np.zeros_like(y)
        lock[75] = True
        stage = classify(y, [[35,125,10,89,49]], lock)
        self.assertEqual(np.bincount(stage[30:-30]).tolist(),[10,20,21,49])
        self.assertEqual(interiors(y,stage)[0].tolist(),[3])
        self.assertEqual(interiors(y,stage)[1].tolist(),[10,20,21,49])

    def test_shared_pairs(self):
        y = np.zeros(122, bool)
        y[[0,2,5,40,41,55,60,62,66]] = True
        x = close_pairs(y,[61,0],[0,5,55,62],[0,2,5,66])
        self.assertEqual(x['1']['pairs'],1)
        self.assertEqual(x['1']['both_gain'],1)
        self.assertEqual(x['2_5']['pairs'],3)
        self.assertEqual(x['2_5']['one_lost'],1)
        self.assertEqual(x['2_5']['both_gain'],1)
        self.assertEqual(x['6_60']['pairs'],0)

    def test_one_point_interior(self):
        y = np.r_[np.ones(61,bool),False,True,False,np.ones(60,bool)]
        stage = np.zeros(len(y),int)
        stage[30]=1
        a,b = interiors(y,stage)
        self.assertEqual(a.tolist(),[1])
        self.assertEqual(b.tolist(),[0,1,0,0])
