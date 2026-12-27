import unittest
import numpy as np
from events import first
from extra12 import pinpoint


class MarkTest(unittest.TestCase):
    def test_shared_and_duplicate(self):
        y = np.zeros(280,int)
        y[[62,69,71]] = 1
        y[115:185] = 1
        c = first(y,[[1,10]],[0,1])
        r = pinpoint(c,[[61,70],[122,140]],[[1,8,54],[1,5,9]],3,'ink')
        self.assertEqual((r['single'],r['long'],r['hits'],r['normal']),(2,1,6,0))
        self.assertEqual((r['multi_single'],r['total']),(1,3))

    def test_previously_seen(self):
        y = np.zeros(200,int)
        y[60:93] = 1
        c = first(y,[[0,8]],[0,1])
        r = pinpoint(c,[[61,70]],[[0]],1,'uniform')
        self.assertEqual((r['hits'],r['total'],r['normal']),(1,0,0))
