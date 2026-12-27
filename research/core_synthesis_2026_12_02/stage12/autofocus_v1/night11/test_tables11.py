import unittest
from tables11 import tiers, totals


class TestTables(unittest.TestCase):
    def test_thresholds(self):
        for lost,net,want in [(0,1,['T0']),(1,9,[]),(1,10,['T1']),(2,20,['T2']),
                              (2,50,['T2','T3']),(6,60,[])]:
            self.assertEqual(tiers(dict(lost_long=lost, gain_short=net+1, lost_short=1)),want)

    def test_long_length(self):
        r = totals([dict(max_lost_long=61,lost_long_points=61),
                    dict(max_lost_long=70,lost_long_points=70)])
        self.assertEqual(r,dict(max_lost_long=70,lost_long_points=131))
