import unittest
from reconcile15 import compare


class Reconcile(unittest.TestCase):
    def test_audit_each_event_column(self):
        base = dict(normal=129, points=240, empty=1, boxes=5, lost=2, gain=1, peak_lost=1, peak_gain=3)
        measured = dict(normal=129, points=240, empty=1, boxes=5,
                        lost_long=2, gain_long=1, lost_peak_long=1, gain_peak_long=3)
        compare(base,measured)
        for k in base:
            with self.assertRaises(ValueError):
                compare({**base,k:base[k]+1},measured)
