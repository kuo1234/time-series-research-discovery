import unittest
from copy import deepcopy
from verify11 import read, check


class TestPublicTables(unittest.TestCase):
    def test_reject_changed_costs_and_gross_losses(self):
        p = read('summary.json')['panels']['U350']
        check(p)
        for table,arm,key in [('alarms','Xstrict','hit_boxes'),('alarms','Xpoints','lost_long'),
                              ('alarms','Y_U2','points'),('alarms','F_U2','normal'),
                              ('reviews','gate','D_lost_total'),('reviews','fill','lost_short'),
                              ('reviews','funnel','stage_pool')]:
            q = deepcopy(p)
            q[table][arm][key] += 1
            with self.subTest(arm=arm,key=key), self.assertRaises(AssertionError):
                check(q)
