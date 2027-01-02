import unittest
from local13 import compare


class Local(unittest.TestCase):
    def test_cross_checks(self):
        v = {'VUS-PR':.68,'AP':.61,'AUC-PR':.61,'Standard-F1':.65}
        q = dict(fast250=.68,AP=.61,standard=.65)
        compare(v,q,.68)
        for k in v:
            with self.assertRaises(AssertionError):
                compare(dict(v,**{k:.4}),q,.68)
        with self.assertRaises(AssertionError):
            compare(v,q,.56)
