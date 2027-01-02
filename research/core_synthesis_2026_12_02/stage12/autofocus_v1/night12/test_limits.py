import unittest
from limits12 import capacity


class LimitTest(unittest.TestCase):
    def test_close(self):
        self.assertEqual(capacity([2,4,6,8,10],5),(5,3))
        self.assertEqual(capacity([2,4,6,8,10],2),(2,2))
        self.assertEqual(capacity([],5),(0,0))
        self.assertEqual(capacity([0,3,60],5),(3,3))
