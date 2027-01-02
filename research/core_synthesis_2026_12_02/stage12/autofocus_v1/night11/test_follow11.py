import unittest
from follow11 import choose


class TestChoice(unittest.TestCase):
    def test_swap_only(self):
        a = dict(M2=[[[0,3]],[1]],Xstrict=[[[0,3]],[2]],Y_U2=[[[2,5]],[4]])
        self.assertEqual(choose(a),'Y_U2')
        a['Xstrict'][0] = [[4,7]]
        self.assertEqual(choose(a),'Xstrict')
