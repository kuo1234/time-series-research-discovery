import unittest
from decide import decode, gate, external, choose


class Checks(unittest.TestCase):
    def test_restore(self):
        self.assertEqual(decode(('Q12','12Q'),('A','C')), 'D')
        self.assertEqual(decode(('Q12','12Q'),('A','A')), '?')
        self.assertEqual(decode(('Q12','12Q'),('SAME','SAME')), 'S')

    def test_reference(self):
        self.assertIn('ONE',gate(True, 60, 0, [4,59]))
        self.assertNotIn('BOTH',gate(True, 60, 0, [4,59]))
        self.assertNotIn('ONE',gate(True, 60, 0, [5,59]))
        self.assertNotIn('ONE',gate(False, 60, 0, [0,0]))
        self.assertIn('OFFSET',gate(True, 60, 0, [30,59]))

    def test_outside(self):
        self.assertTrue(external(60,120,[(0,60,10),(120,133,126)]))
        self.assertFalse(external(60,120,[(119,133,126)]))

    def test_tie_and_abstain(self):
        a=[dict(raw=1,h=2,l=60,tags=['POS']),dict(raw=1,h=1,l=0,tags=['POS'])]
        self.assertEqual(choose(a,'POS'),[1])
        self.assertEqual(choose(a,'AGREE'),[])
        self.assertEqual(choose(a,'SMOOTH'),[0])
        self.assertEqual(choose([],'RAW'),[])


if __name__=='__main__':
    unittest.main()
