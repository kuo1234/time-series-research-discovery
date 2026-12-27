import unittest
from record14 import check_batch


class Receipt(unittest.TestCase):
    def test_capacity(self):
        row = {'capacity':1,'n':50,'peaks':1,'strict':0}
        v = {'rows':{'a':row,'b':row},'spend':2,'limit':8750,
             'counts':{k:{'a':1,'b':1} for k in ('fixed','n_0','peaks_0','peaks_3','strict_3')}}
        check_batch(v,['a','b'])
        with self.assertRaises(AssertionError):
            check_batch(v,['a','b','b'])
        v['counts']['peaks_3'] = {'a':2,'b':0}
        with self.assertRaises(AssertionError):
            check_batch(v,['a','b'])
