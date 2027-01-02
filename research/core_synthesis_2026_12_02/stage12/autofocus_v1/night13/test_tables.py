import unittest
import numpy as np
from ranktables import paired, classification, stats, partitions


class RankTables(unittest.TestCase):
    def test_source_draws(self):
        c = paired(['a','a','b','c'])
        v = np.array([1.,1.,-1.,0.])
        out = stats(c,v)
        self.assertAlmostEqual(out['mean'],.25)
        self.assertAlmostEqual(out['equal'],0)
        self.assertAlmostEqual(out['loo_min'],-.5)
        self.assertAlmostEqual(out['loo_max'],2/3)
        self.assertAlmostEqual(out['drop_best_file'],0)
        self.assertEqual(out['drop_two_positive'],-.5)
        self.assertEqual(stats(c,np.zeros(4))['hi'],0)

    def test_segments(self):
        y = np.r_[np.zeros(3),np.ones(67),np.zeros(3),np.ones(1),np.zeros(2)]
        kinds = classification(y)
        self.assertEqual(len(kinds),len(y))
        self.assertEqual([int(np.sum(kinds==i)) for i in range(5)],[5,3,60,7,1])

    def test_groups(self):
        rows = [{'group':g,'outside':True,'pilot':False,'n':100,'singles':0}
                for g in ('short','long1_5','long6','mixed')]
        groups = partitions(rows)
        self.assertTrue(np.all(sum(groups[g] for g in ('short','long1_5','long6','mixed'))==1))
