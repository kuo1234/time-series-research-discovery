import unittest
import numpy as np
from stats14 import paired, stats, region_moves, groups, top


class Statistics(unittest.TestCase):
    def test_direction_and_seed(self):
        a = np.array([4.,1.,1.,0.])
        c = paired([3,2,2,4])
        np.testing.assert_array_equal(c[2],paired([3,2,2,4])[2])
        row=stats(c,a)
        self.assertEqual(row['mean'],1.5)
        self.assertAlmostEqual(row['equal'],5/3)
        self.assertEqual(row['drop_two_positive'],0)
        self.assertEqual(row['positive'],2)
        self.assertEqual(row['tie'],1)
        self.assertEqual(row['lo'],0.)

    def test_events_not_points(self):
        y=np.array([0,1,1,0,1,0],bool)
        a=top(np.array([2,2,2,2,0,0]))
        b=top(np.array([2,0,2,0,2,0]))
        rows=region_moves(y,a,b,3)
        self.assertEqual((rows['gain'],rows['lost']),(1,0))
        self.assertEqual((rows['in_short'],rows['out_short']),(1,1))
        self.assertEqual(rows['enter'],1)
        self.assertEqual(region_moves(y,a,b,0)['enter'],0)

    def test_no_single(self):
        row=dict(group='long1_5',outside=True,pilot=False,n=4000,singles=0)
        g=groups([row])
        self.assertTrue(g['zero'][0])
        self.assertFalse(g['substitute'][0])

    def test_core_mask(self):
        from movement14 import mask
        from test14 import fixture
        from curves14 import predict
        x=fixture()
        z,m=predict(x)
        core,band,lock=mask(x,m['smooth'])
        self.assertTrue((~core | (band & ~lock)).all())
        self.assertFalse(core[510])
        self.assertTrue((z['P1_CORE'][~core]==z['LOCAL'][~core]).all())
