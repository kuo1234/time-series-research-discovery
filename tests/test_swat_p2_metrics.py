import unittest
from tools.swat_p2_metrics import ranking,frozen_stops


class MetricTests(unittest.TestCase):
    def test_frozen_stop_boundaries(self):
        def metric(x):return {'AUROC':x,'AP':x}
        d={a:{'joint_gain_event_ids':[1,2],'joint_loss_event_ids':[3]} for a in ['I-full','ARX']}
        self.assertEqual(frozen_stops(metric(.8),metric(.75),metric(.7),d,10,8,100,100,1),(False,True,True,False))
        # A representable exact .05 difference is not >.05.
        self.assertFalse(frozen_stops(metric(.05),metric(0),metric(0),d,10,8,100,100,9)[0])
        self.assertTrue(frozen_stops(metric(.06),metric(0),metric(0),d,10,8,100,100,9)[0])
        d['I-full']['joint_loss_event_ids']=[3,4,5]
        self.assertTrue(frozen_stops(metric(.8),metric(.8),metric(.7),d,10,8,100,100,1)[0])
        d['I-full']['joint_loss_event_ids']=[3,4]
        self.assertFalse(frozen_stops(metric(.8),metric(.8),metric(.7),d,10,8,100,100,1)[1])
        self.assertFalse(frozen_stops(metric(.8),metric(.8),metric(.7),d,10,8.01,100,100,1)[2])
        self.assertTrue(frozen_stops(metric(.8),metric(.8),metric(.8),d,10,8,100,100,1)[3])
    def test_ties_grouped(self):
        r=ranking([1,0],[1,1]);self.assertEqual(r['AUROC'],.5);self.assertEqual(r['AP'],.5)
    def test_perfect_and_reverse(self):
        self.assertEqual(ranking([1,0],[2,1])['AUROC'],1)
        self.assertEqual(ranking([1,0],[0,1])['AUROC'],0)

if __name__=='__main__':unittest.main()
