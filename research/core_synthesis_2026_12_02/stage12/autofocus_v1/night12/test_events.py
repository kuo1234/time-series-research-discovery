import unittest
import numpy as np
from events import evaluate, first, oracle


class SharedEvents(unittest.TestCase):
    def test_oracle_against_enumeration(self):
        rng = np.random.default_rng(12)
        for _ in range(100):
            y = rng.random(260)<.08
            boxes = [[2,12],[int(rng.integers(62,210)),211]]
            c = first(y,boxes,[0,7])
            legal = np.where(c['legal'])[0]
            ids = c['ids']
            exact = [{i for i in ids[l:l+61] if c['size'][i]==1 and i not in c['seen']} for l in legal]
            best = max(map(len,exact),default=0)
            for j,l in enumerate(legal):
                for k in np.flatnonzero(legal >= l+61):
                    best = max(best,len(exact[j]|exact[k]))
            self.assertEqual(oracle(c,2),best)

    def test_many_in_one_and_spanning(self):
        y = np.zeros(380,int)
        y[[0,72,78,80,112,279]] = 1
        y[118:210] = 1
        y[265:271] = 1
        c = first(y,[[0,60],[270,275]],[0,0])
        windows = [[61,72],[122,135],[275,279]]
        r = evaluate(c,windows,windows[1:])
        self.assertEqual((r['new_short'],r['new_single'],r['new_long']),(5,5,1))
        self.assertEqual((r['gain_single'],r['lost_single'],r['gain_long']),(4,0,0))
        self.assertEqual((r['multi_single'],r['multi'],r['repeat']),(1,1,1))
        self.assertEqual((r['anchor_single'],r['anchor_long']),(2,1))
        self.assertEqual((r['hit'],r['empty'],r['normal']),(3,0,183-5-65))
        self.assertEqual(oracle(c,1),4)
        self.assertEqual(oracle(c,2),5)
        self.assertEqual(oracle(c,0),0)

    def test_touched_excluded_and_non_overlap(self):
        y = np.zeros(205,int)
        y[60:80] = 1
        c = first(y,[[0,15]],[0,2])
        r = evaluate(c,[[61,70]],[])
        self.assertEqual((r['hit'],r['new_total'],r['empty']),(1,0,0))
        self.assertEqual(evaluate(c,[],[])['sent'],0)
        for windows in ([[60,63]],[[61,64],[121,135]],[[61,122]],[[150,160]]):
            with self.assertRaises(ValueError):
                evaluate(c,windows,[])
