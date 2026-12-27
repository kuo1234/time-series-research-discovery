"""Independent synthetic checks for the published aggregate invariants."""
from copy import deepcopy
import unittest
import numpy as np
from seal11 import predict
from metrics11 import evaluate
from reviews11 import score
from rank11 import ranges, _bi
from scipy.special import ndtri


class TestIntegrity(unittest.TestCase):
    def test_blind_replay_and_geometry(self):
        rng = np.random.default_rng(11)
        def case(n):
            x = {k:rng.normal(size=n) for k in ('d','w2','fine','local','ink','c','c2','deep')}
            x['R6'] = x['w2'] + rng.random(n)
            x['R7'] = x['w2'] + rng.random(n)
            b = _bi(x['d'])
            x['boxes'] = ranges(b > b.mean()+ndtri(.9)*b.std())
            return x
        x = case(2500)
        curves,m = predict(deepcopy(x))
        predict(case(610))
        z,q = predict(deepcopy(x))
        self.assertEqual(m,q)
        for a,v in z.items():
            np.testing.assert_array_equal(v,curves[a])
        masks,centers = {},{}
        for a,(boxes,pts) in m['alarms'].items():
            mask = np.zeros(len(x['d']),bool)
            for i,j in boxes:
                mask[i:j] = True
            masks[a],centers[a] = mask,np.asarray(pts,dtype=int)
        y = rng.random(len(mask)) < .05
        r = evaluate(y,masks,centers)
        self.assertEqual(len(r),24)
        for a in ('Xpoints','Xstrict','Xlong','Xw2','Y_R7','Y_U2','Y_N2'):
            self.assertEqual(r[a]['boxes'],r['M2']['boxes'])
            self.assertEqual(r[a]['points'],r['M2']['points'])
        m['result']['arms'].update(m['bonus'])
        rows = score(y,x['boxes'],[],m['old'],m['result'])
        self.assertEqual(rows['neighbor']['lost_total'],0)
        self.assertEqual(rows['fill']['lost_total'],0)
