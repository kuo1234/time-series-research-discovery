"""Independent synthetic checks for the published aggregate invariants."""
from copy import deepcopy
import unittest
import numpy as np
from seal11 import predict
from metrics11 import evaluate
from reviews11 import score
from rank11 import ranges, _bi
from scipy.special import ndtri
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


class TestIntegrity(unittest.TestCase):
    def test_overlap_graph(self):
        rng = np.random.default_rng(12)
        for _ in range(300):
            n = int(rng.integers(2,350))
            y,m = (rng.random(n) < rng.uniform(.01,.99) for _ in range(2))
            events,boxes = ranges(y),ranges(m)
            r = evaluate(y,{'M2':m},{'M2':boxes[:,0]})['M2']
            matrix = ((events[:,0,None] < boxes[:,1]) & (events[:,1,None] > boxes[:,0]))
            matching = maximum_bipartite_matching(csr_matrix(matrix),perm_type='column')
            self.assertEqual(r['tp11'],np.sum(matching >= 0))
            self.assertEqual(r['hit_boxes'],matrix.any(0).sum())
            self.assertEqual(r['edges'],matrix.sum())
            self.assertEqual(r['missed'],(~matrix.any(1)).sum())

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
