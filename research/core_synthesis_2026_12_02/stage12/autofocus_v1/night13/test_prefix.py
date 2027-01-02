import unittest
import numpy as np
from prefix13 import prefix, independent
from branches13 import predict
from marks13 import select


class Prefix(unittest.TestCase):
    def test_against_generated(self):
        for seed in range(4):
            rng = np.random.default_rng(seed)
            x = {k:rng.normal(size=1400) for k in 'd w2 c c2 deep fine local ink R6 R7'.split()}
            x['boxes'] = np.array([[50,100]])
            curves,m = predict(x)
            p = prefix(x,m)
            plans,_ = select(x,m)
            for (k,t),v in plans.items():
                self.assertEqual(p[f'{t}_{k}'],v)
            for arm,points in independent(x,m).items():
                self.assertEqual(len(points),m['diag'][arm+'_sites'])
                self.assertEqual(sorted(points),np.flatnonzero(curves[arm]!=curves['C_LONG']).tolist())
