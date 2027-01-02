import unittest
import numpy as np
from stats10 import edges, paired


class StatsTest(unittest.TestCase):
    def test_fragment_and_straddle(self):
        y = np.array([1,1,1,0,1,0,0,0,0,1], bool)
        alert = np.array([1,0,1,1,1,0,0,1,0,0], bool)
        self.assertEqual(edges(y, alert), [3,1,1,2,1,1])

    def test_cluster_weighting(self):
        rows = []
        for i, (src, val) in enumerate(zip('aab', [1.,1.,0.])):
            a = [[int(val),1-int(val),1-int(val)] * 2] * 3
            b = [[0,1,1] * 2] * 3
            rows.append(dict(source=src, rank=dict(R0={'AP':0.}, R1={'AP':val}),
                             events=dict(R0=b, R1=a)))
        r = paired(rows)['R1']
        self.assertAlmostEqual(r['AP']['mean'], 2/3)
        self.assertAlmostEqual(r['author_fixed']['mean'], .5)
        self.assertEqual(r['AP']['R0']['loo'], [0.,1.])
        self.assertEqual(r['AP']['R0']['ci'], [0.,1.])


if __name__ == '__main__':
    unittest.main()
