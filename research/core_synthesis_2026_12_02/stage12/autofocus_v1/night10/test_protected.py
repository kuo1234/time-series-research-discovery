import unittest
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protected import predict, evidence


def case(n=300, seed=10):
    rng = np.random.default_rng(seed)
    return {k: rng.normal(size=n) for k in 'd w2 c c2 deep fine local ink'.split()}


class Tests(unittest.TestCase):
    def test_c3_equal(self):
        sys.path.append(str(Path(__file__).resolve().parents[1] / 'night09'))
        from ranking import predict as prior
        for n in (1, 60, 61, 300):
            x = case(n)
            x['c2'] = x['c']
            x['local'][:] = 0
            a = predict(x)
            self.assertEqual(set(a), {f'R{i}' for i in range(8)})
            np.testing.assert_array_equal(a['R2'], prior(dict(x, boxes=np.empty((0, 2), int)))['C3'])
            np.testing.assert_array_equal(a['R0'], x['d'])
            np.testing.assert_array_equal(a['R1'], x['w2'])
            np.testing.assert_array_equal(a['R3'], np.maximum(a['R4'], a['R5']))

    def test_no_vote_and_no_veto(self):
        x = case()
        for k in x:
            if k not in ('d', 'w2'):
                x[k].fill(0)
        for y in list(predict(x).values())[3:]:
            np.testing.assert_array_equal(y, x['w2'])
        for k in ('c', 'c2', 'deep'):
            x[k][100:161] = 1
        a = predict(x)['R6']
        self.assertTrue(np.all(a[100:161] > x['w2'][100:161]))
        for k in ('fine', 'local', 'ink'):
            x[k][130] = 1
        self.assertTrue(np.all(predict(x)['R6'] >= a))

    def test_order_and_contamination(self):
        x = case(1200)
        for k in ('c', 'c2', 'deep'):
            x[k][200:920] += 12
        _, _, l6, l7, _ = evidence(x)
        self.assertGreater(l7.sum(), l6.sum())
        a = predict(x)
        predict(case(17))
        for k, v in predict(x).items():
            np.testing.assert_array_equal(v, a[k])
        with self.assertRaises(ValueError):
            predict(dict(x, source='tag'))
        x['ink'][0] = np.nan
        with self.assertRaises(ValueError):
            predict(x)


if __name__ == '__main__':
    unittest.main()
