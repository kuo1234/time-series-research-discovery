import unittest
import numpy as np
from guard import guard, variants, mask


class TestGuard(unittest.TestCase):
    def test_ties_and_full_fallback(self):
        a = np.zeros(25)
        b = a.copy()
        b[5] = 1
        self.assertEqual(guard(a, a)[1], 1)
        self.assertEqual(guard(a, b)[1], 0)

    def test_same_masks(self):
        rng = np.random.default_rng(108)
        for n in (1, 100, 1001, 10000):
            src = {k: rng.normal(size=n) for k in ('R0', 'R1', 'R3', 'R6')}
            curves, weights = variants(src)
            for key in ('S3', 'S4', 'S5', 'S7'):
                np.testing.assert_array_equal(mask(curves[key]), mask(src['R0']))
                self.assertIn(weights[key], [0] + [2.**-i for i in range(9)])


if __name__ == '__main__':
    unittest.main()
