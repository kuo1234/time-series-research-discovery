import unittest
import numpy as np
from local import repair, extra, mask


class LocalTest(unittest.TestCase):
    def test_local_only(self):
        d = np.tile([-1., 0., 1., 3., 1.], 30)
        target = d.copy()
        target[11] = 3
        target[111] = .05
        a, step = repair(d, target)
        self.assertEqual(step, 1)
        self.assertEqual(a[11], d[11])
        self.assertEqual(a[111], target[111])
        np.testing.assert_array_equal(mask(a), mask(d))

    def test_same_and_random(self):
        rng = np.random.default_rng(1)
        for n in (1, 250, 2048, 10001):
            x = {f'R{i}': rng.normal(size=n) for i in range(8)}
            d = x['R0']
            self.assertEqual(repair(d, d)[1], 0)
            out, steps = extra(x)
            for k in range(3, 8):
                np.testing.assert_array_equal(mask(out[f'U{k}']), mask(d))
                self.assertIn(steps[f'U{k}'], range(11))


if __name__ == '__main__':
    unittest.main()
