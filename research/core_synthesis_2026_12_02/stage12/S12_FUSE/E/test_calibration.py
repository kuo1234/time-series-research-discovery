import unittest
import numpy as np
from calibration import calibrate, combine


class Calibration(unittest.TestCase):
    def test_unavailable_preserves_scores_selection_and_p99(self):
        base = np.r_[np.linspace(-1, 1, 234), np.zeros(240), np.ones(60)]
        for value in (.04872505881776127, .04139247823882137, np.nan):
            s = np.r_[np.full(234, value), np.full(60, 99.), np.zeros(240)]
            other, info = calibrate(s, 234)
            self.assertIsNone(info['scale'])
            self.assertEqual(info['reason'], 'empty' if np.isnan(value) else 'constant')
            for _, z in combine(base, other):
                np.testing.assert_array_equal(z, base)
                self.assertEqual(np.quantile(z[:234], .99), np.quantile(base[:234], .99))
                self.assertGreater(z[-240:].mean(), z[234:474].mean())
            unit, meta = calibrate(s, 234, 'C_unit')
            if np.isfinite(value):
                self.assertEqual(meta['scale'], 1.)
                self.assertEqual(unit[234], 99.-value)
            else:
                self.assertTrue(np.isnan(unit).all())

    def test_outlier(self):
        s = np.r_[np.ones(99), 11., 3.]
        z, info = calibrate(s, 100)
        self.assertEqual(info['reason'], 'std')
        self.assertEqual(z[-1], 2 / s[:100].std())

    def test_relative_tolerance(self):
        for v in (1e-10, 1e10):
            s = np.array([v, v, np.nextafter(v, np.inf), np.nextafter(v, np.inf)])
            self.assertEqual(calibrate(s, 4)[1]['reason'], 'near_zero')
            self.assertEqual(calibrate(np.array([v, 2*v]), 2)[1]['reason'], 'iqr')


if __name__ == '__main__':
    unittest.main()
