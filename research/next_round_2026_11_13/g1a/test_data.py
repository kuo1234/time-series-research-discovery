import unittest
import numpy as np
from data import derangement, sample

class DataContract(unittest.TestCase):
    def test_derangement(self):
        p = derangement(512, np.random.default_rng(3))
        self.assertTrue(np.all(p != np.arange(512)))
        np.testing.assert_array_equal(np.sort(p), np.arange(512))
    def test_reproducible(self):
        np.testing.assert_array_equal(sample('linear_relation', 100, 10), sample('linear_relation', 100, 10))
        self.assertFalse(np.array_equal(sample('linear_relation', 100, 10), sample('linear_relation', 100, 11)))
    def test_finite_all_scenarios(self):
        for s in ['linear_relation','nonlinear_relation','independent_null','marginal_shift']:
            z = sample(s, 100, 2)
            self.assertEqual(z.shape, (100,4))
            self.assertTrue(np.isfinite(z).all())
    def test_nonlinear_dependency(self):
        z = sample('nonlinear_relation', 1000, 1)
        theta = np.arctan2(z[:,1], z[:,0])
        expected = np.column_stack([np.cos(2*theta), np.sin(2*theta)])
        self.assertLess(np.mean((expected-z[:,2:])**2), .02)

if __name__ == '__main__': unittest.main()
