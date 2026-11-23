import unittest
import numpy as np
from data import fixture

class FixtureContract(unittest.TestCase):
    def test_relation_marginals_exact(self):
        for name in ['linear_relation','nonlinear_relation','independent_null']:
            ref,cal,x,y,original = fixture(name,902)
            self.assertEqual(int(y.sum()),512)
            self.assertEqual(ref.shape,(1024,4))
            self.assertEqual(cal.shape,(512,4))
            np.testing.assert_array_equal(x[:,:2], original[:,:2])
            sortrows = lambda a: a[np.lexsort(a.T[::-1])]
            np.testing.assert_array_equal(sortrows(x[:,2:]),sortrows(original[:,2:]))
            self.assertFalse(np.array_equal(ref[:512],cal))
            self.assertFalse(np.array_equal(x[y==1,2:],original[y==1,2:]))
    def test_shift_only_selected_coordinate(self):
        _,_,x,y,original = fixture('marginal_shift',902)
        np.testing.assert_allclose(x[:,2]-original[:,2],3*y,atol=1e-15)
        np.testing.assert_array_equal(x[:,[0,1,3]],original[:,[0,1,3]])

if __name__ == '__main__': unittest.main()

class DiagnosticContract(unittest.TestCase):
    def test_fixed_truth_distance_without_labels(self):
        from data import relation_diagnostic
        good=np.array([[1.,0.,1.,0.], [0.,1.,-1.,0.]])
        self.assertEqual(relation_diagnostic('nonlinear_relation',good)['fraction_within_radius'],1.)
        bad=good.copy(); bad[:,2:]*=-1
        self.assertEqual(relation_diagnostic('nonlinear_relation',bad)['fraction_within_radius'],0.)
        self.assertFalse(relation_diagnostic('independent_null',good)['applicable'])
