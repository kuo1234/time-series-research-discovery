import unittest
import numpy as np
from models import Detector

class ModelContract(unittest.TestCase):
    def test_all_models_finite_and_reference_only(self):
        rng=np.random.default_rng(4)
        ref=rng.normal(size=(64,4)); query=rng.normal(size=(10,4))
        for arm in Detector.ARMS:
            m=Detector(arm,seed=7,epochs=2).fit(ref)
            before=m.mean.copy()
            score=m.score(query)
            self.assertEqual(score.shape,(10,))
            self.assertTrue(np.isfinite(score).all())
            m.score(query+100)
            np.testing.assert_array_equal(before,m.mean)
            np.testing.assert_array_equal(score,m.score(query))
    def test_ridge_relation_residual(self):
        rng=np.random.default_rng(8); a=rng.normal(size=(256,2))
        ref=np.column_stack([a,a])
        m=Detector('ridge',seed=1).fit(ref)
        good=m.score(ref); bad=m.score(np.column_stack([a,-a]))
        self.assertGreater(bad.mean(),good.mean()+1)
    def test_invalid_arrays_fail(self):
        for value in [np.zeros((2,4)),np.full((10,4),np.nan),np.zeros((10,3))]:
            with self.assertRaises(ValueError): Detector('joint_gaussian').fit(value)

if __name__=='__main__': unittest.main()
