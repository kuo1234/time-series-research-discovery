import unittest
import numpy as np
from evaluate import metrics, contrast

class EvaluationContract(unittest.TestCase):
    def test_calibration_only_threshold(self):
        r=metrics(np.arange(100.),np.array([0.,200.]),np.array([0,1]))
        self.assertAlmostEqual(r['threshold'],98.01)
        self.assertEqual(r['fpr'],0)
        self.assertEqual(r['tpr'],1)
        self.assertEqual(r['auroc'],1)
    def test_constant_score(self):
        r=metrics(np.ones(10),np.ones(4),np.array([0,1,0,1]))
        self.assertEqual(r['auroc'],.5)
        self.assertEqual(r['fpr'],0)
    def test_paired_contrast(self):
        r=contrast(np.full(20,.03))
        self.assertTrue(r['increment'])
        self.assertAlmostEqual(r['mean'],.03)
        self.assertFalse(contrast(np.full(20,.01))['increment'])

if __name__=='__main__': unittest.main()
