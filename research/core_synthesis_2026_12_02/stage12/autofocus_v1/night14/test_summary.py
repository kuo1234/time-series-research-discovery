import unittest
import numpy as np
from summary14 import regress, best, difference, contrasts


class Summary(unittest.TestCase):
    def test_paired_regression(self):
        a=np.array([.81,.64])
        self.assertEqual(regress(a,a),0)
        with self.assertRaises(AssertionError):
            regress(a,a[::-1])
        with self.assertRaises(AssertionError):
            regress(a,a[:1])

    def test_oracle(self):
        z={'LOCAL':np.array([.45,.73]),'P1_CORE':np.array([.61,.54])}
        x=best(z,list(z))
        np.testing.assert_array_equal(x,[.61,.73])
        self.assertGreater(x.mean(),max(v.mean() for v in z.values()))

    def test_interaction(self):
        a=np.arange(3)
        s=dict(LOCAL=a,P1_CORE=a+.1,LOCAL_MIX=a+.02,J14=a+.08)
        np.testing.assert_allclose(difference(s,'J14','LOCAL_MIX'),-.04)

    def test_omit_each_source(self):
        a=np.repeat(np.arange(23),2)
        z={k:a/23 for k in ('LOCAL','R7','W2','M2','N0')}
        tab=contrasts({'VUS-PR':z},[dict(source=i) for i in a])
        row=tab['leave_out'][0]
        expected=sorted(z['LOCAL'][a!=i].mean() for i in range(23))
        np.testing.assert_allclose([row[f'omit_{i+1}'] for i in range(23)],expected)
        self.assertEqual(len(tab['rank_sources']),23*4)
