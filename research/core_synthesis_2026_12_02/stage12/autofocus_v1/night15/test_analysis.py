import unittest
import numpy as np
import analysis15 as a


class Analysis(unittest.TestCase):
    def test_holm(self):
        np.testing.assert_allclose(a.holm([.9,.04,.03,.004]), [.9,.09,.09,.016])

    def test_pairing(self):
        c = a.cluster(["g","g","h","j"])
        r = a.stats(c, np.array([0.,0.,1.,2.]))
        self.assertEqual((r["mean"],r["equal"],r["trim"]), (.75,1.,0.))
        self.assertEqual(a.stats(c,np.zeros(4))["p"], 1)

    def test_constraints(self):
        z = {"M2":[.5,.4,.3],"J14":[.7,.75,.85],"R15":[.72,.8,.85]}
        ok = np.array([[True,False,True],[False,False,True]])
        names, vals = a.select(z, ["J14","R15"], ok)
        self.assertEqual(names.tolist(),["J14","M2","J14"])
        np.testing.assert_array_equal(vals,[.7,.4,.85])

    def test_dense(self):
        y = np.zeros(300, bool)
        y[[0,60,121,150,151,294,299]] = True
        self.assertEqual(np.flatnonzero(a.dense(y)).tolist(),[0,60,294,299])

    def test_gate(self):
        self.assertEqual(a.gate([0,.01,.5,1]).tolist(),[0,1,2,3])
