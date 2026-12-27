import unittest
import numpy as np
import analysis15 as a
from audit15 import redistribution
import report15
from collections import defaultdict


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

    def test_retained(self):
        self.assertEqual(redistribution(np.array([1,2,8,0,2]),np.array([0,0,0,5,10])),
                         dict(one=1,few=2,lost=3,output=11,gained=1,added=5,added_held=8,retained=1))

    def test_family(self):
        tables = defaultdict(list)
        z = {arm:np.random.default_rng(i).random(350) for i,arm in enumerate((*report15.ARMS,"N0"))}
        report15.contrasts(tables,{f:z for f in report15.FIELDS},[dict(source=i%23) for i in range(350)])
        tests = [row for row in tables["source_ci"] if "holm" in row]
        self.assertEqual(len(tests),11)
        self.assertTrue(all(row["metric"]=="VUS-PR" and row["p"]<=row["holm"]<=1 for row in tests))
        self.assertEqual(len(tables["tail"]),153)
