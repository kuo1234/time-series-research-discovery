import unittest
import numpy as np
import run_gpu as r
import export_gpu as e

class GPU(unittest.TestCase):
    def test_map(self):
        starts = np.arange(3,2880,60)
        cols = np.arange(720).reshape(48,15)
        y = r.g.project(starts,cols,2884)
        self.assertTrue(np.isnan(y[:3]).all() and np.isnan(y[-1]))
        for j in range(2880):
            self.assertEqual(y[j+3],15*(j//60)+min(14,240*(j%60)//59//16))

    def test_ties(self):
        a = np.zeros((4,3,2877))
        for trim in (0,3):
            for v in r.read(a,a,trim).values():
                self.assertEqual((v["point"],v["extra1"],v["extra3"],v["width"]),
                                 (3+trim,4+trim,6+trim,2877-2*trim))
        a[0,0,0]=1
        with self.assertRaises(AssertionError):
            r.read(a,np.zeros_like(a),0)

    def test_long(self):
        v = r.pick(np.ones(100),0)
        for p,hit,length in [(35,0,0),(36,1,1),(120,1,61),(121,0,60),(181,0,0)]:
            o = e.measures(v,p,2,"mixed","fixed",True)
            self.assertEqual((o["long_peak"],o["coverage"]),(hit,length))

    def test_pair(self):
        v = r.pick(np.r_[4,1,3,np.zeros(58)],0)
        for k,both in [("two3",0),("two1",1)]:
            self.assertEqual(e.measures(v,0,2,"pair",k,True)["both"],both)
        self.assertFalse(e.measures(v,0,2,"pair","refuse",False)["exact"])

    def test_aggregate(self):
        a = np.zeros((4,3,2877))
        value = dict(full=r.read(a,a,0),trim=r.read(a,a,3))
        records = {str(k):value for k,*_ in r.g.fixtures(16000)}
        rows,hits = e.aggregate("smoke",records,{k:value["full"][k]["strength"] for k in r.ARMS})
        for o in rows:
            self.assertEqual(o["sent"],0 if o["policy"] in ("prefix","refuse") else o["n"])
        self.assertFalse(hits.any())

    def test_holm(self):
        hits = np.zeros((20,7),int)
        self.assertTrue(all(o["holm"]==1 and o["status"]=="FAIL" for o in e.paired("holdout",hits)))
        hits[:,0] = 1
        self.assertTrue(all(o["holm"]==3/10001 and o["status"]=="PASS" for o in e.paired("holdout",hits)))

if __name__=="__main__":
    unittest.main()
