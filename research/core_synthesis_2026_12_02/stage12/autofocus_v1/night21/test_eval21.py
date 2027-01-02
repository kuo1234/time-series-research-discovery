"""Independent toy ledgers. No new benchmark labels or predictions."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import np,loc
import alarm21 as a
import location21 as l

class Evaluation(unittest.TestCase):
    def test_edges(self):
        y=np.zeros(700,bool)
        y[[50,53]]=True
        y[60:65]=True
        y[80:220]=True
        t=a.m.alarm13.Truth(y)
        scores=np.arange(len(y),dtype=float)
        mask=y.copy()
        mask[110:130]=False
        before=a.alarm19.measure(t,scores,scores,mask)
        mask=mask.copy()
        mask[50]=False
        mask[80:110]=False
        mask[300]=True
        after=a.alarm19.measure(t,scores,scores,mask)
        r=a.delta(t,before,after)
        self.assertEqual(r["parent_edges"]["lost_long"],1)
        self.assertEqual(r["dense"]["contact_lost"],1)
        self.assertEqual(r["dense"]["contact_gap2_4_lost"],1)
        self.assertEqual(r["gain_loss"]["lost_raw_single"],1)
        self.assertEqual(r["gain_loss"]["normal_add"],1)
        self.assertEqual(r["gain_loss"]["drop_points_long"],30)

    def test_point_charge(self):
        starts=[100,200,300,400,500]
        marks=[w+p for w in starts for p in [5,15,25,35,45]]
        o=dict(starts=starts,marks=marks)
        y=np.zeros(700,bool)
        y[[105,115,120]]=True
        y[200:275]=True
        e=l.loc18.Events(y,[],0,[105])
        z=l.measure(e,o,dict(o,marks=[120,*marks[1:]]),[105],l.loc18.groups(e))
        self.assertEqual(z["lost_single"],1)
        self.assertEqual(z["gain_single"],1)
        self.assertEqual(z["d0_lost_single"],0)
        self.assertEqual(z["paid"],z["normal"]+z["new"]+z["repeat_global"])
        self.assertEqual(z["lost_long_edges"],0)
        with self.assertRaises((ValueError,AssertionError)):
            l.measure(e,o,dict(o,marks=marks[1:]),[105],l.loc18.groups(e))

if __name__=="__main__":
    unittest.main()
