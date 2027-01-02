import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import joint22 as j
from joint22 import np

class Join(unittest.TestCase):
    def test_cuts(self):
        n=550
        starts=[489,0,121,240,320]
        data={j.loc.zoom_start(a,n):{k:np.arange(120,dtype='d')+j.loc.zoom_start(a,n) for k in ('Z21','Z15')} for a in starts}
        z=j.crop(n,starts,data)
        self.assertEqual(z['z21'][:,0].tolist(),sorted(starts))
        self.assertEqual(z['z15'][:,-1].tolist(),[a+60 for a in sorted(starts)])
        data[0]['Z21'][1]=np.nan
        with self.assertRaises(AssertionError):j.crop(n,starts,data)
        with self.assertRaises(AssertionError):j.crop(n,starts[:-1]+[0],data)

    def test_order_and_axes(self):
        xs=[440,0,128,239,355]
        self.assertNotEqual(j.axis_pin(530,xs),j.axis_pin(530,sorted(xs)))
        self.assertNotEqual(j.axis_pin(530,xs),j.axis_pin(530,[441,*xs[1:]]))
        with self.assertRaises(AssertionError):j.axis_pin(530,[440.,*xs[1:]])

if __name__=='__main__':unittest.main()
