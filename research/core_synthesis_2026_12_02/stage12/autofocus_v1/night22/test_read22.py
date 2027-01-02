import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import bg,np,s
import read22 as r

class Reader(unittest.TestCase):
    def test_parity(self):
        for n in [1000,8891,17298]:
            rng=np.random.default_rng(9)
            bank={w:(t,rng.normal(size=(len(t),15,30)).astype('f'))
                  for w in s.GLOBAL for t in [s.starts(n,w)]}
            j=rng.random(n)
            curves,aux=r.compute(j,bank,'R22')
            for label,options in [('',{}),('_WRONG',dict(shift=1)),('_TAIL',dict(metric='tail')),
                                  ('_16',dict(cap=16)),('_256',dict(cap=256))]:
                ref=bg.context(n,bank,**options)
                for rule in (['both'] if label else ['both','240','960','no_short']):
                    arm='R22'+label+('_'+rule.upper() if rule!='both' else '')
                    self.assertTrue(np.array_equal(curves[arm],bg.revise(j,ref,rule=rule)[0]),arm)
            # Redrawn energy comes from the separately sealed GPU pass.
            self.assertEqual(len(curves),9)
            if n==1000:self.assertTrue(np.array_equal(curves['R22'],j))
            bad=bank.copy()
            bad[60]=(bank[60][0][::-1],bank[60][1])
            with self.assertRaises(AssertionError):r.compute(j,bad,'R22')
    def test_constant(self):
        t=np.arange(500)*60
        z=np.zeros((len(t),15,30),'f')
        x,c,ids=r.columns(z,t,60,64,0,False,np.random.default_rng(1))
        self.assertTrue(np.all(x==.5) and np.all(c==64))
        self.assertTrue((abs(t[ids]-t[:,None])>=60).all())
        z[0]=np.nan
        with self.assertRaises(AssertionError):r.columns(z,t,60,64,0,False,None)

if __name__=='__main__':unittest.main()
