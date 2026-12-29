import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnose22 as d
from diagnose22 import np,bg,read22

class Diagnostics(unittest.TestCase):
    def test_ordinal(self):
        y=np.zeros(305,bool)
        y[[0,2,125]]=True
        y[65:69]=True
        vals=np.zeros((5,61))
        vals[0,0]=1.
        vals[0,2]=.5
        vals[2,3]=-1.
        rows=d.within(y,list(range(0,305,61)),vals)
        self.assertEqual(rows['all']['windows'],2)
        self.assertAlmostEqual(rows['all']['rate_sum'],1.)
        self.assertEqual(rows['gap1']['pairs'],118)
        self.assertEqual(rows['background']['total'],2)
        self.assertEqual(rows['background']['windows'],0)
        self.assertEqual(rows['gap1']['impossible'],1)
        self.assertEqual(rows['gap1']['double_relaxed'],1)

    def test_reference(self):
        rng=np.random.default_rng(7)
        n=11520
        bank={w:(t,rng.random((len(t),15,30),dtype='f')) for w in (60,240,960)
              for t in [bg.axes(n,w)[0]]}
        aux={}
        maps=read22.context(n,bank,diagnostics=aux)
        y=np.zeros(n,bool)
        rows,clean=d.references(y,bank,aux)
        self.assertEqual(rows['60A']['same_long'],0)
        for w in maps:
            np.testing.assert_array_equal(maps[w][0],clean[w][0])
        y[:61]=True
        top=lambda v,k:np.argsort(np.argsort(-v,kind='stable'))<k
        j=np.linspace(0,1,n)
        curves=dict(R22=bg.revise(j,maps)[0],R22_16=bg.revise(j,read22.context(n,bank,cap=16))[0])
        rates=d.support(y,j,curves,bank,aux,'R22',top)
        self.assertEqual(rates['R22/inner']['points'],1)
        self.assertEqual(rates['R22/boundary']['points'],60)
        y[:]=False
        rows,clean=d.references(~y,bank,aux)
        self.assertEqual(rows['60A']['same_long'],rows['60A']['columns'])
        self.assertFalse(clean[960][1].any())
        aux['third60A'][0,0]=0
        with self.assertRaises(AssertionError):d.references(y,bank,aux)

    def test_plateau(self):
        y=np.zeros(200,bool)
        y[[32,49]]=True
        x=np.zeros(30)
        x[[1,17]]=1.
        v=np.roll(x,1)
        row=d.platform(y,31,np.arange(30),x,v)
        self.assertEqual((row['base_exact'],row['after_exact'],row['after_within1']),(1,1,2))
        self.assertEqual(row['overlap'],0)
        self.assertEqual(row['singles'],2)

if __name__=='__main__':unittest.main()
