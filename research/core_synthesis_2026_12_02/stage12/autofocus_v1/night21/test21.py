"""Extra host contracts; no answers or benchmark data."""
from pathlib import Path
import sys
import unittest
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import s, loc, np, write, load, unique, axis, legal, check_bank


class Contracts(unittest.TestCase):
    def test_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"a"
            h=write(f,dict(a=3))
            self.assertEqual(load(f,h),dict(a=3))
            with self.assertRaises(FileExistsError):
                write(f,dict(a=4))
            with self.assertRaises(ValueError):
                unique([("a",1),("a",2)])

    def test_geometry(self):
        for w in (15,30,60,240,960):
            for n in (w,w+1,w+w//2,2*w,2*w+1,3*w+5):
                for x,y in zip(axis(n,w),s.geometry(n,w)):
                    np.testing.assert_array_equal(x,y)
        ok=legal(650,[(0,25),(570,650)],50,[120,200,300,371,433])
        self.assertEqual(list(ok),list(range(494,510)))

    def test_bank(self):
        n=120
        b={w:(s.starts(n,w),{l:np.full((len(s.starts(n,w)),15,30),l/5,'f')
                            for l in s.LAYERS}) for w in s.ZOOM}
        h=check_bank(b,n,True)
        a=b[15][1]
        a[4],a[8]=a[8],a[4]
        with self.assertRaises(ValueError):
            check_bank(b,n,True,h)
        del b[30]
        with self.assertRaises(ValueError):
            check_bank(b,n,True)

    def test_seam(self):
        starts=[0,61,122,183,244]
        marks=[a+j for a in starts[:4] for j in (3,12,21,30,39,48)]+[52]
        z={a:np.zeros(61) for a in starts}
        z[0][-1]=z[61][0]=z[244][9]=1
        r=loc.replace(305,starts,marks,[0,120],z)
        self.assertTrue(r["fallback"])
        self.assertEqual(r["marks"],sorted(marks))
        self.assertNotIn(244,[a for a,_,_ in r["attempts"]])


if __name__=="__main__":
    unittest.main()
