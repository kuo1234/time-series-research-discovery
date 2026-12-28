"""Pre-opening rejection tests; no original data."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import s,np,loc
from seals21 import validate_rank,validate_payment,validate_job,validate_keys

class Seals(unittest.TestCase):
    def test_mask(self):
        n=1001
        b={w:(s.starts(n,w),{l:np.zeros((len(s.starts(n,w)),15,30),"f") for l in s.LAYERS}) for w in s.GLOBAL}
        from read21 import readout
        d=readout(b,n,True)
        validate_rank(d,n)
        for field in ("dual60","dual960","P21","P21_winner"):
            old=d[field].copy()
            d[field][0]=1
            with self.assertRaises(AssertionError):
                validate_rank(d,n)
            d[field]=old
        d["dual240"]=np.roll(d["dual240"],1)
        with self.assertRaises(AssertionError):
            validate_rank(d,n)

    def test_job(self):
        validate_job("a_14",["a",14],"a",14,"same","same")
        for args in [("a_14",["a",14],"b",14,"same","same"),
                     ("a_14",["a",14],"a",15,"same","same"),
                     ("a_14",["a",14],"a",14,"same","bad")]:
            with self.assertRaises(AssertionError):
                validate_job(*args)
        with self.assertRaises(AssertionError):
            validate_keys(["a","b"],["a","a"])
        with self.assertRaises(AssertionError):
            validate_keys(["a","b"],["a"])

    def test_payment(self):
        ws=[50+80*i for i in range(5)]
        old=[a+i for a in ws for i in (5,16,25,40,55)]
        o=dict(starts=ws,marks=old)
        validate_payment(700,o,o,False)
        for marks in (old[:-1],old[:-1]+[60],old[:-1]+[old[-2]]):
            with self.assertRaises((AssertionError,ValueError)):
                validate_payment(700,o,dict(starts=ws,marks=marks),False)

if __name__=="__main__":
    unittest.main()
