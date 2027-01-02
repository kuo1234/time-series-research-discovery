from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from upper21 import solve,verify,loc18,np

class Bounds(unittest.TestCase):
    def setUp(self):
        self.ws=[100,200,300,400,500]
        self.o=dict(starts=self.ws,marks=[w+j for w in self.ws for j in (4,12,25,34,46)])
        y=np.zeros(1000,bool)
        y[[117,119,150,505]]=True
        y[200:276]=True
        self.e=loc18.Events(y,[],0,[])

    def test_not_additive(self):
        r=solve(self.e,self.o,self.ws,"free",self.o)
        self.assertEqual(r["forced"],4)
        self.assertEqual(r["value"],3)
        self.assertEqual(r["gap"],0)
        self.assertEqual(r["status"],"OPTIMAL")
        s=solve(self.e,self.o,self.ws,"free",self.o,edits={117:[125],119:[125],150:[125]},quota=True)
        self.assertEqual(s["forced"],3)
        self.assertEqual(s["value"],1)

    def test_lost_edge(self):
        new=dict(starts=[100,300,400,500,700],marks=[p for p in self.o["marks"] if not 200<=p<261]+[705,715,725,735,745])
        self.assertEqual(solve(self.e,self.o,new["starts"],"long",new)["status"],"INFEASIBLE")
        with self.assertRaises(AssertionError):
            verify(self.e,self.o,new["starts"],"all",new)
        with self.assertRaisesRegex(ValueError,"CTX budget"):
            verify(self.e,self.o,self.ws,"free",dict(self.o,marks=self.o["marks"][:-1]))

    def test_saved_witness(self):
        from witness21 import check_slate,check_inside
        from upper21 import inside
        row=solve(self.e,self.o,self.ws,"free",self.o)
        check_slate(self.e,self.o,self.ws,"free",row)
        for field in ("forced","eligible","visible","upper","value","gap"):
            with self.assertRaises(AssertionError):
                check_slate(self.e,self.o,self.ws,"free",dict(row,**{field:row[field]+1}))
        with self.assertRaises(AssertionError):
            check_slate(self.e,self.o,self.ws,"free",dict(row,witness=row["witness"][:1]))
        c=dict(k=1,keep=[108],options=[dict(lo=100,hi=130,stay=117,other=119)])
        h=inside(self.e,c,False,"all")
        check_inside(self.e,c,"all","all",h)
        with self.assertRaises(AssertionError):
            check_inside(self.e,c,"all","all",dict(h,witness=[119]))

if __name__=="__main__":
    unittest.main()
