from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common21 import np
import post21
from stats21 import interval,holm,decision

class Stats(unittest.TestCase):
    def test_zero_accounting(self):
        from report21 import accounting
        for kind in ("fresh","shared"):
            counts=accounting([{"status":{"old":"legacy","new":kind}}])
            self.assertEqual(dict(counts),dict(legacy=1,fresh=int(kind=="fresh"),shared=int(kind=="shared")))

    def test_current_scales(self):
        from report21 import panel_groups
        ix=np.arange(15)
        b=type("Trial",(),{})()
        b.keys=list(ix)
        b.items={i:dict(n=1000 if i<10 else 10000) for i in ix}
        b.cfg={"inputs":{i:dict(x=i if i<10 else 0) for i in ix}}
        bins=[dict(events="short",length="small",scales=1,ratio="r2",positive="p1") for i in ix]
        groups=panel_groups(b,ix,bins)
        self.assertEqual(len(groups["available_3"]),15)
        self.assertEqual(len(groups["duplicate_1"]),6)
        self.assertEqual(len(groups["duplicate_0"]),9)
        self.assertEqual(len(groups["length_small"]),15)
        self.assertNotIn("available_1",groups)

    def test_reference(self):
        rng=np.random.Generator(np.random.PCG64(10))
        n=rng.multinomial(822,[1/23]*23)
        z={"J14":n*.6671333265465389,"P21":n*.66+rng.random(23),"T21":n*.64+rng.random(23)}
        ref=post21.rank_report(n,z)
        result={a:interval(n,z[a]-z["J14"]) for a in ("P21","T21")}
        holm(result)
        for a,r in result.items():
            for f,v in ref["deltas"][a].items():
                self.assertEqual(v,r[f])
        with self.assertRaises(ValueError):
            post21.rank_report(n-1,z)
        self.assertIsNone(interval([7],[1.])["lo"])

    def test_strict(self):
        r=decision(.70,.69)
        self.assertEqual(r["reach70"],1)
        self.assertEqual(r["over70"],0)
        self.assertEqual(r["lower69"],0)
        self.assertIsNone(decision(.701,None)["lower70"])

if __name__=="__main__":
    unittest.main()
