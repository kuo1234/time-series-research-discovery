"""Synthetic only. No host adapters or file roster."""
import unittest
from pathlib import Path
import tempfile
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import review_cases as rc
import supply16
import local16
import review_tables as rt
import verify_review as v


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.y = np.zeros(305, bool)
        self.y[[120,122,126,185]] = True
        self.y[200:265] = True
        self.ink = np.zeros(305)
        self.ink[[120,122,126]] = [3,2,1]

    def test_capacity(self):
        ref = dict(starts=[183], marks=[185,200,203,206,209])
        row = rc.limits(self.y, [], 0, [61,122,183], ref, self.ink)
        self.assertEqual([row[t] for t in ("visible_max","gap_max","ink_max")], [2,2,2])
        self.assertEqual([row[t] for t in ("none","long","all")], [2,1,1])
        row = rc.limits(self.y, [], 0, [61,122], ref, self.ink)
        self.assertEqual(row["all_status"], "INFEASIBLE")
        self.assertIsNone(row["long"])
        ref = dict(starts=[61,122], marks=supply16.marks(self.ink,[61,122]))
        self.assertEqual(rc.limits(self.y, [], 0, [61,122], ref, self.ink)["none"],2)

    def test_seen_repeat(self):
        y = self.y.copy()
        y[55:81] = True
        e = rc.Events(y, [], 0, [])
        z = e.measure(dict(starts=[61], marks=[61,64,67,90,120]))
        self.assertEqual([z[t] for t in ("normal","new","repeat_global","repeated","seen_marks")],
                         [1,1,3,2,3])
        with self.assertRaises(ValueError):
            e.measure(dict(starts=[61], marks=[61,64,67,119,120]))

    def test_no_parent(self):
        x = dict(boxes=np.empty((0,2), int), ink=self.ink, d=self.ink)
        z = rc.score(self.y,x,supply16.propose(x),{},[],{}, {}, extras=False)
        self.assertEqual(z["outside"]["B16",5]["paid"],0)
        self.assertEqual(z["capacity"]["CTX",1]["none_status"],"NO_SERVICE")
        self.assertEqual(z["funnel"]["outside","all"]["unreachable"],4)

    def test_four_cells(self):
        rng = np.random.default_rng(16)
        x = {k:rng.random(1500) for k in rc.shared.KEYS}
        x["boxes"] = np.array([[4,23]])
        plan = local16.extend(x,supply16.propose(x))
        def record(k):
            q = plan["output"][f"CTX/{k}"]
            return dict(context=dict(starts=q["starts"],arms=dict(ink_g3_r0=q["marks"])))
        history = dict(prefix={str(k):record(k) for k in (1,3)})
        meta = dict(boxes=x["boxes"],windows=record(5),short=dict(first=plan["first"]))
        y = rng.random(1500)<.05
        extra = dict(pools={},output={})
        for arm in rc.X0:
            origin = ("B16" if arm.startswith("MATCH") else "B_"+arm[5:] if arm.startswith("CTRL") else "CTX")
            pool = extra["pools"][arm] = plan["pools"][origin]
            for k in rc.K:
                s = pool[:k]
                data = supply16.signals(x)[1] if arm=="B_NOINK" else x["ink"]
                extra["output"][f"{arm}/{k}"] = dict(starts=s,marks=supply16.marks(data,s))
        z = rc.score(y,x,plan,extra,[5],meta,history)
        self.assertEqual(len(z["outside"]),78)
        self.assertEqual(z["comparison"]["B16_C16",5,"B16"]["lost_long"],0)
        self.assertEqual(sum(v["exact"] for (side,g),v in z["funnel"].items() if g=="all"),
                         z["outside"]["B16",5]["single"])


def mock_case(i):
    """Fabricated accounting with the specified margins; no held-out records."""
    real = i<350
    z = dict(source=i%23,clean=not real,outside_panel=i<279,pilot=i<30,
             outside={},dense={},comparison={},capacity={},ridge={},funnel={},audit={})
    if i==0:
        z["audit"] = dict(points=18160361,total=16308,boxes=1902,alarms=1908840,normal=1488905,
            empty=960,centers=5551,covered_single=1312,covered_short=1907,covered_long=1101,
            d0_single=72,d0_short=449,d0_long=619,peak_hit=296,windows_checked=350)
    out = (27-(i<2)) if real else 0
    for k,count in zip(v.K,(52,168,268)):
        s = int(i<count)
        for a in v.ARMS:
            z["outside"][a,k] = dict(windows=k,paid=5*k,normal=5*k-s,new=s,repeat_global=0,repeated=0,
                seen_marks=0,seen_ids=0,new_repeats=0,changed=0,swaps=0,unchanged=1,full=0,partial=0,
                blocked=0,single=s,short=s,short2=0,long=0,visible_single=s,visible_short=s,visible_short2=0,
                visible_long=0,targets=out+int(real),outside_ten=out,pool_single=int(real),pool_escape=0,
                escape_exact=0,escape_visible=0,dense_full=0,empty=k-s,legal=1,novel=0)
            for g in ("connected","alarm13"):
                z["dense"][a,k,g] = dict(full=0,groups=0)
            for b in v.BASE if a.startswith("B16_") else ("CTX",):
                z["comparison"][a,k,b] = {p+t+m:0 for p in ("","visible_") for t in ("gain_","lost_")
                                         for m in ("single","short2","short","long")}
            if a.endswith("_C16"):
                z["ridge"][a,k] = {}
        for a in v.BASE:
            z["capacity"][a,k] = dict(slots=k,subsets=1,window_max=1,visible_max=1,gap_max=1,ink_max=1,
                none=1,long=1,all=1,none_status="OPTIMAL",long_status="OPTIMAL",all_status="OPTIMAL")
    for side,n,h in (("inside",1,s),("outside",out,0)):
        for g in ("all","near:2","window:edge"):
            z["funnel"][side,g] = dict(targets=n,unreachable=n-h,no_vote=0,not_pooled=0,not_front=0,
                                        gap=0,budget=0,exact=h)
    return z


class Public(unittest.TestCase):
    def test_reject_corruption(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            out = rt.tables([mock_case(i) for i in range(366)])
            rt.write(root,out)
            self.assertTrue(v.verify(root))
            for name,mutate in (("marks",lambda r:r[0].update(paid=0)),
                                ("bc_leave_out",lambda r:r.pop()),
                                ("dense",lambda r:r.append(r[0])),
                                ("bc_gate",lambda r:r[0].update(status="PASS"))):
                with self.subTest(name=name):
                    path = root/(name+".csv")
                    original = path.read_bytes()
                    path.unlink()
                    mutate(out[name])
                    rt.write_csv(root,{name:out[name]})
                    with self.assertRaises(ValueError):
                        v.verify(root)
                    path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
