"""Artificial fixtures only. Run with python3 -B -m unittest -v test_review."""
import unittest
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

import review_cases as rc


def fixture(embed=False, clean=False, flip=False):
    n = 6001
    x = {k: np.zeros(n) for k in ("c", "c2", "deep", "w2", "fine", "local", "d")}
    x["ink"] = np.random.default_rng(15).normal(size=n)
    x["d"][[0, 500, 2300, 4510]] = [1, 4, 3, 2]
    x["boxes"] = rc.r.runs(rc.r.alarm(x["d"], False))
    st = rc.starts(n)
    bank = np.zeros((len(st), 15, 896), dtype=np.float32)
    bank[:, :, :15] = np.eye(15)
    if flip:
        bank[38,5] *= -1
    plan = rc.b.select(x, st, bank) if embed else rc.b.select(x)
    d0, old = [], []
    for row in plan["rows"]:
        d0.append(row["p"])
        w = min(5, row["b"]-row["a"])
        a = np.clip(row["p"]-w//2, row["a"], row["b"]-w)
        old.append([int(a), int(a+w)])
    out = plan["outside"]
    def earlier(k):
        g = out["output"]["CTX/"+str(k)]
        return dict(context=dict(starts=g["starts"].copy(), arms=dict(ink_g3_r0=g["marks"].copy())))
    meta = dict(boxes=x["boxes"].tolist(), short=dict(n=n, first=out["first"]), windows=earlier(5))
    extra = dict(prefix={str(k): earlier(k) for k in (1, 3)})
    y = np.zeros(n, bool)
    if clean:
        d0, old = [], []
    else:
        y[[500, 502]] = True
        y[2170:2480] = True
        y[out["output"]["CTX/1"]["marks"][0]] = True
    return y, x, plan, d0, old, meta, extra


class Readout(unittest.TestCase):
    def test_dense_and_long_delay(self):
        y = np.zeros(600, bool)
        y[0:61] = True
        y[[200, 202, 260]] = True
        d = np.zeros(600)
        d[[10, 200, 230, 470]] = [4, 3, 2, 1]
        boxes = np.array([[9, 11], [199, 201], [227, 232], [466, 478]])
        rows = [dict(a=int(a), b=int(b), p=p, height=d[p], context=1, start=max(0,p-30),
                     reason="matched", scores=dict.fromkeys(rc.b.ARMS, s))
                for (a,b), p, s in zip(boxes, [10,200,230,470], [0,1,4,2])]
        plan = dict(rows=rows, orders=rc.b.rerank(rows), drops=rc.b.veto(rows,600))
        out = rc.priority(rc.Events(y), plan, dict(d=d,boxes=boxes))
        z = out["priority"]["first","CROSS"]
        self.assertEqual((z["window"],z["inside"],z["outside_only"]), (1,0,1))
        self.assertEqual((z["single"],z["lost_long"],z["delay_sum"]), (3,1,3))
        self.assertEqual(out["dense"]["first","CROSS"]["all_visible"],1)
        full = out["priority"]["three","CROSS"]
        self.assertEqual((full["single"],full["points"],full["repeat_points"]),(3,152,31))
        equal = out["priority"]["equal","CROSS"]
        self.assertEqual(equal["points"],equal["ref_points"])
        self.assertEqual((equal["ref_events"],equal["ref_normal"]),(4,88))
        self.assertEqual(out["priority_upper"]["protected","ORACLE"]["max_events"],1)
        rows[0]["scores"]["CROSS"] = 1.5
        plan["orders"] = rc.b.rerank(rows)
        equal = rc.priority(rc.Events(y),plan,dict(d=d,boxes=boxes))["priority"]["equal","CROSS"]
        self.assertEqual((equal["sent"],equal["ref_normal"],equal["reduced"]),(2,59,1))

    def test_no_boxes(self):
        x = dict(d=np.zeros(78), boxes=np.empty((0,2), int))
        plan = dict(rows=[], orders=rc.b.rerank([]), drops={})
        z = rc.priority(rc.Events(x["d"].astype(bool)), plan, x)
        self.assertEqual(z["priority"]["first","PEAK"]["sent"], 0)
        self.assertEqual(z["priority_upper"]["all","ORACLE"]["can_hit"], 0)

    def test_prefix_regression_and_capacity(self):
        args = fixture()
        y,x,p,d0,old,m,e = args
        data = rc.score(*args)
        z = data["outside"]["K1","CTX"]
        self.assertEqual((z["sent"],z["single"],z["found"]),(5,1,1))
        self.assertEqual(z["swappable"],0)
        self.assertEqual(data["capacity"]["K1","ORACLE"]["ink_max"],1)
        self.assertEqual(data["veto"]["Bi","M2"]["d0_centers"],len(d0))
        self.assertEqual(data["availability"]["B1","CROSS"]["swappable"],0)
        e["prefix"]["1"]["context"]["arms"]["ink_g3_r0"].reverse()
        with self.assertRaises(ValueError):
            rc.score(*args)

    def test_phase_and_contamination(self):
        args = fixture(True)
        y,x,p,*_ = args
        y[:] = True
        z = rc.score(*args)
        n = z["availability"]["B1","CROSS"]["matched"]
        self.assertGreater(n,1)
        for arm in ("CROSS","MISPAIR"):
            a = z["reference"]["B1",arm]
            self.assertEqual((a["pairs"],a["same_column_event"],a["zero_shift"]),(6*n,6*n,6*n))
        self.assertEqual(z["b_cost"]["B1","SHARED"]["central"],30*n)
        self.assertEqual(z["b_phase"]["B1","h+0"]["selected"],6*n)
        q = next(w for w in p["rows"] if w["reason"]=="matched")
        q["plan"][0]["miss"] = q["plan"][1]["j"]
        with self.assertRaises(ValueError):
            rc.score(*args)

    def test_phase_shift_and_wrong_event(self):
        y,x,p,*_ = fixture(True)
        w = next(w for w in p["rows"] if w["reason"]=="matched" and w["col"]<=8)
        item = w["plan"][0]
        item["h"] = 6
        st = rc.starts(len(y))
        q = w["p"]
        donor = st[item["j"]]+4*(w["col"]+6)
        y[:] = False
        y[q] = y[donor] = True
        def evaluate():
            out = dict(b_cost={},availability={},b_phase={},reference={})
            rc.references(rc.Events(y),"B1",[w],[0],rc.r.alarm(x["d"],False),out)
            return out
        a = evaluate()
        self.assertEqual(a["b_phase"]["B1","h+6"]["selected"],1)
        self.assertEqual(a["reference"]["B1","CROSS"]["same_anchor_event"],0)
        y[min(q,donor):max(q,donor)+1] = True
        z = evaluate()
        self.assertGreater(z["reference"]["B1","CROSS"]["same_anchor_event"],0)
        self.assertEqual(z["reference"]["B1","MISPAIR"]["changed_pair"],6)

    def test_dense_exact_excludes_alarm_only_hits(self):
        args = fixture()
        y,x,p,d0,old,m,e = args
        y[:] = False
        y[[500,502]] = True
        z = rc.score(*args)["dense"]["K1","CTX"]
        self.assertEqual((z["all_visible"],z["all_exact"],z["missing_groups"]),(1,0,0))

    def test_short_supply_and_zero_column(self):
        z = rc.capacity([dict(start=0,reason="long_band")],{2,4,6},np.zeros(61))["K5","ORACLE"]
        self.assertEqual((z["supplied"],z["gap3_max"],z["short_supply"],z["movable_subsets"]),(1,2,1,1))
        st = rc.starts(6001)
        raw = np.repeat(np.eye(15)[None,:,:],len(st),axis=0)
        raw[40,5] = 0
        w = rc.b.query(st,raw,6001,2420,[])
        self.assertEqual(w["reason"],"zero_center")
        data = dict(b_cost={},availability={},b_phase={},reference={})
        rc.references(rc.Events(np.zeros(6001,bool)),"B2",[dict(w,p=2420)],[0],np.zeros(6001,bool),data)
        c = data["b_cost"]["B2","SHARED"]
        self.assertGreater(c["left"],0)
        self.assertEqual((c["central"],c["partial_zero_center"]),(0,1))

    def test_veto_uses_smoothed_and_retains_d0(self):
        y = np.zeros(180, bool)
        y[[10,30]] = True
        rows = [dict(a=i,b=i+3,p=i,reason="matched",height=1,scores={"CROSS":0.1},
                     central=dict(CROSS=[.1]*6,MISPAIR=[.3]*6)) for i in [10,30,50]]
        rows.extend([dict(a=66,b=69,p=66,reason="dense")])
        old = [[w["a"],w["b"]] for w in rows]
        m = np.zeros(len(y),bool)
        for a,b in old:
            m[a:b] = True
        d0 = [a for a,_ in old]
        v = np.zeros(len(y))
        v[11] = 1
        p = dict(rows=rows, drops=rc.b.veto(rows,len(y)))
        z = rc.veto(rc.Events(y),p,d0,old,v,m)["Bi","VETO"]
        self.assertEqual((z["removed"],z["lost_single"],z["lost_peak_single"]),(1,1,0))
        self.assertEqual((z["d0_outside"],z["d0_centers"],z["d0_windows_affected"]),(1,4,1))


class Public(unittest.TestCase):
    def test_protection_is_not_missing_input(self):
        import review_tables as report
        self.assertEqual(report.status(2,0)[0],"PASS")
        self.assertEqual(report.status(2,1)[0],"PARTIAL")
        self.assertEqual(report.status(0,2)[0],"NOT_RUN")
        self.assertEqual(report.status(0,0)[0],"NOT_RUN")

    def test_output_and_pin_guards(self):
        import open_review
        self.assertEqual(open_review.output("a"*64,"public").parent,Path(__file__).resolve().parent)
        for pin,dest in (("a"*64,"../elsewhere"),("a"*64,"."),("z"*64,"public"),("","test")):
            with self.assertRaises(ValueError):
                open_review.output(pin,dest)

    def test_source_pairing(self):
        import review_tables as report
        # Two cases in the first source. Repeated draws must preserve both cases.
        groups = np.array([0,0,1,2])
        draws = np.array([[3,0,0],[0,3,0],[0,0,3],[1,1,1]])
        a = np.array([1.,0,1,0])
        b = np.array([0.,0,0,1])
        z, leave, tail = report.paired(a,b,np.ones(4),np.ones(4),groups,draws,1,False)
        self.assertEqual((z["delta"],z["win"],z["loss"],z["tie"]),(.25,2,1,1))
        self.assertAlmostEqual(z["macro"],1/6)
        self.assertLess(z["macro_low"],z["macro"])
        self.assertGreater(z["macro_high"],z["macro"])
        self.assertEqual(z["trim"],-1)
        self.assertEqual(leave[2]["without"],2/3)
        self.assertEqual(tail[0], -1)
        self.assertEqual(report.holm([.04,.03,.001]),[.06,.06,.003])

    def test_anonymous_tables_and_tamper(self):
        import review_tables as report
        import verify_review as verify
        real = rc.score(*fixture(True,flip=True))
        self.assertEqual(real["priority"]["first","CROSS"]["changed"],1)
        fallback = rc.score(*fixture(False))
        clean = rc.score(*fixture(False,True))
        cases = [(dict(source="secret"+str(i%3),clean=False,pilot=i==1,outside=i!=2),
                  real if i!=3 else fallback) for i in range(5)]
        cases.append((dict(source=None,clean=True),clean))
        with TemporaryDirectory(dir=Path(__file__).parent) as folder:
            root = Path(folder)
            report.write(root,report.tables(cases))
            for p in root.glob("*.csv"):
                self.assertNotIn("secret",p.read_text())
            verify.check_tables(root,production=False)
            with self.assertRaises(ValueError):
                verify.verify(root)  # full-panel regression must reject synthetic inputs
            audit = root/"b_audit.csv"
            text = audit.read_text()
            audit.write_text(text.replace(",PEAK,PEAK,",",PEAK,CTX,",1))
            with self.assertRaises(ValueError):
                verify.check_tables(root,production=False)
            audit.write_text(text)
            p = root/"outside.csv"
            with p.open() as f:
                rows = list(csv.DictReader(f))
            rows[0]["sent"] = "4"
            with p.open("w",newline="") as f:
                w = csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            with self.assertRaises(ValueError):
                verify.check_tables(root,production=False)


if __name__ == "__main__":
    unittest.main()
