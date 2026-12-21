"""CPU-only regression fixtures. No formal inputs."""
import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import time
import resource
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
import calibrate
import cohorts
import detect as d
import evaluate as ev
import stats


def points(T=1440,seed=8):
    rng = np.random.default_rng(seed)
    v = {k:rng.normal(size=T) for k in d.POINTS}
    for k in "ABD":
        v[k+"11"+("1" if k=="D" else "")] = v[k]
    return v


class Methods(unittest.TestCase):
    def test_empty(self):
        v = {k:np.zeros(73) for k in d.POINTS}
        result = d.predict(v,73,None)
        self.assertFalse(result["alarms"])
        self.assertEqual(len(d.SETTINGS),138)
        self.assertEqual(d.local(np.ones(6),2,6),[(2,6)])
        self.assertEqual(d.local(np.array([5,5,2,2,5,1,5]),0,7),[(0,2),(4,5),(6,7)])

    def test_split(self):
        u = np.zeros(30)
        u[[12,16]] = 1
        u[14] = -1
        def split(ts,ban=(),weak=()):
            return d.split(u,ts,set(ban),lambda t:t not in weak)[:2]
        self.assertEqual(split([12,16]),([12,16],[14]))
        self.assertEqual(d.children(10,20,*split([12,16])),[(10,14,12),(15,20,16)])
        self.assertEqual(split([12,16],[14]),([12,16],[13]))
        self.assertEqual(split([12,16],weak=[12]),([12],[]))
        self.assertEqual(split([12,13]),([12],[]))
        u[14] = 1
        self.assertEqual(split([12,14],[13]),([12],[]))
        self.assertEqual(split([12,14]),([12,14],[13]))
        u[10:21:2]=1
        self.assertEqual(split([10,20,14,16,12]),([10,14,16,20],[11,15,17]))

    def test_proximity(self):
        a = np.zeros(10,bool)
        a[0]=1
        masks = (~np.ones(10,bool),a,np.roll(a,4))
        self.assertTrue(d.evidence(0,0,5,masks))
        self.assertFalse(d.evidence(0,0,4,masks))
        self.assertFalse(d.evidence(0,0,6,(*masks[:2],np.roll(a,5))))
        self.assertEqual(d.clip(4,0,8,[(5,7)]),(1,None))
        self.assertEqual(d.clip(3,0,8,[(5,7)]),(2,(0,4)))
        self.assertEqual(d.clip(8,0,10,[(5,7)]),(2,(8,10)))
        self.assertEqual(d.merge([(1,4),(3,6),(6,9),(10,14)]),[(1,9),(10,14)])

    def test_proposals(self):
        z = np.zeros(15)
        masks = (z==0,z==1,z==1)
        parent = dict(parent_id=0,start=1,end=12,A_peak=3,U_peak=4,core_threshold=1,threshold=.5,peak_score=2)
        raw = dict(A=[dict(parent,arm="A")],Y=[])
        a,u = z.copy(),z.copy()
        a[3]=4
        def qualified():
            return [r["origin"] for r in d.proposals(raw,a,u,3,3,masks) if r["qualified"]]
        self.assertEqual(qualified(),["Araw"])
        a[3],u[4]=3,4
        self.assertEqual(qualified(),["A3"])
        raw.update(A=[],Y=[dict(parent,arm="Y")])
        self.assertEqual(qualified(),["Y3"])
        raw["A"]=[dict(parent,arm="A",A_peak=4)]
        a[4]=4
        self.assertEqual(qualified(),["Araw","A3","Y3"])
        self.assertEqual(d.rank_at(4,qualified(),z,z),dict(R=1.,IA=1,IY=1))
        raw["Y"][0]["peak_score"]=1
        self.assertEqual(qualified(),["Araw","A3"])

    def test_budget(self):
        def build(t):
            return dict(start=t-1,end=t+2,t=t,R=2,enabled=1,qualified=1,source_pass=1)
        rows = list(map(build,[22,12,15,4,5]))
        self.assertEqual(d.additions(rows,[],[],[],1,True)[0][:2],(3,7))
        self.assertEqual([x["reason"] for x in rows],["budget_drop"]*3+["added"]*2)
        self.assertEqual([x["rank"] for x in rows],[3,2,2,1,1])
        rows = list(map(build,[4,8,9]))
        self.assertEqual([x[:2] for x in d.additions(rows,[(5,7)],[(5,7)],[(7,9)],2,True)],[(8,11)])
        self.assertEqual(rows[0]["reason"],"touch_blocked")
        self.assertEqual(rows[1]["revived_deleted"],1)

    def test_quiet_and_ties(self):
        T = 100
        v = {k:np.zeros(T) for k in d.POINTS}
        for k in ("A","A11","B","B11"):
            v[k][10:16]=2
        for k in ("local_P","overview_P","D000"):
            v[k][[11,14]]=4
        pred = d.predict(v,T)
        first = [x for x in pred["alarms"] if x["direction"]=="F" and x["alpha"]==.1]
        self.assertEqual([x["peak"] for x in first if x["method"]=="PICK"],[11])
        self.assertEqual([x["peak"] for x in first if x["method"]=="FULL"],[11,14])
        y = np.zeros(T,bool)
        y[[11,14]]=True
        rows,_,_,cuts = ev.assess(v["A"],dict(y=y,events=d.intervals(y)),pred,dict(T=T),None)
        for m in ("FULL","NO_A","NO_Y","A_MAIN"):
            r, = [x for x in rows if (x["method"],x["alpha"],x["direction"])==(m,.1,"F")]
            self.assertEqual((r["cuts"],r["effective"],r["gap_cuts"]),(1,1,1))
        self.assertEqual(len(cuts),sum(r["cuts"] for r in rows))
        c = max(x["strength"] for x in first if x["method"]=="FULL")
        filtered = d.predict(v,T,{(T,"FULL","F"):c})
        self.assertFalse(any(x["method"]=="QUIET95_FULL" for x in filtered["alarms"]))
        self.assertEqual(calibrate.rank(288),275)
        self.assertGreater(calibrate.rank(4),4)
        with self.assertRaises(FileNotFoundError):
            calibrate.load(Path("absent/calibration.csv"))

    def test_boundaries_and_isolation(self):
        import seal
        T = 99
        v = points(T)
        for k in ("A","A11"):
            v[k][[0,-1]]=100
        pred = d.predict(v,T)
        self.assertEqual([(r["start"],r["end"]) for r in pred["alarms"]
                         if (r["method"],r["direction"],r["alpha"])==("ORIG","F",.1)],[(0,1),(98,99)])
        m = dict(cohort="SMOKE2",key="fixture",pair="a",y=np.ones(T))
        def encoded():
            return [seal._csv(m,x,d.COLUMNS[k]) for k,x in d.predict(v,T).items()]
        before = encoded()
        m.update(pair="b",y=np.zeros(T))
        with patch.object(cohorts,"truth",side_effect=AssertionError("label access")):
            self.assertEqual(before,encoded())
        v["rot3"][0]=np.nan
        with self.assertRaises(ValueError):
            d.predict(v,T)


class Scoring(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(ev.count([(0,3)],[(0,1),(2,3)]),(2,0,0,1))
        self.assertEqual(ev.count([(0,3),(4,9)],[(0,9)]),(2,0,0,1))
        self.assertEqual(ev.count([(1,3)],[(0,1)]),(0,1,1,0))
        self.assertEqual(ev.count([(0,3)],[(0,1)]),(1,0,0,1))
        self.assertEqual(ev.count([],[]),(0,0,0,0))
        def row(p):
            return ev.measure([dict(start=0,end=4,peak=p,U_peak=1)],[(0,1)],np.array([1,0,0,0],bool))[0]
        self.assertEqual(row(0)["TP"],row(3)["TP"])
        self.assertNotEqual(row(0)["peak"],row(3)["peak"])

    def test_trim_and_fragmentation(self):
        def measure(bounds,a,b):
            y = np.zeros(100,bool)
            y[a:b] = True
            alarms = [dict(start=s,end=t,peak=p,U_peak=p) for s,t,p in bounds]
            return ev.measure(alarms,[(a,b)],y)[0]
        before = measure([(0,20,15)],0,1)
        after = measure([(11,20,15)],0,1)
        self.assertEqual((before["TP"],before["FP"],before["FN"]),(1,0,0))
        self.assertEqual((after["TP"],after["FP"],after["FN"]),(0,1,1))
        fragment = measure([(0,20,10),(21,86,56)],0,86)
        self.assertEqual([fragment[k] for k in ("TP","repeated","long_split","peak","tp11","fp11")],
                         [2,1,1,1,1,1])
        self.assertEqual(ev.count([(0,86)],[(0,20),(21,86)]),(2,0,0,1))

    def test_capacity(self):
        for a,b in ((4,6),(6,4)):
            truth = [(0,a),(a+1,a+b+1)]
            graph = ev.edges([(0,a+b+1)],truth)
            for sub in ev.subsets(truth,{0,1}).values():
                self.assertEqual(ev.match(graph,sub),int(bool(sub)))
        rng = np.random.default_rng(12)
        for _ in range(120):
            alarms,truth = (d.intervals(rng.integers(2,size=25)) for _ in range(2))
            for sub in ev.subsets(truth,range(len(truth))).values():
                g = [[i for i in ids if rng.integers(2)] for ids in ev.edges(alarms,truth)]
                mat = np.zeros((len(sub),len(alarms)),int)
                for j,k in enumerate(sub):
                    mat[j,g[k]]=1
                expected = (maximum_bipartite_matching(csr_matrix(mat))>=0).sum()
                self.assertEqual(ev.match(g,sub),expected)

    def test_lineage(self):
        rows = []
        for method in d.METHODS:
            for a in d.ALPHAS:
                for i in range(2):
                    r = dict.fromkeys(ev.COUNTS,0)
                    r.update(batch="test",lineage_group="same",source=str(i),method=method,direction="F",
                             alpha=a,events=1,series=1,normal_points=10,tp11=1)
                    hit = int(a==d.ALPHAS[i])
                    r.update(TP=hit,FN=1-hit,covered=hit)
                    rows.append(r)
        t = ev.thresholds(pd.DataFrame(rows))
        self.assertEqual(len(t),len(d.METHODS)*3)
        self.assertTrue(t.F1max.eq(2/3).all())
        self.assertTrue(t.F1_ties.eq("0.1;0.01").all())
        self.assertTrue(t.normal_rate.isna().all())
        self.assertEqual(stats.combine(["INSUFFICIENT","FAIL"]),"FAIL")
        self.assertEqual(len(stats.claim_tests()),7)
        self.assertEqual(len(stats.enumeration(3)),27)
        self.assertEqual(len(stats.enumeration(7)),10000)

    def test_gate_failure(self):
        import gate
        with TemporaryDirectory() as tmp,patch.object(gate,"check",side_effect=ValueError("last batch")), \
                patch.object(cohorts,"truth",side_effect=AssertionError("opened")) as truth:
            with self.assertRaises(ValueError):
                ev.run(Path(tmp),"SMOKE2","bad")
            truth.assert_not_called()
            self.assertFalse((Path(tmp)/"reveal").exists())
        with TemporaryDirectory() as tmp,patch.object(gate,"check",return_value=dict(status="PASS",seals={})), \
                patch.object(cohorts,"truth",side_effect=AssertionError("opened")) as truth:
            with self.assertRaises(ValueError):
                ev.run(Path(tmp),"SMOKE2","unregistered")
            truth.assert_not_called()
            self.assertFalse((Path(tmp)/"reveal").exists())

    def test_redaction(self):
        frame = pd.DataFrame([dict(batch="R_DEV",source=g,T=t,source_delta="details",drop="loo")
                              for g in ("small","large","ALL") for t in (123,"ALL")])
        x = stats.publishable(frame,{"R_DEV":{"small"}})
        self.assertEqual(list(x.source),["large","ALL"])
        self.assertTrue(x.source_delta.isna().all() and x["drop"].isna().all())
        # Complementary suppression: ALL minus visible groups must cover >= 5 series.
        n = pd.Series(dict(a=1,b=1,c=1,d=9,e=6,f=20))
        self.assertEqual(stats.suppressed(n),{"a","b","c","e"})
        self.assertEqual(stats.suppressed(pd.Series(dict(a=3,b=4,c=9))),{"a","b"})
        self.assertEqual(stats.suppressed(pd.Series(dict(a=5,b=9))),set())

    def test_missing_strata(self):
        reg = dict(status="NOT_RUN",eligible_independent=False)
        m = dict(batch="fixture",direction="Bi",alpha=.1,source="ALL",T="ALL",
                 one_events=1,two60_events=0,events=1,series=1,normal_n=0,normal_points=9,
                 normal_rate=np.nan,normal_fp=0,FN=0,FP=0,outside=0,one_peak=0,one_covered=0,
                 two60_peak=0,two60_covered=0)
        risk = pd.DataFrame([dict(m,method=k,FP=int(k!="FULL")) for k in ("ORIG","A3P","X","FULL","PICK")])
        out = dict(contrasts=pd.DataFrame(columns=["metric","batch","population","alpha",*stats.COMPARISON]),
            risk_by_arm=risk,original_retention=pd.DataFrame(
                columns="source batch direction alpha bits ref_method length_class measure".split()))
        dec = stats.decisions(out,("a","b","c"),"CLOSE",reg,True)
        tests = dec[(dec.scope=="fixture")&(dec.ref_method=="ORIG")].set_index("test")
        self.assertEqual(tests.loc["risk","numeric_status"],"INSUFFICIENT")
        self.assertEqual(tests.loc["short","numeric_status"],"INSUFFICIENT")
        self.assertEqual(tests.loc["short_one_peak","numeric_status"],"PASS")

    def test_calibrated_scoring(self):
        v = points()
        y = np.zeros(1440,bool)
        y[56] = True
        cal = {(1440,m,h):100 for m in d.QUIET for h in d.DIRECTIONS}
        pred = d.predict(v,1440,cal)
        s,e,_,_ = ev.assess(v["A"],dict(y=y,events=[(56,57)]),pred,dict(T=1440),cal)
        self.assertEqual(len(s),138)
        self.assertEqual(sum(r["FN"] for r in s if r["method"].startswith("QUIET95")),6)
        self.assertEqual(sum(r.get("hit_QUIET95_FULL",0) for r in e),0)
        self.assertEqual(len([r for r in e if "hit_QUIET95_FULL" in r]),2)

    def test_calibrated_tables(self):
        # Artificial pairs, with one unavailable cell. Exercise NA and max handling.
        parts = [[],[],[],[]]
        cal = {(1440,m,h):10. for m in d.QUIET for h in d.DIRECTIONS}
        del cal[1440,"X","F"]
        for i in range(4):
            meta = dict(batch="fixture",source="artificial",lineage_group="artificial",T=1440,key=str(i))
            y = np.zeros(1440,bool)
            y[130]=i%2
            v = points(1440,i)
            result = ev.assess(v["A"],dict(y=y,events=d.intervals(y)),d.predict(v,1440,cal),meta,cal)
            for r in result[0]:
                r.update(seed=1,side="injected" if i%2 else "normal",pair=str(i//2),block=str(i//2))
            for rows,part in zip(parts,result):
                rows.extend(part)
        s,e,w,c = map(pd.DataFrame,parts)
        out = ev.tables(s,e,w,c,"fixture")
        t = out["by_source"]
        read = pd.read_csv(StringIO(t.to_csv(index=False,na_rep="NA")),float_precision="round_trip",
                           dtype={"F1_ties":str,"match_F1_ties":str})
        pd.testing.assert_frame_equal(t,read,check_exact=True,check_dtype=False)
        self.assertEqual(t.F1max.isna().sum(),5)
        boot = stats.paired_boot(s,draws=12)
        summary = stats.summarize("fixture",(s,e,w,out["pairs"]),boot["fixture"])
        x = summary["contrasts"]
        self.assertEqual(set(x.alpha[x.method.str.startswith("QUIET95")]),{"0.1"})
        self.assertEqual(len(x[x.method.eq("QUIET95_X")&x.direction.eq("F")]),0)
        cells = summary["event_cells"]
        self.assertTrue(cells[cells.length_class.eq("long")].status.eq("INSUFFICIENT").all())

    def test_smoke(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            a,b = [smoke(root/str(n),n) for n in (1,2)]
            self.assertEqual(a,b)


def smoke(root,workers):
    """Isolated artificial SMOKE2, with a local receipt stub; never called on real batches."""
    import gate
    import seal
    import scores
    b="SMOKE2"
    work=root/b
    work.mkdir(parents=True)
    tick=time.monotonic()
    manifest=cohorts.manifest(b)
    assert len(manifest)==9 and manifest["T"].iloc[-1]%60==53
    manifest.status="ok"
    manifest.to_csv(work/"manifest.csv",index=False)
    spec=dict(batch=b,plan_sha=scores.PLAN_SHA,seed=cohorts.SEEDS[b],impl_sha="0"*40,
              calibration_sha256=calibrate.digest() if calibrate.PATH.exists() else None,
              protocol_sha256=scores.digest(cohorts.PROTOCOL),code=scores.code_hashes(),
              manifest_sha256=scores.manifest_hash(manifest))
    (work/"predict_config.json").write_bytes(scores.dump(spec))
    (work/"predict.log").write_text("")
    for i,m in enumerate(manifest.to_dict("records")):
        v = points(m["T"],i)
        scores.store(work,m,v)
    seal.run(work,workers)
    pred_time=time.monotonic()-tick
    tick=time.monotonic()
    proof=dict(status="PASS",seals={b:ev.digest(work/"seal.json")},all_pass_utc=ev.utc())
    with patch.object(gate,"check",return_value=proof) as check:
        checks=ev.run(root,b,"stub",workers)
        check.assert_called_once_with(root,"stub")
    eval_time=time.monotonic()-tick
    tick=time.monotonic()
    out=stats.run(root)
    assert len(out)==18 and not out["decisions"].eligible_independent.any()
    print("SMOKE2",workers,"detect/seal",pred_time,"evaluate",eval_time,"stats",time.monotonic()-tick,
          "CPU/series",checks["detect_per_series"],"KiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {p.name:ev.digest(p) for folder in (work/"predictions",work/"tables",root/"summary")
            for p in folder.iterdir() if p.name not in ("coverage.csv","resources.csv")}


if __name__=="__main__":
    unittest.main()
