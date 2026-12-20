"""CPU regressions. No encoder, no formal data."""
import unittest
import numpy as np
import detect as d


class Tests(unittest.TestCase):
    def test_detection(self):
        x = np.arange(1000, dtype=float)
        assert np.array_equal(d.Bi(x), d.Bi(x[::-1])[::-1])
        assert d.intervals([1,0,0,1,1]) == [(0,1),(3,5)]
        assert d.shift(x,16)[-17:].tolist() == [999]*17
        assert d.peak(np.array([3.,2.,2.,4.]),1,3) == (1,2.,"1;2")
        v = {k:np.zeros(100) for k in d.POINTS}
        assert d.predict(v,100,None) == ([],[],[])
        v["A"][4:6] = v["A11"][4:6] = 1.
        cal = {(100,"A","F"):d.Z(v["A"]).max()}
        alarms, markers, decisions = d.predict(v,100,cal)
        for rows, cols in zip((alarms,markers,decisions),
                              (d.ALARM_COLUMNS,d.MARKER_COLUMNS,d.DECISION_COLUMNS)):
            assert rows and all(set(r)==set(cols) for r in rows)
        assert all(r["peak"]==4 for r in markers)
        assert all(r["weak"]==r["guard"]==r["quota"]==1 for r in decisions
                   if r["arm"] in d.MAIN and r["alpha"]!=.1)
        assert decisions[0]["cal95"]==0
        v["A11"][0] = 1
        with self.assertRaises(ValueError):
            d.predict(v,100,None)
        v["A11"][0] = np.inf
        with self.assertRaises(ValueError):
            d.predict(v,100,None)

    def test_rescue(self):
        for pos in (9,10,11):
            m = np.arange(20)
            r = d.supports(5,11,False,np.zeros(20,int),m<0,m==5,m==pos)
            assert r["rescued"] == int(pos==9)
            if pos==11:
                r = d.supports(5,11,False,np.zeros(20,int),m<0,m==10,m==pos)
                assert not r["guard"]
        r = d.supports(5,11,False,np.zeros(20,int),m==5,m<0,m<0)
        assert r["strong"] == r["rescued"] == 1
        r = d.supports(5,11,False,np.zeros(20,int),m<0,m<0,m<0)
        r.update(peak_score=0,start=5)
        d.rank([r])
        assert r["quota"] == r["budget"] == 0
        # Each channel fires, but no two at the same time.
        assert not d.supports(0,3,False,np.array([1,2,4]),m<0,m<0,m<0)["agree"]
        assert d.supports(0,3,False,np.array([1,6,4]),m<0,m<0,m<0)["support"]=="B+D000"
        rows = [dict(start=t,peak_score=2,guard=t==5) for t in (5,2)]
        d.rank(rows)
        assert [v["quota"] for v in rows]==[0,1]

    def test_counts(self):
        import evaluate as ev
        for bounds, gold, result in [
            ([],[],(0,0,0,0)), ([(0,1)],[],(0,1,0,0)), ([],[(5,6)],(0,0,1,0)),
            ([(0,1),(2,3)],[(1,2)],(0,2,1,0)), ([(0,2),(3,4)],[(1,4)],(2,0,0,1)),
            ([(0,6)],[(0,1),(5,6)],(2,0,0,1))]:
            assert ev.count(bounds,gold)==result
            actual = ev.author().window_wise_metrics(ev.closed(gold),ev.closed(bounds))
            assert tuple(actual[k] for k in ("TP","FP","FN"))==result[:3]
        y = ev.author().align_anomaly_vector(np.arange(240),247,240,60,1)
        assert np.array_equal(y,np.arange(247))
        assert ev.lag(np.ones(1440),np.ones(1440))[-1]=="constant"
        rng = np.random.default_rng(42)
        x = rng.normal(size=1440)
        assert ev.lag(d.shift(x,16),x)[0]==16
        v = {k:rng.normal(size=1440) for k in d.POINTS}
        v["A"] = 1+v["A"]*1e-13
        v.update(A11=v["A"],B11=v["B"],D111=v["D"])
        y = np.zeros(1440,bool)
        y[0] = y[120:124] = y[600:710] = y[-1] = True
        series, events, widths = ev.assess(v,y,d.predict(v,len(y),None),ev.author())
        assert all(t["P"]<=t["K_pick"]<=t["K_any"]<=t["C"]<=t["N"] for t in widths)
        assert all("capacity" not in t for t in events)
        assert all(t["covered"]+t["repeated"]==t["TP"] for t in series)

    def test_regressions(self):
        import audit
        assert len(audit.mixed())==6
        assert [r["claim_status"] for r in audit.claims()]==[
            "INSUFFICIENT","INSUFFICIENT","NOT_RUN","PASS"]
        # Reproduce the A1 evidence independently of the real archive.
        import pandas as pd
        w = pd.read_csv(audit.old.EVIDENCE/"width_issue.csv")
        w = w.assign(arm="A+D111",policy="raw",length_class="width",N=w.events,C=w.covered,
                     P=w.peak,K_any=[3,3,3,1],K_pick=[3,3,2,1],uncovered=w.events-w.covered,
                     shared_limit=[0,0,0,1],candidate_gap=[0,0,1,0],selection_gap=[1,0,0,0])
        assert len(audit.width_check(w))==4

    def test_matching(self):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import maximum_bipartite_matching
        import evaluate as ev
        rng = np.random.default_rng(445)
        for _ in range(100):
            bounds,truth = (d.intervals(rng.random(60)>.4) for _ in range(2))
            graph = [[i for i,(a,b) in enumerate(bounds) if a<t and s<b and rng.random()>.25]
                     for s,t in truth]
            for sub in (range(len(graph)),range(0,len(graph),2)):
                x = csr_matrix([[int(i in graph[j]) for i in range(len(bounds))] for j in sub])
                assert ev.match(graph,sub)==sum(maximum_bipartite_matching(x)>=0)

    def test_calibrated_multievent(self):
        import evaluate as ev
        import pandas as pd
        import stats
        rng = np.random.default_rng(42)
        series,events,widths = [],[],[]
        for i in range(2):
            v = {k:rng.normal(size=1440) for k in d.POINTS}
            v.update(A11=v["A"],B11=v["B"],D111=v["D"])
            y = np.zeros(1440,bool)
            if i:
                y[10] = y[12:16] = y[18:24] = y[120:205] = True
            cal = {(1440,a,r):3. for a in d.MAIN for r in d.DIRECTIONS}
            out = ev.assess(v,y,d.predict(v,len(y),cal),ev.author(),calibration=cal)
            for group,target in zip(out,(series,events,widths)):
                target.extend(dict(row,batch="fixture",source="unit",lineage_group="unit",
                                   key=str(i),T=1440,side="injected" if i else "normal") for row in group)
        s,e,w = map(pd.DataFrame,(series,events,widths))
        t = ev.thresholds(s)
        assert len(t[t.policy=="cal95"])==6 and t[t.policy=="cal95"].F1max.isna().all()
        c = stats.contrasts(t)
        assert set(c.loc[c.policy=="cal95","alpha"])=={"0.1"}
        import audit_tables
        risk,controls = audit_tables.risk(s,e)
        assert len(controls[controls.policy=="cal95"])>0
        assert risk[risk.comparison=="orig"].normal_n.eq(1).all()
        assert set(w[w.length_class=="width"].width)=={1,4,6,85}

    def test_boot(self):
        import stats
        import pandas as pd
        import evaluate as ev
        rows = []
        for seed in (1,2,3):
            for src in ("w","x","y","z"):
                for pair in ("a","b"):
                    for a in d.ALPHAS:
                        for side in ("normal","injected"):
                            hit = int((seed==1)==(a==.1) and side=="injected")
                            r = dict.fromkeys(ev.COUNTS,0)
                            r.update(batch=f"dev{seed}",source=src,lineage_group=src,seed=seed,
                                     pair=pair,T=1440,direction="F",arm="A",policy="raw",alpha=a,
                                     side=side,TP=hit,FN=int(side=="injected")-hit,covered=hit,
                                     events=int(side=="injected"),tp11=hit,fn11=int(side=="injected")-hit)
                            rows.append(r)
        s = pd.DataFrame(rows)
        t = ev.thresholds(s.assign(batch="S"))
        assert t.F1max.eq(.8).all() and t.F1_ties.eq("0.01;0.001").all()
        boot = stats.paired_boot(s,50)
        assert np.all(boot["S"]["A","F","raw"][:,3,0]==.8)
        assert np.all(boot["dev1"]["A","F","raw"][:,3,0]==1)
        assert stats.enumeration(4).shape==(256,4) and stats.enumeration(7).shape==(10000,7)

    def test_smoke(self):
        import gzip
        import json
        from pathlib import Path
        import shutil
        import tempfile
        import time
        from unittest.mock import patch
        import cohorts
        import evaluate as ev
        import scores
        import seal
        import stats
        import calibrate
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root/"SMOKE"
            work.mkdir()
            m = cohorts.manifest("SMOKE")
            m.status = "ok"
            m.to_csv(work/"manifest.csv",index=False)
            cfg = dict(batch="SMOKE",plan_sha=scores.PLAN_SHA,impl_sha="0"*40,code=scores.code_hashes(),
                       protocol_sha256=scores.digest(cohorts.PROTOCOL),seed=cohorts.SEEDS["SMOKE"],
                       packages={},manifest_sha256=scores.manifest_hash(m))
            (work/"predict_config.json").write_bytes(scores.dump(cfg))
            rng = np.random.default_rng(73)
            for meta in m.to_dict("records"):
                v = {k:rng.normal(size=meta["T"]) for k in d.POINTS}
                v["rot3"].fill(.1)
                v.update(A11=v["A"],B11=v["B"],D111=v["D"])
                scores.store(work,meta,v)
            with self.assertRaises(FileNotFoundError):
                calibrate.load(root/"missing")
            other = root/"parallel"
            shutil.copytree(work,other)
            tick = time.monotonic()
            with patch.object(cohorts,"truth",side_effect=AssertionError("premature reveal")):
                seal.run(work)
                seal.run(other,2)
                print("SMOKE seal x2",time.monotonic()-tick)
                for path in (work/"predictions").glob("*.gz"):
                    assert path.read_bytes()==(other/"predictions"/path.name).read_bytes()
                h = ev.digest(work/"seal.json")
                with self.assertRaises(ValueError):
                    ev.verify(work,"SMOKE","bad",{})
                # Re-hash the tampered CSV and seal too: the independent replay
                # itself has to reject the altered decision before reveal.
                path = work/"predictions/decisions.csv.gz"
                raw = path.read_bytes()
                original = (work/"seal.json").read_bytes()
                payload = json.loads(original)
                path.write_bytes(gzip.compress(gzip.decompress(raw).replace(b"SMOKE",b"WRONG",1)))
                payload["predictions"][path.name] = ev.digest(path)
                (work/"seal.json").write_bytes(scores.dump(payload))
                with self.assertRaisesRegex(ValueError,"prediction row mismatch"):
                    ev.run(work,"SMOKE",ev.digest(work/"seal.json"))
                (work/"checks.json").rename(root/"tamper.json")
                (work/"seal.json").write_bytes(original)
                path.write_bytes(raw)
            tick = time.monotonic()
            checks = ev.run(work,"SMOKE",h)
            assert checks["author"]==54 and checks["pairs"]==4 and len(checks["constants"])==9
            other_checks = ev.run(other,"SMOKE",ev.digest(other/"seal.json"),2)
            assert checks["tables"]==other_checks["tables"]
            print("SMOKE evaluate x2",time.monotonic()-tick)
            tick = time.monotonic()
            out = stats.run(root)
            assert out["decisions"].claim_status.tolist()==["NOT_RUN","NOT_RUN","INSUFFICIENT"]
            print("SMOKE stats",time.monotonic()-tick)


if __name__ == "__main__":
    unittest.main()
