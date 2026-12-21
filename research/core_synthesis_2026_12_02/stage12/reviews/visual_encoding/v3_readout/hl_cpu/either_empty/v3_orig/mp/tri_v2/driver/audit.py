"""C0–C7. Only the public child is intended for delivery."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import cohorts
import evaluate as ev
import regress_old as old

ARMS = {"A":"A","A+B":"X","A+D000":"Y"}


@lru_cache(None)
def v1():
    return old.legacy("detect")


def reconcile_one(v,pred):
    d = v1()
    alarms,markers,decisions = d._predict(v,len(v["A"]),None,d.MAIN)
    keys = ["arm","direction","alpha","parent_id"]
    def key(r):
        return tuple(r[k] for k in keys)
    marks = {(*key(r),r["marker"]):r["peak"] for r in markers if r["marker"] in ("A","LGM_0")}
    rows = {key(r):r for r in pred["parents"]}
    assert len(rows)==len(alarms)
    for a,x in zip(alarms,decisions,strict=True):
        arm,*rest = key(a)
        r = rows.pop((ARMS[arm],*rest))
        assert all(a[k]==r[k] for k in ("start","end","threshold","peak_score"))
        assert all(x[k]==r[k] for k in ("core","agree","support","rescue","guard","quota","rank","budget"))
        assert marks[(*key(a),"A")]==r["A_peak"] and marks[(*key(a),"LGM_0")]==r["U_peak"]


def exclusions():
    m = pd.read_csv(old.root("R_P11")/"real_manifest.csv",dtype={"key":str}).sort_values(["source","name","key"])
    roster = re.findall(r"(?:MSL|SMAP)_[A-Z]-\d+",(old.V1.parent/"RUN.md").read_text())
    near = m.name.isin(roster)
    assert len(roster)==near.sum()==8 and m.dev_overlap.sum()==69 and m.input_sha256.nunique()==488
    yahoo = m.source.isin(("A1","A2","A3","A4"))
    nasa = m.source.isin(("MSL","SMAP"))
    keep = {k:sorted(m.key[mask]) for k,mask in {
        "full":m.key.notna(),"exclude_near_constant":~near,"exclude_dev":m.dev_overlap.eq(0),
        "dedup_min":~m.input_sha256.duplicated("first"),"dedup_max":~m.input_sha256.duplicated("last"),
        "exclude_Yahoo":~yahoo,"exclude_NAB":yahoo|nasa,"exclude_NASA":~nasa}.items()}
    assert keep==json.loads((old.BASE/"work/audit/private/cuts.json").read_bytes())
    return keep


def compare(batch,s,truth,seal):
    if batch.startswith("R_"):
        import paper
        orig = paper.compare(batch,seal["manifest"],truth,s)
        assert orig["status"]=="MATCH" and orig["matched"]==len(truth)
        ref = pd.read_pickle(old.BASE/f"work/audit/private/{batch}.series.pkl")
    else:
        ref = pd.read_csv(old.root(batch)/"tables/per_series.csv.gz",dtype={"key":str})
    fields = ev.COUNTS[:18]
    idx = ["source","key","direction","alpha"]
    for m,arm,policy in (("ORIG","A","raw"),("A3P","A","raw"),("X","A+B","raw"),("Y","A+D000","raw"),
                         ("GUARD","A+B","guard"),("QUOTA","A+B","quota")):
        x = ref[(ref.arm==arm)&(ref.policy==policy)].set_index(idx).sort_index()
        y = s[s.method==m].set_index(idx).sort_index()
        if m=="ORIG":
            x["peak"] = x.A_peak
        pd.testing.assert_frame_equal(x[fields],y[fields],check_dtype=False,check_exact=True)
    return dict(series=len(truth),settings=6*6*len(truth),raw_peaks="PASS",guard_quota="PASS",
                author_counts="PASS",original="MATCH" if batch.startswith("R_") else "NA")


def compare_exchange(exchange):
    x = exchange[(exchange.method=="X")&(exchange.ref_method=="Y")]
    idx = ["batch","source","direction","alpha","length_class","measure"]
    x = x.set_index(idx)
    rows = []
    for real in (False,True):
        root = old.BASE/("work/audit/public" if real else "work/formal/summary")
        prior = pd.read_csv(root/"risk_by_arm.csv",low_memory=False,dtype={"T":str})
        prior = prior[(prior.arm=="A+B")&(prior.policy=="raw")&(prior.comparison=="AM0")&
                      (prior["T"]=="ALL")&prior.batch.isin(("R_P11","R_EXT6") if real else
                      ("S4","S5","S6","S","CLOSE","CLOSE_near","Q2"))]
        for b,group in prior.groupby("batch"):
            count = 0
            for r in group.itertuples():
                for label in ev.SIZES:
                    for field,measure in (("cov","cov"),("peak","hit")):
                        key = b,r.source,r.direction,r.alpha,label,measure
                        expect = [getattr(r,label+"_"+k+"_"+field) for k in ("gain","lost")]
                        actual = x.loc[key,["only_new","only_old"]].tolist() if key in x.index else [0,0]
                        assert actual==expect,(key,actual,expect)
                        count += 1
            rows.append(dict(batch=b,test="AM0_margins",stage="C1",expected=count,observed=count,
                             status="PASS",reason="exact comparison"))
    assert {r["batch"] for r in rows}=={*old.DEV,"S","CLOSE_near"}
    return rows


def width_check():
    """Rebuild the four historic A+D111 cases, restricting before matching."""
    prior = pd.read_csv(old.BASE/"work/audit/public/width_check.csv")
    widths = set(prior.loc[prior.case=="A1","width"])
    assert widths=={4,6,7,17}
    totals = defaultdict(Counter)
    def add(label,order,w,sub,g,p,h):
        n,c = len(sub),sum(bool(g[j]) for j in sub)
        k,kp = ev.match(g,sub),ev.match(p,sub)
        hits = sum(h[j] for j in sub)
        assert hits<=kp<=k<=c<=n
        totals[label,order,w].update(N=n,C=c,K_any=k,K_pick=kp,P=hits,
            uncovered=n-c,shared_limit=c-k,candidate_gap=k-kp,selection_gap=kp-hits)

    work = old.root("R_P11")
    receipts = {r["key"]:r for r in json.loads((work/"seal.json").read_bytes())["receipts"]}
    d = ev.d
    for key,info in cohorts.truth("R_P11").items():
        if info["family"]!="A1" or not widths.intersection(info["widths"]):
            continue
        path = work/"local"/(key+".npz")
        assert ev.digest(path)==receipts[key]["npz_sha256"]
        with np.load(path,allow_pickle=False) as v:
            z = d.Z(d.F(v["A"]))+d.Z(d.F(v["D111"]))
            l,g,m = (v[k] for k in ("local_P","overview_P","D000"))
        u = d.Z(l)+d.Z(g)+d.Z(m)
        bounds = d.intervals(z>d.q(z,.1))
        peaks = [[d.peak(x,a,b) for x in (l,g,m,u)] for a,b in bounds]
        truth = info["events"]
        graph = ev.edges(bounds,truth)
        pick = [[i for i in es if any(s<=t<b for t in peaks[i])] for (s,b),es in zip(truth,graph)]
        hits = [any(s<=peaks[i][-1]<b for i in es) for (s,b),es in zip(truth,graph)]
        for (label,w),sub in ev.subsets(truth,()).items():
            if label=="width" and w in widths:
                add("A1","-",w,sub,graph,pick,hits)
    for a,b in ((4,6),(6,4)):
        truth = [(0,a),(a+1,a+b+1)]
        graph = ev.edges([(0,a+b+1)],truth)
        for (label,w),sub in ev.subsets(truth,{0,1}).items():
            if label in ("two60","width"):
                add("mixed",ev.ids((a,b)),w,sub,graph,graph,[1,0])
    assert len(totals)==len(prior)
    for row in prior.fillna("-").to_dict("records"):
        for k,v in totals.pop((row["case"],row["order"],row["width"])).items():
            assert row[k]==v
    assert not totals
    return prior.assign(status="PASS")


def generate(dest,workers):
    public,private = dest/"public",dest/"private"
    dest.mkdir()
    public.mkdir()
    private.mkdir()
    (public/"dev").mkdir()
    start = time.monotonic()
    subprocess.run([sys.executable,"-B",str(old.HERE/"regress_old.py"),str(private/"C0.json"),
                    "--workers",str(workers)],check=True)
    c0 = json.loads((private/"C0.json").read_bytes())
    pd.DataFrame(c0.values()).to_csv(public/"legacy_manifest.csv",index=False)
    checks = dict(C0=c0,replay_seconds=time.monotonic()-start,exposure="DEV / exposed",batches={},status="INCOMPLETE")
    for batch in old.DEV:
        tick,cpu_start = time.monotonic(),ev.cpu()
        work = old.root(batch)
        output = (private if batch.startswith("R_") else public/"dev")/batch
        output.mkdir()
        assert ev.digest(work/"seal.json")==c0[batch]["seal_sha256"]
        seal = json.loads((work/"seal.json").read_bytes())
        truth = cohorts.truth(batch)
        s,e,w,c,seconds = ev.collect(work,seal,truth,None,workers,output)
        check = compare(batch,s,truth,seal)
        frames = ev.tables(s,e,w,c,batch)
        check.update(ev.write(output,seal,frames,workers,seconds,tick,cpu_start))
        check.update(batch=batch,actual_sha256=c0[batch]["seal_sha256"],
                     predictions={p.name:dict(sha256=ev.digest(p),rows=s.attrs["prediction_rows"][p.name.split(".")[0]])
                                  for p in sorted((output/"predictions").iterdir())})
        (output/"checks.json").write_text(json.dumps(check,indent=2)+"\n")
        checks["batches"][batch]=check
        (private/"checks.json").write_text(json.dumps(checks,indent=2)+"\n")
        print(batch,len(truth),check["seconds"],check["detect_per_series"],flush=True)
        del frames,s,e,w,c
    (private/"cuts.json").write_text(json.dumps(exclusions()))


def summarize(dest):
    import stats
    private,public = dest/"private",dest/"public"
    start = time.monotonic()
    checks = json.loads((private/"checks.json").read_bytes())
    assert set(checks["batches"])==set(old.DEV)
    out = stats.run(dest,public/"summary",dev=True)
    risk = out["risk_by_arm"]
    x = risk[(risk.direction=="Bi") & (risk.alpha==.1) & (risk.source=="ALL") & (risk["T"]=="ALL")]
    x = x.set_index(["batch","method"])
    exchange = out["event_exchange"]
    ex = exchange[(exchange.direction=="Bi") & (exchange.alpha==.1) & (exchange.source=="ALL") &
                  (exchange.method=="X") & (exchange.measure=="hit")].set_index(["batch","ref_method","length_class"])
    tests = [(b,k,int(x.loc[(b,"X"),k]),v) for b,k,v in (
        ("S","FP",7601),("S","FN",46),("S","one_covered",132),("S","one_peak",40),
        ("S","two60_covered",543),("S","two60_peak",393))]
    tests.append(("CLOSE","outside_X_minus_ORIG",int(x.loc[("CLOSE","X"),"outside"]-
        x.loc[("CLOSE","ORIG"),"outside"]),3155))
    for b,ref,label,gain,lost in (("S","Y","two60",5,4),("R_P11","A3P","one",23,43)):
        for k,v in (("only_new",gain),("only_old",lost)):
            tests.append((b,f"X_vs_{ref}_{label}_{k}",int(ex.loc[(b,ref,label),k]),v))
    rows = [dict(batch=b,test=k,observed=z,expected=v,status="PASS" if z==v else "FAIL")
            for b,k,z,v in tests]
    rows.extend(dict(batch=b,test="series/parents/guard/quota/author",observed=r["settings"],
                     expected=36*r["series"],status=r["status"]) for b,r in checks["batches"].items())
    rows = [dict(r,stage="C0",reason="exact comparison") for r in rows]+compare_exchange(exchange)
    pd.DataFrame(rows).to_csv(public/"legacy_regression.csv",index=False)
    assert all(r["status"]=="PASS" for r in rows)
    width_check().to_csv(public/"width_check.csv",index=False,na_rep="NA")
    pd.DataFrame(stats.claim_tests()).to_csv(public/"claim_tests.csv",index=False)
    with (public/"tests.log").open("x") as f:
        subprocess.run([sys.executable,"-B","-m","unittest","discover","-p","test_w2*.py","-v"],
                       cwd=old.HERE,stdout=f,stderr=subprocess.STDOUT,check=True)
    for batch in ("R_P11","R_EXT6"):
        # Retry lists can contain IDs. Only retain the count outside private/.
        r = checks["batches"][batch]
        r["resumed"] = len(r["resumed"])
        for name in ("predictions","tables"):
            r[name] = {k:dict(rows=x["rows"]) for k,x in r[name].items()}
    checks.update(status="PASS",summary_seconds=time.monotonic()-start,tests="PASS",
                  claim_regression="PASS",width_regression="PASS",legacy_observations="PASS")
    (public/"checks.json").write_text(json.dumps(checks,indent=2)+"\n")


if __name__=="__main__":
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("CPU only; enable assertions")
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=1)
    args = p.parse_args()
    generate(args.dest,args.workers)
    summarize(args.dest)
