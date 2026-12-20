"""Read-only CPU development audit. Only the public child is for delivery."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import cohorts
import detect as d
import evaluate as ev
import regress_old as old


def mixed():
    rows = []
    for order in ((4,6),(6,4)):
        a,b = order
        truth = [(0,a),(a+1,a+b+1)]
        graph = [[0],[0]]
        for (length,width),sub in ev.subsets(truth,{0,1}).items():
            if length not in ("two60","width"):
                continue
            cap = ev.capacity(graph,graph,[1,0],sub)
            assert cap["K_any"]==cap["K_pick"]==1
            rows.append(dict(case="mixed",order=ev.ids(order),length_class=length,width=width,**cap))
    return rows


def claims():
    import stats
    rows = []
    for label,n,eligible,status,want in (("exposed",11,False,"PASS","INSUFFICIENT"),
                                         ("too_few",3,True,"PASS","INSUFFICIENT"),
                                         ("absent",0,False,"NOT_RUN","NOT_RUN"),
                                         ("approved_other_name",4,True,"PASS","PASS")):
        simulated = dict(delta=2.,low=.2,drop_min=.5,groups=n) if status=="PASS" else None
        r = stats.real_claim("R_example",simulated,simulated,eligible,label)
        assert r["claim_status"]==want
        r["cross_domain"] = stats.cross("PASS",r["claim_status"])
        assert r["cross_domain"]==("PASS" if want=="PASS" else "INSUFFICIENT")
        rows.append(dict(case=label,simulation=True,**r))
    return rows


def legacy(frame):
    return frame[frame.policy.eq("raw") & frame.arm.isin(d.FULL)].replace({"arm":{"A+D111":"A+D"}})


def reconcile(work,frames):
    def read(name):
        return pd.read_csv(work/"tables"/(name+".csv.gz"),dtype={"key":str},float_precision="round_trip")
    def compare(new,prev,keys,cols):
        x = new.set_index(keys)[cols].sort_index()
        y = prev[prev.arm.isin(["A","A+B","A+D","A+D000"])].set_index(keys)[cols].sort_index()
        assert x.index.is_unique and y.index.is_unique
        pd.testing.assert_frame_equal(x,y,check_exact=True,check_dtype=False)
        return len(x)
    keys = ["source","direction","arm","alpha"]
    cols = ev.COUNTS[:17]
    s = legacy(frames["per_series"])
    n = compare(s,read("per_series"),keys+["key"],cols)
    t = legacy(frames["by_source"])
    nt = compare(t,read("thresholds"),keys,cols+["F1","F1max","match_F1","match_F1max"])
    w = legacy(frames["widths"])
    cls = w[w.length_class.isin(ev.SIZES)].rename(columns={"length_class":"length","C":"covered",
                         "N":"events","P":"peak","K_any":"capacity"})
    m = read("markers")
    nm = compare(cls,m[(m.events>0)&(m.marker=="LGM_0")],keys+["length"],
                 ["events","covered","capacity","peak"])
    a = legacy(frames["events"])
    a = a[a.arm!="A+B"].groupby(keys+["length_class"],as_index=False).A.sum()
    compare(a.rename(columns={"length_class":"length","A":"peak"}),
            m[(m.events>0)&(m.marker=="A")&(m.arm!="A+B")],keys+["length"],["peak"])
    exact = w[w.length_class=="width"].rename(columns={"C":"covered","N":"events","P":"peak"})
    previous = read("widths")
    nw = compare(exact,previous[previous.marker=="LGM_0"],keys+["width"],["events","covered","peak"])
    return dict(series_settings=n,thresholds=nt,classes=nm,widths=nw,counts="PASS",F1="PASS",
                unchanged_coverage_peak="PASS",unchanged_class_capacity="PASS",exact_recomputed="PASS")


def width_check(w):
    expected = pd.read_csv(old.EVIDENCE/"width_issue.csv")
    w = legacy(w)
    rows = []
    for r in expected.to_dict("records"):
        x = w
        for k in ("batch","source","arm","direction","alpha","width"):
            x = x[x[k]==r[k]]
        cap, = x[ev.CAP].to_dict("records")
        assert (cap["N"],cap["C"],cap["P"])==(r["events"],r["covered"],r["peak"])
        assert cap["P"]<=cap["K_pick"]<=cap["K_any"]<=cap["C"]<=cap["N"]
        r["old_invalid_capacity"] = r.pop("capacity")
        rows.append(dict(case="A1",**r,**cap))
    return rows


def exclusions(work):
    m = pd.read_csv(work/"real_manifest.csv",dtype={"key":str}).sort_values(["source","name","key"])
    # The exception roster belongs to the pinned work order, never to public code.
    roster = re.findall(r"(?:MSL|SMAP)_[A-Z]-\d+",(old.HERE.parent/"RUN.md").read_text())
    near = m.name.isin(roster)
    assert len(roster)==near.sum()==8 and m.dev_overlap.sum()==69 and m.input_sha256.nunique()==488
    yahoo = m.source.isin(("A1","A2","A3","A4"))
    nasa = m.source.isin(("MSL","SMAP"))
    assert m[~yahoo & ~nasa].source.nunique()==5
    return {k:set(m.key[mask]) for k,mask in {
        "full":m.key.notna(),"exclude_near_constant":~near,"exclude_dev":m.dev_overlap.eq(0),
        "dedup_min":~m.input_sha256.duplicated("first"),"dedup_max":~m.input_sha256.duplicated("last"),
        "exclude_Yahoo":~yahoo,"exclude_NAB":yahoo|nasa,"exclude_NASA":~nasa}.items()}


def measure(start):
    return dict(seconds=time.monotonic()-start,peak_process_KiB=max(
        resource.getrusage(k).ru_maxrss for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)))


def run(dest,workers):
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("CPU only; enable assertions")
    os.umask(0o077)
    public,private = dest/"public",dest/"private"
    dest.mkdir()
    public.mkdir()
    private.mkdir()
    start = time.monotonic()
    subprocess.run([sys.executable,"-B",str(old.HERE/"regress_old.py"),str(private/"C1.json"),
                    "--workers",str(workers)],check=True)
    checks = dict(C1=json.loads((private/"C1.json").read_bytes()),replay_cost=measure(start),
                  exposure="DEV / exposed",batches={},status="INCOMPLETE")
    for batch in cohorts.LEGACY:
        tick = time.monotonic()
        work = old.root(batch)/batch
        assert ev.digest(work/"seal.json")==old.COVERAGE[batch]["seal_sha256"]
        seal = json.loads((work/"seal.json").read_bytes())
        truth = cohorts.truth(batch)
        s,e,w,lags = ev.collect(work,seal,truth,None,workers,True)
        frames = ev.tables(s,e,w,batch)
        check = reconcile(work,frames)
        if batch in cohorts.REAL:
            import paper
            orig = paper.compare(batch,seal["manifest"],truth,s[s.policy=="raw"])
            assert orig==checks["C1"][batch]["orig"]
            check["orig"] = orig
        if batch=="R_P11":
            rows = width_check(frames["widths"])+mixed()
            pd.DataFrame(rows).to_csv(public/"width_check.csv",index=False)
            a4, = frames["by_source"].query(
                "source=='A4' and direction=='F' and arm=='A' and policy=='raw' and alpha==0.1").F1max
            check["A4"] = dict(released=a4,paper=.565,delta_pp=100*(a4-.565))
        check.update(author=6*len(s.key.unique()),A3P="PASS",strict_identity="PASS",
                     guard_superset="PASS",capacity="PASS")
        # Private, checked intermediates are also useful for independent table audits.
        for name,x in (("series",s),("events",e),("widths",frames["widths"]),("lag",lags)):
            x.to_pickle(private/f"{batch}.{name}.pkl")
        check.update(measure(tick))
        checks["batches"][batch] = check
        (private/"checks.json").write_text(json.dumps(checks,indent=2))
        print(batch,"reconciled",check,flush=True)
        del s,e,w,frames
    summarize(dest,checks)


def summarize(dest,checks):
    import stats
    start = time.monotonic()
    private,public = dest/"private",dest/"public"
    out = defaultdict(list)
    pools = [tuple(pd.read_pickle(private/f"{batch}.{name}.pkl")
                   for name in ("series","events","widths","lag")) for batch in ("S1","S2","S3")]
    boot = stats.paired_boot(pd.concat([x[0] for x in pools],ignore_index=True))
    for batch in (*cohorts.LEGACY,"S"):
        if batch=="S":
            s,e,w,l = [pd.concat(z,ignore_index=True).assign(batch="S") for z in zip(*pools)]
        else:
            s,e,w,l = [pd.read_pickle(private/f"{batch}.{name}.pkl")
                       for name in ("series","events","widths","lag")]
        if batch=="R_P11":
            cuts = exclusions(old.root(batch)/batch)
            for cut,keys in cuts.items():
                out["sensitivity"].append(stats.sensitivity(s[s.key.isin(keys)],e[e.key.isin(keys)],cut))
            (private/"cuts.json").write_text(json.dumps({k:sorted(v) for k,v in cuts.items()}))
        tables = stats.summaries(s,e,w,l,dev=True,boot=boot.get(batch))
        if batch in cohorts.REAL:
            c = tables["contrasts"]
            c = c[(c.metric=="author") & (c.alpha=="max") & (c.arm=="A+B") &
                  (c.ref=="A") & (c.direction=="Bi") & (c.ref_direction=="Bi") &
                  (c.policy=="raw") & (c.ref_policy=="raw")]
            pops = c.set_index("population").to_dict("index")
            row = stats.real_claim(batch,pops["all"],pops.get("event_groups"),False,"exposed")
            out["claim_status"].append(pd.DataFrame([dict(case=batch,simulation=False,
                cross_domain=stats.cross("INSUFFICIENT",row["claim_status"]),**row)]))
        for name,frame in tables.items():
            if name!="thresholds":
                out[name].append(frame)
        print(batch,"summarized",flush=True)
    out["claim_status"].append(pd.DataFrame(claims()))
    for name,parts in out.items():
        result = pd.concat(parts,ignore_index=True)
        result.rename(columns=lambda k:k.replace("pair_","paired_"),inplace=True)
        assert not {"key","name","pair","block","start","end","event_id","input_sha256"} & set(result)
        result["exposure"] = "DEV / exposed"
        result.to_csv(public/(name+".csv"),index=False,na_rep="NA")
    checks.update(status="PASS",summary_cost=measure(start),width_regression="PASS",claim_regression="PASS")
    (public/"checks.json").write_text(json.dumps(checks,indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("--workers",type=int,default=1)
    run(**vars(p.parse_args()))
