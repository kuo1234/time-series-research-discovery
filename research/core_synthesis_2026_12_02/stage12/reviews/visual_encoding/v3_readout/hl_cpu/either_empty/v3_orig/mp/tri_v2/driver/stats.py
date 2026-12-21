"""Paired contrasts and preregistered decisions, after all scoring has completed."""
from collections import defaultdict
from functools import lru_cache
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import audit_tables as at
import detect as d
import evaluate as ev

METHOD = ["method","direction"]
PAIR_SEED,GROUP_SEED,NBOOT = 4218401,4218402,10000
LEVELS = ("0.1","0.01","0.001","max")
METRICS = ("author","one_to_one")
PRIMARY = ("FULL","Bi","ORIG","Bi")
COMPARISON = METHOD+["ref_method","ref_direction"]
SUMMARY = ("coverage errors resources thresholds contrasts decisions event_cells event_exchange "
           "original_retention normal_overlap risk_by_arm stage_cost proposals capacity split_quality "
           "paired_controls sensitivity quiet95").split()


@lru_cache(maxsize=None)
def enumeration(n):
    if n>6:
        return np.random.Generator(np.random.PCG64(GROUP_SEED)).integers(n,size=(NBOOT,n))
    return np.array(list(itertools.product(range(n),repeat=n)))


def mapping(names,x):
    return json.dumps(dict(zip(names,map(float,x))),sort_keys=True,separators=(",",":"))


def stability(v,names,resample=True):
    n = len(v)
    row = dict(groups=n,delta=float(v.mean()),win=int((v>0).sum()),tie=int((v==0).sum()),
               loss=int((v<0).sum()),source_delta=mapping(names,v),worst_source=names[int(v.argmin())],
               worst_delta=float(v.min()),losers=";".join(
                   k for k,x in zip(names,v) if x<0),draws=0)
    if n>1 and resample:
        ix = enumeration(n)
        loo = np.array([np.delete(v,i).mean() for i in range(n)])
        lo,hi = np.quantile(v[ix].mean(axis=1),[.025,.975],method="linear")
        row.update(low=lo,high=hi,drop_min=loo.min(),drop_max=loo.max(),draws=len(ix),
                   group_seed=str(GROUP_SEED) if n>6 else "enumerated",drop=mapping(names,loo))
    return row


def paired_boot(s,draws=NBOOT):
    keys = ["seed","source","T","pair"]
    g = s.groupby(keys+METHOD+["alpha"],sort=True)
    assert g.size().eq(2).all() and g.side.nunique().eq(2).all()
    counts = g[["TP","FP","FN","tp11","fp11","fn11"]].sum()
    methods = sorted(set(zip(s.method,s.direction)))
    rng = np.random.Generator(np.random.PCG64(PAIR_SEED))
    batches = dict(zip(s.seed,s.batch))
    frequencies = {}
    for cell,b in counts.groupby(level=keys[:3],sort=True):
        n = b.index.get_level_values("pair").nunique()
        ix = rng.integers(n,size=(draws,n))
        bins = ix+np.arange(draws)[:,None]*n
        frequencies[cell] = np.bincount(bins.ravel(),minlength=ix.size).reshape(ix.shape).astype(float)
    shape = (draws,len(methods),3,2,3)
    means = {b:np.zeros((draws,len(methods),4,2)) for b in [*batches.values(),"S"]}
    nsrc = s.source.nunique()

    def add(batch,x):
        tp,fp,fn = x[...,0],x[...,1],x[...,2]
        f = 2*tp/np.maximum(1,2*tp+fp+fn)
        means[batch][:,:,:3] += f/nsrc
        means[batch][:,:,3] += f.max(axis=2)/nsrc

    for src,background in counts.groupby(level="source"):
        pooled = np.zeros(shape)
        for seed,b in background.groupby(level="seed"):
            x = np.zeros(shape)
            for T,part in b.groupby(level="T"):
                part = part.droplevel(keys[:3])
                pairs = sorted(part.index.get_level_values("pair").unique())
                order = pd.MultiIndex.from_tuples(
                    [(p,*m,a) for p in pairs for m in methods for a in d.ALPHAS],names=part.index.names)
                full = part.reindex(order)
                assert not full.loc[~full.index.get_level_values("method").str.startswith("QUIET95")].isna().any().any()
                a = full.fillna(0).to_numpy(float).reshape(len(pairs),-1)
                x += (frequencies[seed,src,T]@a).reshape(shape)
            pooled += x
            add(batches[seed],x)
        add("S",pooled)
    return {b:{m:x[:,i] for i,m in enumerate(methods)} for b,x in means.items()}


def comparisons():
    for h in d.DIRECTIONS:
        for m,ref in at.PAIRS:
            yield (m,h),(ref,h)
        yield ("FULL-NO_A",h),("NO_Y-NO_BOTH",h)
    for m in ("ORIG","X","Y","FULL"):
        yield (m,"Bi"),(m,"F")
        if m!="ORIG":
            yield (m,"Bi"),("ORIG","F")
            yield (m+"-ORIG","Bi"),(m+"-ORIG","F")


def contrasts(t,boot=None,population="all"):
    batch, = t.batch.unique()
    names = sorted(t.lineage_group.unique())
    block = batch.startswith(("CLOSE","Q","SMOKE"))
    rows = []
    for j,metric in enumerate(METRICS):
        for i,level in enumerate(LEVELS):
            col = ("F1","match_F1")[j]+("max" if i==3 else "")
            x = t[t.alpha==d.ALPHAS[i%3]]
            y = x.pivot(index="lineage_group",columns=METHOD,values=col).loc[names]
            totals = x.pivot(index="lineage_group",columns=METHOD,values="series").loc[names]
            vals = {k:y[k].to_numpy() for k in y if y[k].notna().all()
                    and np.array_equal(totals[k],totals["ORIG","F"])}
            samples = {k:v[:,i,j] for k,v in (boot or {}).items()}
            for z in (vals,samples) if samples else (vals,):
                for h in d.DIRECTIONS:
                    for m,ref in (("FULL","NO_A"),("NO_Y","NO_BOTH"),("FULL","ORIG"),("X","ORIG"),("Y","ORIG")):
                        z[m+"-"+ref,h] = z[m,h]-z[ref,h]
            for m,ref in comparisons():
                if m not in vals or ref not in vals:
                    continue
                a,b = vals[m],vals[ref]
                row = dict(batch=batch,metric=metric,alpha=level,population=population,
                           **dict(zip(COMPARISON,m+ref)),units="percentage_points",
                           primary=(m+ref==PRIMARY and level=="max" and not j),
                           target_F1=a.mean(),ref_F1=b.mean(),source_target=mapping(names,a),
                           source_ref=mapping(names,b),unit="block_descriptive" if block else
                           "lineage_group" if batch.startswith("R_") else "background",
                           **stability(100*(a-b),names,not block))
                if samples:
                    delta = 100*(samples[m]-samples[ref])
                    lo,hi = np.quantile(delta,[.025,.975],method="linear")
                    row.update(pair_unit="pair within seed/source/T",pair_seed=PAIR_SEED,
                               pair_draws=len(delta),pair_low=lo,pair_high=hi)
                rows.append(row)
    result = pd.DataFrame(rows)
    keys = COMPARISON+["alpha"]
    author = result[result.metric=="author"].set_index(keys).delta
    result = result.join(author.rename("author_delta"),on=keys)
    result["one_to_one_reversal"] = result.metric.eq("one_to_one") & (result.delta*result.author_delta<0)
    return result


def load(root,batch,dev):
    import cohorts
    if dev:
        import regress_old as old
        work = (root/"private" if batch.startswith("R_") else root/"public/dev")/batch
        original = old.root(batch)
        expected = int(float(old.COVERAGE[batch]["actual"]))
    else:
        original = work = root/batch
        expected = cohorts.PLAN["expected_series"][batch]
    checks = json.loads((work/"checks.json").read_bytes())
    assert checks["status"]=="PASS" and checks["batch"]==batch
    assert ev.digest(original/"seal.json")==checks["actual_sha256"]
    seal = json.loads((original/"seal.json").read_bytes())
    assert checks["series"]==expected and not checks["failed"] and not checks["excluded"]
    if not dev:
        record = json.loads((root/"reveal"/(batch+".json")).read_bytes())
        assert all(record[k]==checks[k] for k in ("batch","status","all_pass_sha256","reveal_start_utc","reveal_end_utc"))
        if (root/"registration.json").is_file():
            proof = root/"verified/all_pass.json"
            assert ev.digest(proof)==record["all_pass_sha256"]
            assert json.loads(proof.read_bytes())["seals"][batch]==checks["actual_sha256"]
    expected_tables = {"per_series","events","widths","by_source","by_length","cut_truth"}
    if not batch.startswith(("R_","CLOSE")):
        expected_tables.add("pairs")
    if batch.startswith(("CLOSE","Q")):
        expected_tables.add("blocks")
    assert set(checks["tables"])=={name+".csv.gz" for name in expected_tables}
    for name,info in checks["tables"].items():
        assert ev.digest(work/"tables"/name)==info["sha256"]

    def table(name):
        x = pd.read_csv(work/"tables"/(name+".csv.gz"),float_precision="round_trip",
                        dtype={"key":str,"pair":str,"block":str,"F1_ties":str,"match_F1_ties":str})
        assert len(x)==checks["tables"][name+".csv.gz"]["rows"]
        return x

    s,e,w = map(table,("per_series","events","widths"))
    assert s.batch.eq(batch).all() and s.key.nunique()==expected
    assert not s.duplicated(["key",*METHOD,"alpha"]).any()
    assert s[s.method.isin(d.METHODS)].groupby("key").size().eq(len(d.METHODS)*6).all()
    if batch in (*ev.S_BATCHES,"S4","S5","S6"):
        assert s.groupby(["source","T"]).pair.nunique().eq(24).all()
        assert s.groupby("width").pair.nunique().eq(48).all()
    pd.testing.assert_frame_equal(ev.thresholds(s),table("by_source"),check_exact=True,check_dtype=False)
    pd.testing.assert_frame_equal(ev.thresholds(s,["T"]),table("by_length"),check_exact=True,check_dtype=False)
    coverage = dict(batch=batch,expected=expected,actual=checks["series"],pairs=checks["pairs"],
                    blocks=checks["blocks"],npz=checks["series"],arrays=checks["arrays"],missing=0,duplicates=0,
                    failed=0,excluded=0,resumed=len(checks["resumed"]),status="PASS",
                    seal_sha256=checks["actual_sha256"],calibration_sha256=checks.get("calibration_sha256"),
                    nonfinite_series=sum(bool(r.get("nonfinite")) for r in seal["receipts"])
                        if all("nonfinite" in r for r in seal["receipts"]) else None,
                    constant_series=sum(bool(v) for v in seal["constant_scores"].values())
                        if "constant_scores" in seal else None)
    resources = pd.json_normalize({} if dev else seal["resources"],sep="_").assign(
        batch=batch,workers=checks["workers"],evaluation_seconds=checks["seconds"],
        cpu_seconds=checks["cpu_seconds"],evaluation_peak_bytes=1024*checks["peak_process_KiB"],
        replay_detect_cpu_seconds=checks["detect_cpu_seconds"],evaluation_peak_KiB=checks["peak_process_KiB"],
        detect_per_series=checks["detect_per_series"])
    if dev:
        resources["encoded_series"]=0
        resources["full_calls"]=resources["v3_calls"]=0
        resources["elapsed_seconds"]=checks["seconds"]
        resources["peak_bytes"]=1024*checks["peak_process_KiB"]
    p = None if batch.startswith("R_") else table("blocks" if batch.startswith("CLOSE") else "pairs")
    return (s,e,w,p),coverage,resources


def subsets(data,keys,batch):
    return tuple(x[x.key.isin(keys)].assign(batch=batch) if x is not None else None for x in data)


def summarize(batch,data,boot=None):
    s,e,w,p = data
    real = batch.startswith("R_")
    t = ev.thresholds(s)
    c = contrasts(t,boot)
    if real:
        active = t[t.events>0]
        if not active.empty:
            other = (c.assign(population="event_groups") if len(active)==len(t)
                     else contrasts(active,population="event_groups"))
            c = pd.concat([c,other],ignore_index=True)
    risk = at.risk(s,real)
    stage = at.costs(risk)
    cells,exchange,retention = at.event_tables(e,real,s)
    normal,props = at.diagnostics(s,real)
    split = split_quality(risk)
    out = dict(thresholds=t,contrasts=c,risk_by_arm=risk,stage_cost=stage,event_cells=cells,
               event_exchange=exchange,original_retention=retention,normal_overlap=normal,
               proposals=props,capacity=at.capacity(w,real),split_quality=split)
    if p is not None:
        out["paired_controls"]=at.controls(p)
    if batch.startswith("Q") or batch.startswith("CLOSE"):
        cols = ["condition","sign","strength","platform_v","width"] if batch.startswith("Q") else [
            "pattern","r","strength","sign","gap"]
        detail = ev.scores(s.groupby(ev.SETTING+cols,dropna=False,as_index=False)[ev.COUNTS].sum())
        detail["source"]=detail.lineage_group
        detail["T"]=2880
        out["sensitivity"]=detail
        if batch.startswith("CLOSE"):
            by_block = split_quality(detail,cols)
            out["split_quality"] = pd.concat([split,by_block],ignore_index=True)
    return out


def split_quality(risk,extra=()):
    keys = [*at.KEYS,*extra]
    cols = ["FP","FN","long_split","repeated","outside","match_F1","one_peak","two60_peak"]
    baseline = risk[risk.method=="PICK"].set_index(keys)[cols]
    x = risk[risk.method.isin(["ADD","PICK","PICK4","MULTI_ONLY","FULL","MIDPOINT"])].set_index(keys)
    delta = x[cols]-baseline.reindex(x.index)
    return pd.concat([x,delta.add_prefix("delta_")],axis=1).reset_index().assign(
        ref_method="PICK",partition="block" if extra else "pooled")


def status(ok):
    return "PASS" if ok else "FAIL"


def combine(values):
    values = list(values)
    if not values:
        return "INSUFFICIENT"
    return next((s for s in ("FAIL","INCOMPLETE","INSUFFICIENT","NOT_RUN") if s in values),"PASS")


def real_claim(reg,all_groups,event_groups):
    if reg["status"]=="NOT_RUN":
        return "NOT_RUN",False,"NOT_RUN"
    if reg["status"]!="PASS" or not all_groups:
        return "INCOMPLETE",False,"INCOMPLETE"
    n = (event_groups or {}).get("groups",0)
    eligible = n>=4 and reg.get("eligible_independent",False)
    vals = [status(r[k]>0) if pd.notna(r.get(k)) else "INSUFFICIENT"
            for r in (all_groups,event_groups or {}) for k in ("delta","low","drop_min")]
    numeric = combine(vals+([] if n>=4 else ["INSUFFICIENT"]))
    return numeric,eligible,numeric if eligible else "INSUFFICIENT"


def claim_tests():
    good = dict(groups=4,delta=1,low=.5,drop_min=.4)
    bad = dict(good,low=-1)
    rows = []
    for test,reg,a,b,want in (
            ("unregistered","NOT_RUN",None,None,"NOT_RUN"),
            ("registered_missing","PASS",None,None,"INCOMPLETE"),
            ("exposed","PASS",good,good,"INSUFFICIENT"),
            ("three_groups","PASS",good,dict(good,groups=3),"INSUFFICIENT"),
            ("all_fail","PASS",bad,good,"FAIL"),("event_fail","PASS",good,bad,"FAIL"),
            ("both_pass","PASS",good,good,"PASS")):
        numeric,eligible,actual = real_claim(dict(status=reg,eligible_independent=test!="exposed"),a,b)
        assert actual==want
        rows.append(dict(test=test,simulation=True,expected=want,actual=actual,status="PASS",
                         numeric_status=numeric,eligible_independent=eligible))
    return rows


def decisions(out,sb,close,reg,dev=False,smoke=False):
    rows = []
    contrasts = out["contrasts"]
    c = contrasts[contrasts.metric=="author"].set_index([*COMPARISON,"alpha","batch","population"]).to_dict("index")
    results = {}
    def emit(scope,m,h,ref,rh,alpha,test,den,value,gap="",eligible=None,claim=None,observed=None):
        if eligible is None:
            eligible = not dev and not smoke and value not in ("INCOMPLETE","NOT_RUN") and (
                (scope=="S" and (*PRIMARY,"max","S","all") in c) or scope in sb or (
                scope=="R_NEW" and reg.get("eligible_independent",False) and reg["status"]=="PASS"
                and c.get((*PRIMARY,"max","R_NEW","event_groups"),{}).get("groups",0)>=4))
        if claim is None:
            claim = value if value in ("INCOMPLETE","NOT_RUN") or (
                not dev and not smoke and (eligible or scope.startswith(("Q","CLOSE")))) else "INSUFFICIENT"
        if value!="PASS" and not gap:
            gap = f"{test}={observed}; n={den}"
        rows.append(dict(scope=scope,method=m,direction=h,ref_method=ref,ref_direction=rh,alpha=str(alpha),
            test=test,denominator=den,observed=observed,numeric_status=value,
            eligible_independent=eligible,claim_status=claim,gap=gap,
            primary=(m,h,ref,rh)==PRIMARY and alpha=="max" and test=="stable_F1"))
        results[scope,m,h,ref,rh,str(alpha),test] = value
        return value

    def joint(scope,m,h,ref,rh,alpha,test,vals,**opts):
        value = combine(vals.values())
        gap = ";".join(k+":"+v for k,v in vals.items() if v!="PASS")
        return emit(scope,m,h,ref,rh,alpha,test,len(vals),value,gap,**opts)

    def get(scope,test,ref="ORIG",a=".1",rh="Bi",h="Bi"):
        level = str(float(a)) if a!="max" else a
        return results.get((scope,"FULL",h,ref,rh,level,test),"INCOMPLETE")

    for (m,h),(ref,rh) in comparisons():
        if m.startswith(("QUIET","MIDPOINT")) or ref=="MIDPOINT":
            continue
        for level in LEVELS:
            key = m,h,ref,rh,level
            pooled = c.get((*key,"S","all"),{})
            values = {}
            for name in sb:
                values[name] = c.get((*key,name,"all"),{}).get("delta")
            values.update({k:pooled.get(k) for k in ("delta","low","drop_min","pair_low")})
            parts = {}
            for k,v in values.items():
                val = status(v>0) if pd.notna(v) else "NOT_RUN" if smoke else "INCOMPLETE"
                parts[k] = emit("S",*key,"stable_"+k,(864 if k=="pair_low" else 4) if pd.notna(v) else 0,
                                val,observed=v)
            stable = joint("S",*key,"stable_F1",parts)
            all_groups,event = (c.get((*key,"R_NEW",pop)) for pop in ("all","event_groups"))
            num,eligible,claim = real_claim(reg,all_groups,event)
            if all_groups:
                for pop,x in (("all",all_groups),("event_groups",event or {})):
                    for k in ("delta","low","drop_min"):
                        v = x.get(k)
                        emit("R_NEW",*key,"stable_"+pop+"_"+k,x.get("groups",0),
                             status(v>0) if pd.notna(v) else "INSUFFICIENT",eligible=eligible,observed=v)
            emit("R_NEW",*key,"stable_F1",(event or {}).get("groups",0),num,
                 reg.get("reason","") if not eligible else "",eligible=eligible,claim=claim)
            joint("S+R",*key,"cross_domain",dict(S=stable,R=num if eligible or num=="FAIL" else "INSUFFICIENT"),
                  eligible=eligible and not dev and not smoke,claim="INSUFFICIENT" if not eligible or dev else None)
    for scope in ("S","R_NEW"):
        for level in LEVELS:
            joint(scope,*PRIMARY,level,"beats_both_originals",
                  {h:get(scope,"stable_F1",a=level,rh=h) for h in d.DIRECTIONS})
            joint(scope,*PRIMARY,level,"beats_both_and_X",
                  {ref+"_"+h:get(scope,"stable_F1",ref,level,h)
                   for ref,h in (("ORIG","F"),("ORIG","Bi"),("X","Bi"))})
    for scope in ("R_P11","R_EXT6"):
        if not dev:
            continue
        for (m,h),(ref,rh) in comparisons():
            for level in LEVELS:
                key = m,h,ref,rh,level
                all_groups,event = (c.get((*key,scope,pop)) for pop in ("all","event_groups"))
                if not all_groups:
                    continue
                parts = {}
                for pop,x in (("all",all_groups),("event_groups",event or {})):
                    for k in ("delta","low","drop_min"):
                        v = x.get(k)
                        test = "stable_"+pop+"_"+k
                        parts[test] = emit(scope,*key,test,x.get("groups",0),
                            status(v>0) if pd.notna(v) else "INSUFFICIENT",observed=v)
                joint(scope,*key,"stable_F1",parts)
    risk = out["risk_by_arm"]
    overall = risk[(risk.source=="ALL")&(risk["T"]=="ALL")]
    totals = overall.set_index(["batch","direction","alpha","method"]).to_dict("index")
    ret = out["original_retention"]
    ret = ret[(ret.source=="ALL")&(ret.bits=="100")&ret.length_class.isin(ev.SIZES[:2])]
    retained = ret.set_index(["batch","direction","alpha","ref_method","length_class","measure"]).to_dict("index")
    for (scope,h,a,m),x in totals.items():
        if m!="FULL":
            continue
        for ref in ("ORIG","A3P","X","PICK"):
            y = totals[scope,h,a,ref]
            key = scope,m,h,ref,h,a
            assert x["series"]==y["series"] and x["normal_n"]==y["normal_n"]
            if ref in ("ORIG","X"):
                risk_parts = {}
                for k in ("FP","FN","outside","normal_fp","normal_rate"):
                    den = x["normal_n"] if k.startswith("normal") else x["normal_points"] if k=="outside" else (
                          x["events"] if k=="FN" else x["series"])
                    v = x[k]-y[k]
                    value = status(v<0 if k=="FP" else v<=0) if den else "INSUFFICIENT"
                    risk_parts[k]=emit(*key,"risk_"+k,den,value,observed=v)
                joint(*key,"risk",risk_parts)
                emit(*key,"quieter",x["normal_n"],status(v<0) if x["normal_n"] else "INSUFFICIENT",observed=v)
            short,unique = {},{}
            for label in ev.SIZES[:2]:
                for field in ("covered","peak"):
                    k = label+"_"+field
                    den = x[label+"_events"]
                    v = x[k]-y[k]
                    short[k]=emit(*key,"short_"+k,den,status(v>=0) if den else "INSUFFICIENT",observed=v)
                    if ref in ("ORIG","A3P") and "_g" not in scope:
                        r = retained.get((scope,h,a,ref,label,"cov" if field=="covered" else "hit"),{})
                        unique[k]=emit(*key,"unique_"+k,r.get("events",0),r.get("status","INSUFFICIENT"),
                                       observed=r.get("lost_FULL"))
            joint(*key,"short",short)
            if unique:
                joint(*key,"original_unique",unique)
            if scope in (close,close+"_near") and ref=="PICK":
                gap = c[m,h,ref,h,str(a),scope,"all"]
                f = contrasts[(contrasts.batch==scope)&(contrasts.method==m)&(contrasts.direction==h)&
                    (contrasts.ref_method==ref)&(contrasts.alpha==str(a))&(contrasts.metric=="one_to_one")]
                diff, = f.delta
                extra = dict(short)
                for k,v,ok,den in (("effective",x["effective"],x["effective"]>0,y["shared_pairs"]),
                    ("match_F1",diff,diff>=0,gap["groups"]),
                    ("hit_increase",max(x[l+"_peak"]-y[l+"_peak"] for l in ev.SIZES[:2]),
                     any(x[l+"_peak"]>y[l+"_peak"] for l in ev.SIZES[:2]),x["one_events"]+x["two60_events"])):
                    extra[k]=emit(*key,"split_"+k,den,status(ok) if den else "INSUFFICIENT",observed=v)
                joint(*key,"dense_split",extra)
        for test,refs in (("risk",("ORIG","X")),("short",("ORIG","A3P","X")),
                          ("original_unique",("ORIG","A3P"))):
            if "_g" in scope and test=="original_unique":
                continue
            joint(scope,"FULL",h,"+".join(refs),h,a,test+"_all",
                  {r:get(scope,test,r,a,h,h) for r in refs})
    for scope in ("S",close,close+"_near","R_NEW","R_P11","R_EXT6"):
        for h in d.DIRECTIONS:
            if (scope,h,.1,"FULL") not in totals:
                continue
            for ref,test in (("ORIG+X","risk_all"),("ORIG+A3P+X","short_all"),
                             ("ORIG+A3P","original_unique_all")):
                joint(scope,"FULL",h,ref,h,"all","robust_"+test,
                      {str(a):get(scope,test,ref,a,h,h) for a in d.ALPHAS})
    for h in d.DIRECTIONS:
        for a in d.ALPHAS:
            joint(close+"+near","FULL",h,"PICK",h,a,"dense_split",
                  {s:get(s,"dense_split","PICK",a,h,h) for s in (close,close+"_near")})
    for m,h in itertools.product(d.QUIET,d.DIRECTIONS):
        name = "QUIET95_"+m
        key = "S",name,h,m,h,.1
        parts = {}
        for T in (1440,2880,5760):
            x = risk[(risk.batch=="S")&(risk.method==name)&(risk.direction==h)&(risk.source=="ALL")&(risk["T"]==T)]
            den = int(x.normal_n.sum())
            v = x.normal_rate.iloc[0] if den else None
            parts[str(T)] = emit(*key,"quiet_"+str(T),den,status(v<=.05) if den else
                                  "NOT_RUN" if dev or smoke else "INSUFFICIENT",observed=v)
        joint(*key,"quiet_each_T",parts)
        x,y = (totals.get(("S",h,.1,k)) for k in (name,m))
        for k in ("FN","one_covered","one_peak","two60_covered","two60_peak"):
            den = (x["events" if k=="FN" else k.split("_")[0]+"_events"]
                   if x and y and x["series"]==y["series"] else 0)
            v = x[k]-y[k] if den else None
            parts[k]=emit(*key,"quiet_"+k,den,status(v<=0 if k=="FN" else v>=0) if den else
                          "NOT_RUN" if dev or smoke else "INSUFFICIENT",observed=v)
        joint(*key,"quiet_and_retention",parts)
    recommendation = {}
    for scope in ("S","R_NEW",close,close+"_near"):
        if scope=="R_NEW" and reg["status"]!="PASS":
            recommendation[scope]=reg["status"] if reg["status"]!="NOT_RUN" else "INSUFFICIENT"
            for test,refs in (("risk",("ORIG","X")),("short",("ORIG","A3P","X")),("original_unique",("ORIG","A3P"))):
                for ref in refs:
                    emit(scope,"FULL","Bi",ref,"Bi",.1,test,0,reg["status"],reg.get("reason",""))
            continue
        if scope in ("S","R_NEW"):
            for a,rh in (("max","F"),("max","Bi"),("0.1","Bi")):
                recommendation[f"{scope}_stable_{rh}_{a}"]=get(scope,"stable_F1",a=a,rh=rh)
        for test,refs in (("risk",("ORIG","X")),("short",("ORIG","A3P","X")),("original_unique",("ORIG","A3P"))):
            if test=="risk" and scope.endswith("_near"):
                continue
            for ref in refs:
                value = get(scope,test,ref)
                if scope.startswith("CLOSE") and test=="original_unique" and value=="INSUFFICIENT":
                    continue
                recommendation[f"{scope}_{test}_{ref}"]=value
    independent = (reg["status"]=="PASS" and reg.get("eligible_independent",False) and not dev and not smoke
                   and c.get((*PRIMARY,"max","R_NEW","event_groups"),{}).get("groups",0)>=4)
    joint("S+R+"+close,*PRIMARY,.1,"recommend_replacement",recommendation,eligible=independent,
          claim=None if independent else "INSUFFICIENT")
    for r in rows:
        if r["alpha"]!="0.1":
            continue
        k = tuple(r[c] for c in ["scope",*COMPARISON])
        for level in ("0.01","0.001"):
            strict = results.get((*k,level,r["test"]))
            if strict:
                r["reversal_"+level] = {strict,r["numeric_status"]}=={"PASS","FAIL"}
                if level=="0.001":
                    r["strict_reversal"]=r["reversal_"+level]
    return pd.DataFrame(rows)


def suppressed(n,k=5):
    """Groups under k series, plus the smallest others until ALL minus visible covers >= k series."""
    hidden = set(n[n<k].index)
    rest = n[n>=k].sort_values(kind="stable")
    total = int(n[list(hidden)].sum())
    for g,m in rest.items():
        if not 0 < total < k:
            break
        hidden.add(g)
        total += int(m)
    return hidden


def publishable(frame,sparse):
    """Remove small real strata and source breakdowns that would reconstruct them."""
    if "batch" not in frame:
        return frame
    real = frame.batch.str.startswith("R_")
    hide = pd.Series(False,index=frame.index)
    if "T" in frame:
        hide |= real & frame["T"].notna() & frame["T"].ne("ALL")
    for col in ("source","lineage_group"):
        if col in frame:
            for batch,names in sparse.items():
                hide |= frame.batch.eq(batch)&frame[col].isin(names)
            if "cut" in frame:
                hide |= real&frame.cut.notna()&frame[col].notna()
    visible = frame.loc[~hide].copy()
    mask = visible.batch.isin(sparse)
    if "cut" in visible:
        mask |= visible.cut.notna()
    if "source_delta" in visible:
        # The leave-one-out mean also identifies a single omitted group's delta.
        for col in ("source_delta","source_target","source_ref","drop","worst_source","worst_delta","losers"):
            if col in visible:
                visible.loc[mask,col]=None
        visible["source_details_withheld"]=mask
    return visible


def run(root,dest=None,dev=False):
    import cohorts
    import real
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("CPU only, assertions required")
    dest = dest or root/"summary"
    dest.mkdir()
    parts = defaultdict(list)
    coverage,errors,data = [],[],{}
    smoke = not dev and (root/"SMOKE2").exists() and not any((root/b).exists() for b in cohorts.FORMAL)
    batches = cohorts.DEV if dev else ("SMOKE2",) if smoke else cohorts.FORMAL
    for batch in batches:
        try:
            data[batch],cost,resources = load(root,batch,dev)
        except Exception as exc:
            if dev:
                raise
            coverage.append(dict(batch=batch,status="INCOMPLETE",expected=cohorts.PLAN["expected_series"][batch],
                                 reason=type(exc).__name__))
            errors.append(dict(batch=batch,status="INCOMPLETE",reason=type(exc).__name__))
            continue
        coverage.append(cost)
        parts["resources"].append(resources)
    real_status = real.status()
    if not dev and (root/"registration.json").is_file():
        reg = json.loads((root/"registration.json").read_bytes())
        path = root/"R_NEW/status.json"
        real_status = reg["R_NEW"]
        if (not path.is_file() or json.loads(path.read_bytes())!=real_status
                or ("R_NEW" in reg["batches"] and "R_NEW" not in data)):
            real_status = dict(real_status,status="INCOMPLETE",reason="R registration or results missing")
    elif not dev and not smoke:
        real_status = dict(real_status,status="INCOMPLETE",reason="missing registration")
    if real_status["status"]!="NOT_RUN" and "R_NEW" not in data:
        real_status = dict(real_status,status="INCOMPLETE",reason="registered data missing")
    errors.append(dict(batch="R_NEW",status=real_status["status"],reason=real_status.get("reason","")))
    coverage.append(errors[-1])
    if not data:
        pd.DataFrame(errors).to_csv(dest/"errors.csv",index=False)
        pd.DataFrame(coverage).to_csv(dest/"coverage.csv",index=False)
        raise ValueError("No verified tables")
    sb = ("S4","S5","S6") if dev else ev.S_BATCHES
    close = "CLOSE" if dev else "CLOSE2"
    boot = {}
    if all(k in data for k in sb):
        pool = [pd.concat(z,ignore_index=True) for z in zip(*(data[k] for k in sb))]
        assert pool[0].key.nunique()==1728 and pool[0].pair.nunique()==864
        boot = paired_boot(pool[0])
        data["S"] = tuple(z.assign(batch="S") for z in pool)
    if close in data:
        s = data[close][0]
        near = s[s.gap.isna()|s.gap.isin([1,4,16])]
        assert near.key.nunique()==448
        data[close+"_near"] = subsets(data[close],near.key.unique(),close+"_near")
        for gap in (1,4,16,60,240):
            name = close+"_g"+str(gap)
            keys = s[s.gap.isna()|s.gap.eq(gap)].key.unique()
            assert len(keys)==224
            data[name] = subsets(data[close],keys,name)
    for batch,frames in data.items():
        if "_g" in batch:
            s,e,w,p = frames
            risk = at.risk(s,False)
            tables = dict(risk_by_arm=risk,split_quality=split_quality(risk),capacity=at.capacity(w,False),
                          thresholds=ev.thresholds(s),paired_controls=at.controls(p))
        else:
            tables = summarize(batch,frames,boot.get(batch))
        for name,t in tables.items():
            parts[name].append(t)
        if batch=="R_P11":
            for cut,keys in json.loads((root/"private/cuts.json").read_bytes()).items():
                t = ev.thresholds(frames[0][frames[0].key.isin(keys)])
                parts["sensitivity"].extend([x.assign(cut=cut,retained=len(keys),excluded=492-len(keys))
                                             for x in (t,contrasts(t))])
        print(batch,"summarized",flush=True)
    out = {k:pd.concat(v,ignore_index=True) for k,v in parts.items()}
    out["coverage"],out["errors"] = pd.DataFrame(coverage),pd.DataFrame(errors)
    out["decisions"] = decisions(out,sb,close,real_status,dev,smoke)
    stage = out["stage_cost"]
    quiet = stage[stage.method.str.startswith("QUIET95")].copy()
    if quiet.empty:
        quiet = pd.DataFrame([dict(batch="S",method="QUIET95",status="NOT_RUN" if dev or smoke else
                                   "INSUFFICIENT" if "S" in data else "INCOMPLETE",
                                   reason="new S only" if dev or smoke else "no calibration")])
    else:
        quiet["status"] = np.select([quiet.normal_n.eq(0),quiet.normal_rate.le(.05)],
                                   ["INSUFFICIENT","PASS"],default="FAIL")
    out["quiet95"] = quiet
    out["sensitivity"] = pd.concat([out.get("sensitivity",pd.DataFrame()),
                                     out["contrasts"].query("metric=='one_to_one'")],ignore_index=True)
    assert set(out)==set(SUMMARY)
    sparse = {}
    for b,frames in data.items():
        if b.startswith("R_"):
            hidden = suppressed(frames[0].groupby("lineage_group").key.nunique())
            if hidden:
                sparse[b] = hidden
    for name,frame in out.items():
        frame = frame.copy()
        assert not {"key","name","pair","block","start","end","event_id","input_sha256"} & set(frame)
        frame["exposure"] = "DEV / exposed" if dev else "test" if smoke else "registered"
        if "batch" in frame and "scope" not in frame:
            frame["scope"]=frame.batch
        if "source" in frame and "lineage_group" not in frame:
            frame["lineage_group"]=frame.source
        if dev and "batch" in frame:
            restricted = frame[frame.batch.str.startswith("R_")]
            if not restricted.empty:
                restricted.to_csv(root/"private"/(name+".csv.gz"),index=False,na_rep="NA")
        frame = publishable(frame,sparse)
        if "batch" not in frame:
            frame["batch"]=frame.scope
        if "source" not in frame:
            frame["source"]=frame.get("lineage_group","ALL")
        if "lineage_group" not in frame:
            frame["lineage_group"]=frame.source
        if "T" not in frame:
            frame["T"]="ALL"
        frame.to_csv(dest/(name+".csv"),index=False,na_rep="NA")
    print("summary",len(out["contrasts"]),"contrasts",len(out["decisions"]),"decisions",flush=True)
    if not dev and any(r["status"]=="INCOMPLETE" for r in errors):
        raise ValueError("INCOMPLETE: see coverage.csv and errors.csv")
    return out


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)
