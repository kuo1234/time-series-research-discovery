"""tri-v1 paired estimates. CLI: stats.py ROOT [SUMMARY_DIR]."""
from collections import defaultdict
from functools import lru_cache
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import detect as d
import evaluate as ev

S_BATCHES = ev.S_BATCHES
METHOD = ["arm","direction","policy"]
PAIR_SEED,GROUP_SEED,NBOOT = 4217401,4217402,10000
LEVELS = ("0.1","0.01","0.001","max")
METRICS = ("author","one_to_one")
INDEX = (("A+D000","A+D111"),("A00+D000","A00"),("A00","A"),("B00","B"),
         ("A00+B00","A00"),("B","A"),*(("A+"+k,"A+D000") for k in d.SHIFTS))
PRIMARY = ("A+B","Bi","raw","A","Bi","raw")
COMPARISON = METHOD+["ref","ref_direction","ref_policy"]


def claim(scope,numeric,eligible,groups,reason="",gap=""):
    if numeric in ("NOT_RUN","INCOMPLETE"):
        status = numeric
    elif not eligible or groups<4:
        status = "INSUFFICIENT"
    else:
        status = numeric
    return dict(scope=scope,numeric_status=numeric,eligible_independent=eligible,claim_status=status,
                denominator=f"{groups} event groups",eligibility_reason=reason,
                gap=gap or ("fewer than four event groups" if groups<4 else reason if not eligible else ""))


def real_claim(scope,all_groups,event_groups,eligible,reason):
    """Both populations must pass. Eligibility comes only from reviewed lineage."""
    if all_groups is None:
        return claim(scope,"NOT_RUN",False,0,reason)
    n = event_groups["groups"] if event_groups is not None else 0
    tests = {pop+"_"+k:r.get(k,np.nan) for pop,r in
             (("all",all_groups),("events",event_groups or {})) for k in ("delta","low","drop_min")}
    gaps = [k for k,v in tests.items() if not v>0]
    numeric = "INSUFFICIENT" if n<4 else status(not gaps)
    return claim(scope,numeric,eligible,n,reason,";".join(gaps))


def cross(s,r):
    if "INCOMPLETE" in (s,r):
        return "INCOMPLETE"
    if any(v in ("NOT_RUN","INSUFFICIENT") for v in (s,r)):
        return "INSUFFICIENT"
    return "PASS" if s==r=="PASS" else "FAIL"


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
    methods = sorted(set(zip(s.arm,s.direction,s.policy)))
    rng = np.random.Generator(np.random.PCG64(PAIR_SEED))
    batches = dict(zip(s.seed,s.batch))
    # Generate in seed, source, T order, then accumulate in background order
    # so only two resampled count tensors need to be resident.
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
                assert not full.loc[full.index.get_level_values("policy")!="cal95"].isna().any().any()
                # cal95 has no best or strict point. Unavailable lengths are excluded
                # for all cal95 contrasts by the completeness check in contrasts().
                a = full.fillna(0).to_numpy(float).reshape(len(pairs),-1)
                x += (frequencies[seed,src,T]@a).reshape(shape)
            pooled += x
            add(batches[seed],x)
        add("S",pooled)
    return {b:{m:x[:,i] for i,m in enumerate(methods)} for b,x in means.items()}


def comparisons():
    for direction in d.DIRECTIONS:
        def method(a,p="raw"):
            return a,direction,p
        for a,b in (*INDEX,("A+B","A+D000"),("A+D111","A")):
            yield method(a),method(b)
        yield method("A"),method("A")
        for a in d.MAIN:
            for p in (*d.POLICIES,"cal95"):
                x = method(a,p)
                for y in (method("A"),method(a),method("A",p),method("A+D111")):
                    if x!=y:
                        yield x,y
                if p=="guard":
                    for ref in ("weak","quota"):
                        yield x,method(a,ref)
    for a in d.MAIN:
        yield (a,"Bi","raw"),(a,"F","raw")
        if a!="A":
            yield (a,"Bi","raw"),("A","F","raw")
            yield ("delta_"+a,"Bi","raw"),("delta_"+a,"F","raw")


def contrasts(t,boot=None,population="all"):
    batch, = t.batch.unique()
    names = sorted(t.source.unique())
    block = batch in ("CLOSE","CLOSE_near","Q","Q2","SMOKE")
    rows = []
    for j,metric in enumerate(METRICS):
        for i,level in enumerate(LEVELS):
            col = ("F1","match_F1")[j]+("max" if i==3 else "")
            x = t[t.alpha==d.ALPHAS[i%3]]
            y = x.pivot(index="source",columns=METHOD,values=col).loc[names]
            totals = x.pivot(index="source",columns=METHOD,values="series").loc[names]
            vals = {k:y[k].to_numpy() for k in y if y[k].notna().all()
                    and totals[k].equals(totals["A","F","raw"])}
            samples = {k:v[:,i,j] for k,v in (boot or {}).items()}
            for z in (vals,samples) if samples else (vals,):
                for direction in d.DIRECTIONS:
                    for arm in d.MAIN[1:]:
                        z["delta_"+arm,direction,"raw"] = z[arm,direction,"raw"]-z["A",direction,"raw"]
            for m,ref in dict.fromkeys(comparisons()):
                if m not in vals or ref not in vals:
                    continue
                a,b = vals[m],vals[ref]
                is_a3p = m==ref
                if is_a3p:
                    assert np.array_equal(a,b)
                row = dict(batch=batch,metric=metric,alpha=level,population=population,
                           **dict(zip(COMPARISON,m+ref)),units="percentage_points",
                           output="A3P" if is_a3p else output(m),reference=output(ref),
                           target_F1=a.mean(),ref_F1=b.mean(),source_target=mapping(names,a),
                           source_ref=mapping(names,b),unit="block_descriptive" if block else
                           "dataset" if batch.startswith("R_") else "background",
                           **stability(100*(a-b),names,not block))
                if samples:
                    delta = 100*(samples[m]-samples[ref])
                    lo,hi = np.quantile(delta,[.025,.975],method="linear")
                    row.update(pair_unit="pair within seed/source/T",pair_seed=PAIR_SEED,
                               pair_draws=len(delta),pair_low=lo,pair_high=hi)
                rows.append(row)
    return pd.DataFrame(rows)


def output(method):
    arm,_,policy = method
    name = {"A":"ORIG" if policy=="raw" else "A3P","A+B":"AB3P","A+D000":"AM03P"}.get(arm,arm)
    return name if policy=="raw" else name+"+"+policy


def sensitivity(s,e,cut):
    t = ev.thresholds(s)
    t = t[t.policy=="raw"].copy()
    for length in ev.SIZES:
        sums = e[e.length_class==length].groupby(ev.SETTING)[["covered","peak","A"]].sum(min_count=1)
        t = t.join(sums.add_prefix(length+"_"),on=ev.SETTING)
        for k in ("covered","peak","A"):
            t[length+"_"+k] = t[length+"_"+k].fillna(0)
    keys = ["source","direction","alpha"]
    for ref in ("A","A00","A+D111"):
        base = t[t.arm==ref].set_index(keys)
        for k in ("F1","F1max","FP","FN","one_covered","one_peak","two60_covered","two60_peak"):
            t[k+"_minus_"+ref] = t[k]-t.join(base[k].rename("baseline"),on=keys).baseline
    t["macro_F1max"] = t.groupby(METHOD).F1max.transform("mean")
    t["macro_F1"] = t.groupby(METHOD+["alpha"]).F1.transform("mean")
    paired = contrasts(t)
    paired = paired[(paired.metric=="author") & (paired.direction==paired.ref_direction)]
    return pd.concat([t.assign(kind="threshold"),paired.assign(kind="contrast")],
                     ignore_index=True).assign(cut=cut,retained=s.key.nunique(),excluded=492-s.key.nunique())


def summaries(s,e,w,lags,dev=False,boot=None):
    import audit_tables
    batch, = s.batch.unique()
    real = batch.startswith("R_")
    t = ev.thresholds(s)
    c = contrasts(t,boot)
    if real:
        active = t[t.events>0]
        if not active.empty:
            other = (c.assign(population="event_groups") if len(active)==len(t)
                     else contrasts(active,population="event_groups"))
            c = pd.concat([c,other],ignore_index=True)
    loc,o,cap = audit_tables.locations(e,w)
    risk,controls = audit_tables.risk(s,e,real)
    mask = [(a,b) in INDEX for a,b in zip(c.arm,c.ref)]
    idx = c[mask].copy()
    idx["kind"] = "contrast"
    lag = lags.groupby(["batch","source","lineage_group"])[["lead","corr","corr0","corr16"]].agg(
        ["min","median","max","count"])
    lag.columns = ["_".join(k) for k in lag.columns]
    lag = lag.reset_index().assign(arm="D111",ref="D000",kind="raw_lag")
    if real:
        # Width counterexamples are separately registered in width_check.
        cap = cap[cap.length_class!="width"]
    return dict(contrasts=c,thresholds=t,location_by_mask=loc,capacity=cap,overlap=o,
                risk_by_arm=risk,controls=controls,index=pd.concat([idx,lag],ignore_index=True))


def status(ok):
    return "PASS" if ok else "FAIL"


def decisions(c,risk,smoke=False):
    rows = []
    synth = c[c.batch.isin((*S_BATCHES,"S")) & (c.metric=="author")]
    stable = {}
    for key,part in synth.groupby(COMPARISON+["alpha"]):
        r = dict(zip(COMPARISON+["alpha"],key))
        x = part.set_index("batch")
        fields = {}
        if set(x.index)==set((*S_BATCHES,"S")):
            fields = {k:x.loc[k,"delta"] for k in S_BATCHES}
            fields.update(x.loc["S",["delta","low","drop_min","pair_low"]].to_dict())
        numeric = status(all(v>0 for v in fields.values())) if fields else "INCOMPLETE"
        gap = ";".join(k for k,v in fields.items() if not v>0) if fields else "missing S batches"
        primary = key[:-1]==PRIMARY and key[-1]=="max"
        stable[key] = numeric
        dec = claim("S",numeric,bool(fields),4 if fields else 0,"new synthetic seeds only",gap)
        dec.update(denominator="3 seeds; 4 backgrounds; 864 pairs" if fields else f"{len(part)} batches",
                   output=part.output.iloc[0],reference=part.reference.iloc[0],
                   values=json.dumps(fields),test="stable_F1",primary=primary)
        rows.append({**r,**dec})
        if key[:-1]==PRIMARY:
            rows.append({**r,**claim("R_NEW","NOT_RUN",False,0,"no registered independent sources"),
                         "test":"stable_F1","primary":primary})
            rows.append({**r,**claim("S+R",cross(numeric,"NOT_RUN"),False,0,"R_NEW absent"),
                         "test":"cross_domain","primary":primary})
    if not synth.size:
        for scope,numeric in (("S","NOT_RUN" if smoke else "INCOMPLETE"),
                              ("R_NEW","NOT_RUN"),("S+R","INSUFFICIENT")):
            rows.append(dict(**dict(zip(COMPARISON,PRIMARY)),alpha="max",primary=True,test="stable_F1",
                             **claim(scope,numeric,False,0,"no independent run")))
    totals = risk[(risk.source=="ALL") & (risk["T"]=="ALL") & risk.alpha.isin([.1,.001])]
    totals = totals[totals.batch.isin(["S","CLOSE","CLOSE_near"])]
    checks = {}
    for r in totals.itertuples():
        base = dict(scope=r.batch,arm=r.arm,direction=r.direction,policy=r.policy,alpha=r.alpha,
                    ref=r.ref,ref_marker=r.ref_marker,ref_policy=r.ref_policy,comparison=r.comparison,
                    primary=False,denominator=f"{r.normal_n} normal; {r.one_events} single; "
                    f"{r.two60_events} 2-60; {r.long_events} long; {r.normal_points} normal points",
                    eligible_independent=r.batch=="S",eligibility_reason="new synthetic seeds only"
                    if r.batch=="S" else "shared background stress test")
        checks[r.batch,r.arm,r.direction,r.policy,r.alpha,r.comparison] = r
        for test,val in (("risk",r.risk_status),("short",r.short_status)):
            if test=="risk":
                gap = [k for k in ("FP","FN","outside","normal_fp","normal_alerted")
                       if getattr(r,"delta_"+k)>0 or (k=="FP" and r.delta_FP==0)]
                if not r.normal_n:
                    gap.append("no normal series")
            else:
                gap = [l+"_"+k for l in ev.SIZES[:2] for k in ("covered","peak")
                       if getattr(r,"delta_"+l+"_"+k)<0]
                if not min(r.one_events,r.two60_events):
                    gap.append("missing short class")
            rows.append(dict(base,test=test,numeric_status=val,claim_status=val,gap=";".join(gap),
                             normal_all_triggered=r.normal_all_triggered))
        if r.comparison=="orig" and r.policy=="raw":
            changes = [[getattr(r,l+"_peak")-getattr(r,l+"_"+name) for l in ev.SIZES]
                       for name in ("A_peak","local_peak")]
            result = status(all(min(v[:2])>=0 and max(v[:2])>0 for v in changes))
            if not min(r.one_events,r.two60_events):
                result = "INSUFFICIENT"
            rows.append(dict(base,test="fixed_mask_location",numeric_status=result,claim_status=result,
                             gap="long trade-off" if min(v[2] for v in changes)<0 else "",
                             values=json.dumps(changes)))
        if r.comparison=="orig" and r.policy=="cal95":
            part = risk[(risk.batch=="S") & (risk.arm==r.arm) & (risk.direction==r.direction)
                        & (risk.policy=="cal95") & (risk.source=="ALL") & (risk["T"]!="ALL")
                        & (risk.comparison=="orig")]
            result = status(part.cal95_target.eq("PASS").all()) if len(part)==3 else "INSUFFICIENT"
            rows.append(dict(base,test="cal95_each_T",numeric_status=result,claim_status=result,
                             gap=";".join(map(str,part.loc[part.cal95_target!="PASS","T"]))))
    for a,direction,p in itertools.product(d.MAIN,d.DIRECTIONS,d.POLICIES):
        if not checks:
            break
        tests = {}
        refs = ["orig","A3P"]+(["parent"] if p!="raw" else [])
        if p!="raw" and a!="A":
            refs.append("same_policy")
        for batch in ("S","CLOSE","CLOSE_near"):
            for ref in refs:
                row = checks.get((batch,a,direction,p,.1,ref))
                tests[batch+"_"+ref+"_short"] = row.short_status if row else "INCOMPLETE"
                if batch!="CLOSE_near" and ref!="A3P":
                    tests[batch+"_"+ref+"_risk"] = row.risk_status if row else "INCOMPLETE"
        for level in ("max","0.1"):
            tests[level] = stable.get((a,direction,p,"A",direction,"raw",level),
                                      "FAIL" if a=="A" and p=="raw" else "INCOMPLETE")
        result = next((k for k in ("INCOMPLETE","INSUFFICIENT","FAIL") if k in tests.values()),"PASS")
        rows.append(dict(scope="S+CLOSE",test="joint_candidate",arm=a,direction=direction,policy=p,
                         ref="A",ref_policy="raw",alpha=.1,primary=False,numeric_status=result,
                         eligible_independent=False,claim_status="INSUFFICIENT",
                         denominator="864 S pairs; 112 CLOSE blocks; 0 independent R groups",
                         eligibility_reason="synthetic and stress checks only; R_NEW absent",
                         gap=";".join(k for k,v in tests.items() if v!="PASS")))
    if checks:
        for arm,direction in itertools.product(d.MAIN,d.DIRECTIONS):
            same = stable.get((arm,direction,"raw","A",direction,"raw","max"),"INCOMPLETE")
            total = stable.get((arm,"Bi","raw","A","F","raw","max"),"INCOMPLETE")
            if direction=="Bi" and arm!="A":
                val = cross(same,total)
                rows.append(dict(scope="S",test="beats_released_forward",arm=arm,direction=direction,
                                 policy="raw",ref="A",ref_policy="raw",alpha="max",primary=False,
                                 numeric_status=val,claim_status=val,eligible_independent=True,
                                 denominator="3 seeds; 4 backgrounds; 864 pairs",
                                 eligibility_reason="synthetic only",gap=f"Bi vs Bi {same}; Bi vs F {total}"))
            if ("S",arm,direction,"cal95",.1,"orig") not in checks:
                rows.append(dict(scope="S",test="cal95_each_T",arm=arm,direction=direction,policy="cal95",
                                 alpha=.1,primary=False,numeric_status="INSUFFICIENT",claim_status="INSUFFICIENT",
                                 eligible_independent=True,denominator="0 complete comparisons",
                                 eligibility_reason="synthetic only",gap="missing calibrated cells"))
        for row in rows:
            if row["test"] not in ("risk","short") or row["alpha"]!=.1 or row["policy"]=="cal95":
                continue
            strict = checks.get((row["scope"],row["arm"],row["direction"],row["policy"],
                                 .001,row["comparison"]))
            if strict:
                value = getattr(strict,row["test"]+"_status")
                row["strict_reversal"] = row["numeric_status"]=="PASS" and value=="FAIL"
        for direction in d.DIRECTIONS:
            for level in LEVELS:
                for target,zero in (("A+B","A00+B00"),("A+D000","A00+D000")):
                    regular = stable.get((target,direction,"raw","A",direction,"raw",level))
                    symmetric = stable.get((zero,direction,"raw","A00",direction,"raw",level))
                    if regular and symmetric:
                        rows.append(dict(scope="S",test="index_robustness",arm=target,direction=direction,
                                         policy="raw",ref="A",ref_policy="raw",alpha=level,primary=False,
                                         numeric_status=cross(regular,symmetric),claim_status=cross(regular,symmetric),
                                         eligible_independent=True,denominator="3 seeds; 4 backgrounds; 864 pairs",
                                         eligibility_reason="synthetic only",
                                         gap=f"released {regular}; symmetric {symmetric}",
                                         index_sensitive=regular=="PASS" and symmetric=="FAIL"))
    return pd.DataFrame(rows)


def load(root,batch):
    import cohorts
    work = root/batch
    checks = json.loads((work/"checks.json").read_bytes())
    assert checks["status"]=="PASS" and checks["batch"]==batch
    assert ev.digest(work/"seal.json")==checks["actual_sha256"]
    seal = json.loads((work/"seal.json").read_bytes())
    expected = cohorts.PLAN["expected_series"][batch]
    assert checks["series"]==expected and not checks["failed"] and not checks["excluded"]
    for name,info in checks["tables"].items():
        assert ev.digest(work/"tables"/name)==info["sha256"]

    def table(name):
        return pd.read_csv(work/"tables"/(name+".csv.gz"),float_precision="round_trip",
                           dtype={"key":str,"pair":str,"block":str,"F1_ties":str,"match_F1_ties":str})

    s,e,w = map(table,("per_series","events","widths"))
    assert s.batch.eq(batch).all() and s.key.nunique()==expected
    assert not s.duplicated(["key",*METHOD,"alpha"]).any()
    assert s[s.policy!="cal95"].groupby("key").size().eq((len(d.ARMS)+9)*6).all()
    if batch in S_BATCHES:
        assert s.groupby(["source","T"]).pair.nunique().eq(24).all()
        assert s.groupby("width").pair.nunique().eq(48).all()
    pd.testing.assert_frame_equal(ev.thresholds(s),table("by_source"),check_exact=True,check_dtype=False)
    coverage = dict(batch=batch,expected=expected,actual=checks["series"],pairs=checks["pairs"],
                    blocks=checks["blocks"],npz=checks["series"],arrays=checks["arrays"],missing=0,
                    failed=0,excluded=0,resumed=len(checks["resumed"]),status="PASS",
                    seal_sha256=checks["actual_sha256"],calibration_sha256=seal["calibration_sha256"],
                    nonfinite_series=len(checks["nonfinite"]),constant_series=len(checks["constants"]))
    resources = pd.json_normalize(seal["resources"],sep="_").assign(
        batch=batch,evaluation_start=checks["start_utc"],evaluation_end=checks["end_utc"])
    return s,e,w,coverage,resources


def run(root,dest=None):
    import cohorts
    if not __debug__:
        raise RuntimeError("Run without -O")
    dest = dest or root/"summary"
    dest.mkdir()
    parts = defaultdict(list)
    coverage,errors,data = [],[],{}
    smoke = (root/"SMOKE").exists() and not any((root/b).exists() for b in cohorts.FORMAL)
    for batch in ("SMOKE",) if smoke else cohorts.FORMAL:
        try:
            s,e,w,cost,resources = load(root,batch)
        except Exception as exc:
            coverage.append(dict(batch=batch,status="INCOMPLETE",expected=cohorts.PLAN["expected_series"][batch]))
            errors.append(dict(batch=batch,status="INCOMPLETE",reason=type(exc).__name__))
            continue
        data[batch] = s,e,w
        coverage.append(cost)
        parts["resources"].append(resources)
    coverage.append(dict(batch="R_NEW",status="NOT_RUN",reason="no approved unseen sources"))
    pd.DataFrame(coverage).to_csv(dest/"coverage.csv",index=False,na_rep="NA")
    if not data:
        pd.DataFrame(errors).to_csv(dest/"errors.csv",index=False)
        raise ValueError("No verified tables")
    boot = {}
    if all(k in data for k in S_BATCHES):
        pool = [pd.concat(z,ignore_index=True) for z in zip(*(data[k] for k in S_BATCHES))]
        assert pool[0].key.nunique()==1728 and pool[0].pair.nunique()==864
        boot = paired_boot(pool[0])
        data["S"] = tuple(z.assign(batch="S") for z in pool)
    if "CLOSE" in data:
        s,e,w = data["CLOSE"]
        near = s[s.gap.isna()|s.gap.isin([1,4,16])].assign(batch="CLOSE_near")
        assert near.key.nunique()==448
        ne = e[e.key.isin(near.key)].assign(batch="CLOSE_near")
        # Exact matching for the near subset requires whole-sequence capacity
        # counts. The per-series graph is restricted only by removing sequences.
        nw = w[w.key.isin(near.key)].assign(batch="CLOSE_near")
        data["CLOSE_near"] = near,ne,nw
    for batch,(s,e,w) in data.items():
        lags = s.drop_duplicates("key")[["batch","source","lineage_group","lead","corr","corr0","corr16"]]
        tables = summaries(s,e,w,lags,boot=boot.get(batch))
        for name,t in tables.items():
            parts[name].append(t)
        if batch in ("Q2","CLOSE"):
            cols = ["condition","sign","strength","platform_v","width"] if batch=="Q2" else ["pattern","r","gap"]
            grouped = s.groupby(ev.SETTING+cols,dropna=False,as_index=False)[ev.COUNTS].sum(min_count=1)
            parts["sensitivity"].append(ev.scores(grouped).assign(unit="shared block"))
    out = {k:pd.concat(v,ignore_index=True) for k,v in parts.items()}
    out["decisions"] = decisions(out["contrasts"],out["risk_by_arm"],smoke)
    out["sensitivity"] = pd.concat([out.get("sensitivity",pd.DataFrame()),
                                    out["contrasts"].query("metric=='one_to_one'")],ignore_index=True)
    errors.append(dict(batch="R_NEW",status="NOT_RUN",reason="no approved unseen sources"))
    out["errors"] = pd.DataFrame(errors)
    for name,frame in out.items():
        frame.to_csv(dest/(name+".csv"),index=False,na_rep="NA")
    print("summary",len(out["contrasts"]),"contrasts",len(out["decisions"]),"decisions",flush=True)
    return out


if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)
