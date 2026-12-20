"""Verify the sealed inventory and all three prediction streams before truth()."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from datetime import datetime,timezone
from functools import lru_cache
import gzip
import hashlib
import importlib.util
import io
import itertools
import json
from multiprocessing import Pool
import os
from pathlib import Path
import traceback

import numpy as np
import pandas as pd

import calibrate
import detect as d

EU_SHA = "1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae"
SIZES = ("one","two60","long")
S_BATCHES = ("S4","S5","S6")
ID = ["batch","source","lineage_group","arm","direction","policy"]
SETTING = ID+["alpha"]
COUNTS = ("TP FP FN events covered repeated alerts inside outside normal_points normal_fp "
          "normal_alerted normal_n injected_fp tp11 fp11 fn11 peak A_peak series "
          "parents deleted deleted_fp deleted_overlap lost_last lost_peak rescued rescued_fp "
          "rescued_events rescued_peak rescued_inside rescued_outside multi_segments shared_events "
          "split_events missed_all separated").split()
CAP = "N C K_any K_pick P uncovered shared_limit candidate_gap selection_gap".split()
NAMES = ("alarms","markers","decisions")
COLUMNS = (d.ALARM_COLUMNS,d.MARKER_COLUMNS,d.DECISION_COLUMNS)
digest = calibrate.digest


@lru_cache(maxsize=1)
def author():
    path = Path(os.environ.get("AD_EVALUATOR",
                               "~/vlm4ts_phase_r/VLM4TS/src/evaluation/evaluation_utils.py")).expanduser()
    if digest(path)!=EU_SHA:
        raise ValueError("author evaluator SHA")
    spec = importlib.util.spec_from_file_location("eu",path)
    eu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eu)
    return eu


def closed(ix):
    return [(a,b-1) for a,b in ix]


def match(graph,subset):
    """Maximum matching on two sorted, internally disjoint interval sets.

    Edges cannot cross (also true for any subset of candidate edges). The
    first edge can replace either incident edge of an optimum, never both.
    """
    last,n = -1,0
    for j in subset:
        for parent in graph[j]:
            if parent>last:
                last,n = parent,n+1
                break
    return n


def count(bounds,events):
    graph = [[i for i,(a,b) in enumerate(bounds) if a<t and s<b] for s,t in events]
    return (sum(map(len,graph)),len(bounds)-len(set(itertools.chain.from_iterable(graph))),
            graph.count([]),match(graph,range(len(events))))


def lag(a,b):
    x = a[32:-32]
    if len(x)<2:
        return None,None,None,None,"short"
    if x.min()==x.max():
        return None,None,None,None,"constant"
    x = x-x.mean()
    den = x@x
    scores = []
    for k in range(-32,33):
        y = b[32+k:len(b)-32+k]
        if y.min()==y.max():
            return None,None,None,None,"constant"
        y = y-y.mean()
        scores.append((x@y)/np.sqrt(den*(y@y)))
    assert np.isfinite(scores).all()
    return int(np.argmax(scores))-32,max(scores),scores[32],scores[48],"ok"


def size(w):
    return "one" if w==1 else "two60" if w<=60 else "long"


def subsets(truth,shared):
    groups = defaultdict(list)
    groups["all",0] = list(range(len(truth)))
    for j,(a,b) in enumerate(truth):
        groups[size(b-a),0].append(j)
        groups["width",b-a].append(j)
        if j in shared:
            groups["shared",0].append(j)
    return groups


def capacity(graph,pick,hits,sub):
    n,c = len(sub),sum(bool(graph[j]) for j in sub)
    ka,kp = match(graph,sub),match(pick,sub)
    p = sum(hits[j] for j in sub)
    assert 0<=p<=kp<=ka<=c<=n
    return dict(N=n,C=c,K_any=ka,K_pick=kp,P=p,uncovered=n-c,shared_limit=c-ka,
                candidate_gap=ka-kp,selection_gap=kp-p)


def ids(items):
    return ";".join(map(str,items)) or "-"


def assess(v,y,prediction,eu,projection=None,calibration=None,audit=False):
    alarms,markers,decisions = prediction
    masks,marks = defaultdict(list),defaultdict(dict)
    for alarm,r in zip(alarms,decisions,strict=True):
        assert all(alarm[c]==r[c] for c in d.ID)
        key = tuple(r[c] for c in d.ID[:3])
        assert r["parent_id"]==len(masks[key])
        masks[key].append({**alarm,**r})
    for r in markers:
        key = tuple(r[c] for c in d.ID)
        assert r["marker"] not in marks[key]
        marks[key][r["marker"]] = r["peak"]
    truth = d.intervals(y)
    n,neg = len(truth),len(y)-int(y.sum())
    series,events,widths = [],[],[]
    for direction,alpha in itertools.product(d.DIRECTIONS,d.ALPHAS):
        refs = {}
        for arm in d.AUDIT_ARMS if audit else d.ARMS:
            k = arm,direction,alpha
            parents = masks.pop(k,[])
            names = d.locators(arm,alpha)
            peaks = {}
            for r in parents:
                i = r["parent_id"]
                peaks[i] = marks.pop((*k,i))
                assert tuple(peaks[i])==names
                assert all(0<=r["start"]<=p<r["end"]<=len(y) for p in peaks[i].values())
            policies = d.POLICIES if arm in d.MAIN else ("raw",)
            if alpha==.1 and arm in d.MAIN and (len(y),arm,direction) in (calibration or {}):
                policies += ("cal95",)
            for policy in policies:
                base = dict(arm=arm,direction=direction,alpha=alpha,policy=policy,
                            mask_id=f"{arm}:{direction}:{alpha}:{policy}")
                kept = {r["parent_id"]:(r["start"],r["end"]) for r in parents if r[policy]==1}
                bounds = list(kept.values())
                assert all(b<c for (_,b),(c,_) in zip(bounds,bounds[1:]))
                if policy=="raw":
                    assert len(bounds)==len(parents)
                elif alpha!=.1:
                    assert len(bounds)==len(parents) and all(r["core"] for r in parents)
                if policy=="guard":
                    assert all(r["weak"]<=r["guard"] and r["rescued"]==r["guard"]-r["weak"]
                               for r in parents)
                if policy=="quota":
                    assert len(bounds)==sum(r["guard"] for r in parents)
                tp,fp,fn,ka = count(bounds,truth)
                if arm=="A" and policy=="raw":
                    value = v["A"] if direction=="F" else d.Bi(v["A"])
                    actual,q,_ = eu.compute_detection_intervals(value,alpha,smoothing=direction=="F")
                    assert actual==closed(bounds) and all(r["threshold"]==q for r in parents)
                    ref = eu.window_wise_metrics(closed(truth),actual)
                    assert (tp,fp,fn)==tuple(ref[c] for c in ("TP","FP","FN"))
                    for name in ("A","LGM_0"):
                        same = [b for i,b in kept.items() if name in peaks[i]]
                        assert same==bounds and count(same,truth)==(tp,fp,fn,ka)
                inside = sum(int(y[a:b].sum()) for a,b in bounds)
                outside = sum(b-a for a,b in bounds)-inside
                graph = [[i for i,(a,b) in kept.items() if a<t and s<b] for s,t in truth]
                degree = defaultdict(int)
                for i in itertools.chain.from_iterable(graph):
                    degree[i] += 1
                shared = {j for j,g in enumerate(graph) if any(degree[i]>1 for i in g)}
                pick,hit,cov = [],[],[]
                here = []
                for j,((s,t),g) in enumerate(zip(truth,graph,strict=True)):
                    found = {name:[i for i in g if s<=peaks[i][name]<t] for name in names}
                    pick.append(sorted(set().union(*(found[name] for name in ("L","G","M_0","LGM_0")))))
                    hit.append(int(bool(found["LGM_0"])))
                    cov.append(int(bool(g)))
                    e = dict(base,event_id=j,width=t-s,length_class=size(t-s),related=ids(g),
                             covered=cov[-1],peak=hit[-1],shared=int(j in shared),repeated=max(0,len(g)-1))
                    for name,idx in found.items():
                        e[name] = int(bool(idx))
                        e["marked_"+name] = ids(idx)
                    e["bits"] = 4*e["L"]+2*e["G"]+e["M_0"]
                    here.append(e)
                for (length,width),sub in subsets(truth,shared).items():
                    cap = capacity(graph,pick,hit,sub)
                    if length=="all":
                        assert ka==cap["K_any"]
                    for name in names:
                        assert sum(here[j][name] for j in sub)<=cap["K_any"]
                    widths.append(dict(base,length_class=length,width=width,**cap))
                assert sum(cov)==n-fn and sum(map(len,graph))==tp
                assert sum(not y[a:b].any() for a,b in bounds)==fp
                row = dict(base,TP=tp,FP=fp,FN=fn,events=n,covered=n-fn,repeated=tp-(n-fn),
                           alerts=len(bounds),inside=inside,outside=outside,normal_points=neg,
                           normal_fp=fp if not n else 0,normal_alerted=int(not n and fp>0),
                           normal_n=int(not n),injected_fp=fp if n else 0,tp11=ka,
                           fp11=len(bounds)-ka,fn11=n-ka,marker="LGM_0",peak=sum(hit),
                           A_peak=sum(e["A"] for e in here) if "A" in names else None,series=1,
                           parents=len(parents),multi_segments=sum(v>1 for v in degree.values()),
                           shared_events=len(shared),split_events=sum(len(g)>1 for g in graph),
                           missed_all=int(n>0 and fn==n),
                           separated=int(n>1 and not shared and all(len(g)==1 for g in graph)))
                if projection:
                    s,t = projection
                    row["projected_cover"] = int(any(a<t and s<b for a,b in bounds))
                    for name in ("LGM_0","A"):
                        if name in names:
                            row["projected_"+name] = int(any(s<=peaks[i][name]<t for i in kept))
                refs[arm,policy] = row,here
                raw,old = refs[arm,"raw"]
                deleted = [(r["start"],r["end"]) for r in parents if r["parent_id"] not in kept]
                deleted_fp = sum(not y[a:b].any() for a,b in deleted)
                row.update(deleted=len(deleted),deleted_fp=deleted_fp,deleted_overlap=len(deleted)-deleted_fp,
                           lost_last=raw["covered"]-row["covered"],lost_peak=raw["peak"]-row["peak"])
                assert fp==raw["FP"]-deleted_fp and fn==raw["FN"]+row["lost_last"]
                assert all(e["covered"]<=r["covered"] and e["peak"]<=r["peak"] for e,r in zip(here,old))
                weak = refs[arm,"weak"][0] if policy=="guard" else row
                for col,target in zip(("alerts","FP","covered","peak","inside","outside"),
                                      ("rescued","rescued_fp","rescued_events","rescued_peak",
                                       "rescued_inside","rescued_outside")):
                    row[target] = row[col]-weak[col]
                    assert row[target]>=0
                if policy=="guard":
                    assert row["rescued"]==sum(r["rescued"] for r in parents)
                series.append(row)
                events.extend(here)
        for (arm,policy),(_,here) in refs.items():
            for j,e in enumerate(here):
                for label,ref in (("orig",("A","raw")),("parent",(arm,"raw")),
                                  ("same_policy",("A",policy)),("AB",("A+B","raw")),
                                  ("AM0",("A+D000","raw")),("AD",("A+D111","raw"))):
                    if ref not in refs:
                        continue
                    other = refs[ref][1][j]
                    e["cov_"+label] = other["covered"]
                    e["hit_"+label] = other["A" if label=="orig" else "peak"]
                    e["cover_cell_"+label] = 2*other["covered"]+e["covered"]
                    e["peak_cell_"+label] = 2*e["hit_"+label]+e["peak"]
                e["hit_A3P"] = refs["A","raw"][1][j]["peak"]
                e["peak_cell_A3P"] = 2*e["hit_A3P"]+e["peak"]
                if policy=="guard":
                    for p in ("weak","quota"):
                        other = refs[arm,p][1][j]
                        e["cov_"+p],e["hit_"+p] = other["covered"],other["peak"]
    assert not masks and not marks
    return series,events,widths


def scores(t):
    t = t.copy()
    for prefix,cols in [("",["TP","FP","FN"]),("match_",["tp11","fp11","fn11"])]:
        tp,fp,fn = (t[k] for k in cols)
        t[prefix+"P"] = tp/(tp+fp)
        t[prefix+"R"] = tp/(tp+fn)
        den = 2*tp+fp+fn
        t[prefix+"zero_den"] = den.eq(0).astype(int)
        t[prefix+"F1"] = 2*tp/den.clip(lower=1)
    t["outside_rate"] = t.outside/t.normal_points
    t["normal_rate"] = t.normal_alerted/t.normal_n
    return t


def thresholds(series):
    t = scores(series.groupby(SETTING,as_index=False)[COUNTS].sum(min_count=1))
    full = t[t.policy!="cal95"]
    assert full.groupby(ID).size().eq(3).all()
    for f in ("F1","match_F1"):
        t[f+"max"] = full.groupby(ID)[f].transform("max")
        best = t[t[f]==t[f+"max"]].sort_values("alpha",ascending=False).groupby(ID).alpha
        t = t.join(best.first().rename(f+"_alpha"),on=ID)
        t = t.join(best.agg(lambda s:";".join(map(str,s))).rename(f+"_ties"),on=ID)
    assert (t.TP==t.covered+t.repeated).all() and (t.FN==t.events-t.covered).all()
    assert (t.normal_fp+t.injected_fp==t.FP).all()
    return t


def paired(s):
    keys = SETTING+["pair","T","width","strength","sign"]
    if "condition" in s:
        keys.extend(["condition","block","h","s","r","platform_v"])
    fields = ["projected_cover","projected_LGM_0","projected_A","FP","FN","outside","inside","key"]
    n,i = (s[s.side==side].set_index(keys)[fields] for side in ("normal","injected"))
    assert n.index.is_unique and n.index.sort_values().equals(i.index.sort_values())
    out = n.add_prefix("normal_").join(i.add_prefix("injected_")).reset_index()
    for name in ("cover","LGM_0","A"):
        a,b = (out[side+"_projected_"+name] for side in ("normal","injected"))
        valid = a.notna() & b.notna()
        out.loc[valid,name+"_cell"] = np.choose((2*a[valid]+b[valid]).astype(int),
                                                ["neither","injected_only","normal_only","both"])
    return out


def read_points(work,m,r):
    path = work/"local"/(m["key"]+".npz")
    assert digest(path)==r["npz_sha256"]
    assert all(m[k]==r[k] for k in ("T","key","windows","input_sha256")) and r["batch"]==m["cohort"]
    with np.load(path,allow_pickle=False) as f:
        assert len(f.files)==len(d.POINTS) and set(f.files)==set(d.POINTS)
        v = dict(f)
    assert all(x.flags.c_contiguous and x.dtype.str=="<f8" and x.shape==(m["T"],)
               and np.isfinite(x).all() for x in v.values())
    assert {k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in v.items()}==r["scores"]
    assert {k:dict(shape=list(x.shape),dtype=x.dtype.str) for k,x in v.items()}==r["arrays"]
    return v


def ordered(fn,jobs,workers):
    if workers==1:
        yield from map(fn,jobs)
    else:
        with Pool(workers) as pool:
            yield from pool.imap(fn,jobs)


def replay_one(job):
    work,m,r,cal = job
    v = read_points(work,m,r)
    constant = [k for k,x in v.items() if x.min()==x.max()]
    chunks = []
    for rows,columns in zip(d.predict(v,m["T"],cal),COLUMNS,strict=True):
        buf = io.StringIO()
        w = csv.writer(buf,lineterminator="\n")
        w.writerows([m["cohort"],m["key"],*(format(r[c],".17g") if isinstance(r[c],float)
                                           else r[c] for c in columns)] for r in rows)
        chunks.append((len(rows),buf.getvalue().encode()))
    return constant,chunks


def verify(work,batch,expected,checks,workers=1,calibration=None):
    import cohorts
    import scores as storage
    actual = checks["actual_sha256"] = digest(work/"seal.json")
    if actual!=expected:
        raise ValueError("seal SHA mismatch")
    seal = json.loads((work/"seal.json").read_bytes())
    cfg = seal["config"]
    assert seal["batch"]==cfg["batch"]==batch and cfg["seed"]==cohorts.SEEDS[batch]
    assert seal["plan_sha"]==cfg["plan_sha"]==storage.PLAN_SHA
    assert seal["protocol_sha256"]==cfg["protocol_sha256"]==digest(cohorts.PROTOCOL)
    assert digest(work/"predict_config.json")==seal["predict_config_sha256"]
    assert storage.dump(cfg)==(work/"predict_config.json").read_bytes()
    storage.verify_code(seal)
    storage.verify_code(cfg)
    path = Path(calibration or calibrate.PATH)
    h = seal["calibration_sha256"]
    assert cfg.get("calibration_sha256",h)==h
    if h:
        assert digest(path)==h
    cal = calibrate.load(path) if h and batch in S_BATCHES else None
    if batch in S_BATCHES:
        checks["cal95_missing"] = [list(k) for k in itertools.product(
            (1440,2880,5760),d.MAIN,d.DIRECTIONS) if k not in (cal or {})]
    assert digest(work/"manifest.csv")==seal["manifest_sha256"]
    m = storage.read_manifest(work/"manifest.csv")
    assert m.to_dict("records")==seal["manifest"]
    assert storage.manifest_hash(m)==cfg["manifest_sha256"]
    assert m.status.isin(["ok","resumed"]).all() and not seal["failed"]
    assert len(m)==m.key.nunique()==cohorts.PLAN["expected_series"][batch]
    assert m.key.tolist()==seal["success"]
    assert set(m.key)=={p.stem for p in (work/"local").glob("*.npz")}
    checks.update(expected=len(m),resumed=seal["resumed"],excluded=[],failed=[],calibration_sha256=h)
    paths = [work/"predictions"/(k+".csv.gz") for k in NAMES]
    assert {p.name:digest(p) for p in paths}==seal["predictions"]
    checks["phase"] = "replay"
    constants,nonfinite = {},{}
    with ExitStack() as stack:
        readers = [stack.enter_context(gzip.open(p,"rb")) for p in paths]
        for reader,cols in zip(readers,COLUMNS):
            assert reader.readline()==(",".join(["batch","key",*cols])+"\n").encode()
        counts = [0]*3
        jobs = []
        for meta,r in zip(seal["manifest"],seal["receipts"],strict=True):
            assert r["batch"]==batch and r["key"]==meta["key"]
            if r["nonfinite"]:
                nonfinite[r["key"]] = r["nonfinite"]
            jobs.append((work,meta,r,cal))
        for key,(const,chunks) in zip(seal["success"],ordered(replay_one,jobs,workers),strict=True):
            checks["key"] = key
            if const:
                constants[key] = const
            for i,(n,rows) in enumerate(chunks):
                observed = readers[i].read(len(rows))
                if observed!=rows:
                    checks["file"] = NAMES[i]
                    for j,(x,y) in enumerate(itertools.zip_longest(rows.splitlines(),observed.splitlines())):
                        if x!=y:
                            checks.update(line=counts[i]+j+2,expected_row=(x or b"").decode(),
                                          observed_row=(y or b"").decode(errors="replace"))
                            break
                    raise ValueError("prediction row mismatch")
                counts[i] += n
        assert all(not reader.read(1) for reader in readers)
    checks.pop("key")
    checks.update({k+"_rows":n for k,n in zip(("alarm","marker","decision"),counts)})
    checks.update(seal="PASS",replay="PASS",constants=constants,nonfinite=nonfinite,finite="PASS",
                  aliases="PASS",series=len(m),arrays=len(m)*len(d.POINTS),verified_utc=utc())
    return seal,cal


def score_one(job):
    work,m,r,info,cal,audit = job
    batch,key = m["cohort"],m["key"]
    y = info["y"]
    assert m["source"]==info["family"] and m["T"]==info["T"]==len(y)
    assert m["pair"]==info["pair"] and info["events"]==d.intervals(y)
    v = read_points(work,m,r)
    pred = d._predict(v,len(y),None,d.AUDIT_ARMS) if audit else d.predict(v,len(y),cal)
    proj = None
    if info["side"] in ("normal","injected") and batch!="CLOSE":
        proj = info["start"],info["end"]
        assert info["events"]==([proj] if info["side"]=="injected" else [])
    s,e,w = assess(v,y,pred,author(),proj,cal,audit)
    meta = dict(batch=batch,source=m["source"],lineage_group=m["source"],key=key)
    extra = {k:info[k] for k in ("T","pair","side","block","width","sign","strength",
                                 "condition","h","s","r","i","p","gap") if k in info}
    if "condition" in extra:
        inverse = info["condition"]=="inside" or (info["condition"]=="cross" and info["r"]%2)
        extra["platform_v"] = -info["s"] if inverse else info["s"]
    if batch=="CLOSE":
        extra.update(pattern=ids(info["pattern"]),amplitudes=ids(info["amplitudes"]))
    for row in s:
        row.update(meta,seed=m["seed"],**extra)
    for row in e:
        row.update(meta,T=m["T"])
    for row in w:
        row.update(meta)
    lead,best,zero,c16,reason = lag(v["D111"],v["D000"])
    return s,e,w,dict(meta,lead=lead,corr=best,corr0=zero,corr16=c16,reason=reason)


def collect(work,seal,truth,cal,workers,audit=False):
    assert set(truth)==set(seal["success"])
    jobs = [(work,m,r,truth[m["key"]],cal,audit)
            for m,r in zip(seal["manifest"],seal["receipts"],strict=True)]
    s,e,w,l = [],[],[],[]
    for series,events,widths,lead in ordered(score_one,jobs,workers):
        s.extend(series)
        e.extend(events)
        w.extend(widths)
        l.append(lead)
    return tuple(pd.DataFrame(x) for x in (s,e,w,l))


def utc():
    return datetime.now(timezone.utc).isoformat()


def run(work,batch,expected,workers=1,calibration=None):
    if not __debug__ or workers<1:
        raise RuntimeError("Assertions and positive worker count required")
    import cohorts
    import scores as storage
    path = work/"checks.json"
    with path.open("x") as f:
        checks = dict(batch=batch,workers=workers,phase="verify",status="INCOMPLETE",start_utc=utc())
        try:
            seal,cal = verify(work,batch,expected,checks,workers,calibration)
            checks["phase"] = "evaluation"
            assert storage.manifest_hash(cohorts.manifest(batch))==seal["config"]["manifest_sha256"]
            author()
            checks["reveal_utc"] = utc()
            truth = cohorts.truth(batch)
            s,e,w,lags = collect(work,seal,truth,cal,workers)
            checks.update(phase="tables",author=len(truth)*6,peak_bounds="PASS",capacity="PASS",
                          unchanged_intervals="PASS",gain_lost="PASS",fp_controls="PASS",
                          strict_identity="PASS",guard_superset="PASS",exact_width="PASS")
            frames = tables(s,e,w,batch)
            frames["per_series"] = frames["per_series"].merge(lags,on=["batch","source","lineage_group","key"],
                                                               validate="many_to_one")
            checks.update(source_totals="PASS",maxima="PASS",pairs=frames["pairs"].pair.nunique()
                          if "pairs" in frames else 0,blocks=s.block.nunique() if batch in ("CLOSE","Q2") else 0)
            dest = work/"tables"
            dest.mkdir()
            checks["tables"] = {}
            for name,frame in frames.items():
                p = dest/(name+".csv.gz")
                frame.to_csv(p,index=False,na_rep="NA",compression=dict(method="gzip",compresslevel=4,mtime=0))
                checks["tables"][p.name] = dict(rows=len(frame),sha256=digest(p))
            checks.update(status="PASS",phase="done")
        except Exception as exc:
            checks["error"] = type(exc).__name__
            checks["trace"] = [f"{Path(t.filename).name}:{t.lineno}" for t in traceback.extract_tb(exc.__traceback__)]
            raise
        finally:
            checks["end_utc"] = utc()
            json.dump(checks,f,indent=2)
            print(batch,checks["status"],checks["phase"],flush=True)
    return checks


def tables(s,e,w,batch):
    assert not s.duplicated(SETTING+["key"]).any()
    assert not e.duplicated(SETTING+["key","event_id"]).any()
    t = thresholds(s)
    by_side = s.groupby(SETTING+["side"])[COUNTS].sum(min_count=1).groupby(SETTING).sum(min_count=1)
    pd.testing.assert_frame_equal(by_side,t.set_index(SETTING)[COUNTS].sort_index())
    again = 2*by_side.TP/(2*by_side.TP+by_side.FP+by_side.FN).clip(lower=1)
    assert again.equals(t.set_index(SETTING).F1.sort_index())
    widths = w.groupby(SETTING+["length_class","width"],as_index=False)[CAP].sum()
    totals = widths[widths.length_class=="all"].set_index(SETTING)
    for c,field in (("N","events"),("C","covered"),("P","peak"),("K_any","tp11")):
        assert totals[c].equals(t.set_index(SETTING)[field])
    for subset in (widths.length_class.isin(SIZES),widths.length_class=="width"):
        got = widths[subset].groupby(SETTING)[["N","C","P"]].sum()
        assert got.equals(totals.loc[totals.N>0,["N","C","P"]])
    assert e.covered.sum()==t.covered.sum() and e.peak.sum()==t.peak.sum()
    assert e.repeated.sum()==t.repeated.sum() and len(e)==t.events.sum()
    for col in ("covered","peak","repeated"):
        assert e.groupby(SETTING)[col].sum().equals(t.set_index(SETTING)[col])
    out = dict(per_series=scores(s),events=e,by_source=t,widths=widths,
               by_length=scores(s.groupby(SETTING+["T"],as_index=False)[COUNTS].sum(min_count=1)))
    if batch!="CLOSE" and not batch.startswith("R_"):
        out["pairs"] = paired(s)
    if batch=="Q2":
        assert s.block.nunique()==96 and out["pairs"].pair.nunique()==272
        out["blocks"] = out["pairs"].sort_values(["block","condition"],kind="stable")
    if batch=="CLOSE":
        assert s.block.nunique()==112 and s.groupby(SETTING+["block"]).size().eq(6).all()
        assert s[s.side=="normal"].groupby(SETTING+["block"]).size().eq(1).all()
        assert s.loc[s.side=="injected","gap"].isin([1,4,16,60,240]).all()
        out["widths"] = w
        out["blocks"] = out["per_series"].sort_values(["block","gap"],kind="stable")
    return out


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("batch")
    p.add_argument("expected")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--calibration",type=Path)
    run(**vars(p.parse_args()))
