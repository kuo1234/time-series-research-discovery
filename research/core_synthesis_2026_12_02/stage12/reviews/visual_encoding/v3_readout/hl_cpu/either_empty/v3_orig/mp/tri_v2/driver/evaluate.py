"""Score only after all registered batches have passed replay."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
from functools import lru_cache
import gzip
import importlib.util
import itertools
import json
from multiprocessing import Pool
import os
from pathlib import Path
import resource
import time

import numpy as np
import pandas as pd
import calibrate
from calibrate import digest
import detect as d
from detect import ids

EU_SHA = "1bc86c8475c303c9232e96d3aaa0812ecd3908f3ddec391ec7caf962044626ae"
SIZES = ("one","two60","long")
S_BATCHES = ("S7","S8","S9")
ID = ["batch","lineage_group","method","direction"]
SETTING = ID+["alpha"]
STAGES = ("X","GUARD","TRIM","ADD","PICK","FULL")
COUNTS = ("TP FP FN events covered repeated alerts inside outside normal_points normal_fp "
          "normal_alerted normal_n injected_fp tp11 fp11 fn11 peak U_peak series empty "
          "normal_empty injected_n pure before between after multi_segments shared_events "
          "split_events long_split missed_all separated effective effective_marked both_marked "
          "cuts gap_cuts event_cuts long_cuts outer_cuts deleted_fp trim_new_fp extra_fp "
          "candidate_count candidate_outside candidate_recall split_extra_fp split_lost_inside "
          "trim_lost_inside adjacent_pairs shared_pairs").split()+[
              l+"_"+k for l in SIZES for k in ("events","covered","peak")]
CAP = ("N C K_any P uncovered shared_limit K4 Kwide P_PICK4 P_PICK candidate_gap "
       "selection_gap expansion recall4 recallwide recall_multi C4_count Cwide_count multi_count "
       "C4_outside Cwide_outside multi_outside segments").split()
CUT = "batch key source lineage_group T direction alpha method pool_id left right v kind gap event_id width adjacent effective both_marked".split()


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
    # Sorted, disjoint intervals on each side imply noncrossing edges.
    last,n = -1,0
    for j in subset:
        for parent in graph[j]:
            if parent>last:
                last,n = parent,n+1
                break
    return n


def edges(bounds,events):
    return [[i for i,(a,b) in enumerate(bounds) if a<t and s<b] for s,t in events]


def count(bounds,events):
    graph = edges(bounds,events)
    return (sum(map(len,graph)),len(bounds)-len(set(itertools.chain.from_iterable(graph))),
            graph.count([]),match(graph,range(len(events))))


def size(w):
    return "one" if w==1 else "two60" if w<=60 else "long"


def subsets(truth,shared):
    groups = defaultdict(list)
    groups["all",0] = list(range(len(truth)))
    groups["shared",0] = sorted(shared)
    for l in SIZES:
        groups[l,0] = []
    for j,(a,b) in enumerate(truth):
        groups[size(b-a),0].append(j)
        groups["width",b-a].append(j)
    return groups


def measure(alarms,truth,y):
    bounds = [(r["start"],r["end"]) for r in alarms]
    n = len(truth)
    assert all(0<=a<=r["peak"]<b<=len(y) and a<=r["U_peak"]<b for (a,b),r in zip(bounds,alarms))
    assert all(b<c for (_,b),(c,_) in zip(bounds,bounds[1:]))
    graph = edges(bounds,truth)
    degree = Counter(itertools.chain.from_iterable(graph))
    shared = {j for j,g in enumerate(graph) if any(degree[i]>1 for i in g)}
    tp,fp,fn,k = sum(degree.values()),len(bounds)-len(degree),graph.count([]),match(graph,range(n))
    marks = [{alarms[i]["peak"] for i in g if s<=alarms[i]["peak"]<t}
             for (s,t),g in zip(truth,graph)]
    u_hits = sum(any(s<=alarms[i]["U_peak"]<t for i in g) for (s,t),g in zip(truth,graph))
    inside = sum(int(y[a:b].sum()) for a,b in bounds)
    outside = sum(b-a for a,b in bounds)-inside
    before = sum(max(0,min(b,truth[0][0])-a) for a,b in bounds) if n else 0
    after = sum(max(0,b-max(a,truth[-1][1])) for a,b in bounds) if n else 0
    row = dict(TP=tp,FP=fp,FN=fn,events=n,covered=n-fn,repeated=tp-(n-fn),
        alerts=len(bounds),inside=inside,outside=outside,normal_points=len(y)-int(y.sum()),
        normal_fp=fp if not n else 0,normal_alerted=int(not n and fp>0),normal_n=int(not n),
        injected_n=int(bool(n)),normal_empty=int(not n and not fp),empty=int(not bounds),
        injected_fp=fp if n else 0,tp11=k,fp11=len(bounds)-k,fn11=n-k,
        peak=sum(map(bool,marks)),U_peak=u_hits,series=1,pure=outside if not n else 0,before=before,
        between=outside-before-after if n else 0,after=after,multi_segments=sum(v>1 for v in degree.values()),
        shared_events=len(shared),split_events=sum(len(g)>1 for g in graph),
        long_split=sum(len(g)>1 and t-s>60 for g,(s,t) in zip(graph,truth)),
        missed_all=int(n>0 and fn==n),separated=int(n>1 and not shared and all(len(g)==1 for g in graph)),
        adjacent_pairs=max(n-1,0),shared_pairs=sum(bool(set(a)&set(b)) for a,b in zip(graph,graph[1:])),
        both_marked=sum(bool(a and b) for a,b in zip(marks,marks[1:])),
        segments=ids(f'{r["start"]}:{r["end"]}:{r["peak"]}' for r in alarms))
    for l in SIZES:
        sub = [j for j,(s,t) in enumerate(truth) if size(t-s)==l]
        row.update({l+"_events":len(sub),l+"_covered":sum(bool(graph[j]) for j in sub),
                    l+"_peak":sum(bool(marks[j]) for j in sub)})
    assert row["peak"]<=k<=row["covered"] and row["between"]>=0
    return row,graph,marks,shared,bounds


def capacity(truth,results,alarms,pools,y,base):
    out = []
    for m in ("ADD","FULL"):
        row,graph,marks,shared,bounds = results[m]
        if m=="ADD":
            sets = [[pools[r["pool_id"]][k] for r in alarms[m]] for k in ("C4","wide","multi")]
            graphs = [[[i for i in g if any(s<=p<t for p in cs[i])] for (s,t),g in zip(truth,graph)]
                      for cs in sets]
            costs = {}
            for label,cs in zip(("C4","Cwide","multi"),sets):
                costs[label+"_count"] = sum(map(len,cs))
                costs[label+"_outside"] = sum(not y[t] for c in cs for t in c)
            for name,cs,g in zip(("PICK4","PICK","MULTI_ONLY"),sets,graphs):
                results[name][0].update(candidate_count=sum(map(len,cs)),
                    candidate_outside=sum(not y[t] for c in cs for t in c),candidate_recall=sum(map(bool,g)))
        for (label,w),sub in subsets(truth,shared).items():
            n,c = len(sub),sum(bool(graph[j]) for j in sub)
            ka,p = match(graph,sub),sum(bool(marks[j]) for j in sub)
            assert 0<=p<=ka<=c<=n
            x = dict(base,method=m,length_class=label,width=w,N=n,C=c,K_any=ka,P=p,
                     uncovered=n-c,shared_limit=c-ka,segments=len(bounds) if label=="all" else None)
            if m=="ADD":
                k4,kw = (match(g,sub) for g in graphs[:2])
                p4,pw = (sum(bool(results[k][2][j]) for j in sub) for k in ("PICK4","PICK"))
                assert p<=k4<=kw<=ka and p4<=k4 and pw<=kw
                x.update(K4=k4,Kwide=kw,P_PICK4=p4,P_PICK=pw,candidate_gap=ka-kw,
                         selection_gap=kw-pw,expansion=kw-k4)
                for k,g in zip(("recall4","recallwide","recall_multi"),graphs):
                    x[k] = sum(bool(g[j]) for j in sub)
                if label=="all":
                    x.update(costs)
            out.append(x)
    return out


def split_truth(truth,results,alarms,m,base,y):
    row,graph,marks,_,_ = results[m]
    # Each ablation has its own pre-split parents. Rejoin siblings only.
    parents = []
    for _,siblings in itertools.groupby(alarms[m],key=lambda x:x["pool_id"]):
        group = list(siblings)
        parents.append((group[0]["start"],group[-1]["end"]))
    if m in ("FULL","MIDPOINT"):
        assert parents==results["ADD"][4]
    if len(parents)==len(alarms[m]):
        return []
    orig = edges(parents,truth)
    effective = [j for j in range(len(truth)-1) if set(orig[j])&set(orig[j+1]) and
                 graph[j] and graph[j+1] and not set(graph[j])&set(graph[j+1])]
    row.update(effective=len(effective),effective_marked=sum(bool(marks[j] and marks[j+1]) for j in effective))
    cuts = []
    for i,(x,r) in enumerate(zip(alarms[m],alarms[m][1:])):
        if x["pool_id"]!=r["pool_id"]:
            continue
        v = x["end"]
        assert v+1==r["start"]
        event = next((j for j,(s,t) in enumerate(truth) if s<=v<t),None)
        gap = next((j for j in range(len(truth)-1) if truth[j][1]<=v<truth[j+1][0]),None)
        kind = "event" if event is not None else "gap" if gap is not None else "outer"
        width = truth[event][1]-truth[event][0] if event is not None else None
        separated = [j for j in effective if max(graph[j])<=i<min(graph[j+1])]
        cuts.append(dict(base,method=m,pool_id=x["pool_id"],left=x["peak"],right=r["peak"],v=v,
            kind=kind,event_id=event,width=width,adjacent=gap,
            gap=truth[gap+1][0]-truth[gap][1] if gap is not None else None,effective=int(bool(separated)),
            separated_pairs=ids(separated),both_marked=int(any(marks[j] and marks[j+1] for j in separated))))
    row.update(cuts=len(cuts),long_cuts=sum((x["width"] or 0)>60 for x in cuts),
               split_extra_fp=row["FP"]-sum(not y[a:b].any() for a,b in parents),
               split_lost_inside=sum(int(y[a:b].sum()) for a,b in parents)-row["inside"])
    for k in ("event","gap","outer"):
        row[k+"_cuts"] = sum(x["kind"]==k for x in cuts)
    assert len(cuts)==row["alerts"]-len(parents)
    assert row["event_cuts"]==row["split_lost_inside"] and row["split_extra_fp"]>=0
    assert row["effective"]<=sum(bool(set(a)&set(b)) for a,b in zip(orig,orig[1:]))
    return cuts


def normal_overlap(y,truth,results):
    bits = np.zeros(len(y),np.uint8)
    arms = ("ORIG","X","Y")
    for m,bit in zip(arms,(4,2,1)):
        row,_,_,_,bounds = results[m]
        for a,b in bounds:
            bits[a:b] |= bit
        for ref in arms:
            if m==ref:
                continue
            cnt = Counter()
            for a,b in bounds:
                if y[a:b].any():
                    continue
                hits = [(l,r) for l,r in results[ref][4] if l<b and a<r]
                fp = sum(not y[l:r].any() for l,r in hits)
                cnt["fp_overlap" if fp else "tp_extension" if hits else "isolated"] += 1
                cnt["all_edges"] += len(hits)
                cnt["fp_edges"] += fp
            assert sum(cnt[k] for k in ("fp_overlap","tp_extension","isolated"))==row["FP"]
            row["fp_"+ref] = json.dumps(cnt,sort_keys=True)
    regions = {"pure":bits} if not truth else {"before":bits[:truth[0][0]],
        "after":bits[truth[-1][1]:],"between":bits[truth[0][0]:truth[-1][1]][~y[truth[0][0]:truth[-1][1]]]}
    hist = {k:np.bincount(v,minlength=8).tolist() for k,v in regions.items()}
    assert sum(map(sum,hist.values()))==len(y)-y.sum()
    results["ORIG"][0]["normal_cells"] = json.dumps(hist)


def trace(base,truth,results,alarms,pools,props,y):
    out = []
    candidates = {k:set().union(*(pools[r["pool_id"]][k] for r in alarms["ADD"]))
                  for k in ("wide","C4","multi")}
    final = {r["peak"] for r in alarms["FULL"]}
    pick = {r["peak"] for r in alarms["PICK"]}
    detail = []
    for r in props:
        t = r["t"]
        detail.append(dict(origin=r["origin"],proposal_id=r["proposal_id"],reason=r["reason"],
            qualified=r["qualified"],revived_deleted=r["revived_deleted"],candidate=int(t in candidates["wide"]),
            source_pass=r["source_pass"],peak_pass=r["peak_pass"],inside=r["inside"],
            picked=int(t in pick),selected=int(t in final),in_event=int(y[t]),marked=int(y[t] and t in final)))
    results["FULL"][0]["proposal_truth"] = json.dumps(detail,separators=(",",":"))
    gains = []
    seen_cov = {j for j,g in enumerate(results["TRIM"][1]) if g}
    seen_peak = {j for j,g in enumerate(results["TRIM"][2]) if g}
    for r in alarms["ADD"]:
        if r["arm"]!="ADD":
            continue
        a,b = r["start"],r["end"]
        cov = {j for j,(s,t) in enumerate(truth) if a<t and s<b}
        hit = {j for j,(s,t) in enumerate(truth) if s<=r["peak"]<t}
        origins = sorted({p["origin"] for p in props if p["component_id"]==r["component_id"]})
        gains.append(dict(component_id=r["component_id"],origin=ids(origins),reason="component",
            FP=int(not cov),outside=b-a-int(y[a:b].sum()),gain_cov=len(cov-seen_cov),gain_peak=len(hit-seen_peak)))
        seen_cov.update(cov)
        seen_peak.update(hit)
    results["ADD"][0]["component_truth"] = json.dumps(gains)
    for j,(a,b) in enumerate(truth):
        e = dict(base,event_id=j,start=a,end=b,width=b-a,length_class=size(b-a))
        for m,(_,g,marks,shared,_) in results.items():
            e["cov_"+m],e["hit_"+m] = int(bool(g[j])),int(bool(marks[j]))
            e["related_"+m],e["points_"+m] = ids(g[j]),ids(sorted(marks[j]))
            e["U_points_"+m] = ids(alarms[m][i]["U_peak"] for i in g[j] if a<=alarms[m][i]["U_peak"]<b)
            e["shared_"+m],e["repeated_"+m] = int(j in shared),max(0,len(g[j])-1)
            for ref in ("ORIG","A3P","X","Y"):
                e["same_"+ref+"_"+m] = int(bool(marks[j]&results[ref][2][j]))
        for name,cs in candidates.items():
            e["candidate_"+name] = int(any(a<=p<b for p in cs))
        for flag in ("cov","hit"):
            for ref in ("A3P","ORIG","X","Y"):
                if ref in ("A3P","ORIG"):
                    e[f"{flag}_bits_{ref}"] = 4*e[flag+"_"+ref]+2*e[flag+"_X"]+e[flag+"_Y"]
                seq = STAGES if ref=="X" else [ref,*STAGES]
                e[f"{flag}_loss_{ref}"] = next((v for u,v in zip(seq,seq[1:])
                    if e[flag+"_"+u] and not e[flag+"_"+v]),"-")
                e[f"{flag}_recovered_{ref}"] = int(e[f"{flag}_loss_{ref}"]!="-" and e[flag+"_FULL"])
        assert e["cov_bits_ORIG"]==e["cov_bits_A3P"]
        e["hit_bits_four"] = 8*e["hit_ORIG"]+e["hit_bits_A3P"]
        for ref,origin in (("ORIG","Araw"),("A3P","A3"),("Y","Y3")):
            ts = results[ref][2][j]
            records = [r for r in props if r["origin"]==origin and r["t"] in ts]
            e["proposal_"+ref] = ids(f'{r["proposal_id"]}:{r["reason"]}' for r in records)
            e["passed_"+ref] = int(any(r["qualified"] for r in records))
            e["guarded_"+ref] = int(any(s<=t<end for s,end in results["GUARD"][4] for t in ts))
            e["trimmed_"+ref] = int(any(s<=t<end for s,end in results["TRIM"][4] for t in ts))
            e["blocked_"+ref] = int(any(r["reason"]=="touch_blocked" for r in records))
            e["budget_drop_"+ref] = int(any(r["reason"]=="budget_drop" for r in records))
            e["in_pool_"+ref] = int(bool(ts&candidates["wide"]))
            e["reason_"+ref] = ("not_marked" if not ts else "same" if ts&final else
                "replaced" if e["hit_FULL"] else "ranking" if e["candidate_wide"] else
                "no_candidate" if e["cov_ADD"] else ids(sorted({r["reason"] for r in records})))
        out.append(e)
    return out


def invariants(results,alarms,y,alpha):
    row = {k:x[0] for k,x in results.items()}
    bounds = {k:x[4] for k,x in results.items()}
    for m,ref in (("A3P","ORIG"),("PICK4","ADD"),("PICK","ADD"),("MULTI_ONLY","PICK")):
        assert bounds[m]==bounds[ref]
        for k in ("TP","FP","FN","covered","tp11","fp11","fn11","inside","outside"):
            assert row[m][k]==row[ref][k]
    if alpha!=.1:
        assert bounds["X"]==bounds["GUARD"]==bounds["QUOTA"]
    assert set(bounds["GUARD"])<=set(bounds["X"]) and len(bounds["GUARD"])==len(bounds["QUOTA"])
    deleted = set(bounds["X"])-set(bounds["GUARD"])
    row["GUARD"]["deleted_fp"] = sum(not y[a:b].any() for a,b in deleted)
    assert row["X"]["FP"]-row["GUARD"]["FP"]==row["GUARD"]["deleted_fp"]
    assert row["GUARD"]["FN"]-row["X"]["FN"]==sum(bool(x) and not g for x,g in
        zip(results["X"][1],results["GUARD"][1]))
    assert all(a<=s<t<=b for (a,b),(s,t) in zip(bounds["GUARD"],bounds["TRIM"],strict=True))
    assert results["GUARD"][2]==results["TRIM"][2]
    row["TRIM"]["trim_new_fp"] = sum(y[a:b].any() and not y[s:t].any()
        for (a,b),(s,t) in zip(bounds["GUARD"],bounds["TRIM"]))
    row["TRIM"]["trim_lost_inside"] = row["GUARD"]["inside"]-row["TRIM"]["inside"]
    assert row["TRIM"]["trim_new_fp"]==row["TRIM"]["FP"]-row["GUARD"]["FP"]
    assert set(bounds["TRIM"])<=set(bounds["ADD"])
    row["ADD"]["extra_fp"] = row["ADD"]["FP"]-row["TRIM"]["FP"]
    assert row["ADD"]["extra_fp"]>=0
    assert {r["peak"] for r in alarms["PICK"]}<={r["peak"] for r in alarms["FULL"]}
    assert results["PICK"][2]==results["MULTI_ONLY"][2]
    assert all(any(a<=s<t<=b for a,b in bounds["PICK"]) for s,t in bounds["FULL"])
    assert row["FULL"]["inside"]+row["FULL"]["outside"]+row["FULL"].get("cuts",0)==(
        row["PICK"]["inside"]+row["PICK"]["outside"])


def assess(A,info,pred,meta,cal,midpoint=False):
    y = info["y"]
    truth = d.intervals(y)
    assert truth==info["events"] and len(y)==meta["T"]
    stream = defaultdict(list)
    for k in ("alarms","parents","proposals","candidates"):
        for r in pred[k]:
            stream[k,r["direction"],r["alpha"]].append(r)
    s,e,w,cuts = [],[],[],[]
    bi = d.Bi(A)
    for direction,alpha in itertools.product(d.DIRECTIONS,d.ALPHAS):
        base = dict(meta,direction=direction,alpha=alpha)
        alarms = defaultdict(list)
        for r in stream["alarms",direction,alpha]:
            alarms[r["method"]].append(r)
        methods = list(d.METHODS)
        if midpoint:
            methods.append("MIDPOINT")
        if alpha==.1:
            methods.extend("QUIET95_"+m for m in d.QUIET if (len(y),m,direction) in (cal or {}))
        assert set(alarms)<=set(methods)
        results = {m:measure(alarms[m],truth,y) for m in methods}
        pools = defaultdict(lambda:defaultdict(set))
        for r in stream["candidates",direction,alpha]:
            pool = pools[r["pool_id"]]
            pool["wide"].add(r["t"])
            for k in ("C4","multi"):
                if r[k]:
                    pool[k].add(r["t"])
        props = [r for r in stream["proposals",direction,alpha] if r["method"]=="FULL"]
        for m in methods[methods.index("FULL"):]:
            if not m.startswith("QUIET95"):
                cuts.extend(split_truth(truth,results,alarms,m,base,y))
        invariants(results,alarms,y,alpha)
        eu = author()
        actual,q,_ = eu.compute_detection_intervals(A if direction=="F" else bi,alpha,smoothing=direction=="F")
        assert actual==closed(results["ORIG"][4])
        assert all(r["threshold"]==q for r in stream["parents",direction,alpha] if r["arm"]=="A")
        assert eu.window_wise_metrics(closed(truth),actual)=={k:results["ORIG"][0][k] for k in ("TP","FP","FN")}
        normal_overlap(y,truth,results)
        w.extend(capacity(truth,results,alarms,pools,y,base))
        e.extend(trace(base,truth,results,alarms,pools,props,y))
        for m,(row,*_) in results.items():
            for k in COUNTS:
                row.setdefault(k,0)
            s.append(dict(base,method=m,mask_id=alarms[m][0]["mask_id"] if alarms[m] else "empty",**row))
    return s,e,w,cuts


def scores(t):
    t = t.copy()
    for pre,cols in [("",("TP","FP","FN")),("match_",("tp11","fp11","fn11"))]:
        tp,fp,fn = (t[k] for k in cols)
        den = 2*tp+fp+fn
        t[pre+"P"],t[pre+"R"] = tp/(tp+fp),tp/(tp+fn)
        t[pre+"zero_den"] = den.eq(0).astype(int)
        t[pre+"F1"] = 2*tp/den.clip(lower=1)
    t["outside_rate"] = t.outside/t.normal_points
    t["normal_rate"] = t.normal_alerted/t.normal_n
    t["normal_all_triggered"] = (t.normal_n.gt(0)&t.normal_n.eq(t.normal_alerted)).astype(int)
    for f,n in (("FP","series"),("normal_fp","normal_n"),("injected_fp","injected_n")):
        t[f+"_per_series"] = t[f]/t[n]
    return t


def thresholds(s,extra=()):
    keys = [*ID,*extra]
    t = scores(s.groupby(keys+["alpha"],as_index=False)[COUNTS].sum())
    t["source"] = t.lineage_group
    full = t[~t.method.str.startswith("QUIET95")]
    assert full.groupby(keys).size().eq(3).all()
    for f in ("F1","match_F1"):
        t[f+"max"] = full.groupby(keys)[f].transform("max")
        best = t[t[f]==t[f+"max"]].sort_values("alpha",ascending=False).groupby(keys).alpha
        t = t.join(best.first().rename(f+"_alpha"),on=keys)
        t = t.join(best.agg(ids).rename(f+"_ties"),on=keys)
        t[f+"_posthoc"] = t[f].eq(t[f+"max"])
    chosen = t[t.alpha.eq(t.F1_alpha)].set_index(keys)
    t = t.join(chosen[["match_F1","FP","FN","outside","normal_rate","one_covered","one_peak",
                       "two60_covered","two60_peak"]].add_suffix("_at_author_max"),on=keys)
    assert (t.TP==t.covered+t.repeated).all() and (t.FN==t.events-t.covered).all()
    assert (t.normal_fp+t.injected_fp==t.FP).all()
    assert (t.pure+t.before+t.between+t.after==t.outside).all()
    return t.sort_values(keys+["alpha"],ascending=[True]*len(keys)+[False],ignore_index=True)


def projections(s,e,close):
    key = ["block" if close else "pair","direction","alpha","method"]
    normals = s[s.side=="normal"].set_index(key)
    assert normals.index.is_unique
    injections = s[s.side=="injected"]
    assert len(injections)==(5 if close else 1)*len(normals)
    joined = injections.join(normals[["key","segments","FP","outside"]].add_prefix("normal_"),on=key)
    assert joined.normal_key.notna().all()
    times = e.drop_duplicates(["key","event_id"]).groupby("key")[["start","end"]]
    by_key = {k:x.values.tolist() for k,x in times}
    rows = []
    for r in joined.to_dict("records"):
        segments = {prefix:[tuple(map(int,x.split(":"))) for x in r[prefix+"segments"].split(";") if x!="-"]
                    for prefix in ("normal_","")}
        for j,(a,b) in enumerate(by_key[r["key"]]):
            row = {k:r[k] for k in ("batch","source","lineage_group","T","seed","pair","block","key",
                "method","direction","alpha","normal_key","normal_FP","normal_outside","FP","FN","outside",
                "pattern","r","p","sign","strength","condition","platform_v","gap","amplitudes") if k in r}
            row.update(event_id=j,start=a,end=b,width=b-a,normal_reused=int(close),normal_count=1,
                       near=int(r["gap"] in (1,4,16)) if close else None)
            for prefix,items in segments.items():
                g = [i for i,(s,t,_) in enumerate(items) if a<t and s<b]
                row[prefix+"related"] = ids(g)
                row[prefix+"covered"] = int(bool(g))
                row[prefix+"peak"] = int(any(a<=items[i][2]<b for i in g))
            for field in ("covered","peak"):
                row[field+"_cell"] = ("neither","injected_only","normal_only","both")[
                    2*row["normal_"+field]+row[field]]
            rows.append(row)
    return pd.DataFrame(rows)


def tables(s,e,w,cuts,batch):
    assert not s.duplicated(SETTING+["key"]).any()
    assert not e.duplicated(["key","direction","alpha","event_id"]).any()
    t = thresholds(s)
    assert s.cuts.sum()==len(cuts)
    assert (s.cuts==s.gap_cuts+s.event_cuts+s.outer_cuts).all()
    if not cuts.empty:
        ids = [*SETTING,"key"]
        pd.testing.assert_series_equal(s[s.cuts>0].set_index(ids).cuts.sort_index(),
                                       cuts.groupby(ids).size(),check_names=False)
    totals = w[w.length_class=="all"].groupby(SETTING)[["N","C","P","K_any"]].sum()
    base = t[t.method.isin(("ADD","FULL"))].set_index(SETTING).sort_index()
    for a,b in (("N","events"),("C","covered"),("P","peak"),("K_any","tp11")):
        assert totals[a].equals(base[b])
    for mask in (w.length_class.isin(SIZES),w.length_class=="width"):
        got = w[mask].groupby(SETTING)[["N","C","P"]].sum()
        assert got.equals(totals.loc[got.index,["N","C","P"]])
    for m,x in s.groupby("method"):
        for c,k in (("covered","cov_"),("peak","hit_"),("repeated","repeated_")):
            assert e[k+m].sum()==x[c].sum()
    out = dict(per_series=scores(s),events=e,widths=w,by_source=t,by_length=thresholds(s,["T"]),cut_truth=cuts)
    if not batch.startswith("R_"):
        close = batch.startswith("CLOSE")
        pair = projections(s,e,close)
        if not close:
            out["pairs"] = pair
        if close or batch.startswith("Q"):
            assert s.block.nunique()==(112 if close else 96)
            if close:
                assert s.groupby(SETTING+["block"]).size().eq(6).all()
                assert s[s.side=="normal"].groupby(SETTING+["block"]).size().eq(1).all()
            else:
                assert pair.pair.nunique()==272
            out["blocks"] = pair.sort_values(["block","key","event_id"],kind="stable")
    return out


def score_one(job):
    work,m,r,info,cal,dev = job
    b,key = m["cohort"],m["key"]
    assert m["source"]==info["family"] and m["T"]==info["T"] and m["pair"]==info["pair"]
    path = work/"local"/(key+".npz")
    assert digest(path)==r["npz_sha256"] and key==r["key"]
    with np.load(path,allow_pickle=False) as f:
        v = dict(f)
    meta = dict(batch=b,key=key,T=m["T"],source=m["source"],lineage_group=m.get("lineage_group",m["source"]))
    begin = time.process_time()
    pred = d._predict(v,m["T"],cal,dev and b=="CLOSE")
    elapsed = time.process_time()-begin
    chunks = {}
    if dev:
        import seal
        from audit import reconcile_one
        reconcile_one(v,pred)
        chunks = {name:(len(rows),gzip.compress(seal._csv(m,rows,d.COLUMNS[name]),compresslevel=3,mtime=0))
                  for name,rows in pred.items() if rows}
    result = assess(v["A"],info,pred,meta,cal,dev and b=="CLOSE")
    extra = {k:info[k] for k in ("pair","side","block","width","sign","strength","condition",
                                "h","s","r","i","p","gap") if k in info}
    if "condition" in extra:
        inv = info["condition"]=="inside" or (info["condition"]=="cross" and info["r"]%2)
        extra["platform_v"] = -info["s"] if inv else info["s"]
    if b.startswith("CLOSE"):
        extra.update(pattern=ids(info["pattern"]),amplitudes=ids(info["amplitudes"]),
                     strength=2 if info["r"]<2 else 4,sign=1 if info["r"]%2==0 else -1)
    for row in result[0]:
        row.update(seed=m["seed"],**extra)
    return result,chunks,elapsed


def collect(work,seal,truth,cal,workers,dev_dir=None):
    from contextlib import ExitStack
    assert set(truth)==set(seal["success"])
    jobs = [(work,m,r,truth[m["key"]],cal,dev_dir is not None)
            for m,r in zip(seal["manifest"],seal["receipts"],strict=True)]
    frames = [[],[],[],[]]
    seconds = 0.
    pred_rows = dict.fromkeys(d.PRED_FILES,0)
    with ExitStack() as stack:
        streams = {}
        if dev_dir:
            (dev_dir/"predictions").mkdir()
            for k in d.PRED_FILES:
                f = stack.enter_context((dev_dir/"predictions"/(k+".csv.gz")).open("xb"))
                f.write(gzip.compress((",".join(["batch","key",*d.COLUMNS[k]])+"\n").encode(),mtime=0))
                streams[k]=f
        ordered = map if workers==1 else stack.enter_context(Pool(workers)).imap
        for result,chunks,elapsed in ordered(score_one,jobs):
            seconds += elapsed
            for name,(count,chunk) in chunks.items():
                streams[name].write(chunk)
                pred_rows[name] += count
            for rows,part in zip(frames,result):
                rows.extend(part)
    s,e,w = (pd.DataFrame(x) for x in frames[:3])
    if dev_dir:
        assert pred_rows["alarms"]==s.alerts.sum()
        s.attrs["prediction_rows"] = pred_rows
    return s,e,w,pd.DataFrame(frames[3],columns=CUT+["separated_pairs"]),seconds


def cpu():
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+child.ru_utime+child.ru_stime


def write(work,seal,frames,workers,seconds,start,cpu_start):
    dest = work/"tables"
    dest.mkdir()
    files = {}
    for name,frame in frames.items():
        p = dest/(name+".csv.gz")
        frame.to_csv(p,index=False,na_rep="NA",compression=dict(method="gzip",compresslevel=3,mtime=0))
        files[p.name] = dict(rows=len(frame),sha256=digest(p))
    s = frames["per_series"]
    n = s.key.nunique()
    return dict(tables=files,status="PASS",series=n,expected=len(seal["manifest"]),arrays=29*n,author=n*6,
        workers=workers,seconds=time.monotonic()-start,cpu_seconds=cpu()-cpu_start,
        detect_cpu_seconds=seconds,detect_per_series=seconds/n,
        peak_process_KiB=max(resource.getrusage(k).ru_maxrss for k in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)),
        resumed=seal["resumed"],failed=seal["failed"],excluded=[],pairs=frames["pairs"].pair.nunique()
        if "pairs" in frames else 0,blocks=s.block.nunique() if "blocks" in frames else 0,
        **dict.fromkeys(("author_counts","A3P","strict_identity","guard_deletions","trim_subset",
          "trim_peak","add_superset","pick_mask_counts","full_subset","first_pick_retained",
          "capacity","exact_width","source_totals","peak_bounds","maxima"),"PASS"))


def utc():
    return datetime.now(timezone.utc).isoformat()


def run(root,batch,all_pass_sha,workers=1,calibration=None):
    if not __debug__ or workers<1 or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("CPU only, assertions and positive worker count required")
    import gate
    start,cpu_start = time.monotonic(),cpu()
    proof = gate.check(root,all_pass_sha)
    if proof["status"]!="PASS" or batch not in proof["seals"]:
        raise ValueError("unregistered reveal")
    work = root/batch
    assert digest(work/"seal.json")==proof["seals"][batch]
    seal = json.loads((work/"seal.json").read_bytes())
    cal = None
    if batch in S_BATCHES:
        path = calibration or root/"calibration.csv"
        assert digest(path)==seal["calibration_sha256"]
        cal = calibrate.load(path)
    author()
    import cohorts
    reveal = root/"reveal"/(batch+".json")
    reveal.parent.mkdir(exist_ok=True)
    rec = dict(batch=batch,all_pass_sha256=all_pass_sha,reveal_start_utc=utc(),status="INCOMPLETE")
    assert proof["all_pass_utc"]<=rec["reveal_start_utc"]
    with reveal.open("x") as f:
        json.dump(rec,f)
    checks = dict(rec,actual_sha256=proof["seals"][batch],calibration_sha256=seal["calibration_sha256"])
    with (work/"checks.json").open("x") as f:
        try:
            truth = cohorts.truth(batch)
            s,e,w,c,sec = collect(work,seal,truth,cal,workers)
            counts = {(key,m,h,a):n for key,m,h,a,n in s[["key","method","direction","alpha","alerts"]].itertuples(index=False,name=None)}
            assert seal["settings"]==list(map(list,d.SETTINGS))
            assert seal["segment_counts"]=={k:[counts.get((k,*setting),0) for setting in d.SETTINGS]
                                           for k in seal["success"]}
            frames = tables(s,e,w,c,batch)
            checks["quiet_missing"] = [k for k in itertools.product((1440,2880,5760),d.QUIET,d.DIRECTIONS)
                                       if k not in cal] if cal is not None else []
            checks.update(write(work,seal,frames,workers,sec,start,cpu_start))
        except Exception as exc:
            checks.update(status="INCOMPLETE",error=type(exc).__name__)
            raise
        finally:
            rec.update(reveal_end_utc=utc(),status=checks["status"])
            checks.update(rec)
            json.dump(checks,f,indent=2)
            reveal.write_text(json.dumps(rec,indent=2)+"\n")
    print(batch,checks["status"],checks["series"],flush=True)
    return checks


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("batch")
    p.add_argument("all_pass_sha")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--calibration",type=Path)
    run(**vars(p.parse_args()))
