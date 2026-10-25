"""Pure P0.7 metric and paired-bootstrap aggregation helpers."""
from __future__ import annotations

import hashlib
import numpy as np
from sklearn.metrics import average_precision_score

OPERATORS = ("candidate", "mean", "max", "hardgate", "fusion_only", "local_only")
ANOMALIES = ("point", "level", "inversion", "frequency", "repeated", "omission")
INTERVALS = ANOMALIES[1:]
CONTROLS = ("clean", "regime", "unseen_regime", "drift")
FAMILIES = ANOMALIES + CONTROLS
METRICS = ("raw_point_ap", "event_top1pct_localization", "event_recall", "normal_fpr", "alarm_fraction", "point_precision", "anomaly_point_recall", "event_precision", "nearest_alarm_distance")
CONTRASTS = ("point_ap_candidate_minus_local", "point_top1_candidate_minus_local", "interval_macro_candidate_minus_max", "interval_macro_candidate_minus_mean", "interval_macro_candidate_minus_hardgate") + tuple("{}_candidate_minus_fusion_only".format(x) for x in INTERVALS)


def _events(labels):
    edges = np.diff(np.r_[0, labels, 0].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))


def metrics_for(scores, labels, threshold):
    s = np.asarray(scores, dtype=float); y = np.asarray(labels)
    if s.shape != (880,) or y.shape != (880,): raise ValueError("scores and labels must both have shape 880")
    if not np.isfinite(s).all() or not np.isfinite(threshold): raise ValueError("scores and threshold must be finite")
    if not np.isin(y, (0, 1)).all(): raise ValueError("labels must be binary 0/1")
    y = y.astype(np.uint8); alarm = s > threshold; ev = _events(y); pos = int(y.sum()); n_alarm=int(alarm.sum())
    ap = float(average_precision_score(y, s)) if pos else None
    # Stable descending order; exactly ceil(1% * 880) points.
    order = np.argsort(-s, kind="stable")
    stable_ranks=np.empty(len(s),dtype=np.int64); stable_ranks[order]=np.arange(1,len(s)+1)
    top = order[:9]
    top_hits = sum(any(a <= i <= b for i in top) for a,b in ev)
    hit = sum(bool(alarm[a:b+1].any()) for a,b in ev)
    # Alarm episodes and anomaly events are matched one-to-one by overlap.
    alarm_runs = _events(alarm.astype(np.uint8))
    adj = [[j for j,(a,b) in enumerate(ev) if max(a,lo) <= min(b,hi)] for lo,hi in alarm_runs]
    matched = {}
    def aug(i, seen):
        for j in adj[i]:
            if j in seen: continue
            seen.add(j)
            if j not in matched or aug(matched[j], seen): matched[j]=i; return True
        return False
    matches=sum(aug(i,set()) for i in range(len(alarm_runs)))
    alarm_pts = np.flatnonzero(alarm)
    distances=[int(min(max(a-p, 0, p-b) for p in alarm_pts)) for a,b in ev] if len(alarm_pts) else [None]*len(ev)
    label_point_ranks=[]
    for i in np.flatnonzero(y):
        equal_count=int(np.count_nonzero(s==s[i]))
        greater_count=int(np.count_nonzero(s>s[i]))
        midrank=1+greater_count+.5*(equal_count-1)
        label_point_ranks.append({"index":int(i),"stable_rank":int(stable_ranks[i]),"midrank":float(midrank),"equal_count":equal_count,"tie_mass":equal_count/len(s),"fractional_midrank":float(midrank/len(s))})
    return {"raw_point_ap":ap,"event_top1pct_localization":top_hits/len(ev) if ev else None,
      "event_recall":hit/len(ev) if ev else None,"normal_fpr":float(alarm[y==0].mean()) if np.any(y==0) else None,
      "alarm_fraction":float(alarm.mean()),"point_precision":float((alarm & (y==1)).sum()/n_alarm) if n_alarm else None,
      "anomaly_point_recall":float((alarm & (y==1)).sum()/pos) if pos else None,
      "event_precision":matches/len(alarm_runs) if alarm_runs else None,
      "nearest_alarm_distance":float(np.mean([d for d in distances if d is not None])) if any(d is not None for d in distances) else None,
      "event_nearest_alarm_distances":distances,"label_point_ranks":label_point_ranks}


def _decision(lo, hi, margin):
    if lo is None or hi is None or not np.isfinite([lo,hi]).all() or lo>hi: return "INCONCLUSIVE"
    if lo >= margin: return "PASS"
    if hi < margin: return "FAIL"
    return "INCONCLUSIVE"


def _episodes(plan):
    # plan can be list of {seed, stratum} or list of integer seeds in canonical order.
    if len(plan)!=24: raise ValueError("episode plan must have 24 episodes")
    strata=[int(x.get("stratum",i%12)) if isinstance(x,dict) else i%12 for i,x in enumerate(plan)]
    if sorted(strata)!=sorted([k for k in range(12) for _ in range(2)]): raise ValueError("episode plan must contain two episodes in each of 12 strata")
    return strata


def aggregate(records, episode_plan, eligibility_complete=True):
    strata=_episodes(episode_plan)
    table={}
    for r in records:
        key=(int(r["seed"]),r["family"],r["method"])
        if key in table: raise ValueError("duplicate record: {}".format(key))
        if key[1] not in FAMILIES or key[2] not in OPERATORS: raise ValueError("unknown family or method")
        if any(metric not in r for metric in METRICS): raise ValueError("record missing required metric")
        for metric in METRICS:
            v=r[metric]
            if v is not None and not np.isfinite(v): raise ValueError("record metric must be finite or None")
        table[key]=r
    seeds=[int(x["seed"]) if isinstance(x,dict) else int(x) for x in episode_plan]
    if len(set(seeds))!=24: raise ValueError("episode seeds must be unique")
    expected={(seed,f,m) for seed in seeds for f in FAMILIES for m in OPERATORS}
    complete=eligibility_complete and set(table)==expected
    if not eligibility_complete or not complete:
        return {"status":"NOT_EVALUABLE","eligibility_complete":bool(eligibility_complete),"records_complete":set(table)==expected,"contrasts":{},"control_safety":{}}, np.empty((0,24),dtype=np.int64)
    required={"raw_point_ap","event_top1pct_localization","event_recall","normal_fpr","alarm_fraction","anomaly_point_recall"}
    for family in ANOMALIES:
        for method in OPERATORS:
            for seed in seeds:
                if any(table[(seed,family,method)][metric] is None for metric in required):
                    raise ValueError("required anomaly metric is None: {} {} {}".format(seed,family,method))
    for family in CONTROLS:
        for method in OPERATORS:
            for seed in seeds:
                if any(table[(seed,family,method)][metric] is None for metric in ("normal_fpr","alarm_fraction")):
                    raise ValueError("required control metric is None: {} {} {}".format(seed,family,method))
    rng=np.random.default_rng(20261025)
    groups={k:np.flatnonzero(np.asarray(strata)==k) for k in range(12)}
    draws=np.concatenate([rng.choice(groups[k],size=(10000,2),replace=True) for k in range(12)],axis=1)
    digest=hashlib.sha256(draws.astype("<i8").tobytes()).hexdigest()
    def vals(f,m,metric): return np.array([table[(seed,f,m)][metric] for seed in seeds],dtype=float)
    arrays={}
    arrays[CONTRASTS[0]]=vals("point","candidate","raw_point_ap")-vals("point","local_only","raw_point_ap")
    arrays[CONTRASTS[1]]=vals("point","candidate","event_top1pct_localization")-vals("point","local_only","event_top1pct_localization")
    for c,base in zip(CONTRASTS[2:5],("max","mean","hardgate")):
        arrays[c]=np.mean([vals(f,"candidate","raw_point_ap")-vals(f,base,"raw_point_ap") for f in INTERVALS],axis=0)
    for f,c in zip(INTERVALS,CONTRASTS[5:]): arrays[c]=vals(f,"candidate","raw_point_ap")-vals(f,"fusion_only","raw_point_ap")
    results={}; fails=[]; unclear=[]
    for c,a in arrays.items():
        boot=a[draws].mean(axis=1); mean=float(a.mean()); ci=np.quantile(boot,[.025,.975]); adj=np.quantile(boot,[.0025,.9975])
        is_gain=c in CONTRASTS[2:5]
        margin=0.0 if is_gain else (-.05 if "top1" in c else -.02)
        mean_requirement=.02 if is_gain else None
        if is_gain:
            dec="FAIL" if mean<.02 else ("PASS" if adj[0]>0 else "INCONCLUSIVE")
        else:
            dec=_decision(float(adj[0]),float(adj[1]),margin)
        if dec=="FAIL": fails.append(c)
        if dec=="INCONCLUSIVE": unclear.append(c)
        results[c]={"mean":mean,"ci95":[float(x) for x in ci],"adjusted_ci99_5":[float(x) for x in adj],"decision":dec,"margin":margin,"mean_requirement":mean_requirement,"draws_degenerate":bool(adj[0]==adj[1]),"ties_or_ceiling":bool(np.any(a==margin)),"draw_hash":digest,"bootstrap_coverage":"approximate only"}
    control={f:float(np.mean(vals(f,"candidate","alarm_fraction"))) for f in CONTROLS}
    safety={f:control[f]<=.03 for f in CONTROLS}; safety_pass=all(safety.values())
    point_retain=all(results[c]["decision"]=="PASS" and results[c]["mean"]>=results[c]["margin"] for c in CONTRASTS[:2])
    gain_means=all(results[c]["mean"]>=.02 for c in CONTRASTS[2:5])
    gain_cis=all(results[c]["adjusted_ci99_5"][0]>0 for c in CONTRASTS[2:5])
    family_ni={f:results["{}_candidate_minus_fusion_only".format(f)]["decision"] for f in INTERVALS}
    family_ni_means=all(results["{}_candidate_minus_fusion_only".format(f)]["mean"]>=-.02 for f in INTERVALS)
    gains=gain_means and gain_cis and family_ni_means and all(v=="PASS" for v in family_ni.values())
    utility=all(float(np.mean(vals(f,"candidate","event_recall")))>=.50 for f in INTERVALS) and float(np.mean(vals("point","candidate","event_recall")-vals("point","local_only","event_recall")))>=0
    support_alarms={f:float(np.mean(vals(f,"candidate","alarm_fraction"))) for f in ("clean","regime")}
    anomaly_fpr={f:float(np.mean(vals(f,"candidate","normal_fpr"))) for f in ANOMALIES}
    gate=all(v<=.03 for v in support_alarms.values()) and all(v<=.03 for v in anomaly_fpr.values())
    definite_gain_mean_fail=any(results[c]["mean"]<.02 for c in CONTRASTS[2:5]) or any(results["{}_candidate_minus_fusion_only".format(f)]["mean"]<-.02 for f in INTERVALS)
    hardfail=bool(fails or definite_gain_mean_fail or not utility or not gate)
    status="POINT_MECHANISM_STOP" if hardfail else ("P07_INCONCLUSIVE" if unclear or not point_retain or not gains else "POINT_MECHANISM_GO")
    family_summary={f:{m:{metric:(float(np.mean(vals(f,m,metric))) if all(table[(seed,f,m)][metric] is not None for seed in seeds) else None) for metric in METRICS} for m in OPERATORS} for f in FAMILIES}
    episode_summary=[{"seed":seed,"family":f,"method":m,**{metric:table[(seed,f,m)][metric] for metric in METRICS},**{extra:table[(seed,f,m)][extra] for extra in ("event_nearest_alarm_distances","label_point_ranks") if extra in table[(seed,f,m)]}} for seed in seeds for f in FAMILIES for m in OPERATORS]
    return {"status":status,"method_accepted":status=="POINT_MECHANISM_GO" and safety_pass,"eligibility_complete":True,"records_complete":True,"contrasts":results,"interval_family_noninferiority":family_ni,"control_safety":safety,"all_control_safety":safety_pass,"point_retain":point_retain,"interval_gain":gains,"utility_gate":utility,"in_support_alarm_gate":gate,"in_support_alarm_means":support_alarms,"anomaly_normal_fpr_means":anomaly_fpr,"mean_or_ni_failures":fails,"unclear_contrasts":unclear,"family_means":family_summary,"episode_metrics":episode_summary}, draws
