"""Source-paired summaries; only anonymous counts and scores leave this module."""
from collections import defaultdict
import csv
import math
import numpy as np

from review_cases import B1, B2, B3, require


def header(panel,arm,ref,policy,n,status="PASS",reason=""):
    return dict(panel=panel,arm=arm,reference=ref,policy=policy,n=n,status=status,reason=reason)


def ratio(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)


def paired(a,b,na,nb,groups,draws,direction,macro):
    """Paired ratio-of-sums. Source F1 first pools edges, then weights sources equally."""
    def totals(values):
        return np.bincount(groups,weights=values)
    x,y,u,v = map(totals,(a,b,na,nb))
    require((u>0).all() and (v>0).all(),"empty source denominator")
    counts = np.bincount(groups)
    if macro:
        x,y = x/u,y/v
        u = v = np.ones_like(x)
    left, right = x.sum()/u.sum(), y.sum()/v.sum()
    a_boot, b_boot = (draws@x)/(draws@u), (draws@y)/(draws@v)
    lo,hi = np.quantile(a_boot-b_boot,[.025,.975])
    la,ha = np.quantile(a_boot,[.025,.975])
    lb,hb = np.quantile(b_boot,[.025,.975])
    source = x/u-y/v
    ml,mh = np.quantile((draws@source)/len(counts),[.025,.975])
    contribution = x/u.sum()-y/v.sum()
    deleted = (x.sum()-x)/(u.sum()-u)-(y.sum()-y)/(v.sum()-v)
    positive = np.flatnonzero(direction*contribution>0)
    cut = positive[np.argsort(-direction*contribution[positive],kind="stable")[:2]]
    keep = np.ones(len(counts),bool)
    keep[cut] = False
    trimmed = x[keep].sum()/u[keep].sum()-y[keep].sum()/v[keep].sum()
    file_delta = ratio(a,na)-ratio(b,nb)
    gain = direction*file_delta
    z = dict(sources=len(counts),direction=direction,value=left,baseline=right,delta=left-right,
             low=lo,high=hi,arm_low=la,arm_high=ha,ref_low=lb,ref_high=hb,
             macro=source.mean(),macro_low=ml,macro_high=mh,source_win=int((direction*source>0).sum()),
             source_loss=int((direction*source<0).sum()),source_tie=int((source==0).sum()),
             win=int((gain>0).sum()),loss=int((gain<0).sum()),tie=int((gain==0).sum()),
             loo_min=deleted.min(),loo_max=deleted.max(),trim=trimmed,trim_count=len(cut),
             positive_share2=contribution[cut].sum()/contribution[positive].sum() if len(cut) else 0.)
    leave = [dict(group=f"S{i+1:02d}",files=int(counts[i]),arm_num=x[i],ref_num=y[i],
                  arm_den=u[i],ref_den=v[i],contribution=contribution[i],source_delta=source[i],
                  without=deleted[i],trimmed=int(not keep[i])) for i in range(len(counts))]
    return z,leave,file_delta[np.argsort(gain,kind="stable")[:10]]


def holm(p):
    order = np.argsort(p,kind="stable")
    q = [0.]*len(p)
    level = 0.
    for j,i in enumerate(order):
        level = max(level,min(1.,p[i]*(len(p)-j)))
        q[i] = level
    return q


F1 = {"author":("edges","empty","missed"),"one":("tp11","fp11","fn11"),
      "point_micro":("tp_points","normal","fn_points")}
METRICS = {
    "first":"window box inside point outside_only normal changed events single short2 short long anchor_single lost_long",
    "three":"window points normal events single short long",
    "K":"single_windows single found events short2 long normal normal_window empty visible lost_long",
    "Bi":"normal empty points lost_long lost_short peak_single lost_peak_long lost_peak_short d0_outside "
         "author one point_micro point_f1 normal_rate",
}
LOWER = set("normal normal_window empty lost_long lost_short lost_peak_short lost_peak_long "
            "normal_rate d0_outside outside_only points".split())


def family(policy,arm,ref,metric):
    if policy=="first" and arm=="CROSS" and ref!="PEAK" and metric=="window":
        return "B1_controls"
    if policy=="K5" and arm=="CROSS" and ref!="CTX" and metric in ("single","single_windows"):
        return "B2_controls"
    if policy=="Bi" and arm=="VETO" and ref!="M2" and metric in ("normal","empty"):
        return "B3_controls"
    return ""


def intervals(real, out, state):
    _,group = np.unique([m["source"] for m,_ in real],return_inverse=True)
    n = len(real)
    g = int(group.max())+1
    require(g>=3, "need at least three sources")
    draws = np.random.default_rng(15).multinomial(g,[1/g]*g,size=10000).astype(float)
    signs = np.random.default_rng(15).choice([-1.,1.],size=(10000,g))
    tests = defaultdict(list)
    for table,arms,policies,primary in (("priority",B1,("first","three"),"CROSS"),
                                      ("outside",B2,("K1","K3","K5"),"CROSS"),
                                      ("veto",B3,("Bi",),"VETO")):
        pairs = [(a,arms[0]) for a in arms[1:]]+[(primary,a) for a in arms[1:] if a!=primary]
        for policy in policies:
            for name in METRICS["K" if policy.startswith("K") else policy].split():
                values = {}
                for arm in arms:
                    rows = [z[table][policy,arm] for _,z in real]
                    def col(field):
                        return np.array([r[field] for r in rows],float)
                    if name in F1:
                        tp,fp,fn = map(col,F1[name])
                        values[arm] = (2*tp, 2*tp+fp+fn)
                    elif name=="normal_rate":
                        values[arm] = (col("normal"),col("normal_total"))
                    else:
                        values[arm] = (col(name),np.ones(n))
                for arm,ref in pairs:
                    a,na = values[arm]
                    b,nb = values[ref]
                    status,reason = ("PASS","") if arm=="SCORE" else state
                    h = dict(header("U350",arm,ref,policy,n,status,reason),metric=name)
                    z,leave,tail = paired(a,b,na,nb,group,draws,-1 if name in LOWER else 1,name in ("author","one"))
                    entry = dict(h,**z,draws=10000,seed=15)
                    out["b_ci"].append(entry)
                    out["b_leave_out"].extend(dict(h,**row) for row in leave)
                    out["b_tail"].extend(dict(h,rank=i+1,delta=d) for i,d in enumerate(tail))
                    label = family(policy,arm,ref,name)
                    if label and status!="NOT_RUN":
                        difference = np.bincount(group,weights=a-b)
                        p = (1+np.count_nonzero(abs(signs@difference)>=abs(difference.sum())))/10001
                        tests[label].append(dict(h,family=label,p=p))
    for rows in tests.values():
        for row,q in zip(rows,holm([x["p"] for x in rows])):
            out["b_holm"].append(dict(row,adjusted=q,family_size=len(rows)))
    if not tests:
        out["b_holm"].append(header("U350","CROSS","PEAK","controls",n,"NOT_RUN","no embeddings"))


def status(available,missing):
    # Protected positions are fixed before the embedding check in boxes15.select.
    # Keep those files in the service denominator; only no_embed means a missing input.
    if available==0:
        return "NOT_RUN","no observed embeddings; original order retained"
    if missing:
        return "PARTIAL","includes fallback for missing embeddings"
    return "PASS",""


def aggregate(records):
    row = {}
    for key in records[0]:
        values = [z[key] for z in records]
        if key in ("max_drop_points_long","max_drop_fraction_long","max_lost_long","max_gap_long","delay_max"):
            row[key] = max(values)
        elif isinstance(values[0],(float,np.floating)):
            row[key] = math.fsum(values)
        else:
            row[key] = sum(int(v) for v in values)
    return row


def f1(row,fields):
    t,p,n = (row[k] for k in fields)
    return 2*t/(2*t+p+n) if t else 0.


def summarize(panel,cases,out):
    n = len(cases)
    observed = sum(z["availability"]["B1","CROSS"]["embed"] for _,z in cases)
    missing = sum(z["availability"]["B1","CROSS"]["missing"] for _,z in cases)
    for table,items in cases[0][1].items():
        for policy,arm in items:
            lane = policy if policy in ("B1","B2") else ("B2" if policy.startswith("K") else "B1")
            ref = "M2" if table=="veto" else ("CTX" if lane=="B2" else "PEAK")
            if table in ("reference","b_phase"):
                ref = "CROSS"
            records = [z[table][policy,arm] for _,z in cases]
            z = aggregate(records)
            state = ("PASS","")
            if arm not in ("M2","PEAK","SCORE","CTX","ORACLE") and table!="availability":
                state = status(observed,missing)
            if table=="reference":
                for key,num,den in (("distance","distance_sum","pairs"),("near_distance","nearest_sum","nearest"),
                                    ("same_rate","same_column_event","pairs"),
                                    ("conditional_rate","same_column_event","query_column_event"),
                                    ("view_rate","same_view_event","query_view_event"),
                                    ("mismatch_rate","changed_pair","pairs")):
                    z[key] = z[num]/z[den] if z[den] else ""
                if not z["pairs"]:
                    state = ("NOT_RUN","no matched queries")
            if table=="veto":
                z["normal_rate"] = z["normal"]/z["normal_total"] if z["normal_total"] else ""
                if panel!="CLEAN16":
                    groups = defaultdict(list)
                    for (m,_),record in zip(cases,records):
                        groups[m["source"]].append(record)
                    sources = [aggregate(group) for group in groups.values()]
                    for name,fields in F1.items():
                        z[name] = (f1(z,fields) if name=="point_micro" else
                                   math.fsum(f1(group,fields) for group in sources)/len(groups))
                    for key in ("author_file","one_file","point_f1"):
                        z[key] /= n
                else:
                    for key in ("author_file","one_file","point_f1"):
                        z[key] = ""
            if table=="priority":
                z["service_rate"] = z["window"]/n
                z["delivered_rate"] = z["window"]/z["delivered"] if z["delivered"] else ""
            out[table].append(dict(header(panel,arm,ref,policy,n,*state),**z))
    return status(observed,missing)


def tables(cases):
    from verify_review import decisions
    panels = defaultdict(list)
    for m,z in cases:
        keys = ["CLEAN16"] if m["clean"] else ["U350","U279" if m["outside"] else "OTHER71"]
        if not m["clean"]:
            if not m["pilot"]:
                keys.append("OMIT30")
            if z["availability"]["B1","CROSS"]["embed"]:
                keys.append("EMBED")
            keys.append("SWAPPABLE" if z["availability"]["B1","CROSS"]["swappable"] else "FIXED")
            if z["availability"]["B2","CROSS"]["swappable"]:
                keys.append("OUTSIDE_SWAP")
            if z["outside"]["K5","CROSS"]["swappable"]:
                keys.append("OUTSIDE_K5")
            if z["veto"]["Bi","VETO"]["removed"]:
                keys.append("DROPPED")
        for name in keys:
            panels[name].append((m,z))
    out = defaultdict(list)
    states = {panel:summarize(panel,rows,out) for panel,rows in panels.items()}
    intervals(panels["U350"],out,states["U350"])
    out["b_gate"] = decisions(out)
    return out


def write(root, tables):
    for name,rows in tables.items():
        fields = dict.fromkeys(k for row in rows for k in row)
        with (root/(name+".csv")).open("x",newline="",encoding="utf-8") as stream:
            w = csv.DictWriter(stream,fieldnames=fields,lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
