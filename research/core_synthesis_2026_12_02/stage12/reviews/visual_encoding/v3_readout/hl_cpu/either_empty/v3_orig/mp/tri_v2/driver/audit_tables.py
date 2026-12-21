"""Aggregations shared by exposed replay and post-gate evaluation."""
from collections import Counter,defaultdict
import json
import numpy as np
import pandas as pd
import detect as d
import evaluate as ev

PAIRS = tuple(dict.fromkeys([
    *((m,"ORIG") for m in d.METHODS if m!="ORIG"),
    *((m,"A3P") for m in d.METHODS[2:]),
    *((m,"X") for m in d.METHODS[3:]),
    *((m,"Y") for m in ("X","ADD","PICK","FULL")),
    *(("FULL",m) for m in (*d.METHODS[4:12],*d.METHODS[13:],"MIDPOINT")),
    ("GUARD","QUOTA"),("TRIM","GUARD"),("ADD","TRIM"),("PICK","ADD"),("PICK4","ADD"),
    ("PICK","PICK4"),("MULTI_ONLY","PICK"),("MIDPOINT","PICK"),
    *(("QUIET95_"+m,m) for m in d.QUIET)]))
KEYS = ["batch","direction","alpha","source","T"]


def risk(s,real):
    parts = []
    for extra in ([],["lineage_group"],["T"],["lineage_group","T"]):
        g = s.groupby(["batch","direction","alpha","method",*extra],as_index=False)[ev.COUNTS].sum()
        if real and "T" in extra:
            g = g[g.series>=5]
        if "lineage_group" not in extra:
            g["lineage_group"]="ALL"
        g["source"]=g.lineage_group
        if "T" not in extra:
            g["T"]="ALL"
        parts.append(g)
    return ev.scores(pd.concat(parts,ignore_index=True))


def costs(r):
    nums = ("TP FP FN alerts events outside inside pure before between after covered peak normal_fp "
            "normal_alerted normal_rate injected_fp repeated long_split effective F1 match_F1").split()
    nums.extend(l+"_"+k for l in ev.SIZES for k in ("covered","peak"))
    groups = {m:v.set_index(KEYS) for m,v in r.groupby("method")}
    out = []
    for m,ref in PAIRS:
        if m not in groups or ref not in groups:
            continue
        x = groups[m]
        y = groups[ref].reindex(x.index)
        ok = x.series.eq(y.series)
        x,y = x[ok],y[ok]
        z = pd.concat([x,y[nums].add_prefix("ref_"),(x[nums]-y[nums]).add_prefix("delta_")],axis=1)
        out.append(z.reset_index().assign(ref_method=ref,improvement="lower FP/FN/outside; higher hit/F1"))
    interaction = groups["FULL"][nums]-groups["NO_A"][nums]-groups["NO_Y"][nums]+groups["NO_BOTH"][nums]
    out.append(interaction.add_prefix("delta_").reset_index().assign(method="FULL-NO_A",
        ref_method="NO_Y-NO_BOTH",improvement="lower FP/FN/outside; higher hit/F1"))
    return pd.concat(out,ignore_index=True)


def event_tables(e,real,s):
    # Sum Boolean functions of each original event. Cells are wide across stages.
    groups = ["batch","source","direction","alpha","length_class"]
    frames = [e]
    if not real:
        frames.append(e.assign(length_class="w"+e.width.astype(str)))
    x = pd.concat(frames,ignore_index=True)
    x = pd.concat([x,x.assign(source="ALL")],ignore_index=True)
    x = x.reset_index(drop=True)
    axes = s[["batch","source","direction","alpha"]].drop_duplicates()
    axes = pd.concat([axes,axes.assign(source="ALL")]).drop_duplicates()
    empty = axes.merge(pd.DataFrame({"length_class":ev.SIZES}),how="cross")
    counts = x.groupby(groups,sort=True).size()
    grid = counts.index.union(pd.MultiIndex.from_frame(empty))
    index = counts.reindex(grid,fill_value=0).reset_index(name="events")
    codes = grid.get_indexer(pd.MultiIndex.from_frame(x[groups]))
    assert (codes>=0).all()
    n = len(index)
    def totals(v):
        return np.bincount(codes,weights=v,minlength=n).astype(int)
    changes = []
    for m,ref in PAIRS:
        if "hit_"+m not in x or "hit_"+ref not in x:
            continue
        for flag in ("cov","hit"):
            u,v = x[flag+"_"+m].to_numpy(),x[flag+"_"+ref].to_numpy()
            valid = np.isfinite(u)&np.isfinite(v)
            both = valid&(u==1)&(v==1)
            gain = valid&(u==1)&(v==0)
            lost = valid&(u==0)&(v==1)
            z = index.assign(method=m,ref_method=ref,measure=flag,both=totals(both),
                only_new=totals(gain),only_old=totals(lost),neither=totals(valid&(u==0)&(v==0)),
                lost_still_covered=totals(lost&x["cov_"+m].eq(1)),
                delta=totals(np.where(valid,u-v,0)))
            assert (z.delta==z.only_new-z.only_old).all()
            z["denominator"] = z.both+z.only_new+z.only_old+z.neither
            if m.startswith("QUIET95"):
                z = z[z.alpha.eq(.1)&z.denominator.gt(0)]
            z = z[z.denominator.eq(z.events)].copy()
            z["status"] = np.where(z.denominator>0,"OBSERVED","INSUFFICIENT")
            changes.append(z)
    cells = []
    for flag,ref in (("cov","ORIG"),("cov","A3P"),("hit","ORIG"),("hit","A3P"),("hit","four")):
        length = 16 if ref=="four" else 8
        bits = x[flag+"_bits_"+ref].to_numpy()
        def sums(v):
            return np.bincount(codes*length+bits,weights=v,minlength=n*length).astype(int)
        z = index.loc[index.index.repeat(length)].reset_index(drop=True)
        z["denominator"] = z["events"]
        z["events"] = sums(np.ones(len(x)))
        z["bits"] = np.tile([format(j,"04b" if length==16 else "03b") for j in range(length)],n)
        z["measure"],z["ref_method"] = flag,ref
        z["order"] = "ORIG,A3P,X,Y" if length==16 else ref+",X,Y"
        z["status"] = np.where(z.events>0,"OBSERVED","INSUFFICIENT")
        added = {}
        for m in ("ORIG","A3P","X","Y","GUARD","TRIM","ADD","PICK4","PICK","FULL","NO_A",
                  "NO_A3","NO_Araw","NO_Y","NO_BOTH"):
            added["cov_"+m] = sums(x["cov_"+m])
            added["hit_"+m] = sums(x["hit_"+m])
            added["lost_"+m] = z.events-added[flag+"_"+m]
            for a in ("ORIG","A3P","X","Y"):
                added[f"same_{a}_{m}"] = sums(x["same_"+a+"_"+m])
                added[f"changed_{a}_{m}"] = sums(x["hit_"+m]*x["hit_"+a]-x["same_"+a+"_"+m])
        for field in ("shared_X","candidate_C4","candidate_wide","candidate_multi","passed_ORIG","passed_A3P",
                      "passed_Y","in_pool_ORIG","in_pool_A3P","in_pool_Y"):
            added[field] = sums(x[field])
        for a in ("ORIG","A3P","Y"):
            for field in ("guarded","trimmed","blocked","budget_drop"):
                added[field+"_"+a] = sums(x[field+"_"+a])
            for reason in x["reason_"+a].unique():
                added[a+"_reason_"+reason.replace(";","_")] = sums(x["reason_"+a].eq(reason))
        for a in ("ORIG","A3P","X","Y"):
            for metric in ("hit","cov"):
                added[f"{metric}_recovered_{a}"] = sums(x[f"{metric}_recovered_{a}"])
        for old,new in zip(ev.STAGES,ev.STAGES[1:]):
            for metric in ("hit","cov"):
                v,u = x[metric+"_"+old],x[metric+"_"+new]
                both = sums(v*u)
                added[f"{metric}_both_{new}"] = both
                added[f"{metric}_gain_{new}"] = sums(u)-both
                added[f"{metric}_loss_{new}"] = sums(v)-both
                added[f"{metric}_neither_{new}"] = z.events-sums(u)-sums(v)+both
                if metric=="hit":
                    added[f"lost_covered_{new}"] = sums(v*(1-u)*x["cov_"+new])
        # Mutually exclusive diagnosis for baseline X misses, with the ADD
        # candidate sets used only for the downstream opportunity assessment.
        missed = x.hit_X.eq(0)
        shared = x.shared_X.eq(1)
        candidate = x.candidate_wide.eq(1)
        for reason,mask in {
            "X_uncovered":x.cov_X.eq(0),"X_shared":shared,
            "X_covered_no_wide":x.cov_X.eq(1)&~shared&~candidate,
            "X_covered_rank_loss":~shared&candidate&x.cov_X.eq(1)&x.hit_PICK.eq(0),
            "X_covered_pick_recovers":~shared&candidate&x.cov_X.eq(1)&x.hit_PICK.eq(1)
        }.items():
            added[reason] = sums(missed&mask)
        assert np.array_equal(sum(added[k] for k in added if k.startswith("X_")),sums(missed))
        cells.append(pd.concat([z,pd.DataFrame(added)],axis=1))
    cells = pd.concat(cells,ignore_index=True).assign(method="FULL")
    retention = cells[cells.bits.isin(["100","010","001","101"])].copy()
    retention["retained"] = retention.events-retention.lost_FULL
    retention["status"] = np.select([retention.events.eq(0),retention.lost_FULL.gt(0)],
                                    ["INSUFFICIENT","FAIL"],default="PASS")
    return cells,pd.concat(changes,ignore_index=True),retention


def diagnostics(s,real):
    normal,proposals = defaultdict(Counter),defaultdict(Counter)
    for row in s[s.method.isin(("ORIG","X","Y","ADD","FULL"))].itertuples():
        common = row.batch,row.direction,row.alpha
        for source,T in [(row.lineage_group,"ALL"),("ALL","ALL")]+(
                [] if real else [(row.lineage_group,row.T),("ALL",row.T)]):
            group = (*common,source,T)
            if row.method=="ORIG":
                data = json.loads(row.normal_cells)
                for region in ("pure","before","between","after"):
                    for i,n in enumerate(data.get(region,[0]*8)):
                        normal[group+("ORIG,X,Y","NA",region,format(i,"03b"))]["points"] += n
            if row.method in ("ORIG","X","Y"):
                for ref in ("ORIG","X","Y"):
                    if row.method!=ref:
                        values = json.loads(getattr(row,"fp_"+ref))
                        r = normal[group+(row.method,ref,"FP","-")]
                        r.update(values)
                        r["FP"] += row.FP
            else:
                detail = row.component_truth if row.method=="ADD" else row.proposal_truth
                for x in json.loads(detail):
                    key = group+(row.method,x.pop("origin"),x.pop("reason"))
                    x.pop("proposal_id",None)
                    x.pop("component_id",None)
                    proposals[key].update(x)
                    proposals[key]["count"] += 1
    def frame(data,extra):
        return pd.DataFrame([{**dict(zip(KEYS+extra,k)),**v} for k,v in data.items()])
    a = frame(normal,["method","ref_method","region","bits"])
    for field in ("fp_overlap","tp_extension","isolated","all_edges","fp_edges"):
        if field not in a:
            a[field]=0
        a.loc[a.region=="FP",field]=a.loc[a.region=="FP",field].fillna(0)
    b = frame(proposals,["method","origin","reason"])
    if b.empty:
        b = pd.DataFrame([dict(batch=s.batch.iloc[0],method="FULL",origin="-",reason="no_proposals",count=0)])
    return a,b


def capacity(w,real):
    if real:
        w = w[w.length_class!="width"]
    keys = ["batch","source","direction","alpha","method","length_class","width"]
    x = pd.concat([w,w.assign(source="ALL")],ignore_index=True).groupby(keys,as_index=False)[ev.CAP].sum(min_count=1)
    assert ((x.P<=x.K_any)&(x.K_any<=x.C)&(x.C<=x.N)).all()
    y = x[x.method=="ADD"]
    assert ((y.P<=y.K4)&(y.K4<=y.Kwide)&(y.Kwide<=y.K_any)&(y.P_PICK4<=y.K4)&(y.P_PICK<=y.Kwide)).all()
    for name,k in (("C4","recall4"),("Cwide","recallwide"),("multi","recall_multi")):
        x[name+"_per_segment"] = x[name+"_count"]/x.segments
        x[name+"_recall"] = x[k]/x.N
    x["status"]=np.where(x.N>0,"OBSERVED","INSUFFICIENT")
    return x


def controls(p):
    keys = ["batch","source","direction","alpha","method"]
    out = []
    for field in ("covered","peak"):
        strata = [[],["width"],["T","width"]]
        if "condition" in p:
            strata.append(["width","strength","sign","condition","platform_v"])
        elif "gap" in p and "_g" not in p.batch.iloc[0]:
            strata.append(["gap","pattern","strength","sign"])
        for cols in strata:
            x = pd.concat([p,p.assign(source="ALL")],ignore_index=True)
            g = x.groupby(keys+cols+[field+"_cell"]).size().unstack(fill_value=0)
            g = g.reindex(columns=["both","injected_only","normal_only","neither"],fill_value=0)
            g["denominator"]=g.sum(axis=1)
            out.append(g.reset_index().assign(measure=field,partition=";".join(cols) or "all"))
    return pd.concat(out,ignore_index=True)
