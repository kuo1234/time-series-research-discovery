"""Mechanism diagnostics, paired fixtures, and truth-only upper bounds."""
import sys,math
from pathlib import Path
from collections import Counter,defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from report21 import (H,OLD,NEW,FULL,PRIMARY,np,head,sha,load,totals,weighted,sources,
                     shadow20,MODES,MAIN,interval,location21)

def history(b,ix,old,rank,bins,tables):
    n,groups=sources(b,ix)
    score=np.array([r["values"]["J14"]["VUS-PR"] for r in rank])
    has=np.array([z["targets"]>0 for z in old])
    large=np.array([z["length"]=="large" for z in bins])
    assert sum(has[ix])==sum(large[ix])==125 and sum(has[ix]&large[ix])==3
    ctx=totals(old[i]["ctx"] for i in ix)
    assert ctx["visible_single"]==977 and ctx["single"]==671
    tables["d21"].append(dict(head(FULL,"O",len(ix),"historical","Z0","baseline"),**ctx,
                              targets_125=has[ix].sum(),large_125=large[ix].sum(),both=(has[ix]&large[ix]).sum()))
    data=[dict(bins=bins[i]) for i in ix]
    for ratio in (False,True):
        result=weighted(data,b.src[ix],score[ix],ratio)
        tables["d21"].append(dict(head(FULL,"J14",len(ix),"middle",policy="match_ratio" if ratio else "match"),**result))
    for field in ("length","events","positive","ratio","scales","duplicates"):
        for value in sorted({bins[i][field] for i in ix}):
            indices=[i for i in ix if bins[i][field]==value]
            if len(indices)<5:
                continue
            v=score[indices]
            tables["strata"].append(dict(head(FULL,"J14",len(v),"absolute",policy="legacy_scales" if field=="scales" else field),stratum=value,
                total=math.fsum(v),gap70=math.fsum(.70-v),remaining=math.fsum(1-v),large=large[indices].sum(),
                targets=has[indices].sum(),both=(large[indices]&has[indices]).sum()))
    for j,g in enumerate(groups):
        v=score[g]
        tables["strata"].append(dict(head(FULL,"J14",len(ix),"absolute",policy="source"),stratum="group",
            group=j,units=len(v),total=math.fsum(v),gap70=math.fsum(.70-v),remaining=math.fsum(1-v)))
    for a in old[0]["alt"]:
        z=[old[i]["alt"][a] for i in ix]
        tables["d21"].append(dict(head(FULL,a,len(z),"O","Z0","historical"),
            gain=sum(r["gain"] for r in z),lost=sum(r["lost"] for r in z),
            **totals(r["metrics"] for r in z)))
    area=defaultdict(list)
    for i in ix:
        for name,z in old[i]["c20"].items():
            a,order=name.split("/")
            seen=set().union(*map(set,z["ids"].values()))
            area[a,order,"all"].append(dict(gain=len(z["new"]),lost=len(z["lost"]),kept=len(z["old"])-len(z["lost"]),
                events=len(seen),touched_new=len(seen.intersection(z["new"])),paid=len(z["peaks"]),peak_slots=z["slots"],
                points=sum(r["points"] for r in z["rows"].values())))
            for key,r in z["rows"].items():
                area[a,order,key].append(r)
    for (a,order,key),rows in sorted(area.items()):
        if len(rows)>=5:
            tables["d21"].append(dict(head(FULL,a,len(rows),"J14","W60",order),stratum=key,**totals(rows)))
    for a in OLD:
        cells=defaultdict(Counter)
        for i in ix:
            proof=old[i]["proof"][a]
            level=shadow20.admissible([z["cell"] for z in proof])
            v=rank[i]["values"][a]["VUS-PR"]
            label=("positive" if v>score[i] else "nonpositive","long_loss" if not level[5] else
                   "short_loss" if not level[6] else "cost" if not level[7] else "safe")
            cells[label].update(files=1,delta=v-score[i],gap70=.70-v,below70=int(v<.70),
                rank_up_unsafe=int(v>score[i] and not level[7]),safe_below70=int(level[7] and v<.70),
                positive=sum(d["positive"] for d in proof),retained=sum(d["retained"] for d in proof),
                normal=sum(d["normal"] for d in proof),old_normal=sum(d["old_normal"] for d in proof))
        small=Counter()
        for label,c in cells.items():
            if c["files"]<5:
                small.update(c)
            else:
                tables["d21"].append(dict(head(FULL,a,c["files"],"M2","four","cross"),stratum="/".join(label),**c))
        if small["files"]>=5:
            tables["d21"].append(dict(head(FULL,a,small["files"],"M2","four","cross"),stratum="pooled",**small))

def diagnostics(ix,rows,tables):
    for name in ("top","support","phase"):
        groups=defaultdict(list)
        for i in (range(len(rows)) if name=="phase" else ix):
            for label,d in rows[i][name].items():
                groups[label].append(d)
        for label,parts in groups.items():
            if name=="phase":
                a,l,w,tag=label.split("/")
                assert len(parts)==42
                h=dict(head("Extremes42",a,42,"base","phase",tag),layer=l,width=w)
                if tag=="grid":
                    h["reference"]="grid_A"
            elif name=="top":
                order,a=label.split("/")
                h=head(FULL,a,len(parts),"J14","top1",order)
            else:
                a,g=label.split("/")
                h=head(FULL,a,len(parts),"J14","support",g)
            tables[name].append(dict(h,**totals(parts)))
    for a in NEW:
        for j in range(6):
            pairs=[rows[i]["pairs"][a][j] for i in ix]
            z=totals({k:v for k,v in p.items() if k not in ("zone","group")} for p in pairs)
            assert z["new_cost2"]-z["old_cost2"]==z["tie_delta2"]+z["strict_delta2"]
            tables["top"].append(dict(head(FULL,a,len(ix),"J14","inversion",pairs[0]["zone"]),
                                      size=pairs[0]["group"],**z))

def layers(ix,alarm,tables):
    for mode in MODES:
        for policy in MAIN:
            for a in PRIMARY:
                for field in ("hit","exact","raw"):
                    hist=Counter()
                    for i in ix:
                        tr=alarm[i]["trace"]
                        get=lambda arm:set(tr[f"{mode}/{policy}/{arm}"][field])
                        raw=[get(arm) for arm in (a,a+"_8",a+"_12")]
                        base=get("J14")
                        u=set.union(*raw)
                        hist.update(j14=len(base),union_truth_bound=len(u),intersection=len(set.intersection(*raw)),
                                    lost_all=len(base-u))
                        for j,z in enumerate(raw):
                            layer=(4,8,12)[j]
                            hist.update({f"hit{layer}":len(z),f"lost{layer}":len(base-z),f"gain{layer}":len(z-base),
                                         f"only{layer}":len(z-set.union(*(raw[:j]+raw[j+1:])))})
                    tables["layers"].append(dict(head(FULL,a,len(ix),"J14",mode,policy),field=field,**hist))

def synthetic(book,tables):
    groups=defaultdict(Counter)
    comparisons=defaultdict(lambda:defaultdict(Counter))
    counts=Counter()
    for k,pin in book["files"].items():
        r=load(H/"synthetic"/(k+".json"),pin)
        assert r["pin"]==book["pin"] and r["code"]==book["code"]
        for row in r["data"]:
            seed,bg,kind=row["key"]
            counts[seed,bg,kind]+=1
            for label,z in row["cells"].items():
                lane,arm,policy=label.split("/")
                groups[bg,kind,lane,arm,policy,"all"].update(z)
                if kind=="pair":
                    gap=(2,3,6,16,59)[(seed//60)%5]
                    groups[bg,kind,lane,arm,policy,str(gap)].update(z)
                if lane=="global" and arm in PRIMARY:
                    refs=[arm+"_"+tag for tag in ("ONE","MIS","POOL","60","8","12")]
                elif arm=="Z21":
                    refs=["Z_ONE","Z_MIS","Z_POOL","Z60","Z60_REPEAT","Z15","Z30","Z8","Z12"]
                elif arm.startswith("direct"):
                    refs=[arm.replace("direct","pixel")]
                else:
                    continue
                for ref in refs:
                    other=row["cells"][f"{lane}/{ref}/{policy}"]
                    fields=("paid","submitted","peak") if kind in ("clean","periodic") else ("hits","double","exact")
                    record=comparisons[kind,lane,arm,ref,policy][seed]
                    record.update({f:z[f]-other[f] for f in fields})
    assert len(counts)==12600 and set(counts.values())=={1}
    for (bg,kind,mode,a,policy,gap),z in sorted(groups.items()):
        assert z["cases"]==(600 if gap=="all" else 120)
        tables["synthetic"].append(dict(head("Synthetic",a,z["cases"],"absolute",mode,policy),
            background=bg,kind=kind,gap=gap,**z))
    for (kind,mode,a,ref,policy),by in sorted(comparisons.items()):
        assert len(by)==600
        for field in by[21000]:
            values=np.array([by[k][field]/3 for k in sorted(by)])
            tables["fixture_pairs"].append(dict(head("Synthetic",a,600,ref,mode,policy),kind=kind,metric=field,
                delta=values.mean(),sd=values.std(ddof=1),wins=(values>0).sum(),ties=(values==0).sum(),
                losses=(values<0).sum()))

def oracle(b,ix,old,rank,alarm,upper,checks,tables):
    n,groups=sources(b,ix)
    arms=OLD+NEW
    levels={"free":0,"long":5,"all":6,"cost":7}
    proof=np.zeros((len(rank),len(arms),8),bool)
    values=np.array([[r["values"][a]["VUS-PR"] for a in arms] for r in rank])
    for i in ix:
        for j,a in enumerate(arms):
            cells=([z["cell"] for z in old[i]["proof"][a]] if a in OLD else alarm[i]["proof"][a])
            proof[i,j]=shadow20.admissible(cells)
    for pool,extra in (("old46",[]),("add_main",["P21","T21"]),("add_MIS",["P21_MIS","T21_MIS"])):
        cols=[arms.index(a) for a in OLD+extra]
        for name,level in levels.items():
            h=head(FULL,pool,len(ix),"truth_bound","rank",name,"ORACLE")
            rows=[]
            for j,g in enumerate(groups):
                valid=proof[g,:,level][:,cols]
                assert valid[:,0].all()
                v=values[g][:,cols]
                each=np.where(valid,v,-np.inf).max(1)
                source=v[:,valid.all(0)].sum(0).max()
                assert source<=each.sum()+1e-10
                z=dict(h,group=j,units=len(g),total=source,file_sum=each.sum(),
                       eligible=valid.sum(),common=valid.all(0).sum())
                tables["oracle_source"].append(z)
                rows.append(z)
            keep=np.argsort(-n,kind="stable")[2:]
            source=math.fsum(r["total"] for r in rows)/len(ix)
            if (pool,name)==("old46","free"):
                assert abs(source-.6875162377659289)<1e-12
            tables["oracle"].append(dict(h,source=source,file=math.fsum(r["file_sum"] for r in rows)/len(ix),
                source_trim=math.fsum(rows[j]["total"] for j in keep)/n[keep].sum(),
                file_trim=math.fsum(rows[j]["file_sum"] for j in keep)/n[keep].sum()))
    for label in upper[0]:
        mode,a,level=label.split("/")
        h=head(FULL,a,len(ix),"truth_bound",mode,level,"ORACLE")
        agg=[]
        for j,g in enumerate(groups):
            parts=[upper[i][label] for i in g]
            state=Counter(d["status"] for d in parts)
            totals0=totals({k:z[k] for k in ("points","windows","visible","targets","eligible","forced","forced_complete")}
                          for z in parts)
            feasible=[d for d in parts if d["value"] is not None]
            z=dict(optimal=state["OPTIMAL"],infeasible=state["INFEASIBLE"],unresolved=state["UNRESOLVED"],
                   feasible=len(feasible),joint=sum(d["value"] for d in feasible),
                   upper=sum(d["upper"] for d in parts if d["upper"] is not None),
                   witnesses=sum(len(d["witness"]) for d in parts),**totals0)
            z["gap"]=z["upper"]-z["joint"]
            assert z["gap"]>=0 and z["joint"]<=z["forced"]<=z["eligible"]
            assert z["optimal"]+z["infeasible"]+z["unresolved"]==len(g)
            tables["oracle_source"].append(dict(h,group=j,units=len(g),total=z["joint"],**z))
            agg.append(z)
        tables["oracle"].append(dict(h,**totals(agg)))
        tables["witness_checks"].append(dict(h,**totals(agg),verified=sum(checks[i]["checked"][label] for i in ix)))
