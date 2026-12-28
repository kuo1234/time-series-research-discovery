"""Anonymous REL2 CPU replay: factorial effects, witnesses, receipts and source sensitivity."""
from collections import defaultdict
from itertools import product
import sys
import pandas as pd
import numpy as np
from effects import decompose

assert __debug__
def table(n):
    return pd.read_csv(n+".csv",keep_default_na=False)

keys=["stage","panel","file_id","source_id"]
idx=keys+["arm"]
f=table("files").set_index(keys,verify_integrity=True)
c=table("counts").set_index(idx,verify_integrity=True)
g=table("guard").set_index(idx,verify_integrity=True)
assert len(f)==708 and c.index.equals(g.index)
assert f.index.equals(c.index.droplevel("arm").unique())
assert not g[["missing_primary","changed_alarms"]].any().any()
assert (c.extra==c.normal+c["repeat"]+c.new).all() and (c.new==c.repair+c.second).all()
assert c.extra.eq(c.k.where(c.index.get_level_values("arm")!="P0",0)).all()
assert (g.duplicate_primary+g.duplicate_extra==c["repeat"]).all()
assert g[g.index.get_level_values("arm").str.endswith("_L61")].lost_edges.sum()==0
loss=table("losses")
assert not loss.duplicated(idx+["event_id"]).any()
loss["delta"]=np.where(loss.change=="gain",1,-1)
net=loss.groupby(idx+["kind"]).delta.sum().unstack(fill_value=0).reindex(c.index,fill_value=0)
assert g.lost_long.eq(loss[(loss.kind=="long")&(loss.change=="loss")].groupby(idx).size().reindex(c.index,fill_value=0)).all()
fields=["single","two60","long","normal","repeat","new","repair","second"]
source=[]
effects=[]
for (stage,panel,arm),rows in c.reset_index().groupby(["stage","panel","arm"]):
    ref="HEIGHT" if stage=="H" else "true_000"
    if arm.startswith("EXTRA_"):ref="EXTRA_SEC_MAX"
    if arm.startswith("REAL3_"):ref="REAL3_first_peak"
    if arm.endswith(("_PREFIX","_REFUSE")):ref=arm.split("_")[0]+"_PREFIX"
    a=rows.set_index(["file_id","source_id"]).sort_index()
    b=c.xs((stage,panel,ref),level=["stage","panel","arm"]).sort_index()
    assert a.k.equals(b.k)
    d=a[fields]-b[fields]
    assert (d[fields[:3]]==net.xs((stage,panel,arm),level=["stage","panel","arm"]).sort_index()[fields[:3]]).all().all()
    if arm in (ref,"P0"):continue
    d["short"]=d.single+d.two60
    sums=d.groupby(level="source_id").sum()
    means=d.groupby(level="source_id").mean()
    n=len(means)
    draws=np.random.default_rng(4218430).integers(n,size=(10000,n))
    lo,hi=np.quantile(means.values[draws].mean(1),[.025,.975],axis=0)
    for j,col in enumerate(d):
        tag=dict(stage=stage,panel=panel,arm=arm,reference=ref,measure=col)
        total=d[col].sum()
        effects.append(dict(**tag,total=total,mean=means[col].mean(),lo=lo[j],hi=hi[j],positive=(d[col]>0).sum(),
                            zero=(d[col]==0).sum(),negative=(d[col]<0).sum(),
                            outside_three=sums.loc[~sums.index.isin(["S17","S19","S22"]),col].sum() if stage=="H" else "NA"))
        for s,v in sums[col].items():
            source.append(dict(**tag,source_id=s,total=v,exclude_total=total-v,exclude_mean=means[col].drop(s).mean()))
for name,data in [("source",source),("effects",effects)]:
    frame=pd.DataFrame(data)
    if "--export" in sys.argv:
        frame.to_csv(name+".csv",index=False)
    else:
        saved=table(name)
        if name=="effects":frame["outside_three"]=frame.outside_three.astype(str)
        pd.testing.assert_frame_equal(frame,saved,atol=1e-12,rtol=1e-12)
fact=table("factorial")
assert len(fact)==216
for r in fact.itertuples():
    values={}
    for i in range(8):
        key=(r.stage,r.panel,r.file_id,r.source_id,f"{r.arm}_{i:03b}")
        v=c.loc[key]
        values[f"{i:03b}"]=int(v.single+v.two60 if r.measure=="short" else
                               g.loc[key,"lost_edges"] if r.measure=="lost_edges" else v[r.measure])
    for k,x in decompose(values).items():
        assert getattr(r,k)==(";".join(map(str,x)) if isinstance(x,list) else x)
gap=table("gap")
assert len(gap)==70 and not gap.duplicated(keys+["event_id"]).any()
for _,x in gap.groupby("panel"):
    assert len(x)==35 and x.original20.sum()==20 and x.common.sum()==24
    assert (x.original20==x.EXTRA_MICRO-x.EXTRA_SEC_MAX).all()
    assert (x.ADD1-x.HEIGHT).eq(1).all()
assert gap.groupby(["file_id","event_id"]).size().eq(2).all()
edges=defaultdict(lambda:defaultdict(dict))
for r in table("matching").itertuples():
    if r.arm=="F" and int(float(r.allowed)):
        edges[r.panel,r.file_id][r.parent_id][r.position]=(r.event_id,int(float(r.cert)))
def unpack(s):
    return set() if s=="NA" else set(s.split(";"))
bounds=table("bounds")
assert len(bounds)==8400
for r in bounds.itertuples():
    graph=edges[r.panel,r.file_id]
    assert len(graph)==r.k
    lock=unpack(r.locked_ids)
    targets=unpack(r.target_ids)
    allowed={i:{v:e for v,(e,safe) in opts.items() if safe or not r.arm.endswith("_cert")} for i,opts in graph.items()}
    optimum=max((len(targets&set(es)) for es in product(*(set(a.values()) for a in allowed.values()))
                 if lock<=set(es)),default=-1)
    if r.status=="optimal":
        witness=dict(pair.split(":") for pair in unpack(r.witness))
        assert witness.keys()==graph.keys()
        hits={allowed[i][v] for i,v in witness.items()}
        assert lock<=hits and optimum==int(r.upper)==len(hits&targets)
    else:
        assert r.status=="infeasible" and optimum==-1 and r.upper=="NA"
assert table("supply").groupby("arm").protected_short.sum().to_dict()==dict(fresh_chosen=13,fresh_fixed=23,fresh_pool=28)
for stage,num in [("H",39415),("DEV1",430)]:
    receipts=table("receipts").query("stage==@stage")
    assert receipts.request_id.nunique()==receipts.cache.eq(0).sum()==num
    assert receipts.status.eq(200).all() and receipts.finish.eq("stop").all()
assert table("relations").groupby(keys+["parent_id","arm"]).size().eq(2).all()
assert table("localization").groupby(keys+["parent_id","grid"]).size().eq(2).all()
print("Verified",len(c),"arm rows,",len(bounds),"bounds,",len(fact),"factorial rows and historical receipts.")
