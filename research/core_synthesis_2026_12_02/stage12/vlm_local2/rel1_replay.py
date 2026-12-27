"""Recompute paired historical effects, budgets, event differences and guard totals."""
import sys
import numpy as np
import pandas as pd

assert __debug__
key=["panel","file_id","source_id"]
arms=key+["arm"]
def read(name):
    return pd.read_csv(name+".csv")

files=read("files").set_index(key,verify_integrity=True)
counts=read("counts").set_index(arms,verify_integrity=True)
guard=read("guard").set_index(arms,verify_integrity=True).loc[counts.index]
assert len(counts)==len(read("guard"))
assert counts.stage.eq("H").all() and files.exposed.eq(1).all()
assert not guard[["missing_primary","changed_alarms","violations"]].any().any()
assert (counts.extra==counts.normal+counts["repeat"]+counts.new).all()
assert (counts.new==counts.repair+counts.second).all()
assert (counts.extra==counts.k.where(counts.index.get_level_values("arm")!="P0",0)).all()
assert counts.index.droplevel("arm").unique().sort_values().equals(files.index.sort_values())
diffs=read("losses")
assert not diffs.duplicated(arms+["event_id"]).any()
diffs["delta"]=np.where(diffs.change=="gain",1,-1)
net=diffs.groupby(arms+["kind"]).delta.sum().unstack(fill_value=0).reindex(counts.index,fill_value=0)
lost=diffs[(diffs.kind=="long")&(diffs.change=="loss")].groupby(arms).size()
assert guard.lost_long.eq(lost.reindex(counts.index,fill_value=0)).all()
assert guard.lost_parent_long.ge(guard.lost_long).all()
fields=["single","two60","long","normal","repeat","repair","second"]
results=[]
sources=[]
for panel,f in files.groupby(level="panel"):
    assert len(f)==(350 if panel.startswith("U350") else 53)
    ref,=guard.loc[panel].reference.unique()
    a=counts.loc[panel].xs(ref,level="arm")[fields].sort_index()
    if panel=="U350_Bi_ADD1":
        assert (f.boxes.sum(),f.covered.sum(),f[fields[:3]].sum().sum())==(1902,3008,16308)
    for name,grp in counts.loc[panel].groupby(level="arm"):
        b=grp.droplevel("arm").sort_index()
        assert b.k.equals(f.droplevel("panel").k.sort_index())
        d=b[fields]-a
        assert (d[fields[:3]]==net.loc[panel].xs(name,level="arm")[fields[:3]].sort_index()).all().all()
        if name in (ref,"P0"):
            continue
        d["short"]=d.single+d.two60
        s=d.groupby(level="source_id")
        m=s.mean()
        n=len(m)
        pick=np.random.default_rng(4218430).integers(n,size=(10000,n))
        lo,hi=np.quantile(m.values[pick].mean(1),[.025,.975],axis=0)
        leave=(m.sum()-m)/(n-1)
        for j,col in enumerate(d):
            z=dict(stage="H",panel=panel,arm=name,reference=ref,measure=col)
            results.append(dict(**z,total=d[col].sum(),estimate=m[col].mean(),lo=lo[j],hi=hi[j],
                                leave_min=leave[col].min(),leave_max=leave[col].max(),
                                win=(d[col]>0).sum(),tie=(d[col]==0).sum(),loss=(d[col]<0).sum()))
            for source,value in s[col].sum().items():
                sources.append(dict(**z,source_id=source,total=value,leave=leave.loc[source,col]))
for name,rows in [("effects",results),("source",sources)]:
    frame=pd.DataFrame(rows)
    if "--export" in sys.argv:
        frame.to_csv(name+".csv",index=False)
    else:
        pd.testing.assert_frame_equal(frame,read(name),rtol=1e-12,atol=1e-13)
cost=read("cost")
r=read("receipts")
assert len(r)==cost.views.sum() and r.cache.eq(0).sum()==r.request_id.nunique()==cost.success.sum()
assert r.groupby("pair_id").size().eq(2).all() and not cost.new_requests.any()
assert read("eligibility").query("panel=='W60_join'").units.sum()==703
supply=read("supply")
assert supply.status.eq("optimal").all() and (supply.protected_short<=supply.max_short).all()
assert (supply.protected_short>=supply.reference_new_short).all()
assert supply.groupby("panel").protected_short.sum().to_dict().items() >= dict(
    old_first=14,old_all=15,fresh_fixed=23,fresh_pool=28).items()
print("H replay:",len(counts),"arm rows,",len(results),"effects,",len(r),"historical views")
