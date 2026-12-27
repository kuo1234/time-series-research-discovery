"""Exploratory replay. Requires only the public VP3 archive. No fitting or model access."""
from pathlib import Path
import argparse
import hashlib
import zipfile
import numpy as np
import pandas as pd

PIN="3294bfd7d984c999aa57acb8d845e21915664ab7accca6a8ec7356a3a9a13f7e"
SCORES=["VUS-PR","AP","Standard-F1"]
PANELS=["U350","U279","New472","New248"]

def extract(path):
    with open(path,"rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==PIN
    z=zipfile.ZipFile(path)
    def table(n,cols):
        with z.open(n) as f:
            a=pd.read_csv(f,compression="gzip" if n.endswith(".gz") else None,
                          usecols=["split","key",*cols],low_memory=False)
        return a[a.split=="REAL"].drop(columns="split")
    roi=table("roster.csv",["source","scope","overlap"]).set_index("key")
    roi=roi.loc[roi.scope.isin(["old","extra"])].sort_index()
    assert len(roi)==822 and roi.index.is_unique
    # Selection features are computed only from the frozen M2 and W2 score maps.
    ex=table("rank/exchange.csv.gz",["arm","budget","cap","segments"])
    ex=ex.loc[ex.arm.isin(["M2","W2_L4"])&ex.budget.isin([1,5])]
    ex["run"]=ex.cap/ex.segments.clip(lower=1)
    v=ex.pivot(index="key",columns=["arm","budget"],values="run").loc[roi.index]
    assert v.notna().all().all()
    rank=table("rank/rank.csv.gz",["arm","smooth","status","T",*SCORES])
    rank=rank[rank.arm.isin(["M2","W2_L4","N0"])]
    def scores(arm,method):
        r=rank[(rank.arm==arm)&(rank.smooth==method)].set_index("key")
        assert r.index.is_unique and (r.status=="OK").all()
        return r.reindex(roi.index)[SCORES]
    scores0=scores("W2_L4","NONE")
    adaptive=scores("W2_L4","CAP240")
    raw=scores("M2","NONE")
    bi=scores("W2_L4","Bi")
    assert not any(a.isna().any().any() for a in (scores0,adaptive,raw,bi))
    ev=table("alarm/events.csv.gz",["size_bin"])
    freq=pd.crosstab(ev.key,ev.size_bin).loc[roi.index]
    roi["long"]=freq[3]
    roi["short"]=freq[[0,1,2]].sum(axis=1)
    roi["single"]=freq[0]
    roi["group"]=np.select([roi.long==0,roi.short==0],["short_only","long_only"],"mixed")
    u=roi[roi.scope=="old"]
    assert (len(u),u.long.sum(),u.short.sum(),u.single.sum())==(350,2668,13640,11536)
    assert abs(scores0.loc[u.index,"VUS-PR"].mean()-.68210444)<1e-8
    assert abs(raw.loc[u.index,"VUS-PR"].mean()-.67752002)<1e-8
    return roi,v,scores0,adaptive,raw,bi,scores("N0","NONE")

def stats(d,groups):
    grp,ids=np.unique(groups,return_inverse=True)
    sums=np.bincount(ids,weights=d)
    counts=np.bincount(ids)
    rng=np.random.default_rng(130031)
    w=rng.multinomial(len(grp),np.ones(len(grp))/len(grp),size=10000)
    lo,hi=np.quantile((w@sums)/(w@counts),[.025,.975])
    leave=(sums.sum()-sums)/(len(d)-counts)
    return dict(delta=d.mean(),lower=lo,upper=hi,leave_min=leave.min(),leave_max=leave.max(),
                source_avg=(sums/counts).mean(),sources_up=(sums>1e-12).sum(),
                sources_down=(sums< -1e-12).sum(),wins=(d>1e-12).sum(),losses=(d< -1e-12).sum(),
                loss_gt_05=(d<-.05).sum(),without_top2=np.sort(d)[:-2].mean())

def run(path,out):
    out.mkdir(parents=True,exist_ok=True)
    r,v,w,c,m,b,n=extract(path)
    results,structure,sources,breakdown=[],[],[],[]
    for panel in PANELS:
        use=r.scope.eq("old" if panel.startswith("U") else "extra")
        if panel in ["U279","New248"]:
            use &= r.overlap.eq(0)
        x=r.loc[use]
        assert len(x)==int("".join(i for i in panel if i.isdigit()))
        idx=x.index
        # Truth is used only for summaries, never for choosing the curve.
        for group,mask in dict(all=use,short_only=use&(r.long==0),mixed=use&(r.short>0)&(r.long>0),
                long_only=use&(r.short==0),long_1to5=use&(r.short==0)&(r.long<=5),
                long_6plus=use&(r.short==0)&(r.long>5)).items():
            i=r.index[mask]
            if not len(i):
                continue
            z=r.loc[i]
            vals={k:y.loc[i,"VUS-PR"].mean() for k,y in dict(N0=n,M2=m,W2=w,cap=c,bi=b).items()}
            d=(c.loc[i,"VUS-PR"]-w.loc[i,"VUS-PR"]).to_numpy()
            structure.append(dict(panel=panel,group=group,files=len(i),sources=z.source.nunique(),
                short=z.short.sum(),single=z.single.sum(),long=z.long.sum(),**vals,
                cap_delta=d.mean(),cap_contribution=d.sum()/len(x),cap_wins=(d>1e-12).sum(),
                cap_losses=(d< -1e-12).sum(),W2_contribution=(vals['W2']-vals['M2'])*len(i)/len(x),
                room=(1-vals["W2"])*len(i)/len(x),
                oracle_cap=np.maximum(0,d).sum()/len(x)))
        # Routing trials, fully enumerated here. All trials are retrospective.
        strategies=[("M2",m,None),("CAP240",c,None),("Bi",b,None)]
        for arm in ["M2","W2_L4"]:
            for level in [1,5]:
                for t in (60,90,120,180,240):
                    mask=v[arm,level].ge(t)
                    strategies.append((f"{arm}_B{level}_{t}",c,mask))
        for method,s,mask in strategies:
            use_curve=mask.loc[idx].to_numpy() if mask is not None else np.ones(len(x),bool)
            diff=s.loc[idx].to_numpy()-w.loc[idx].to_numpy()
            change=np.where(use_curve[:,None],diff,0.)
            for j,k in enumerate(SCORES):
                ref=w.loc[idx,k].mean()
                a=change[:,j]
                details=stats(a,x.source) if k=='VUS-PR' else {'delta':a.mean()}
                results.append(dict(panel=panel,policy=method,metric=k,files=len(x),routed=use_curve.sum(),
                                    estimate=ref+a.mean(),baseline=ref,**details))
            if method in ("M2_B1_90","CAP240"):
                for key,j in x.groupby('group').indices.items():
                    breakdown.append(dict(panel=panel,policy=method,group=key,files=len(j),
                        routed=use_curve[j].sum(),delta=change[j,0].mean(),ap_delta=change[j,1].mean(),
                        contribution=change[j,0].sum()/len(x)))
                for key,j in x.groupby("source").indices.items():
                    sources.append(dict(panel=panel,policy=method,source=key,files=len(j),
                        routed=use_curve[j].sum(),delta=change[j,0].mean(),ap_delta=change[j,1].mean(),
                        contribution=change[j,0].sum()/len(x)))
    for k,rows in dict(results=results,structure=structure,sources=sources,breakdown=breakdown).items():
        pd.DataFrame(rows).to_csv(out/(k+'.csv'),index=False,float_format='%.12g')

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("zip",type=Path)
    parser.add_argument("out",type=Path)
    opt=parser.parse_args()
    run(opt.zip,opt.out)
