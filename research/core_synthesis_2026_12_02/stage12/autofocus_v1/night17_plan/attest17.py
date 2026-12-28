"""After opening. Private side once original M2, score870 and local truth are available."""
from rank17 import need, views, covers
import numpy as np


def events(y):
    ids = np.cumsum(np.diff(y.astype(int),prepend=0)>0)*y
    return ids, np.bincount(ids,minlength=1)


def sets(ids,mask):
    return set(ids[mask])-{0}


def difference(a,b,sizes):
    return {tag:[int(t) for t in sorted(group)] for tag,group in (
        ("gain",b-a),("loss",a-b),("lost_long",{t for t in a-b if sizes[t]>=61}))}


def trace(y,m2,v,save_centers=False):
    """Peak ledgers for raw vs smoothed maxima, plus all contact and length-61 witnesses."""
    need(y.ndim==1 and y.dtype==bool and y.shape==m2.shape==v.shape,"shape")
    ids,size=events(y)
    result={}
    for cap in (False, True):
        ref=views(m2,cap)
        for k in (None,int(ref[0].sum())):
            other=views(v,cap,k)
            key=("CAP240" if cap else "Bi")+("/points" if k is not None else "/0.1")
            row={}
            for name,before,after in zip(("contact","smooth","raw"),ref,other):
                delta=difference(sets(ids,before),sets(ids,after),size)
                safe=covers(before,after)
                need(not safe or not delta["lost_long"],"invalid long certificate")
                row[name]=dict(delta,guard=safe)
                if save_centers:
                    row[name]["centers"]=np.flatnonzero(after).tolist()
            counts=np.bincount(ids[other[0]],minlength=len(size))
            prior=np.bincount(ids[ref[0]],minlength=len(size))
            row["coverage_reduced"]=np.flatnonzero((counts<prior)&(size>=61)&(np.arange(len(size))>0)).tolist()
            row["normal_delta"]=int(counts[0]-prior[0])
            result[key]=row
    return result


def ceiling(values,ledger,arms):
    """Diagnostic only. M2 must be admitted to every nested feasible set."""
    need("M2" in arms and all(np.isfinite(values[k]) for k in arms),"oracle")
    out={}
    for j,level in enumerate(("free","contact","smooth","raw","coverage")):
        possible=[]
        for a in arms:
            rows=ledger[a].values()
            if any(r[f]["lost_long"] for r in rows for f in ("contact","smooth","raw")[:j]):
                continue
            if j==4 and any(r["coverage_reduced"] for r in rows):
                continue
            possible.append(a)
        need("M2" in possible,"infeasible baseline")
        winner=max(possible,key=values.__getitem__)
        out[level]=dict(winner=winner,score=float(values[winner]),eligible=len(possible))
    return out
