"""Reconstruct a source-cluster interval from public sufficient statistics, no individual files.

CSV fields: comparison,group,n,total. Assign group=0..m-1 in increasing original source
order within each comparison. Macro F1 uses n=1 and a source-level paired F1 difference.
"""
from collections import defaultdict
import csv
import json
import sys
import numpy as np


def summarize(rows,seed=16,draws=10000):
    pairs=sorted((int(r["group"]),int(r["n"]),float(r["total"])) for r in rows)
    m=len(pairs)
    n=np.array([p[1] for p in pairs],dtype=np.int64)
    d=np.array([p[2] for p in pairs])
    if (not m or [p[0] for p in pairs]!=list(range(m)) or (n<=0).any() or
        not np.isfinite(d).all() or draws<1):
        raise ValueError("source statistics")
    avg=d.sum()/n.sum()
    out=dict(sources=m,units=int(n.sum()),estimate=float(avg),equal=float((d/n).mean()))
    if m<2:
        return dict(out,status="INSUFFICIENT")
    weights=np.random.default_rng(seed).multinomial(m,[1/m]*m,size=draws)
    boot=(weights@d)/(weights@n)
    lo,hi=np.quantile(boot,[.025,.975])
    omit=(d.sum()-d)/(n.sum()-n)
    p=(1+np.count_nonzero(abs(boot-avg)>=abs(avg)))/(draws+1)
    top=np.argsort(-d,kind="stable")[:2]
    keep=np.ones(m,bool)
    keep[top[d[top]>0]]=False
    return dict(out,status="OK",lo=float(lo),hi=float(hi),p=float(p),
                leave_low=float(omit.min()),leave_high=float(omit.max()),
                trim=float(d[keep].sum()/n[keep].sum()) if keep.any() else None)


def holm3(results):
    names=("R17","A17","C17")
    order=sorted(names,key=lambda k:results[k]["p"])
    previous=0.
    for j,k in enumerate(order):
        previous=max(previous,min(1.,(3-j)*results[k]["p"]))
        results[k]["holm3"]=previous


def main(path):
    tables=defaultdict(list)
    with open(path,encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            tables[row["comparison"]].append(row)
    results={k:summarize(rows) for k,rows in tables.items()}
    for k in ("R17","A17","C17"):
        if results[k]["sources"]!=23 or results[k]["units"]!=(23 if k=="A17" else 822):
            raise ValueError("incomplete primary "+k)
    holm3(results)
    print(json.dumps(results,sort_keys=True,allow_nan=False,indent=2))


if __name__=="__main__":
    main(sys.argv[1])
