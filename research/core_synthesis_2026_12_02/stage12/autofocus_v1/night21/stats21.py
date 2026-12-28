"""Aggregate-only analysis. Each panel uses its own ordered list of represented sources."""
from functools import lru_cache
import numpy as np

PRIMARY=("P21","T21")
METRICS=("VUS-PR","AP","Standard-F1")
F1={"author":("edges","empty","missed"),"one":("tp11","fp11","fn11"),"point":("tp_points","normal","fn_points")}

@lru_cache(maxsize=32)
def weights(size):
    w=np.random.Generator(np.random.PCG64(16)).multinomial(size,[1/size]*size,10000)
    w.flags.writeable=False
    return w

def interval(counts,totals):
    n=np.asarray(counts)
    x=np.asarray(totals,float)
    assert n.shape==x.shape and n.ndim==1 and n.dtype.kind in "iu" and n.min()>0 and np.isfinite(x).all()
    size=len(n)
    mean=x.sum()/n.sum()
    out=dict(mean=float(mean),units=int(n.sum()),sources=size,equal=float(np.mean(x/n)))
    if size==1:
        return dict(out,lo=None,hi=None,p=None,leave_min=None,leave_max=None,trim=None)
    w=weights(size)
    boot=(w*x).sum(1)/(w@n)
    lo,hi=np.quantile(boot,[.025,.975],method="linear")
    omit=(x.sum()-x)/(n.sum()-n)
    top=np.argsort(-x,kind="stable")[:2]
    keep=np.ones(size,bool)
    keep[top[x[top]>0]]=False
    return dict(out,lo=float(lo),hi=float(hi),p=(1+np.count_nonzero(abs(boot-mean)>=abs(mean)))/10001,
                leave_min=float(omit.min()),leave_max=float(omit.max()),
                trim=float(x[keep].sum()/n[keep].sum()) if keep.any() else None)

def holm(results):
    assert set(results)==set(PRIMARY)
    p=min(v["p"] for v in results.values())
    for v in results.values():
        assert (v["units"],v["sources"])==(822,23)
        v["holm2"]=min(1.,max(v["p"],2*p))

def decision(value,low):
    r={}
    for k in (69,70):
        r[f"reach{k}"]=int(value>=k/100)
        r[f"over{k}"]=int(value>k/100)
        r[f"lower{k}"]=None if low is None else int(low>k/100)
    return r

def f1(tp,fp,fn):
    return 2*tp/(2*tp+fp+fn) if tp else 0.

def rank_gates(arm,paired,stress):
    def get(p="Full822",ref="J14",metric="VUS-PR"):
        return paired[p,arm,ref,metric]
    z=get()
    base=dict(floor=z["mean"]>=.003)
    base.update({p:get(p)["mean"]>0 for p in ("New472","New248","NoYAHOO","NoUCR")})
    base.update({c:get(ref=arm+"_"+c)["mean"]>0 for c in ("ONE","MIS","POOL")})
    stable=dict(base,ci=z["lo"]>0,holm=z["holm2"]<.05,leave=z["leave_min"]>0,U350=get("U350")["mean"]>=0)
    stable.update({g:stress[arm,g]>=0 for g in ("pure_short","pure_long","mixed")})
    stable.update({f:get(metric=f)["mean"]>=0 for f in METRICS[1:]})
    return dict(increment=base,stable=stable,multiscale=dict(base,scale60=get(ref=arm+"_60")["mean"]>0))

def alarm_gates(means,g,edge,dense,z,ref):
    tests=dict(author=means["author"]["lo"]>0,one=means["one"]["mean"]>=0,
               point=means["point"]["mean"]>=0,normal=z["normal"]<ref["normal"],empty=z["empty"]<=ref["empty"],
               coverage=g["less_long"]==0,parent=edge["lost_long"]==0)
    for f in ("contact","peak","raw"):
        for size in ("single","short2","long"):
            tests[f+"_"+size]=g["lost_"+f+"_"+size]==0
        tests["dense_"+f]=dense[f+"_lost"]==0
    return tests

def location_gates(paid,net):
    z=paid["Z21"]
    tests=dict(net=sum(net)>=10,sources=sum(v>0 for v in net)>=3,leave=sum(net)>max(net),
               normal=z["normal_more"]==0,repeat=z["repeat_more"]==0,edges=z["lost_long_edges"]==0,
               dense=z["alarm13_lost_full"]==0)
    for k in ("single","short2","long"):
        tests[k]=z["lost_"+k]==0
        tests["d0_"+k]=z["d0_lost_"+k]==0
    for a in ("Z60","Z_MIS","Z_ONE"):
        tests[a]=z["single"]>paid[a]["single"]
    return tests
