"""Opening-side reference checks only. Do not import into the predictor."""
import numpy as np


def need(ok, message):
    if not ok:
        raise ValueError(message)


def rank_report(counts, totals):
    """Full822, by-source sums in locked source order. No file-weight approximation."""
    n = np.asarray(counts)
    need(n.shape==(23,) and n.dtype.kind in 'iu' and np.all(n>0) and n.sum()==822,'cohort')
    z = {a:np.asarray(s,dtype=float) for a,s in totals.items()}
    need({'J14','P21','T21'}<=set(z) and all(x.shape==n.shape and np.isfinite(x).all()
         and (x>=0).all() and (x<=n+1e-9).all() for x in z.values()),'source totals')
    need(abs(z['J14'].sum()/822-.6671333265465389)<1e-9,'J14 regression')
    w = np.random.Generator(np.random.PCG64(16)).multinomial(23,[1/23]*23,10000)
    denom = w@n
    def stats(x):
        m = x.sum()/822
        boot = (w*x).sum(1)/denom
        lo,hi = np.quantile(boot,[.025,.975],method='linear')
        p = (1+np.count_nonzero(abs(boot-m)>=abs(m)))/10001
        return dict(mean=float(m),lo=float(lo),hi=float(hi),p=float(p),
                    leave_min=float(np.min((x.sum()-x)/(822-n))),equal=float(np.mean(x/n)))
    diffs = {a:stats(z[a]-z['J14']) for a in ('P21','T21')}
    low = min(row['p'] for row in diffs.values())
    for row in diffs.values():
        row['holm2'] = min(1.,max(row['p'],2*low))
    return dict(deltas=diffs,absolute={a:stats(x) for a,x in z.items()},
                total_gap70={a:float(.70*822-x.sum()) for a,x in z.items()})


def compare(y, windows0, old, windows1, new, locked=()):
    """Per-file gross changes on actual marks. Supply true locked points, never full masks.
    Caller separately checks CTX quotas, dense groups and PEAK/M2 exclusion targets.
    """
    y = np.asarray(y)
    need(y.ndim==1 and len(y) and np.isin(y,[0,1]).all(),'labels')
    b = np.diff(np.r_[0,y.astype(np.int64),0])
    ids = np.cumsum(b==1)[:-1]*y
    ids = ids.astype(np.int64)
    length = np.bincount(ids)
    def hit(ps):
        return {int(ids[p]) for p in ps if ids[p]}
    fixed = hit(locked)
    def state(starts,points):
        need(len(points)==len(set(points)) and all(0<=p<len(y) for p in points),'points')
        hits = hit(points)
        unique = hits-fixed
        normal = sum(int(not ids[p]) for p in points)
        edges = {(a,int(ids[p])) for a in starts for p in points
                 if a<=p<a+61 and ids[p] and length[ids[p]]>=61}
        return hits,unique,normal,len(points)-normal-len(unique),edges
    need(len(old)==len(new),'unequal spending')
    h0,a,n0,r0,e0 = state(windows0,old)
    h1,b,n1,r1,e1 = state(windows1,new)
    def counts(s):
        return [sum(1 for k in s if lo<=length[k]<hi) for lo,hi in
                [(1,2),(2,61),(61,np.inf)]]
    need(len(b)-len(a)+n1-n0+r1-r0==0,'payment mismatch')
    return dict(paid=len(old),all_lost=counts(h0-h1),union_lost=counts(a-b),
                union_gain=counts(b-a),lost_long_edges=len(e0-e1),
                normal_delta=n1-n0,repeat_delta=r1-r0)


def opportunity(before, after, changed, target=.70):
    """A deliberately loose upper bound when only a subset of files is mutable."""
    x,z = np.asarray(before,float),np.asarray(after,float)
    take = np.asarray(changed)
    need(x.ndim==1 and len(x)>0 and x.shape==z.shape==take.shape and take.dtype==np.bool_
         and all(np.isfinite(v).all() and (v>=0).all() and (v<=1+1e-9).all() for v in (x,z))
         and np.allclose(x[~take],z[~take],atol=1e-9,rtol=0),'panel')
    h = int(take.sum())
    return dict(h=h,required_mean=float((target*len(x)-x.sum())/h) if h else None,
                ceiling=float(x.mean()+(1-x[take]).sum()/len(x)),actual=float(z.mean()))
