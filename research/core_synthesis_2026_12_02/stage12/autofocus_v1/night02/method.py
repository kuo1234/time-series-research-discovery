"""MIX10 geometry and cached visual proposals only. No filesystem interface."""
from bisect import bisect_left
import numpy as np

def check(n,old,now,length=61):
    # Failure iff a gap in the final set contains a lost point and has >=length integers.
    x=[-1,*sorted(now),n]
    for p in set(old)-set(now):
        j=bisect_left(x,p)
        if x[j]-x[j-1]>length:return False
    return True

def midrank(x):
    _,inv,cnt=np.unique(x,return_inverse=True,return_counts=True)
    return ((np.cumsum(cnt)-cnt*.5)/len(x))[inv.reshape(-1)]

def peaks(x):
    if np.ptp(x)==0:return np.array([],int)
    a=np.r_[0,np.flatnonzero(np.diff(x))+1];v=x[a];return a[np.r_[True,v[1:]>v[:-1]]&np.r_[v[:-1]>v[1:],True]]

def predict(d,fine,local,dual,starts,p0,boxes,pts,ordinal):
    n=len(d);P=set(map(int,p0));D=set(map(int,pts));assert P<=D and len(D)==len(pts) and len(P)==len(boxes)
    assert n>=240 and all(x.shape==(n,) and np.isfinite(x).all() for x in [d,fine,local]) and dual.shape==(len(starts),60) and np.isfinite(dual).all()
    ok=np.ones(n,bool);ok[:2]=False;ok[-2:]=False
    for a,b in boxes:ok[max(0,a-2):b+2]=False
    t=np.arange(n);ok&=(t%60>=2)&(t%60<=57)
    q=np.unique(np.concatenate([peaks(x) for x in [d,fine,local]]));q=q[ok[q]];cells,start,count=np.unique(q//60,return_index=True,return_counts=True);K=min(4,len(cells))
    A=np.minimum(midrank(fine),midrank(local));H=midrank(d)
    # 26-point bands on either side, exclude a nine-point center, ignore nonexistent flank.
    acc=np.r_[0.,np.cumsum(A)];l=np.maximum(t-30,0);r=np.maximum(t-4,0);a=np.minimum(t+5,n);b=np.minimum(t+31,n)
    floor=((acc[r]-acc[l])+(acc[b]-acc[a]))/(r-l+b-a)
    spire=.45*midrank(A-floor)+.35*A+.20*H
    def order(x):return list(map(int,q[np.argsort(-x[q],kind='stable')]))
    def take(*ranks):
        it=[iter(row) for row in ranks];used=set();out=[]
        for k in range(K):
            p=next(p for p in it[k%len(it)] if p//60 not in used);out.append(p);used.add(p//60)
        return out
    def align(p):
        k=int(np.searchsorted(starts+60,p,side='right'));s=int(starts[k]);c=s+(p-s)//4*4
        opts=[u for u in range(max(c,p-2),min(c+4,p+3)) if ok[u] and u//60==p//60]
        return min(opts,key=lambda u:(-dual[k,u-s],abs(u-p),u))
    raw=order(d);ag=order(A);sp=order(spire)
    Q={'RAW':take(raw),'AGREE':take(ag),'SPIRE':take(sp),'BRAID':take(raw,sp),'PAIR':take(raw,ag),'INK':[align(p) for p in take(sp)],'SHIFT':take(order(np.roll(spire,n//2)))}
    for j in range(10):
        rng=np.random.default_rng([4218428,j,ordinal]);Q['R'+str(j)]=[int(q[start[i]+rng.integers(count[i])]) for i in rng.permutation(len(cells))[:K]]
    # Anchor plan: remove only redundant points. Sequential certification prevents merged gaps.
    anchors=D.copy();drop=[];strength=.5*A+.5*H
    while len(drop)<K:
        tmp=[-1]+sorted(anchors)+[n];cost=[]
        for i,p in enumerate(tmp[1:-1],1):
            if p in P or tmp[i+1]-tmp[i-1]>61:continue
            near=min(p-tmp[i-1],tmp[i+1]-p)
            cost.append((strength[p]+.10*min(1,near/30.),p))
        if not cost:break
        p=min(cost)[1];anchors.remove(p);drop.append(p);assert check(n,D,anchors)
    for row in Q.values():
        assert len(row)==K==len({p//60 for p in row}) and not D.intersection(row) and all(ok[p] for p in row)
        final=anchors|set(row[:len(drop)]);assert check(n,D,final) and P<=final and len(final)==len(D)
    return dict(Q=Q,drop=drop)
