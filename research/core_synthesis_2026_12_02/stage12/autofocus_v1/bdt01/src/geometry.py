"""E6 two-point geometry replay from verified L4 seed records."""
import numpy as np
if not __debug__: raise RuntimeError('enable checks')
KEYS={'s60','dual','ref4','ref12','refconv','neg'}

def geometry(grid,arms,data,T):
    st=data['s60'].astype(np.int64);n=len(st);assert set(data)==KEYS
    assert st.shape==(n,) and st[0]==0 and st[-1]+60==T and np.all(np.diff(st)>0)
    assert data['dual'].shape==(n,60)
    for name in KEYS-{'s60','dual'}:
        r=data[name];assert r.shape==(n,15,8) and r.dtype.kind in 'iu'
        assert (r>=0).all() and (r<n).all()
    result=[];end=0
    for i,(box,(ii,R),(jj,D)) in enumerate(zip(grid,arms['L4_RAW'],arms['L4_LOCK2'],strict=True)):
        a,b,p,m=map(int,box);assert end<=a<=p<b<=T and i==ii==jj and 1<=m==len(R)==len(D)<=4;end=b
        seeds=sorted(int(r[1]) for r in R);assert len(set(seeds))==m
        cuts=[a]+[(u+v)//2+1 for u,v in zip(seeds,seeds[1:])]+[b]
        for j,(r,z) in enumerate(zip(R,D,strict=True)):
            order,u,x,idx,s,col,phase,l,h,lo,hi=map(int,r[:11]);d=int(z[2]);t=seeds.index(u)
            assert len(r)==len(z)==14 and order==j and u==x and r[:2]==z[:2] and r[3:11]==z[3:11]
            assert idx==np.searchsorted(st+60,u,side='right') and s==st[idx] and 0<=u-s<60
            assert (col,phase)==divmod(u-s,4) and [l,h]==cuts[t:t+2]
            c=s+4*col;assert (lo,hi)==(max(l,c,u-2),min(h,c+4,u+3)) and lo<=u<hi and lo<=d<hi
            if j==0:assert u==p==d;lo,hi=u,u+1
            v=data['dual'][idx,4*col:4*col+4]
            answer=u if not np.isfinite(v).all() or np.ptp(v[lo-c:hi-c])==0 else min(range(lo,hi),key=lambda x:(-v[x-c],abs(x-u),x))
            assert d==answer
            result.append([i,j,u,d,idx,col,lo,hi])
    rows=sorted(result,key=lambda r:r[2]);assert all(a[7]<=b[6] for a,b in zip(rows,rows[1:]))
    return np.asarray(result,dtype='int64').reshape(-1,8)
