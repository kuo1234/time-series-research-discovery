import sys, json, re, os, io, hashlib, zipfile, signal
from pathlib import Path
signal.alarm(80)

def check(ok,tag):
    if not ok: raise ValueError(tag)

def fatal(kind,error,tb):
    while tb.tb_next: tb=tb.tb_next
    print('STOP',kind.__name__,tb.tb_lineno, str(error) if kind is ValueError and re.fullmatch('[a-z_]{1,30}',str(error)) else '')
sys.excepthook=fatal
import numpy as np

def readfiles():
    base=Path.home()/'mix10'
    body=(base/'inputs.json').read_bytes()
    check(hashlib.sha256(body).hexdigest()=='3ce0b6ae1fb4088c0709316b2b4fc96954ea7cccdffc86cdd1dd2083a0f733a5','manifest')
    entries=json.loads(body)['files']
    check(len(entries)==10 and not (base/'in').is_symlink(),'inputs')
    for key,sha in entries.items():
        check(re.fullmatch('[a-zA-Z0-9_-]+',key),'key')
        path=base/'in'/(key+'.npz')
        check(not path.is_symlink() and path.is_file() and path.stat().st_size<64000000,'container')
        raw=path.read_bytes()
        check(hashlib.sha256(raw).hexdigest()==sha,'digest')
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            check(sum(m.file_size for m in z.infolist())<96000000,'size')
        with np.load(io.BytesIO(raw),allow_pickle=False) as data:
            yield data
if 'schema' in sys.argv:
    schemas={tuple(sorted(z.files)) for z in readfiles()}
    check(len(schemas)==1,'schema')
    keys=set(schemas.pop()); known=keys.intersection('d fine local dual starts p0 boxes pts m2 w60 layer4 old D P0 alarm alarms visual scores l4 h f l v n'.split())
    print('digests=10',sorted(known),'other fields',len(keys-known));sys.exit()
from bisect import bisect_right
from itertools import product,combinations
from collections import Counter

def frontier(n,D,P,Q,limit,L=61,C=60):
    # A selected point x hits starts [x-L+1,x]. Keep first uncovered required start.
    k=len(D); lim=min(limit,k-len(P),len({x//C for x in Q}))
    W=sorted({s for d in D for s in range(max(0,d-L+1),min(n-L,d)+1)})+[n]
    useful={x for d in D for x in range(d-L+1,d+L)} & Q
    # Cost counts OLD points only. A useless new point can always be added later.
    states={(0,False,W[0]):0}; prev=-1
    for x in sorted(D|useful):
        new=x not in D; locked=x in P; cell=x//C
        next_start=W[bisect_right(W,x)]
        out={}
        for (r,busy,s),cost in states.items():
            if s+L<=x: continue
            used=busy and cell==prev
            if not locked:
                key=(r,used,s)
                if cost<out.get(key,k+1): out[key]=cost
                if s>x: continue
            if new and (used or r==lim): continue
            key=(r+new,used or new,next_start)
            v=cost+(not new)
            if v+key[0]<=k and v<out.get(key,k+1): out[key]=v
        prev=cell;states=out
    costs=[k+1]*(lim+1)
    for (r,b,s),cost in states.items():
        if s==n: costs[r]=min(costs[r],cost)
    # Pad to exactly r new points from arbitrary unused offer cells, never repeating one.
    return {r:r+min(costs[:r+1]) for r in range(lim+1) if r+min(costs[:r+1])<=k}

def direct(n,D,P,Q,limit,L,C):
    windows=[set(range(i,i+L)) for i in range(n-L+1)]
    windows=[w for w in windows if w&D]
    ans={}
    for j in range(len(D)-len(P)+1):
        for part in combinations((D-P)|Q,j):
            selected=P|set(part); new=selected&Q;r=len(new)
            if r<=limit and r==len({x//C for x in new}) and all(w&selected for w in windows):
                ans[r]=min(ans.get(r,n+1),len(selected))
    return ans

def tests():
    total=0
    for n in range(1,7):
        for t in product(range(4),repeat=n):
            D,P,Q=({x for x,a in enumerate(t) if a in choices} for choices in ((1,2),(2,),(3,)))
            a=(n,D,P,Q,4,3,3)
            check(frontier(*a)==direct(*a),'small');total+=1
    for D,Q in [({15,45,98,130},{72,191}),({15,45,130},{72})]:
        a=(240,D,{15,130},Q,4,61,60)
        check(frontier(*a)==direct(*a),'example');total+=1
    return total

def pool(z):
    v=[z[k] for k in ('d','fine','local')];n=len(v[0]);check(240<=n<=378222,'length')
    check(all(a.shape==(n,) and a.dtype.kind in 'fiu' and np.isfinite(a).all() for a in v),'visual')
    d,p,b=(z[k] for k in ('pts','p0','boxes'))
    check(all(a.dtype.kind in 'iu' for a in (d,p,b)) and d.ndim==p.ndim==1 and b.shape==(len(p),2),'geometry')
    D=set(map(int,d));P=set(map(int,p))
    check(len(D)==len(d) and len(P)==len(p) and P<=D,'anchors')
    inside=np.zeros(n,bool);end=0
    for i,j in sorted(b.tolist()):
        check(end<=i<j<=n and sum(i<=x<j for x in P)==1,'boxes');end=j;inside[i:j]=True
    check(all(0<=x<n and inside[x] for x in D),'old')
    # Compute five-point legality directly, including the last partial cell.
    pos=np.arange(2,n-2);ok=np.zeros(n,bool)
    ok[pos]=((pos-2)//60==(pos+2)//60) & ~np.logical_or.reduce([inside[pos+i] for i in range(-2,3)])
    peaks=np.zeros(n,bool);votes=np.zeros(n,np.int8)
    for a in v:
        starts=np.r_[0,np.flatnonzero(a[:-1]!=a[1:])+1];heights=a[starts]
        if len(starts)>1:
            flags=np.ones(len(starts),bool);flags[:-1]&=heights[:-1]>heights[1:];flags[1:]&=heights[1:]>heights[:-1]
            peaks[starts[flags]]=True
        ordered=np.sort(a)
        votes+=(np.searchsorted(ordered,a,'left')+np.searchsorted(ordered,a,'right'))*100>=198*n
    Q=set(np.flatnonzero(peaks&ok).tolist());strong=set(np.flatnonzero(peaks&ok&(votes>=2)).tolist())
    check(not Q&D,'exterior')
    return n,D,P,Q,strong

def summary(f,k,cells,cap):
    os=k-f[0];om=min(os,cells,cap);pm=max(f);sp=k-min(f.values())
    check(om<=pm and os<=sp and 0<=sp<=k,'bounds')
    return Counter(old_spare=os,old_moves=om,patched_moves=pm,spare_after_protection=sp,
        more_moves=int(pm>om),more_spare=int(sp>os),zero_old_spare=int(not os),zero_spare=int(not sp),zero_patched=int(not pm))

def main():
    out={'checks':tests()}; totals=Counter(); groups={k:Counter() for k in ('all4','strong4','all_uncapped')}
    for z in readfiles():
        n,D,P,Q,H=pool(z);k=len(D)
        totals.update(files=1,T=n,K=k,P0=len(P),offers=len(Q),strong=len(H))
        check(totals['K']<=184 and totals['T']<=378222,'scope')
        f=frontier(n,D,P,Q,k);g=frontier(n,D,P,H,4)
        check(f[0]==g[0] and all(f[r]<=m for r,m in g.items()),'nested')
        for name,h,q,limit in [('all4',f,Q,4),('strong4',g,H,4),('all_uncapped',f,Q,k)]:
            groups[name].update(summary({r:m for r,m in h.items() if r<=limit},k,len({x//60 for x in q}),limit))
    check(totals['T']==378222 and totals['K']==184 and totals['files']==10,'sample')
    out.update(totals=totals,groups=groups)
    print(json.dumps(out,sort_keys=True))
main()
