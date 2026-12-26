"""CPU capacity proof kernels: no model, paths, case data or identifiers."""
from collections import deque, defaultdict
from itertools import chain
if not __debug__:raise RuntimeError('assertions required')

def dual(intervals, ev, ids):
    """Two-pointer intersections vs independently assigned per-point owner IDs."""
    one=[{} for _ in intervals]; two=[];end=0
    for lo,hi in intervals:
        assert end<=lo<hi<=len(ids);end=hi;entry={}
        for p in range(lo,hi):
            j=ids[p]
            if j<0:continue
            if j not in entry:entry[j]=[p,0]
            entry[j][1]+=1
        two.append(entry)
    i=j=0
    while i<len(intervals) and j<len(ev):
        a,b=intervals[i];u,v=ev[j];l,r=max(a,u),min(b,v)
        if l<r:one[i][j]=[l,r-l]
        i+=b<=v;j+=v<=b
    assert one==two
    return one,two

def flow_cut(edges,quota,targets):
    """Independent integer residual flow with a capacity per box, not replicated slots."""
    origin='s';sink='t';cap={};res=defaultdict(dict)
    def add(a,b,c):
        assert (a,b) not in cap;cap[a,b]=c;res[a][b]=c;res[b][a]=0
    for i,(es,q) in enumerate(zip(edges,quota,strict=True)):
        assert q>=0;add(origin,i,q)
        for j in es:
            if j in targets:add(i,-1-j,1)
    for j in targets:add(-1-j,sink,1)
    value=0
    while True:
        parent={origin:None};queue=deque([origin])
        while queue and sink not in parent:
            u=queue.popleft()
            for v,c in res[u].items():
                if c and v not in parent:parent[v]=u;queue.append(v)
        if sink not in parent:break
        value+=1;v=sink
        while v!=origin:
            u=parent[v];res[u][v]-=1;res[v][u]+=1;v=u
    balance=defaultdict(int);cut=0;used=[]
    for (u,v),c in cap.items():
        f=c-res[u][v];assert 0<=f<=c and isinstance(f,int)
        balance[u]-=f;balance[v]+=f
        if f:used.append([u,v,f])
        if u in parent and v not in parent:cut+=c
    assert -balance[origin]==balance[sink]==cut==value
    assert not any(b for u,b in balance.items() if u not in (origin,sink))
    return dict(flow=value,cut=cut,reachable=list(parent),used=used)

def match(edges,quota,targets,must=()):
    """First cover mandatory events; augment without losing any saturated event."""
    owner={};by_event=defaultdict(list);must=set(must);assert must<=targets
    for i,(es,q) in enumerate(zip(edges,quota,strict=True)):
        for j in es:
            if j in targets:by_event[j].extend((i,k) for k in range(q))
    def extend(j,seen):
        for slot in by_event[j]:
            if slot in seen:continue
            seen.add(slot)
            if slot not in owner or extend(owner[slot],seen):owner[slot]=j;return True
        return False
    for j in sorted(must):
        if not extend(j,set()):raise ValueError('required events infeasible')
    for j in sorted(set(by_event)-must):extend(j,set())
    assert must<=set(owner.values()) and len(set(owner.values()))==len(owner)
    return owner

def solve(pair,quota,targets,required,domains,ids,short,locked=(),fallback=None):
    first,second=pair;chosen=match(first,quota,targets,required);cert=flow_cut(second,quota,targets)
    assert len(chosen)==cert['flow'] and len(domains)==len(quota)
    frozen=list(locked);occupied=set(frozen);points=[];last=0
    assert len(occupied)==len(frozen)
    for i,((a,b),q) in enumerate(zip(domains,quota)):
        assert last<=a<b and 0<=q<=b-a;last=b
        fixed=int(bool(frozen));assert not fixed or a<=frozen[i]<b
        row=[]
        for k in range(q):
            if (i,k) not in chosen:continue
            eid=chosen[i,k];p=first[i][eid][0];assert ids[p]==eid and p not in occupied
            row.append(p);occupied.add(p)
        if fallback is not None:
            assert q==1 and a<=fallback[i]<b
            if not row:row.append(fallback[i]);occupied.add(fallback[i])
        else:
            for p in range(a,b):
                if len(row)==q:break
                if p not in occupied:row.append(p);occupied.add(p)
        assert len(row)==q and all(a<=p<b for p in row)
        points.extend(sorted(row+([frozen[i]] if frozen else [])))
    assert points==sorted(occupied) and len(points)==sum(quota)+len(frozen)
    hit={ids[p] for p in points}-{ -1 };base={ids[p] for p in frozen}&short
    assert not base&targets and set(required)<=hit
    assert (hit&short)==(set(chosen.values())&short)|base
    loss=len(set(required)-short);n=cert['flow']+len(base)-loss
    assert len(hit&short)==n
    cert.update(points=points,assignments=[[i,k,j] for (i,k),j in chosen.items()],required=sorted(required),offset=len(base)-loss,short_count=n,hits=sorted(hit))
    return cert
