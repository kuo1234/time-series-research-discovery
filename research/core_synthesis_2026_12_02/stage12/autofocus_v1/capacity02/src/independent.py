"""Independent replay of every slot. No solver imports. Rebuild degrees and min-cut capacities."""
from collections import Counter
if not __debug__:raise RuntimeError('verification requires assertions')
def validate_points(ps,dom,ids,need):
    assert len(ps)==len(dom) and sorted(set(ps))==ps
    assert all(a<=p<b for p,(a,b) in zip(ps,dom,strict=True))
    H={ids[p] for p in ps}-{-1};assert need<=H
    return H

def check_cut(z,rows,target):
    src=set(z['reachable']);assert 's' in src and 't' not in src
    cap={('s',i):1 for i in range(len(rows))}
    cap.update({(i,-1-j):1 for i,r in enumerate(rows) for j in r&target})
    cap.update({(-1-j,'t'):1 for j in target})
    balance=Counter();seen=set()
    for u,v,w in z['used']:
        assert (u,v) not in seen and cap[u,v]==w==1
        seen.add((u,v));balance[u]-=w;balance[v]+=w
    n=sum(c for (u,v),c in cap.items() if u in src and v not in src)
    assert -balance.pop('s',0)==balance.pop('t',0)==n==z['cut']==z['flow']
    assert not any(balance.values());return n

def check_conflict(z,rows,need):
    x=set(z['events']);neighbors={i for i,r in enumerate(rows) if x&r}
    assert x<=need and neighbors==set(z['neighbors']) and len(neighbors)<len(x)
    assert len(x)-len(neighbors)==len(need)-check_cut(z['certificate'],rows,need)
    return len(x)-len(neighbors)

def compare(before,after,S):
    c=Counter()
    for t,a,b in [('short',before&S,after&S),('long',before-S,after-S)]:
        for col,v in [('before',a),('kept',a&b),('lost',a-b),('new',b-a),('after',b)]:c[col+'_'+t]=len(v)
    return c

def stats(ps,H,ids,ad):
    normal=sum(ids[p]==-1 for p in ps);dup=len(ps)-normal-len(H);assert dup>=0
    return Counter(normal_peaks=normal,duplicate_peaks=dup,moved_slots=sum(p!=q for p,q in zip(ps,ad,strict=True)),total_slots=len(ps))

def minimal(ad,candidate,ids,S):
    """Keep D unchanged except the first witness for each previously unseen short event."""
    seen={ids[p] for p in ad};out=ad.copy()
    for i,p in enumerate(candidate):
        if ids[p] in S and ids[p] not in seen:
            assert ids[ad[i]]<0
            out[i]=p;seen.add(ids[p])
    return out
