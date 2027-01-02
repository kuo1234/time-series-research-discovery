"""Supplementary E6 capacity: identity constraints and complete point witnesses."""
from proof import match, dual, solve, flow_cut
if not __debug__: raise RuntimeError('assertions required')

def hall(edges, need):
    # Residual min cut: from the event side outside the reachable set,
    # obtain all of its neighboring slots, including capacity-one cut edges.
    cut=flow_cut(edges,[1]*len(edges),need)
    assert cut['flow']<len(need)
    X={j for j in need if -1-j not in cut['reachable']}
    N={i for i,row in enumerate(edges) if X.intersection(row)}
    assert len(X)-len(N)==len(need)-cut['flow']>0
    return dict(events=sorted(X),neighbors=sorted(N),certificate=cut)

def extend(d,ids):
    ev=d['ev'];S={j for j,(a,b) in enumerate(ev) if b-a<=60}
    out={}
    for tag,arm in [('A','C'),('B','D')]:
        slots=d['slots'][tag];dom=[(r[3],r[4]) for r in slots]
        raw=[r[5] for r in slots];ad=[r[6] for r in slots];q=[1]*len(dom)
        old={ids[p] for p in raw}-{-1};cur={ids[p] for p in ad}-{-1}
        assert old-S<=cur and (tag=='A' or old-S==cur-S)
        pair=dual(dom,ev,ids)
        for sc,need,prior in [('Ukeep_plus_'+tag,(old-S)|(cur&S),'plus'),(arm+'_ALL',cur|(old-S),'plus'),(tag+arm+'_ALL',cur|old,'both')]:
            target=S|(need-S);z=d['cert'].get(tag+prior)
            if z is None or need!=set(z['required']):
                try:z=solve(pair,q,target,need,dom,ids,S,fallback=raw)
                except ValueError:
                    out[sc]=dict(conflict=hall(pair[1],need));continue
            assert need==set(z['required'])
            # Reuse certified matching; prefer the adopted point if still in that event.
            ps=raw.copy();goal=ad.copy()
            for i,k,j in z['assignments']:
                assert k==0
                ps[i]=goal[i]=ad[i] if ids[ad[i]]==j else pair[0][i][j][0]
            out[sc]=dict(cert=z,points=ps)
            if sc=='D_ALL':out[sc]['target']=goal
        if tag=='B':
            locked=[(p,p+1) if ids[p]>=0 else box for p,box in zip(ad,dom)]
            z=solve(dual(locked,ev,ids),q,S|(cur-S),cur,locked,ids,S,fallback=ad)
            ps=ad.copy()
            for i,k,j in z['assignments']:
                if ids[ad[i]]!=j:ps[i]=ids.index(j,*locked[i])
            out['D_NORMAL_ONLY']=dict(cert=z,points=ps)
    return out
