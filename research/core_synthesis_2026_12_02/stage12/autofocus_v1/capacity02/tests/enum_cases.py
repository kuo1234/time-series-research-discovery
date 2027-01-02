from itertools import product,combinations
from proof import *

def fixture(bits):
    ids=[];ev=[]
    for t,b in enumerate(bits):
        if b and (not t or not bits[t-1]):ev.append([t,t+1])
        if b:ev[-1][1]=t+1
        ids.append(len(ev)-1 if b else -1)
    return ev,ids

def verify():
    counts=defaultdict(int)
    for n in range(1,5):
        for bits in product((0,1),repeat=n):
            ev,ids=fixture(bits);events=set(range(len(ev)))
            for dom in [[],[(0,n)]]+[[ (0,i),(i,n)] for i in range(1,n)]:
                pair=dual(dom,ev,ids);ranges=[range(a,b) for a,b in dom]
                for q in product(*(range(1,len(r)+1) for r in ranges)):
                    bags=list(product(*(list(combinations(r,k)) for r,k in zip(ranges,q))))
                    for locked in [()]+list(product(*ranges)):
                        target=events-{ids[p] for p in locked}
                        c=solve(pair,[k-bool(locked) for k in q],target,set(),dom,ids,events,locked)
                        best=max(len({ids[p] for p in chain(*b)}&events) for b in bags if not locked or all(p in row for p,row in zip(locked,b)))
                        assert c['short_count']==best;counts['boxes']+=1
                for flags in product((0,1),repeat=len(ev)):
                    S={i for i,f in enumerate(flags) if f};raw=[a for a,b in dom];H={ids[p] for p in raw}&(events-S)
                    possibilities=[{ids[p] for p in row}&events for row in product(*ranges)]
                    for protect in [set(),H,H|({ids[p] for p in raw}&S)]:
                        c=solve(pair,[1]*len(dom),S|protect,protect,dom,ids,S,fallback=raw)
                        assert c['short_count']==max(len(h&S) for h in possibilities if protect<=h);counts['slots']+=1
    ev,ids=fixture([1]*61+[0,1]);assert [b-a for a,b in ev]==[61,1]
    for fn in [lambda:dual([(0,2),(1,4)],ev,ids),lambda:dual([(0,1)],ev,[-1]*63),lambda:match([{0}],[1],{0,1},{0,1}),lambda:solve(([{}],[{}]),[2],set(),set(),[(0,1)],[-1],set())]:
        try:fn()
        except (AssertionError,ValueError):counts['rejected']+=1
        else:raise AssertionError('invalid accepted')
    assert len(match([{0,1},{0}],[1,1],{0,1},{0}))==2
    print(dict(counts))
if __name__=='__main__':verify()
