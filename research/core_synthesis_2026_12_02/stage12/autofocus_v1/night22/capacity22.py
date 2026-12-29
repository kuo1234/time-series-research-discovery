"""Opening only: exact per-file bounds with separately witnessed target unions."""
from itertools import combinations
from dataclasses import astuple
import legal as l

def options(f,edits,limit):
    assert limit in (1,2) and len(edits)==len(set(edits))
    assert all(l.slate(f,[e]) is not None for e in edits)
    yield ()
    yield from ((e,) for e in edits)
    if limit==2:
        for pair in combinations(edits,2):
            if l.slate(f,pair,limit=2) is not None:
                yield pair

def costs(e,normal,hits,local):
    return (normal,*(25-normal-len(hits-t) for t in (e.seen,set(),e.initial)),local)

def solve(f,e,pool,limit=1):
    assert set(pool)==set(f.starts) and len(e.ids)==f.length
    def hit(points):
        return frozenset(int(e.ids[p]) for p in points if e.ids[p])
    def normal(points):
        return sum(not e.ids[p] for p in points)
    def repeats(points):
        return len(points)-normal(points)-len(hit(points))
    before=hit(f.original)
    base=costs(e,normal(f.original),before,sum(repeats(f.part(a)) for a in f.starts))
    visible={a:hit(range(a,a+61)) for a in f.starts}
    # Only hits visible again in a later window affect future distinct-event counts.
    # Each state retains a full path plus one path per individually reachable target.
    states={(-3,frozenset(),False,False,0,0,0,0,0,0):[1,(),{}]}
    sizes=[]
    for i,a in enumerate(f.starts):
        later=f.starts[i+1:]
        future=set().union(*(visible[w] for w in later))
        closing=(before & visible[a])-future
        old=set(f.part(a))
        edges={j for j in hit(old) if e.size[j]>=61}
        choices=[]
        assert all(v.a==a for v in pool[a])
        for part in options(f,pool[a],limit):
            pts=sorted(old-{v.d for v in part}|{v.p for v in part})
            got=hit(pts)
            goals=e.targets.intersection(pts)
            choices.append((part,pts,got,goals,normal(pts),repeats(pts),bool(edges-got)))
        sizes.append(len(choices))
        nxt={}
        for key,(count,path,proofs) in states.items():
            last,active,long_loss,loss,score,n,global_new,unique,d0_new,local=key
            for part,pts,got,goals,dn,dl,dropped in choices:
                if pts and pts[0]-last<3:
                    continue
                end=pts[-1] if pts else last
                if not later or end<=later[0]-3:
                    end=-3
                added=got-active
                union=got|active
                state=(end,union&future,long_loss or dropped,loss or bool(closing-union),
                       score+len(goals),n+dn,global_new+len(added-e.seen),
                       unique+len(added),d0_new+len(added-e.initial),local+dl)
                if state not in nxt:
                    nxt[state]=[0,path+part,{}]
                entry=nxt[state]
                entry[0]+=count
                for p,trial in proofs.items():
                    if p not in entry[2]:
                        entry[2][p]=trial+part
                for p in goals:
                    entry[2].setdefault(p,path+part)
        states=nxt
    result={}
    for level in ('free','long','all','cost','strict'):
        feasible=0
        reached={}
        best=None
        for key,(count,path,proofs) in states.items():
            _,active,long_loss,loss,score,n,ng,nu,nd,local=key
            assert not active
            if level!='free' and long_loss or level not in ('free','long') and loss:
                continue
            cost=(n,25-n-ng,25-n-nu,25-n-nd,local)
            guards={'cost':4,'strict':5}.get(level,0)
            if any(v>b for v,b in zip(cost[:guards],base)):
                continue
            feasible+=count
            reached.update(proofs)
            trial=(-score,cost,len(path),path)
            if best is None or trial<best:
                best=trial
        assert best is not None and feasible>=1
        neg,cost,_,winner=best
        witnesses=[winner]
        covered=e.targets.intersection(l.slate(f,winner,limit=limit))
        for p,trial in sorted(reached.items()):
            if p not in covered:
                witnesses.append(trial)
                covered.update(e.targets.intersection(l.slate(f,trial,limit=limit)))
        assert covered==reached.keys()
        result[level]=dict(value=-neg,upper=-neg,gap=0,status='OPTIMAL',cost=list(cost),
            combinations=feasible,choices=sizes,forced=len(reached),
            witness=[[list(astuple(v)) for v in trial] for trial in witnesses])
    return result
