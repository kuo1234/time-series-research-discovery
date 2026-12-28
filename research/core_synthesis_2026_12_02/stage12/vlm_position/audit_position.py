"""Independent checks on the original real envelopes, never used to select an arm."""
from collections import Counter
from itertools import combinations
import numpy as np
from join import ready,case
from position import Window,ARMS,P,read,s,os,digest,parent
from collect import BOUND

LEDGER='a4b889cd9dff0766f90ce8894c88f9e322f13b550f52182badc637c9c2bf32f3'


def witness(o,fixed):
    # Enumerate deletions, then greedily pack any remaining *new* positions
    # from left to right in the gaps not already blocked by fixed/kept points.
    for n in range(3):
        if len(fixed-set(o))>n:
            continue
        for drop in combinations(o,n):
            if set(drop)&fixed:
                continue
            keep=(set(o)-set(drop))|fixed
            ps=sorted(keep)
            if any(y-x<3 for x,y in zip(ps,ps[1:])):
                continue
            for p in range(61):
                if len(keep)==len(o):
                    return True
                if p not in o and all(abs(p-x)>=3 for x in keep):
                    keep.add(p)
            if len(keep)==len(o):
                return True
    return False


def audit():
    src,items=ready()
    ledger=read(P/'analysis.json',LEDGER)
    assert ledger['bounds']==BOUND and ledger['reg']==os.environ['REG']
    counts=Counter()
    records={}
    for k,d in sorted(items.items()):
        c,t,b=case(src,k,d)
        r=read(P/'score'/(k+'.json'),ledger['scores'][k])
        forced={x['origin']:x for x in r['forced']}
        paid=b['paid']
        p0=set(read(parent.OLD/'private/slates'/(k+'.json'),d['old'])['d0']['p0'])
        seen=set()
        agree=Counter()
        for name,ps in paid.items():
            if name=='whole' or name=='U' or name.startswith(('whole_','U_')):
                agree[name]=int(ps==paid['V'])
            if name.startswith('guard_') and tuple(ps) not in seen:
                seen.add(tuple(ps))
                # Compulsory rollback on any uncovered interval. Validate
                # cover directly by testing every allowable start index.
                for x in set(c.o)-set(ps):
                    kept=p0|{p for p in ps if c.win[p]==c.win[x]}
                    assert all(any(a<=p<a+61 for p in kept)
                               for a in range(max(0,x-60),min(x,b['n']-61)+1))
        for w,slate in zip(b['windows'],c.v['rows']):
            a=w['start']
            o=tuple(p-a for p in c.o if c.win[p]==a)
            # An interior option on *every* window proves that every valid
            # forced row extends to a full-file completion on this cohort.
            assert interior(o)
            assert w['sites']==(1<<61)-1
            assert all(witness(o,{p}) for p in range(61))
            for key in ARMS:
                pair={x-a for x in w['proposals'][key]}
                assert len(pair)==2 and witness(o,pair)==w['joint'][key]
            counts.update(windows=1,forced_positions=61,forced_pairs=len(ARMS))
            remove=[x for x in forced if c.win[x]==a]
            if remove:
                view=np.zeros(a+61,dtype=int)
                view[a:]=w['values']['V']
                group=Window(dict(start=a,choices=[tuple(ps) for ps in slate['choices']]),dict(V=view))
                ok=np.ones(len(group.ps),dtype=bool)
                for y in c.o:
                    if c.win[y]!=a and a-2<=y<=a+62:
                        ok&=(abs(group.ps-y)>=3).all(axis=1)
                for p in remove:
                    ix=np.flatnonzero(ok & np.any(group.ps==p,axis=1))
                    best=ix[group.score[ix]==group.score[ix].max()]
                    assert min(group.key(i) for i in best)[2]==tuple(forced[p]['forced'])
                    counts['forced_optima']+=1
        records[k]=agree
        counts['files']+=1
    summary=Counter()
    for k,d in items.items():
        if 'Full822' in d['panels']:
            summary.update(records[k])
    print(dict(counts),dict(summary))
    print(s.save(P/'audit.json',dict(ledger=LEDGER,checks=counts,full_agreement=summary,hash=digest(records))))


def interior(o):
    inside={x for x in o if 2<=x<=58}
    for i in range(2,59):
        if len(inside)==len(o):
            break
        if all(abs(i-x)>=3 for x in inside):
            inside.add(i)
    return len(inside)==len(o) and len(inside-set(o))<=2


if __name__=='__main__':
    audit()
