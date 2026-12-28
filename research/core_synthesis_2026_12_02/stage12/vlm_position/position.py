"""Blind phase. Only private REL4 inputs and label-free visual decisions."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import os
import sys
import time
import numpy as np

ROOT=Path.cwd()
P=ROOT/'private'
os.chdir(os.environ['REL4'])
import blind4 as parent
from blind4 import W, s, q, read, digest, sha256
os.chdir(ROOT)

ARMS=('V','ink','local','L','radius','uniform')
PINS=dict(plan='765e98fca7e889e6eab912e8973392efe337d552447f2eb3257cea1c6248f2e6',
          release='3bca15cd3132544b3676f700a45c5b5267843747b5a959320b06afb14ccd7635',
          candidates='863e5f28a5aede46526a18e0551b733cabe7e405023f66446a08aaa4efef0de7',
          decisions='85247e51a06d8460aa9c6e9c2aa0307c60a755c3e52c7fd35b983b56cd7ddd5e')


def config():
    s.check(P/'NEXT.md',PINS['plan'])
    s.check(parent.D/'vlm_rel4_results_v1.zip',PINS['release'])
    assert s.digest(parent.D/'blind4.py')=='37427d686cc28ba8e0ad3f9dd7061d2e32f464a3b50e1579c96034968cc8927e'
    return dict(parents=PINS,code={n:s.digest(ROOT/n) for n in
                ('position.py','protocol.md','test_position.py')},arms=list(ARMS),requests=0,
                grid=dict(columns=61,pitch=8,center=4,rendered=False),seed='pos1',bootstrap=4218430)


def inputs():
    items=parent.inputs()
    files=read(W/'candidates.json',PINS['candidates'])['files']
    book=read(W/'decisions.json',PINS['decisions'])
    assert book['candidates']==PINS['candidates'] and items.keys()==files.keys()==book['choices'].keys()
    for k,d in items.items():
        d.update(expected=files[k],actions=book['choices'][k])
    return items


def rebuild(k,d):
    slate,actions,maps=parent.one(k,d)
    assert digest(slate)==d['expected']
    for arm in 'OVL':
        assert digest(actions[arm])==digest(d['actions'][arm])
        assert list(actions[arm]['ids'])==actions[arm]['votes']
    raw=[maps[key] for key in ('ink','fine','local')]
    a,b,c=ranks=[(q.rankdata(v)-.5)/len(v) for v in raw]
    floats=[.5*a+.5*np.minimum(b,c),.25*a+.75*c]
    v,l=[np.rint(x*1e6).astype(int) for x in floats]
    views=dict(zip(('ink','fine','local','ri','rf','rl','vf','lf','V','L'),[*raw,*ranks,*floats,v,l]))
    return slate['rows'],actions,views,d['d0']['p0']


@lru_cache(None)
def pairs(n):
    return np.column_stack(np.triu_indices(n,1))


class Window:
    """Enumerate each legal set once; defer inter-window spacing to composition."""
    def __init__(self,r,views):
        self.a=a=r['start']
        self.o=o=r['choices'][0]
        self.points=set(range(a,a+61))
        self.u=set().union(*r['choices'])
        self.values=views['V']
        old=np.array(o,dtype=int)
        new=np.array(sorted(self.points-set(o)))
        k=len(o)
        assert k>0  # This cohort has no zero-budget windows.
        pieces=[old[None,:]]
        for n in range(1,min(k,2)+1):
            kept=np.array(list(combinations(o,k-n)),dtype=int)
            gap=(np.abs(new[:,None,None]-kept)>=3).all(axis=2)
            if n==1:
                take,keep=np.nonzero(gap)
                p=new[take,None]
            else:
                ij=pairs(len(new))
                ij=ij[np.diff(new[ij],axis=1)[:,0]>=3]
                take,keep=np.nonzero(gap[ij[:,0]] & gap[ij[:,1]])
                p=new[ij[take]]
            pieces.append(np.sort(np.column_stack([kept[keep],p]),axis=1))
        self.ps=np.vstack(pieces)
        self.edits=np.repeat(np.arange(len(pieces)),list(map(len,pieces)))
        self.masks=(np.int64(1)<<(self.ps-a)).sum(axis=1)
        self.whole=np.flatnonzero(np.isin(self.masks,[self.mask(ps) for ps in r['choices']]))
        assert len(self.whole)==len(r['choices'])
        self.score=self.values[self.ps].sum(axis=1)
        self.left=np.maximum(0,a+2-self.ps[:,0])
        self.right=np.maximum(0,self.ps[:,-1]-a-58)

    def mask(self,points):
        return sum(1<<(int(x)-self.a) for x in points)

    def pool(self,points):
        return np.flatnonzero((self.masks & ~self.mask(points))==0)

    def key(self,i):
        return -int(self.score[i]),int(self.edits[i]),tuple(map(int,self.ps[i]))


def choose(ws,options):
    # Future compatibility depends only on the last point. Within 2 ticks
    # of a seam retain distinct endpoints, otherwise a single state suffices.
    states={-3:(0,0,())}
    for j,(w,ix) in enumerate(zip(ws,options,strict=True)):
        nxt={}
        seam=j+1<len(ws) and ws[j+1].a<w.a+63
        for last,(v,n,ps) in states.items():
            valid=ix[w.ps[ix,0]>=last+3]
            for edge in (range(3) if seam else [None]):
                sel=valid if edge is None else valid[w.right[valid]==edge]
                if not len(sel):
                    continue
                best=sel[w.score[sel]==w.score[sel].max()]
                cost,add,group=min(w.key(i) for i in best)
                key=group[-1] if edge else w.a+58
                cand=(v+cost,n+add,ps+group)
                if key not in nxt or cand<nxt[key]:
                    nxt[key]=cand
        states=nxt
    value,edits,points=min(states.values())
    assert q.valid(points)
    return (value,edits),points


def geometry(ws):
    # Forward/backward reachable sets. At a forced row its two witnesses
    # extend independently to the left and right.
    lo=-3
    left=[]
    for w in ws:
        ok=w.ps[:,0]>=lo+3
        lo=int(w.ps[ok,-1].min())
        left.append(ok)
    hi=ws[-1].a+63
    for w,ok in reversed(list(zip(ws,left))):
        right=w.ps[:,-1]<=hi-3
        hi=int(w.ps[right,0].max())
        w.valid=ok & right
        assert w.valid[0]
        w.possible=int(np.bitwise_or.reduce(w.masks[w.valid]))


def nearest(x,points):
    if not points:
        return None
    return min(points,key=lambda y:(abs(y-x),y))-x


def panel(w,views,allpoints,previous,following):
    a=w.a
    idx=list(range(a,a+61))
    assert a+61<=len(views['V']) and list(reversed(idx))[::-1]==idx
    row=dict(start=a,quota=len(w.o),sets=len(w.ps),legal=int(w.valid.sum()),
             sites=w.possible,positions=idx,reverse=idx[::-1])
    for j,p in enumerate(idx):
        assert a+j==a+60-(60-j)==idx[::-1][60-j]==p
        assert (8*j+4)//8==j and (488-(8*j+4))//8==60-j
    assert idx[-1]-idx[0]+1==len(idx)==61 and idx[-1]+1==a+61
    row['seams']=[p for p in idx if p-previous<3 or following-p<3]
    row['blocked']=[p for p in idx if any(abs(p-t)<3 for t in allpoints['O'] if t not in w.points)]
    row['values']={k:x[idx].tolist() for k,x in views.items()}
    row['ties']={}
    for name,x in row['values'].items():
        counts=Counter(x)
        row['ties'][name]=[counts[v] for v in x]
    row['dist']={}
    for arm,ps in allpoints.items():
        here=[p for p in ps if p in w.points]
        other=[p for p in ps if p not in w.points]
        row['dist'][arm]=[[nearest(x,ps),nearest(x,here),nearest(x,other)] for x in idx]
    return row


def rng(k,tag):
    return np.random.default_rng(int(digest(['pos1',k,tag]),16))


def proposals(w,views,random):
    def top(name,points):
        return sorted(points,key=lambda p:(-float(views[name][p]),p))[:2]
    out={name:top(name,w.points) for name in ARMS[:4]}
    near=[p for p in w.points if abs(nearest(p,w.o))<=2]
    out['radius']=top('V',near)
    out['uniform']=list(map(int,random.choice(sorted(w.points),2,replace=False)))
    return out


def protect(w,ps,p0,n):
    # A removed anchor must be covered on every possible length-61 interval.
    keep=sorted([*ps,*p0,-1,n])
    for p in set(w.o)-set(ps):
        if p not in keep and min(x for x in keep if x>p)-max(x for x in keep if x<p)>61:
            return w.o
    return ps


def decide(k,d):
    rows,actions,views,p0=rebuild(k,d)
    ws=[Window(r,views) for r in rows]
    geometry(ws)
    ps={a:actions[a]['points'] for a in 'OVL'}
    random=rng(k,'proposals')
    windows=[]
    length=len(views['V'])
    for j,w in enumerate(ws):
        row=panel(w,views,ps,ws[j-1].a+60 if j else -3,ws[j+1].a if j<4 else length+2)
        row['proposals']=proposals(w,views,random)
        row['joint']={a:bool(np.any(((w.masks & w.mask(x))==w.mask(x)) & w.valid))
                      for a,x in row['proposals'].items()}
        windows.append(row)
    paid=dict(ps)
    paid['whole']=choose(ws,[w.whole for w in ws])[1]
    paid['U']=choose(ws,[w.pool(w.u) for w in ws])[1]
    for arm in ARMS:
        for budget in (1,2):
            tag=f'{arm}{budget}'
            pool=[set(r['proposals'][arm][:budget]) for r in windows]
            base=[w.pool(set(w.o)|add) for w,add in zip(ws,pool)]
            pick=choose(ws,base)[1]
            paid['O_'+tag]=pick
            paid['U_'+tag]=choose(ws,[w.pool(w.u|add) for w,add in zip(ws,pool)])[1]
            groups=[]
            for w in ws:
                mask=w.mask(w.points.intersection(pick))
                groups.append(np.union1d(w.whole,np.flatnonzero(w.masks==mask)))
            paid['whole_'+tag]=choose(ws,groups)[1]
    controls={}
    for name,points in list(paid.items()):
        if name=='O':
            continue
        safe=tuple(p for w in ws for p in protect(w,tuple(x for x in points if x in w.points),p0,length))
        paid['guard_'+name]=safe if q.valid(safe) else ps['O']
    for name,points in list(paid.items()):
        edits=tuple(len((set(points)&w.points)-set(w.o)) for w in ws)
        assert max(edits)<=2 and q.valid(points)
        if edits not in controls:
            rand=rng(k,edits)
            options=[np.flatnonzero(w.edits==n) for w,n in zip(ws,edits)]
            while True:
                x=tuple(int(p) for w,ix in zip(ws,options) for p in w.ps[rand.choice(ix)])
                if q.valid(x):
                    controls[edits]=x
                    break
        paid['random_'+name]=controls[edits]
    return dict(parent=d['expected'],n=length,windows=windows,paid=paid,original=ps)


def main():
    if sys.argv[1]=='freeze':
        print(s.save(P/'freeze.json',dict(config=config(),utc=time.time())))
        return
    pin=sys.argv[2]
    assert read(P/'freeze.json',pin)['config']==config()
    items=inputs()
    assert len(items)==870
    part,count=map(int,sys.argv[3:5])
    files={}
    for k in sorted(items)[part::count]:
        path=P/'blind'/(k+'.json')
        if sys.argv[1]=='predict':
            if not path.exists():
                s.save(path,decide(k,items[k]))
        elif sys.argv[1]=='check':
            s.check(path,digest(decide(k,items[k])))
        else:
            assert sys.argv[1]=='seal' and count==1 and part==0
        files[k]=s.digest(path)
    if sys.argv[1]=='seal':
        print(s.save(P/'blind.json',dict(freeze=pin,files=files,utc=time.time(),requests=0)))
    print(part,len(files))


if __name__=='__main__':
    main()
