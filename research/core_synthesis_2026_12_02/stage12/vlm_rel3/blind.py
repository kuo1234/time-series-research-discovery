"""REL3 blind runner. CWD is a private working directory. No opening imports."""
from pathlib import Path as P
import hashlib
import json
import os
import secrets
import sys
import time
import numpy as np
from scipy.special import ndtri

assert __debug__ and os.nice(0)==19 and os.environ['CUDA_VISIBLE_DEVICES']==''
D=P.cwd()
H=P(os.environ['PARENT'])
B=H/'night16_all870'
T=D/'plan/relation_v3'
W=D/'private'
sys.path[:0]=[str(T),str(H/'night17'),str(H/'night16_plan'),str(H/'night18_plan')]
from bind17 import s,read
import bridge18 as bridge
import supply16, outside18, rank13
from rank17 import mid

FREEZE='f045663a9ac1eb965be682c32b400f33f3267339c713419f2adae7fcf2b04bb9'
PINS={'night18/export18.py':'254034f862a4204935c8ae3590f755f862d7838fdb7766c01b2238bae5041416',
      'night13_plan/rank13.py':'853d9e897d813fefccd1074cae1ac1db036dc6265bc259664e4bb619f73f0956',
      'night16_plan/supply16.py':'6277fa4bb07bf9f24235e25d619adc5741d65cccffc0fe37f6217a7abce4baaa',
      'night18_plan/outside18.py':'c9ff3edb8998308ff3138ab5be3d3001faad3a51bfe92160728dd43002e0c263'}
HISTORY={'h.pred':'169831fa449a30b2b98d0ebf31f6408c312186938bc05023db62b865735e63fa',
         'dev1.pred':'5b76777792cb476f0f551f7563fd58315f1ad52866c225f5dedcad504920963c'}


def digest(x):
    return hashlib.sha256(x).hexdigest()


def freeze():
    for f,h in PINS.items():
        s.check(H/f,h)
    for f in ['bridge18.py','open18.py','H18.md']:
        s.check(H/'night18_plan'/f,s.digest(T/f))
    for f,h in HISTORY.items():
        s.check(P(os.environ['PREV'])/'private'/f,h)
    cfg=read(H/'night17/freeze_public.json',FREEZE)
    assert cfg['plan']==s.code() and cfg['inputs']==s.PINS
    return dict(history=HISTORY,night17=FREEZE,plan=s.digest(D/'plan.zip'),parents=PINS,
                rules=s.digest(D/'protocol.md'),blind=s.digest(P(__file__)),
                lanes=cfg['lanes'],budget={'H18':1,'CTX':25,'rank':1},new_requests=0,
                panel='exposed historical only; no fresh cohort')


def export():
    # Reuse the pinned, restricted unpickler. Redirect its sole output.
    sys.path.insert(0,str(H/'night18'))
    os.chdir(B)
    import export18
    export18.H=W
    export18.export()


def check():
    original=read(B/'centers.json',read(B/'visual.json',s.PINS['visual'])['d0'])
    h=s.digest(W/'d0.json')
    fresh=read(W/'d0.json',h)
    assert fresh.keys()==original.keys() and len(fresh)==870
    assert all(all(fresh[k][a]==v[a] for a in ('windows','centers')) for k,v in original.items())
    s.check(H/'night18/d0.json',h)
    print('checked D0',h)


def pair(boxes,keep,u,v):
    unlocked=np.ones(len(u),bool)
    unlocked[keep]=False
    best=None
    for l,r in boxes:
        idx=np.flatnonzero(unlocked[l:r])+l
        if idx.size<2:
            continue
        d=v[idx]-u[idx]
        a,b=idx[d.argmax()],idx[d.argmin()]
        if v[a]>u[a] and v[b]<u[b] and u[a]<u[b] and v[a]>v[b] and u[b]-u[a]<=.04:
            candidate=(float(d.max()-d.min()),-int(l),int(a),int(b))
            if best is None or candidate>best:
                best=candidate
    return [] if best is None else list(best[-2:])


def proposals(maps,boxes,anchors,keep,local=False):
    free=np.ones(len(maps['raw']),bool)
    for p in keep:
        free[max(0,p-2):p+3]=False
    rows=[]
    for (l,r),p in zip(boxes,anchors,strict=True):
        votes={}
        for method,curve in maps.items():
            v=curve[l:r]
            if local:
                idx=np.flatnonzero(free[l:r] & np.r_[True,v[1:]>v[:-1]] & np.r_[v[:-1]>=v[1:],True])
                if not len(idx):
                    continue
                i=int(l+idx[v[idx].argmax()])
            else:
                i=int(l+v.argmax())
            if free[i]:
                votes.setdefault(i,[]).append(method)
        order=sorted(votes,key=lambda i:(-len(votes[i]),-maps['raw'][i],i))
        rows.append(dict(lo=l,hi=r,anchor=p,pool=[[i,votes[i]] for i in order]))
    options=[dict(t,stay=t['pool'][0][0],other=t['pool'][1][0]) for t in rows if len(t['pool'])>=2]
    options.sort(key=lambda t:(-len(t['pool'][1][1]),-len(t['pool']),t['lo']))
    case=dict(n=len(free),boxes=boxes,anchors=anchors,keep=keep,options=options,k=int(bool(options)))
    if not local:
        assert case==bridge.build(maps,boxes,anchors,keep)
    choices={}
    if options:
        t=options[0]
        a,b,p=t['stay'],t['other'],t['anchor']
        criteria={name:curve[b]>curve[a] for name,curve in maps.items() if name in ('raw','smooth','local')}
        criteria.update(near=abs(b-p)<abs(a-p),far=abs(b-p)>abs(a-p),early=b<a,late=b>a,stay=False,other=True)
        choices={m:b if ok else a for m,ok in criteria.items()}
        for side in ('stay','other'):
            assert bridge.apply(case,side,bridge.seal(case))==sorted(keep+[choices[side]])
    return dict(case=case,rows=rows,choices=choices)


def one(k,d,d0,rank,loc):
    with np.load(s.check(B/'visual'/(k+'.npz'),d['visual'])) as z:
        x={a:z[a] for a in ('ink','fine','local','d','boxes')}
    with np.load(s.check(B/d['lane']/(k+'.npz'),d['pred'])) as z:
        raw,j,taper=(z[a] for a in ('M2','J14','R_TAPER'))
    assert np.array_equal(raw,x['d'])
    with np.load(s.check(H/'night17/rank'/(k+'.npz'),rank['pred'])) as z:
        short=z['R17_SHORT']
    h=rank13.bi(raw,max(1,len(raw)//100))
    boxes=rank13.runs(h>h.mean()+ndtri(.9)*h.std()).tolist()
    assert boxes==x['boxes'].tolist()
    peaks=lambda vals:[int(l+vals[l:r].argmax()) for l,r in boxes]
    assert peaks(raw)==d0['p0'] and set(d0['p0'])<=set(d0['centers'])
    outside=read(B/d['lane']/(k+'.json'),d['meta'])['outside']
    ctx=outside['pools']['CTX']
    first=outside['first']
    assert 6<=len(ctx)<=10 and all(abs(a-first)>=61 and all(a+61<=l or r<=a for l,r in boxes) for a in ctx)
    options=[dict(starts=ctx[:4]+[a],marks=supply16.marks(x['ink'],ctx[:4]+[a])) for a in ctx[4:]]
    assert options[0]==outside['output']['CTX/5']
    c17=read(H/'night17/loc'/(k+'.json'),loc['meta'])['outside']['C17/5']
    assert c17['starts']==ctx[:5]
    selected=outside18.propose(ctx,[],x['ink'],x['fine'],x['local'])['W1_M0']
    which=options.index(selected)
    keep=sorted(set(d0['centers']+d0['p0']+options[0]['marks']))
    maps=dict(raw=raw,smooth=h,j14=j,taper=taper,local=x['local'])
    assert all(v.shape==raw.shape and v.dtype==np.float64 and np.isfinite(v).all() for v in [*maps.values(),short])
    strict=proposals(maps,boxes,d0['p0'],keep)
    alt=proposals(maps,boxes,d0['p0'],keep,True)
    u,v=mid(j),mid(short)
    swaps=[pair(boxes,keep,u,w) for w in (v,np.roll(v,len(v)//2))]
    hashes=[]
    for ix in ([],*swaps):
        a=j.copy()
        a[ix]=j[ix[::-1]]
        hashes.append(digest(a.tobytes()))
    tracks={m:digest(a.tobytes()) for m,a in maps.items()}
    peaks_all=[sorted({int(l+v[l:r].argmax()) for v in maps.values()}) for l,r in boxes]
    return dict(strict=strict,alt=alt,tracks=tracks,peaks=peaks_all,raw=peaks(raw),smooth=peaks(h),d0=d0,
                first=first,options=options,which=which,swaps=swaps,hashes=hashes,c17=c17)


def run(cfg,reverse):
    root=W/'slates'
    if not reverse:
        root.mkdir()
    d0=read(W/'d0.json',s.digest(H/'night18/d0.json'))
    roster=s.roster(B)
    rank,loc=[read(H/'night17'/a/'sealed.json',cfg['lanes'][a]['sealed'])['files'] for a in ('rank','loc')]
    files,common,ids,choices={},{},{},{}
    for k in sorted(roster,reverse=reverse):
        v=one(k,roster[k],d0[k],rank[k],loc[k])
        path=root/(k+'.json')
        files[k]=digest(s.encode(v))
        if reverse:
            s.check(path,files[k])
        else:
            assert s.save(path,v)==files[k]
        common[k]=dict(tracks=v['tracks'],d0=v['d0'],first=v['first'],ctx=v['options'][0],case=v['strict']['case'])
        choices[k]={a:v[a]['choices'] for a in ('strict','alt')}
        ids[k]=secrets.token_hex(16)
    assert len(set(ids.values()))==len(files)==870
    shared=digest(s.encode(common))
    cases=digest(s.encode({k:v['case'] for k,v in common.items()}))
    print('common',shared,'cases',cases,'slots',sum(bool(t['strict']) for t in choices.values()),
          'alternate',sum(bool(t['alt']) for t in choices.values()))
    if reverse:
        assert files==read(W/'candidates.json',sys.argv[2])['files']
        assert choices==read(W/'choices.json',sys.argv[3])['choices']
        return
    pin=s.save(W/'candidates.json',dict(files=files,qids=ids,common=shared,cases=cases,queue=[],views=[],
               freeze=s.digest(W/'freeze.json'),utc=time.time()))
    print('candidates',pin)
    print('decisions',s.save(W/'choices.json',dict(candidates=pin,choices=choices,receipts=[],votes=[],utc=time.time())))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='freeze':
        print('freeze',s.save(W/'freeze.json',dict(freeze(),utc=time.time())))
    else:
        cfg=read(W/'freeze.json',os.environ['SEAL'])
        cfg.pop('utc')
        assert freeze()==cfg
        if mode=='d0':
            export()
        elif mode=='check':
            check()
        else:
            assert mode in ('blind','reverse')
            run(cfg,mode=='reverse')
