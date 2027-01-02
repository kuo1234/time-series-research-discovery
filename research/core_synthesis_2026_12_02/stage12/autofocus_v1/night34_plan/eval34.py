"""Isolated side only. Score event sets and incremental burden against sealed masks."""
import argparse
import json
import numpy as np
from common34 import check, digest, read, runs, masks
from run34 import BASE, NOM, SEATS, MARKS
from pulse34 import DRAWS, SHORT, peaks, strata

TRUTH='y alarm'


def summary(mask,y,old,alarm):
    # Count hits on previously unseen events, even if the new point itself is new.
    truth=runs(y)
    a,b=truth.T
    def hit(z):
        pref=np.r_[0,np.cumsum(z)]
        return pref[b]>pref[a]
    fresh=hit(mask)&~hit(old)
    duration=b-a
    normal=mask&~y
    return dict(points=int(mask.sum()),single=int((fresh&(duration==1)).sum()),
                short=int((fresh&(duration<=60)).sum()),long=int((fresh&(duration>60)).sum()),
                normal=int(normal.sum()),runs=len(runs(normal)),
                outside=int((mask&~alarm).sum()),outside_normal=int((normal&~alarm).sum()),
                new_alarm_short=int((fresh&(duration<=60)&~hit(alarm)).sum()),
                inside_short=int((fresh&(duration<=60)&hit(mask&alarm)).sum()))


def evaluate(base,truth,data,kind,markers=None):
    a,b,p=masks(base)
    n=len(p)
    check(data['parent'].item()==digest(base),'wrong base')
    check(all(t.shape==(n,) and np.isin(t,[0,1]).all() for t in truth.values()),'labels/mask')
    y=truth['y'].astype(bool)
    alarm=truth['alarm'].astype(bool)
    old=a|b
    def calc(z):
        check(not (old&z).any(),'overlap with old seat')
        return summary(z,y,old,alarm)
    def span(starts,lengths):
        v=np.zeros(n,bool)
        for s,l in zip(starts,lengths,strict=True):
            check(0<=s<s+l<=n and not v[s:s+l].any(),'bad span')
            v[s:s+l]=True
        return calc(v)
    if kind=='nominate':
        check(np.array_equal(runs(p&~old),data['raw']), 'raw pool')
        pairs=data['matched']
        check(set(map(tuple,pairs))<=set(map(tuple,data['raw'])), 'unknown run')
        check(data['controls'].shape==(len(pairs),DRAWS),'draw count')
        lens=pairs[:,1]-pairs[:,0]
        sid=strata(n,peaks(base['res'],a)+peaks(base['j14'],b))
        mid=(lens-1)//2
        for starts in data['controls'].T:
            order=np.argsort(starts)
            check(((starts>=0)&(starts+lens<=n)).all() and
                  (starts!=pairs[:,0]).all() and (starts%8==pairs[:,0]%8).all() and
                  (sid[starts+mid]==sid[pairs[:,0]+mid]).all() and
                  (np.diff(starts[order])>lens[order][:-1]).all(), 'unmatched control')
        out=dict(raw=calc(p&~old),matched=span(pairs[:,0],lens),
                 controls=[span(t,lens) for t in data['controls'].T])
        out['overlap']=[sum(int(p[s:s+d].sum()) for s,d in zip(t,lens))
                        for t in data['controls'].T]
        return out
    # Reconstruct the blind cell pool from positions independently of its scores.
    check(int(data['n'])==n,'axis length')
    whole=np.repeat((p&~old)[:n//8*8].reshape(-1,8).all(1),8)
    whole=np.pad(whole,(0,n-len(whole)))
    valid=whole.copy()
    for h in (0,120):
        inner=np.zeros(n,bool)
        for start in range(h,n-239,240):
            inner[start+16:start+224]=True
        valid &= inner
    check(np.array_equal(data['pool'],np.flatnonzero(valid)[::8]),'wrong candidate pool')
    k=len(data['DOT'])
    for arm in SHORT:
        ix=data[arm]
        check(len(ix)==k<=4 and (np.diff(np.sort(ix))>=64).all() and
              np.isin(ix,data['pool']).all() and (ix%8==0).all(), 'wrong seats')
    if kind=='separate':
        out={key:span(data[key],np.full(k,8)) for key in SHORT}
        out['CENTER']=span(data['DOT']+3,np.ones(k,dtype=int))
        out['funnel']=dict(raw=calc(p&~old),whole=calc(whole),interior=calc(valid))
        return out
    check(markers['parent'].item()==digest(data),'wrong zoom parent')
    out={}
    for key in ('CENTER','MIRROR','W90'):
        v=markers[key]
        check(v.shape==data['DOT'].shape and ((data['DOT']<=v)&(v<data['DOT']+8)).all(),
              'moved outside DOT')
        out[key]=span(v,np.ones(k,dtype=int))
    check(np.array_equal(markers['CENTER'],data['DOT']+3),'moved center')
    a0,b0=runs(y).T
    def touched(pos):
        m=np.zeros(n,bool)
        m[pos]=True
        c=np.r_[0,np.cumsum(m)]
        return c[b0]>c[a0]
    dropped=touched(markers['CENTER']) & ~touched(markers['W90'])
    out['lost_long']=int((dropped & (b0-a0>60)).sum())
    out['lost_medium']=int((dropped & (b0-a0>1) & (b0-a0<=60)).sum())
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',choices=('nominate','separate','zoom'))
    p.add_argument('base')
    p.add_argument('truth')
    p.add_argument('blind')
    p.add_argument('--markers')
    a=p.parse_args()
    check(bool(a.markers)==(a.kind=='zoom'),'markers only on zoom')
    result=evaluate(read(a.base,BASE),read(a.truth,TRUTH),
                    read(a.blind,NOM if a.kind=='nominate' else SEATS),a.kind,
                    read(a.markers,MARKS) if a.markers else None)
    print(json.dumps(result,allow_nan=False))
