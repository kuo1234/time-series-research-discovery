"""Run in the staging directory on kuo. No B0 inputs."""
import csv, ctypes, hashlib
from pathlib import Path
import numpy as np
import stumpy
from s7_p1 import fixed_candidate_budget_recall

DATA = Path.home()/'core2612'
join = ctypes.CDLL('./join.so').join
join.restype = None


def key(s):
    return hashlib.sha256(s.encode()).hexdigest()[:24]


def load(s):
    with np.load(DATA/f'S4_BENCH/data/series/{key(s)}.npz') as f:
        assert str(f['id'].item()) == s
        return f['x'].reshape(-1).astype(float), f['label'].reshape(-1).astype(int)


def cohort():
    groups = {r['retained_id']:r for r in csv.DictReader(open('groups_v2.csv')) if r['retained_id']}
    rows = list(csv.DictReader(open('periods.csv')))
    assert len(rows)==len(groups)==559
    for r in rows:
        g = groups[r['id']]
        assert r['group_id']==g['group_id'] and r['T']==g['length']
        r['family']=g['family']
    return sorted(rows,key=lambda r:-int(r['T']))


def windows(r):
    p=int(r['P0']) if int(r['reliable']) else 240
    return [min(2000,max(8,m)) for m in ((p+3)//4,p,3*p)]


def events(y,cut):
    return (np.flatnonzero(np.diff(np.r_[0,y[cut:],0]))+cut).reshape(-1,2)


def profiles(x,y,m,detector):
    n=len(x)-m+1
    # Global affine transformation preserves ranks, rescales raw distances back.
    scale=x.std() or 1.
    a=(x-x.mean())/scale
    a,mu,inv,_,finite,flat=stumpy.core.preprocess_diagonal(a,m)
    assert finite.all()
    inv/=np.sqrt(m)
    inv[flat]=0
    sq=stumpy.core.rolling_window(a,m)
    energy=np.einsum('ij,ij->i',sq,sq)
    c=np.r_[0,y.cumsum()]
    query=c[m:]!=c[:-m]
    flags=np.r_[0,query.cumsum(),0,flat.cumsum()].astype('i')
    z,raw,mp=np.full(n,-1e100),np.full(n,1e100),np.full(n,-1e100)
    arrays=[np.r_[a,0.],mu,inv,energy,flags,z,raw,mp]
    assert all(t.flags.c_contiguous and (t.dtype==float or t is flags) for t in arrays)
    join(n,m,int(detector),*(t.ctypes.data_as(ctypes.c_void_p) for t in arrays))
    if detector:
        mp[~query]=np.maximum(mp[~query],z[~query])
    def dist(r):
        return np.where(r < -2,np.nan,np.sqrt(2*m*np.where(r>=1-1e-12,0,1-r)))
    raw[raw>1e99]=np.nan
    return query,dist(z),scale*np.sqrt(np.where(raw<=1e-12*m,0,raw)),dist(mp)


def hits(s,y,cut,ev):
    if len(y)-cut<240 or not np.isfinite(s[cut:]).all():
        return [None]*len(ev)
    result=fixed_candidate_budget_recall(s[cut:],y[cut:],window=240,stride=60,
                                         nms_distance=120,proportions=[.01])[0]
    starts=np.array(result['selected_starts'])+cut
    h=[int(np.any((starts<b)&(starts+240>a))) for a,b in ev]
    assert np.isclose(np.mean(h),result['event_recall'])
    return h


def measure(x,y,m,ev,cut,last):
    out={}
    if len(x)<m:
        return out
    q,z,d,mp=profiles(x,y,m,last)
    for name,v in [('z',z),('raw',d)]:
        ref=np.sort(v[~q & np.isfinite(v)])
        out['n']=len(ref)
        if len(ref):
            peak=[v[max(0,a-m+1):b].max() for a,b in ev]
            assert np.isfinite(peak).all()
            out[name+'_max']=peak
            out[name]=(100*ref.searchsorted(peak,side='left')/len(ref)).tolist()
    if last:
        start=m//2
        scores=np.pad(mp,(start,m-1-start),mode='edge')
        out['mp_hit']=hits(scores,y,cut,ev)
    return out


