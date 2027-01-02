"""Cycle scores indexed by the end cycle (first index 0)."""
import json, sys, time, resource
from pathlib import Path
from itertools import permutations
import numpy as np
from encode import inputs, cache


def distance(x,n):
    f=x.reshape(len(x),-1)
    f=f-f[:n].mean(0)
    a=np.einsum('ij,ij->i',f,f)
    return np.maximum(0,(a[:,None]+a[None,:n]-2*(f@f[:n].T))/f.shape[1])


def score(row):
    name,x,y,cut,p,e,group=row
    n=len(e)-1
    r=int((e<=cut).sum()-1)
    start=time.process_time()
    out={}
    info=dict(group=group,cut=cut,p=p,r=r,views={},arms={},legal={})
    def save(key,k,d,cols,conditional=None,independent=False):
        # Query starts i, reference starts j. Prefix calibration uses leave-block-out.
        mask=np.abs(np.arange(n-k+1)[:,None]-np.arange(r-k+1))>=k
        assert mask.shape==d.shape
        if conditional is not None:
            nearest=np.where(mask,conditional,np.inf).argmin(1)
            v=d[np.arange(len(d)),nearest]
        elif independent:
            v=d.min(1)
        else:
            v=np.where(mask,d,np.inf).min(1)
        v[~mask.any(1)]=np.nan
        out[key]=np.r_[np.full(k-1,np.nan),v]
        m=mask[r-k+1:]
        info['arms'][key]=[k,cols]
        info['legal'][f'{k}/{cols}']=dict(fraction=float(m.mean()),empty=float((~m.any(1)).mean()),
            histogram={0:int((~m).sum()),cols:int(m.sum())},fallback=0)
    def block(d,k,a,b):
        return d[a:a+n-k+1,b:b+r-k+1]
    def joint(d,k):
        return sum(block(d,k,j,j) for j in range(k))/k
    if p<8 or r<1:
        raise ValueError(f'{name}: unavailable')
    for k in [1,3,5]:
        if r<k:
            continue
        path=cache/f'{name}_{k}.npy'
        info['views'][k]=json.loads(path.with_suffix('.json').read_text())
        grid=np.load(path,mmap_mode='r')
        assert len(grid)==n-k+1
        col=grid.mean(1)
        for tag,feat in [('col',col),('grid',grid),('pool',col.reshape(len(grid),k,15//k,-1).mean(2))]:
            d=distance(feat,r-k+1)
            suffix='' if tag=='col' else '_'+tag
            if k>1:
                save('L'+str(k)+suffix,k,d,15)
                continue
            for h in (3,5):
                if r>=h:
                    save('C'+str(h if h==3 else '3x5')+suffix,h,joint(d,h),15*h)
            if tag!='col':
                continue
            save('C0',1,d,15)
            if r>=2:
                save('C1',2,distance(np.diff(col,axis=0),r-1),30)
                save('C2',2,joint(d,2),30)
                save('C5',2,block(d,2,1,1),30,block(d,2,0,0))
            if r>=3:
                assignment=[sum(block(d,3,j,b) for j,b in enumerate(perm))/3
                            for perm in permutations(range(3))]
                save('C4',3,np.minimum.reduce(assignment),45)
                worst=np.maximum.reduce([distance(col[:,j],r) for j in range(15)])
                save('C6',3,np.maximum.reduce([block(worst,3,j,j) for j in range(3)]),45)
            for h in (3,5):
                if r<h:
                    continue
                # Same eligible tuple starts, independent reference choice at each position.
                legal=np.abs(np.arange(n-h+1)[:,None]-np.arange(r-h+1))>=h
                v=sum(np.where(legal,block(d,h,j,j),np.inf).min(1) for j in range(h))/h
                save('I'+str(h),h,np.broadcast_to(v[:,None],legal.shape),15*h,independent=True)
        del grid,feat
    raw=np.stack([np.interp(np.linspace(a,b-1,p),np.arange(a,b),x[a:b]) for a,b in zip(e,e[1:])])
    save('duration',1,distance(np.diff(e)[:,None].astype(float),r),1)
    for k in (2,3,5):
        if r>=k:
            f=np.concatenate([raw[j:j+n-k+1] for j in range(k)],axis=1)
            z=(f-f.mean(1,keepdims=True))/np.maximum(1e-12,f.std(1,keepdims=True))
            for tag,t in [('raw',f),('z',z)]:
                save('C7_'+tag+str(k),k,distance(t,r-k+1),k*p)
    info.update(cpu_s=time.process_time()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    dest=Path('scores')/name
    dest.parent.mkdir(exist_ok=True)
    np.savez_compressed(dest,e=e,y=y,x=x,**out)
    dest.with_suffix('.json').write_text(json.dumps(info))
    print(name,info['cpu_s'])


if __name__=='__main__':
    for sample in inputs(sys.argv[1]=='real'):
        score(sample)
