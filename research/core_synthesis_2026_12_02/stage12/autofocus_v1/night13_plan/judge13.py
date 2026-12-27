"""Score-only primitives. Keep in a different process from seal13.py."""
import numpy as np
from scipy.special import ndtri
from rank13 import bi, runs


def native(y,x,w,generate_curve):
    if (y.ndim!=1 or x.shape!=y.shape or not np.isin(y,[0,1]).all() or not 0<y.sum()<len(y)
            or not np.isfinite(x).all() or int(w)!=w or w<=0):
        raise ValueError('native requires mixed binary y, finite aligned score and official w')
    z = (x-x.min())/np.ptp(x) if np.ptp(x) else np.zeros_like(x)
    value = float(generate_curve(y.astype(int),z,int(w),'opt',250)[-1])
    if not 0<=value<=1:
        raise ValueError('invalid native score')
    return value


def reads(curves, mode, alpha=.1, equal=False):
    if mode not in ('Bi','CAP240'):
        raise ValueError('unknown alarm smoother')
    span = max(1,len(curves['M2'])//100)
    if mode=='CAP240':
        span = min(span,240)
    masks,peaks = {},{}
    for arm in ['M2']+[a for a in curves if a!='M2']:
        b = bi(curves[arm],span)
        m = b > b.mean()+ndtri(1.-alpha)*b.std()
        if equal and arm!='M2':
            k = int(masks['M2'].sum())
            m[:] = False
            m[np.argsort(-b,kind='stable')[:k]] = True
        masks[arm] = m
        peaks[arm] = np.array([a+b[a:e].argmax() for a,e in runs(m)],dtype=int)
    return masks,peaks


def event_table(y, mask, points):
    """Columns sorted by local private event ID. Never publish coordinates."""
    a,b = runs(y.astype(bool)).T
    l,r = runs(mask).T
    p = np.unique(np.asarray(points,dtype=int))
    if len(p)!=len(points) or np.any(p<0) or np.any(p>=len(y)):
        raise ValueError('duplicate or illegal point')
    prefix = np.r_[0,mask.cumsum()]
    return dict(length=b-a, covered=prefix[b]-prefix[a],
                pieces=l.searchsorted(b)-r.searchsorted(a,side='right'),
                exact=p.searchsorted(b)>p.searchsorted(a))


def paired(ref,row):
    size = ref['length']
    if not np.array_equal(row['length'],size):
        raise ValueError('event IDs must match')
    out = {}
    for name,group in dict(single=size==1, short2=(size>=2)&(size<=60), long=size>=61).items():
        d = out[name] = dict(n=int(group.sum()))
        for key in ('covered','exact'):
            a,b = ref[key]>0,row[key]>0
            d[key] = dict(hit=int((group&b).sum()), gain=int((group&~a&b).sum()),
                          lost=int((group&a&~b).sum()))
        d.update(fragments=int(np.maximum(0,row['pieces'][group]-1).sum()),
                 covered_points=int(row['covered'][group].sum()),
                 less=int((group & (ref['covered']>row['covered'])).sum()),
                 sum_fraction=float((row['covered'][group]/size[group]).sum()))
    return out


def reviews(y, original, review, d0):
    """Added marks separate from alarm TP. Only first-time distinct events count."""
    first = review['first'][0]
    seen = original.copy()
    seen[first:first+61] = True
    def dots(mask, points):
        m = event_table(y,mask,points)
        points = np.asarray(points,dtype=int)
        return dict(k=len(points),normal=int((y[points]==0).sum()),
                    single=int(((m['length']==1)&m['exact']&(m['covered']==0)).sum()),
                    short2=int(((m['length']>=2)&(m['length']<=60)&m['exact']&(m['covered']==0)).sum()),
                    long=int(((m['length']>=61)&m['exact']&(m['covered']==0)).sum()))
    results = {'direct':{a:dots(seen,p) for a,p in review['direct'].items()}}
    protected = np.zeros(len(y),bool)
    if any(p<0 or p>=len(y) or not original[p] for p in d0):
        raise ValueError('D0 outside original boxes')
    protected[d0] = True
    results['joint'] = {}
    for name,pts in review['joint'].items():
        d = dots(protected,pts)
        d['repeated_center'] = int(protected[pts].sum())
        d['inside'] = dots(protected,[p for p in pts if original[p]])
        d['outside'] = dots(original,[p for p in pts if not original[p]])
        results['joint'][name] = d
    for name,arm in review['windows'].items():
        visible = np.zeros_like(seen)
        for l in arm['starts']:
            visible[l:l+61] = True
        m = event_table(y,seen,[])
        new = (event_table(y,visible,[])['covered']>0)&(m['covered']==0)
        results[name] = dict(visible_single=int(((m['length']==1)&new).sum()),
                             normal_window_points=int((visible&(y==0)).sum()),
                             marks={a:dots(seen,p) for a,p in arm['marks'].items()})
    return results


def source_ci(sources,delta,seed=13):
    """File-weighted paired mean differences resampling whole sources with replacement."""
    d = np.asarray(delta,float)
    if d.ndim!=1 or len(d)!=len(sources) or not np.isfinite(d).all():
        raise ValueError('one finite paired difference per file')
    values,groups = np.unique(sources,return_inverse=True)
    n = len(values)
    if n<2:
        raise ValueError('need at least two sources')
    sums,counts = np.bincount(groups,weights=d),np.bincount(groups)
    samples = np.random.default_rng(seed).integers(0,n,size=(10000,n))
    boot = sums[samples].sum(1)/counts[samples].sum(1)
    loo = (sums.sum()-sums)/(len(d)-counts)
    return dict(delta=float(d.mean()), equal_source=float((sums/counts).mean()),
                ci=np.quantile(boot,[.025,.975]).tolist(), loo=loo.tolist(),
                sources=values.tolist())
