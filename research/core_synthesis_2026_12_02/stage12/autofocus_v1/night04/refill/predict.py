"""Blind rank/conditional-quota pass. Only the two frozen EDGE arms are checked."""
from pathlib import Path
import sys, time, resource, itertools, json
from collections import Counter, defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lock
import numpy as np


def ranks(a):
    perm=np.argsort(a,kind='stable')
    y=a[perm]
    bounds=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1,len(y)]
    out=np.empty(len(y))
    out[perm]=np.repeat((bounds[1:]+bounds[:-1])/(2.*len(y)),np.diff(bounds))
    return out


def representatives(points, values, cap):
    cells={}
    for t in sorted(points,key=lambda p:(-values[p],p)):
        cells.setdefault(t//60,t)
        if len(cells)==cap:
            break
    return list(cells.values())


def contrast(x,n):
    starts=x['starts'].astype(np.int64)
    ink=x['dual']
    assert ink.shape==(len(starts),60) and np.isfinite(ink).all()
    assert starts[0]==0 and starts[-1]==n-60 and np.all((np.diff(starts)>0)&(np.diff(starts)<=60))
    diff=np.empty(n)
    for lo in range(0,n,16384):
        idx=np.arange(lo,min(lo+16384,n))
        row=np.searchsorted(starts+59,idx)
        col=idx-starts[row]
        for c in np.unique(col):
            mask=col==c
            r=row[mask]
            near=np.abs(np.arange(60)-c)
            side=np.flatnonzero((near>=3)&(near<=8))
            diff[idx[mask]]=ink[r,c]-np.median(ink[r[:,None],side],axis=1)
    return diff,len(starts)


def extract(x):
    lanes=[x[s] for s in ['d','fine','local']]
    n=len(lanes[0]); pos=np.arange(n)
    outside=np.ones(n,bool)
    for a,b in x['boxes']:
        assert 0<=a<b<=n
        outside[a:b]=False
    legal=(pos%60>=2)&(pos%60<=57)&(pos+2<n)
    for delta in range(-2,3):
        legal &= np.roll(outside,delta)
    peaks=np.zeros(n,bool)
    for arr in lanes:
        assert arr.shape==(n,) and np.isfinite(arr).all()
        ix=np.r_[0,np.flatnonzero(arr[1:]!=arr[:-1])+1]
        vals=arr[ix]
        if len(vals)>1:
            peaks[ix] |= (vals>np.r_[-np.inf,vals[:-1]])&(vals>np.r_[vals[1:],-np.inf])
    cand=np.flatnonzero(legal&peaks).tolist()
    agree=np.minimum(ranks(lanes[1]),ranks(lanes[2]))
    union=sorted(set(representatives(cand,lanes[0],12))|set(representatives(cand,agree,12)))
    signed,w60=contrast(x,n)
    assert np.isfinite(signed).all()
    edge=np.maximum(0,signed)
    center={p:max(range(p-2,p+3),key=lambda u:(edge[u],-abs(p-u),-u)) for p in union}
    total=ranks(agree[union])+ranks(edge[list(center.values())])
    order=representatives(union,dict(zip(union,total)),24)
    assert len(order)>=2
    diag=dict(W60=w60,points=n,pool_seeds=len(union),cells=len(order),peaks=len(cand))
    spans=np.array(order)[:,None]+np.arange(-2,3)
    zs=[]
    for key,arr in zip(('d','fine','local','stroke'),lanes+[signed]):
        bg=arr[outside]; mid=np.median(bg); scale=1.4826*np.median(np.abs(bg-mid))
        usable=np.isfinite(scale) and scale>1.e-8
        diag['off_'+key]=int(not usable)
        score=(arr[spans]-mid)/scale if usable else None
        if key!='stroke' and usable:
            zs.append(score)
    confidence={}
    if zs and score is not None:
        scores=np.minimum(np.median(zs,axis=0).max(axis=1),score.max(axis=1))
        assert np.isfinite(scores).all()
        confidence=dict(zip(order,scores))
    diag['unscorable']=int(not confidence)
    diag['unscorable_cells']=len(order)-len(confidence)
    return order,center,sorted(confidence,key=confidence.get,reverse=True),diag


def groups(order,center,by_conf,rng):
    arms={'D':[],'EDGE1':order[:1],'EDGE2':order[:2]}
    for count in (1,2):
        passed=set(by_conf[:count]); seq=[p for p in order if p in passed]
        tag=f'T{count}_'
        for k in (1,2):
            arms[tag+'ASK'+str(k)]=[p for p in order[:k] if p in passed]
            arms[tag+'REFILL'+str(k)]=seq[:k]
        arms[tag+'KEEP1_REFILL']=(order[:1]+[p for p in seq if p!=order[0]])[:2]
    pool=defaultdict(list)
    for p in center:
        pool[p//60].append(p)
    def send(seeds,mode='edge'):
        assert len(seeds)<=2 and len({p//60 for p in seeds})==len(seeds)
        def target(p):
            c=center[p]
            return p if mode=='seed' or (mode=='back' and abs(c-p)==2) else c
        return [list(seeds),[target(p) for p in seeds]]
    pack={}
    for name,seeds in arms.items():
        pack[name]=send(seeds)
        if name!='D':
            for mode in ('seed','back'):
                pack[name+'_'+mode]=send(seeds,mode)
    matched={}
    cells=sorted(pool)
    for w in range(3):
        rand=[]
        for _ in range(200):
            choices=rng.choice(cells,size=w,replace=False)
            rand.append(send([int(rng.choice(pool[c])) for c in choices]))
        matched[str(w)]={'prefix':send(order[:w]),'subsets':[send(v) for v in itertools.combinations(order[:2],w)],'random':rand}
    return dict(arms=pack,match=matched)


def run(pin):
    cfg,parent,files=lock.verify(pin)
    start=time.process_time(); rng=np.random.Generator(np.random.PCG64(2026122704))
    tally=Counter(); out=lock.HERE/'private.jsonl'
    with out.open('x') as f:
        for key in sorted(files):
            path=Path('in')/(key+'.npz'); assert lock.digest(path)==files[key]
            with np.load(path,allow_pickle=False) as x:
                order,center,confidence,diag=extract(x)
            original=lock.read(Path('pred')/(key+'.json'),parent['files'][key])
            for k in (1,2):
                reference=original[f'EDGE/ALL/{k}']
                assert order[:k]==reference[0], 'EDGE seed replay mismatch'
                assert [center[p] for p in order[:k]]==reference[1], 'EDGE center replay mismatch'
            row=groups(order,center,confidence,rng)
            row.update(key=key,cost=diag)
            f.write(json.dumps(row,separators=(',',':'))+'\n'); tally.update(diag)
    lock.verify(pin)
    seal=dict(lock=pin,predictions=lock.digest(out),replay=[52,52],cpu_s=time.process_time()-start,
              peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,numpy=np.__version__,at=time.time())
    print('SEALED',lock.write('seal.json',seal),'replay',seal['replay'])

if __name__=='__main__':
    run(sys.argv[1])
