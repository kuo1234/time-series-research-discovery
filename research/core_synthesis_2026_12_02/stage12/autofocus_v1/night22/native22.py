"""Formal native scoring with same-file sharing, uncached repeats and VP4 endpoints."""
import sys,fcntl
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from open22 import H,OLD,Open,load,write,sha,keys,time,resource,parent,np,digest,ProcessPoolExecutor
from native21 import m,endpoint,native20,prev,METRICS

def fields(b,k):
    old=b.prev.host['files'][k]['pins']
    historical=b.prev.vis[k]['fields']
    assert not old.keys() & historical.keys()
    historic=old|historical
    pins={a:historic[a] for a in b.base}
    for prefix in ('R22','S22'):
        if prefix in b.books:
            fresh=b.books[prefix][k]['fields']
            assert not fresh.keys() & pins.keys()
            pins.update(fresh)
    keys(b.base+b.arms,pins)
    return pins

def allocation(b):
    jobs=[]
    shared={}
    for k in b.keys:
        b.old_rank(k)
        cost=b.prev.previous(k)['seconds']
        pins=fields(b,k)
        seen={}
        shared[k]={}
        for a in b.base+b.arms:
            h=pins[a]
            if a in b.arms:
                if h in seen:
                    shared[k][a]=seen[h]
                else:
                    jobs.append((k,a,h,cost))
            seen.setdefault(h,a)
        if k in b.prev.repeat:
            jobs.extend((k,'repeat-'+a,pins[a],cost) for a in reversed(['J14',*b.arms]))
    jobs.sort(key=lambda row:-row[3])
    assert len(jobs)==len({(k,a) for k,a,*_ in jobs})
    assert len(jobs)+sum(map(len,shared.values()))==len(b.keys)*len(b.arms)+len(b.prev.repeat)*(1+len(b.arms))
    return jobs,shared

def score(peer_id):
    peer=None
    if peer_id<2:
        with endpoint.START:
            peer=endpoint.connect(peer_id,b.pin)
    else:
        fn=m.rankwork.evaluator(m.cache)
    count=0
    try:
        for k,name,h,_ in work['jobs']:
            if peer_id<2 and peer_id not in b.owners[k]:
                continue
            tag=k+'-'+name
            path=H/'scores'/(tag+'.json')
            if path.exists():
                continue
            with path.with_suffix('.lock').open('a') as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if path.exists():
                    continue
                start=time.monotonic()
                a=name.removeprefix('repeat-')
                folder=OLD/'historical' if a=='J14' else H/('S22' if a=='R22_REDRAW' else a[:3])
                with np.load(folder/(k+'.npz'),allow_pickle=False) as z:
                    x=z[a]
                assert x.dtype==np.float64 and x.shape==(b.items[k]['n'],) and digest(x)==h and np.isfinite(x).all()
                r=endpoint.remote(peer,b,k,x,h) if peer else native20.local(b,k,x,h,fn)
                assert r['env']==b.audit['environments'][str(peer_id)]
                assert r['curve']==h and max(r['errors'])<=1e-9 and set(r['metrics'])==m.cache.native_keys
                assert np.isfinite(list(r['metrics'].values())).all()
                m.prior.write(path,dict(tag=tag,pin=b.pin,work=workpin,truth=b.items[k]['truth'],peer=peer_id,
                    seconds=time.monotonic()-start,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,**r))
                count+=1
    finally:
        if peer:
            peer.stdin.close()
            assert peer.wait()==0
    print('DONE',peer_id,count,flush=True)

def reconcile(k):
    cpu=time.process_time()
    y,w,old=b.prev.previous_curves(k)
    truth,window=b.labels(k)
    assert w==window and np.array_equal(y,truth)
    x={a:old[a] for a in b.base if a in old}
    del old
    historical=b.prev.ranks(k)
    x.update({a:historical[a] for a in b.base if a in historical})
    del historical
    x.update(b.ranking(k))
    assert fields(b,k)=={a:digest(v) for a,v in x.items()}
    prior=b.old_rank(k)
    values={a:prior['values'][a] for a in b.base}
    opts={a:values[a]['VUS-PR'] for a in b.base}
    errors={a:prior['errors'][a] for a in b.base}
    receipts,checks,cost={},{},Counter()
    states=dict.fromkeys(b.base,'legacy')
    def read(name,a):
        r,pin=prev.score_receipt(H,k,name,b.pin,workpin,b.items[k]['truth'],digest(x[a]))
        i=r['peer']
        assert (i==2 or i in b.owners[k]) and r['env']==b.audit['environments'][str(i)]
        receipts[name]=pin
        cost[f'{i}_seconds']+=r['seconds']
        cost[f'{i}_'+('repeat' if name.startswith('repeat-') else 'fresh')]+=1
        z=m.normalized(x[a])
        point=m.cache.basic_metrics.basic_metricor().metric_PointF1(y,z,preds=None)
        err=max(prev.rank19.validate_metrics(r['metrics'],r['opt'],point,y,z))
        assert err<=1e-9
        return {f:r['metrics'][f] for f in METRICS},err,r['opt']
    for a in b.arms:
        ref=work['shared'][k].get(a)
        if ref is None:
            values[a],errors[a],opts[a]=read(a,a)
            states[a]='fresh'
        else:
            prev.match(dict(curve=digest(x[ref])),x[a],x[ref])
            opts[a]=opts[ref]
            values[a],errors[a],states[a]=values[ref],errors[ref],'shared'
    if k in b.prev.repeat:
        for a in reversed(['J14',*b.arms]):
            rechecked,_,opt=read('repeat-'+a,a)
            checks[a]={f:abs(rechecked[f]-values[a][f]) for f in METRICS}
            checks[a]['opt']=abs(opt-opts[a])
            assert max(checks[a].values())<=1e-9
    assert len(receipts)==len(b.arms)-len(work['shared'][k])+len(checks)
    data=dict(values=values,errors=errors,constant={a:int(not np.ptp(v)) for a,v in x.items()},
              status=states,shared=work['shared'][k],replay=checks,cost=cost,window=w)
    path=H/'rank'/(k+'.json')
    row=dict(key=k,pin=b.pin,work=workpin,truth=b.items[k]['truth'],receipts=receipts,data=data)
    if path.exists():
        r=load(path,sha(path))
        assert all(r[a]==v for a,v in row.items())
    else:
        m.prior.write(path,dict(row,cpu=time.process_time()-cpu,rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return k,sha(path)

def run(action,pin,*args):
    global b,work,workpin
    b=Open(pin)
    spec=dict(pin=pin,worker=sha(__file__),opening=sha(H/'open22.py'),endpoint=endpoint.PEER,
              evaluator=b.cfg['evaluator'],arms=b.arms)
    if action=='prepare':
        jobs,shared=allocation(b)
        (H/'scores').mkdir(exist_ok=True)
        print('WORK',write(H/'work.json',dict(spec,jobs=jobs,shared=shared,utc=time.time())),len(jobs))
        return
    workpin=args[0]
    work=load(H/'work.json',workpin)
    assert all(work[k]==v for k,v in spec.items()) and work['utc']>b.opened['utc']
    if action=='peers':
        a,c=map(int,args[1:])
        assert 0<=a<=24 and 0<=c<=20 and a+c
        with ThreadPoolExecutor(a+c) as pool:
            list(pool.map(score,[0]*a+[1]*c))
    elif action=='local':
        score(2)
    else:
        assert action=='ledger' and 1<=int(args[1])<=12
        start=time.time()
        jobs,shared=allocation(b)
        assert work['jobs']==list(map(list,jobs)) and shared==work['shared']
        keys([k+'-'+a for k,a,*_ in jobs],[p.stem for p in (H/'scores').glob('*.json')])
        (H/'rank').mkdir(exist_ok=True)
        with ProcessPoolExecutor(int(args[1])) as pool:
            files=dict(pool.map(reconcile,sorted(b.keys,key=lambda k:-b.items[k]['n'])))
        keys(b.keys,files)
        print('LEDGER',write(H/'ledger.json',dict(spec,files=files,work=workpin,start=start,utc=time.time())))

if __name__=='__main__':run(*sys.argv[1:])
