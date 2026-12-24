"""Terminal tail only. Fill missing per-digest caches; never write a file result or seal."""
import hashlib, os, sys, time, json
from pathlib import Path
from multiprocessing import get_context
import numpy as np

root = Path.cwd()
out = root/'assist2'
sys.path.insert(0,str(root/'code'))
import rank_eval as e
assert __debug__ and e.sig=='5ba37657d680be9450a38167eef35e797e9c3747e92330a6ff314aa2d65d7a47'
assert e.sha('code/score_io.py')=='526f91339ad95f722464e3852380713911d13addba3dcfda8fffb72b6b979f0c'
assert e.sha('code/fastvus.py')=='73898e1ccace3e8c12109b8f59ff87dff1d6fc35d2a69f89ff201dd0c39eee4d'
worker=e.sha(__file__)
inputs={}


def candidates(k):
    y,w,src=e.read(k,e.jobs)
    if not 0<int(y.sum())<len(y):return
    inputs[k]=(y,w,src)
    with np.load(src/'scores.npz') as scores:
        names=[n for n in ['M2','V4_BOTH','N0','V4_UP','V4_DOWN','VEC','B0'] if n in scores]
        names+=sorted(set(scores.files)-set(names)-{'qF','qC'})
        seen=set()
        for arm in names:
            x=scores[arm]
            # Forward control is only on the first two arms, already evaluated by the driver.
            for sm in ('NONE','Bi','CAP240'):
                a=x if sm=='NONE' else e.hcurve(x,sm)
                dig=hashlib.sha256(a.astype('<f8').tobytes()).hexdigest()
                if dig not in seen:
                    seen.add(dig)
                    yield k,arm,sm,dig


def score(item,verify=False):
    k,arm,sm,dig=item
    target=root/'rank'/k/(dig+'.json')
    if not verify and target.exists():return k,dig,'driver'
    y,w,src=inputs[k]
    with np.load(src/'scores.npz') as scores:x=scores[arm]
    a=x if sm=='NONE' else e.hcurve(x,sm)
    assert hashlib.sha256(a.astype('<f8').tobytes()).hexdigest()==dig
    z=np.zeros_like(a) if np.ptp(a)==0 else (a-a.min())/np.ptp(a)
    start=time.monotonic()
    m={key:float(v) for key,v in e.get_metrics(z,y,slidingWindow=w,pred=None,version='opt',thre=250).items()}
    m['AP']=float(e.average_precision_score(y,z))
    m['full']=float(e.fastvus.vus_pr(z,y,w,len(y)))
    m['check']=abs(float(e.fastvus.vus_pr(z,y,w))-m['VUS-PR'])
    assert m['check']<=1e-9 and all(np.isfinite(v) for v in m.values())
    obj=dict(code=e.sig,y=e.jobs['truth'][k],seconds=time.monotonic()-start,metrics=m,status='OK',error='',cache_worker=worker)
    if not verify:
        local=out/k/(dig+'.json');e.save(local,obj)
        try:
            os.link(local,target)
            return k,dig,'added',obj['seconds']
        except FileExistsError:pass
    other=e.load(target)
    assert all(obj[f]==other[f] for f in ('code','y','metrics','status','error'))
    return k,dig,'equal'


if __name__=='__main__':
    assert not Path('out/rank.json').exists()
    completed=[k for k in e.jobs['truth'] if Path('rank',k,'result.json.gz').exists()]
    control=min(completed,key=lambda k: (Path('inputs')/(k+'.npz')).stat().st_size)
    for item in list(candidates(control))[:6]:print('PARITY',*score(item,True))
    queue=[]
    for k in sorted(e.jobs['truth']):
        d=root/'rank'/k
        if not d.is_dir() or (d/'result.json.gz').exists():continue
        missing=[t for t in candidates(k) if not (d/(t[-1]+'.json')).exists()]
        # Leave leading work for active sequential workers. Don't duplicate any old helper cache.
        todo=[t for t in missing[2:] if not (root/'assist1/rank'/k/(t[-1]+'.json')).exists()]
        if todo:
            (out/k).mkdir();queue.extend(reversed(todo))
        print('PENDING',k,len(missing),len(todo))
    slots=int(os.environ['NCPU']);assert 1<=slots<=16
    e.save(out/'plan.json',dict(start=time.time(),eval=e.sig,worker=worker,slots=slots,queue=queue))
    print('READY',slots,len(queue))
    with get_context('fork').Pool(slots,maxtasksperchild=3) as pool:
        for rec in pool.imap_unordered(score,queue):print(*rec)
    print('DONE',len(queue))
