"""Controller: verify all inputs, freeze then run/replay blind workers. No answer reader."""
from pathlib import Path as P
import sys,os,json,hashlib,time,subprocess as sp,struct,io,gzip,resource
from concurrent.futures import ThreadPoolExecutor
import numpy as np
if not __debug__:raise RuntimeError('assertions required')
os.umask(0o077)
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(f):return sha(P(f).read_bytes())
def load(f):return json.loads(P(f).read_bytes())
def put(f,x):
    with P(f).open('x') as stream:json.dump(x,stream,sort_keys=True,allow_nan=False)
    P(f).chmod(0o400);return digest(f)
def valid(slots,v,arms):
    assert set(v['points'])==set(v['cost'])==arms and len(v['info'])==len(slots)
    assert v['stats']['denied']==4 and all(t['cpu']>=0 and t['wall']>=0 for t in v['cost'].values())
    x=np.asarray(list(v['points'].values()),dtype=np.int64);idx=np.argsort(slots[:,2]);n=len(slots)
    assert x.shape==(318,n) and (x>=slots[:,6]).all() and (x<slots[:,7]).all() and (np.diff(x[:,idx],axis=1)>0).all()
    assert v['points']['ZB']==slots[:,2].tolist() and v['points']['ZD']==slots[:,3].tolist()
    for r,o,p in zip(slots.tolist(),v['info'],v['points']['P'],strict=True):
        i,j,b,d,idx,col,lo,hi=r;assert (i,j)==(o['box'],o['j'])
        if not o['valid']:assert p==d;continue
        vals=dict(zip(range(lo,hi),o['e'],strict=True));top=sorted((a for a in vals if a!=d),key=lambda a:(-vals[a],a!=b,abs(a-d),abs(a-b),a))[0]
        runner=max(e for a,e in vals.items() if a!=top);assert top==o['top']
        expected=top if o['v_d']<1.5 and vals[top]>=2.5 and vals[top]-runner>=1 else d
        assert p==expected
    moved=sum(slots[:,3]!=v['points']['P']);assert len(v['random'])==300 and all(a['moved']==moved for a in v['random'].values())

def batch(jobs,replay=False):
    results={};env={key:os.environ[key] for key in ['PYTHONPATH','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']}
    with sp.Popen([sys.executable,'-P','-B',str(P('blind.py').absolute())],stdin=sp.PIPE,stdout=sp.PIPE,env=env,cwd=run/'empty') as child:
        for ordinal,name in jobs:
            data=(blind/(name+'.npz')).read_bytes();assert sha(data)==manifest[name]
            with np.load(io.BytesIO(data),allow_pickle=False) as x:
                slots=x['slots']
                if replay:
                    dest=io.BytesIO();np.savez(dest,**{k:(slots[::-1] if k=='slots' else x[k]) for k in x.files[::-1]});data=dest.getvalue()
            child.stdin.write(struct.pack('>QQ',ordinal,len(data))+data);child.stdin.flush()
            line=child.stdout.readline();assert line,'blind subprocess failed';v=json.loads(line);valid(slots,v,arms)
            path=run/'pred'/(name+'.json.gz')
            if replay:
                left=json.loads(gzip.decompress(path.read_bytes()))
                assert all(left[k]==v[k] for k in ['info','points','random','half_groups'])
            else:
                with path.open('xb') as f:f.write(gzip.compress(line,compresslevel=3,mtime=0))
                path.chmod(0o400)
            results[name]=digest(path)
        child.stdin.close();assert child.wait()==0
    return results

def parallel(n,replay):
    order=list(enumerate(sorted(manifest)));order=order[::-1] if replay else order
    with ThreadPoolExecutor(n) as ex:
        jobs=[ex.submit(batch,order[i::n],replay) for i in range(n)]
        return {k:h for job in jobs for k,h in job.result().items()}
if __name__=='__main__':
    run=P(sys.argv[1]);impl=sys.argv[2];assert len(impl)==40 and not P('opened.json').exists()
    run.mkdir();(run/'empty').mkdir();(run/'pred').mkdir();data=P('data');blind=data/'blind';inventory=data/'inventory.json'
    assert digest(inventory)==sys.argv[3];inv=load(inventory);assert digest(data/'inputs.json')==inv['inputs'];manifest=load(data/'inputs.json');assert len(manifest)==350
    cfg=load('config.json');arms=set(cfg['arms'])|{f'{a}:{r}' for a in cfg['random'] for r in range(100)};assert len(arms)==318
    code={n:digest(n) for n in ['geometry.py','export_blind.py','blind.py','selector.py','config.json','seal.py']}
    freeze=put(run/'freeze.json',dict(commit=impl,inputs=digest(inventory),code=code,time=time.time(),files=350,arms=318))
    start=time.time();pred=parallel(4,False);end=time.time();assert pred.keys()==manifest.keys();print('PRED',len(pred),end-start)
    replay=parallel(2,True);assert pred==replay and all(digest(n)==h for n,h in code.items())
    assert not (run/'opened.json').exists() and not P('opened.json').exists()
    (run/'pred').chmod(0o500)
    print('SEALED',put(run/'pred_seal.json',dict(files=pred,freeze=freeze,start=start,end=end,time=time.time(),replayed=len(replay))))
