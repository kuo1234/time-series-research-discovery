"""Isolated score side: only an externally pinned complete CPU seal permits opening."""
from pathlib import Path as P
from collections import Counter
import ast
import gzip
import json
import os
import sys
import time
import numpy as np

ROOT = P(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/p) for p in ('night13_plan','night09','scorecache02')]
from score13 import preflight, ORIGIN, TRUTH, UPSTREAM, get, check, sha, write
from rank13 import runs
from judge13 import native
from base import array

if not __debug__:
    raise RuntimeError('assertions required')
CPU = P('cpu')
VP = P('../vit_parallel2')
N = P('../night11')
U = P('../night10u')
BASE = ('M2','W2','R7','N2','U2')
MAIN = ('C_JOINT','PERM')
FULL = MAIN+BASE[2:]
REST = tuple('CAP240 FILE90 LOCAL NO_LOCK SHIFT PLACEBO SHUFFLE C_LONG C_SHORT S_ONLY C_SHIFT C_CLIP C_INK C_FONLY C_IONLY'.split())
ARMS = BASE+MAIN+REST
CACHE = 'f0c31b4201bb88f11f2fb66aa0b1d9eaf83ed770b7a0210aec60ba3a13338ca6'


def category(lengths):
    n = sum(int(v>60) for v in lengths)
    if not n:
        return 'short'
    if n<len(lengths):
        return 'mixed'
    return 'long6' if n>=6 else 'long1_5'


def check_band(w,z,bands,lock):
    other = np.ones(len(w),bool)
    for i,j in bands:
        other[i:j] = False
        if np.sort(w[i:j]).tobytes()!=np.sort(z[i:j]).tobytes():
            raise ValueError('band histogram')
    other |= lock
    if w[other].tobytes()!=z[other].tobytes():
        raise ValueError('outside band or locked')


def exchange(y,w,z,b):
    ids = np.cumsum(np.diff(y.astype(int),prepend=0)>0)*y
    ranks = []
    for v in (w,z):
        r = np.empty(len(y),int)
        r[np.argsort(-v,kind='stable')] = np.arange(len(y))
        ranks.append(r)
    result = {}
    for name,k in [('1',(len(y)+99)//100),('5',(len(y)+19)//20),('10',(len(y)+9)//10),('B',b)]:
        a,c = [r<k for r in ranks]
        enter,leave = c&~a,a&~c
        old,new = set(ids[a])-{0},set(ids[c])-{0}
        assert enter.sum()==leave.sum()
        result[name] = dict(k=int(k),enter=int(enter.sum()),in_true=int(y[enter].sum()),
                            out_true=int(y[leave].sum()),normal=int(k-y[c].sum()),
                            gain=len(new-old),lost=len(old-new))
    return result


def queue(rows,mode):
    keys = sorted(rows,key=lambda k:-rows[k]['n'])
    if mode=='quick':
        return [(k,'ALL') for k in keys]
    groups = {'full':(MAIN,BASE[2:]),'vus':(REST,), 'primary':(MAIN,)}[mode]
    return [(k,a) for g in groups for k in keys for a in g]


def prepare(pin):
    files,m = preflight(CPU,pin)
    sig = sha(P(__file__))
    opened = write(P('rank_open.json'),dict(at=time.time(),seal=pin,code=sig,arms=ARMS))
    links = get(N/'links.json',m['links'])
    origin = get(U/'links.json',ORIGIN)
    truth = get(VP/'out/REAL_opened.json',TRUTH)['truth']
    prior = get(N/'rows.json','75857ad5c82d41294351029d3fe0da5389d873bb52c406f730285638433bf886')
    old = get(N/'sealed.json','6514c297d2b3641762db2d4a01880eef6e54a9fee7224acc1e31300eb7509086')['files']
    pilot = {j:k for k,(f,j) in links.items() if f=='night10'}
    real = {j:k for k,(f,j) in links.items() if f=='night10u'}
    assert len(pilot)==46 and origin.keys()==real.keys() and len(real)==350
    table = get(VP/'out/REAL_rank.json','b9363c0efdf7db2fd46358ff9d97e63dbd69322424130479811625392d019c13')
    reports = {}
    for i,h in enumerate(table['shards']):
        d = VP/'private/REAL/jobs'/str(i)/'rank'
        r = get(d/'receipt.json',h)
        assert r['status']=='DONE' and not r['errors']
        for k,f in r['files'].items():
            assert k not in reports
            reports[k] = (d/k/'result.json.gz',f)
    prev = get(N/'native_receipt.json','3cd727a1c202dc1c2626c4f92115f09bdb28e61dd5bae1a5b259aa79d4115d18')
    r7 = get(U/'replay_R7/receipt.json','a7882885954a2e510887157d31cfc1cd9b68c1c8f8e38a112e9a2200dca4d11f')
    rows = {}
    duplicates = 0
    for j,k in real.items():
        v = origin[j]
        key = v['key']
        if v['pilot']:
            h = pilot[v['pilot']]
            assert files[h]['meta']==files[k]['meta']
            with np.load(CPU/'pred'/f'{h}.npz') as a,np.load(CPU/'pred'/f'{k}.npz') as b:
                assert set(a.files)==set(b.files)==set(ARMS)
                assert all(a[t].tobytes()==b[t].tobytes() for t in ARMS)
            duplicates += 1
        lab = array(VP/'private/REAL/labels'/f'{key}.npz',truth[key])
        y = lab['y'].astype(int)
        assert np.array_equal(lab['y'],y) and np.isin(y,[0,1]).all() and 0<y.sum()<len(y)
        lengths = np.diff(runs(y>0),axis=1).ravel()
        path,digest = reports[key]
        history = json.loads(gzip.decompress(check(path,digest).read_bytes()))['tables']['files']
        baselines = {}
        with np.load(CPU/'pred'/f'{k}.npz') as z,np.load(check(N/'pred'/f'{k}.npz',old[k]['sha'])) as before:
            assert set(z.files)==set(ARMS) and all(np.array_equal(z[t],before['R1' if t=='W2' else t]) for t in BASE)
            for t in ('M2','W2','N0'):
                [r] = [a for a in history if a['arm']==('W2_L4' if t=='W2' else t) and a['smooth']=='NONE']
                assert r['status']=='OK' and r['w']==lab['w'] and r['T']==len(y)
                if t!='N0':
                    import hashlib
                    assert hashlib.sha256(z[t].astype('<f8')).hexdigest()==r['hash']
                baselines[t] = {a:r[a] for a in METRICS}
        refs = {t:b['VUS-PR'] for t,b in baselines.items()}
        refs['R7'] = get(U/'replay_R7'/f'{j}.json',r7['files'][j])['vus']
        for t in ('N2','U2'):
            name = f'{k}_{t}.json'
            refs[t] = get(N/'native'/name,prev[name])['vus']
        p = prior[k]
        rows[k] = dict(key=key,truth=truth[key],pred=files[k]['sha'],blind=m['files'][k],
                       diag=files[k]['meta']['diag'],source=p['source'],outside=p['outside'],
                       pilot=bool(p['pilot']),n=len(y),group=category(lengths),singles=int((lengths==1).sum()),
                       historical=baselines,refs=refs)
    assert duplicates==30 and sum(r['n'] for r in rows.values())==18160361
    assert len({r['source'] for r in rows.values()})==23 and sig==sha(P(__file__))
    print('READY',write(P('roster.json'),dict(opened=opened,code=sig,rows=rows)))


METRICS = 'AP AUC-PR AUC-ROC VUS-PR VUS-ROC Standard-F1 PA-F1 Event-based-F1 R-based-F1 Affiliation-F full check'.split()


def evaluator(cache):
    # Same isolated import as SCORECACHE02: avoid invoking the VP4 scheduler.
    path = check(P('../vit_parallel4/post/native4.py'),cache.NATIVE).resolve()
    node, = [n for n in ast.parse(path.read_bytes()).body if isinstance(n,ast.FunctionDef) and n.name=='evaluate']
    env = dict(time=time,np=np,fastvus=cache.fastvus,average_precision_score=cache.average_precision_score,
               get_metrics=cache.metrics.get_metrics)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
    return env['evaluate']


def quick(z,y,w,store,pin,r,cache):
    out = {}
    for a in ARMS:
        x = z[a]
        v,status,_ = store.score(x,y,w,pin)
        assert status in ('HIT','MISS')
        norm = (x-x.min())/np.ptp(x) if np.ptp(x) else np.zeros_like(x)
        f1 = float(cache.basic_metrics.basic_metricor().metric_PointF1(y,norm,preds=None))
        if a in BASE:
            assert abs(v['fast250']-r['refs'][a])<=1e-9
        out[a] = dict(**v,state=status,standard=f1,changed=int(np.count_nonzero(x!=z['W2'])))
    return out


def work(pin,mode):
    import fcntl
    import cache
    check(P(cache.__file__),CACHE)
    check(P(cache.basic_metrics.__file__),UPSTREAM)
    rec = get(P('roster.json'),pin)
    assert rec['code']==sha(P(__file__))
    rows = rec['rows']
    d = P(mode)
    d.mkdir(exist_ok=True)
    store = cache.Store('native' if mode=='full' else 'quick')
    fn = evaluator(cache) if mode=='full' else None
    done = 0
    for k,a in queue(rows,mode):
        target = d/f'{k}_{a}.json'
        if target.exists():
            continue
        with (d/f'{k}_{a}.lock').open('a') as guard:
            try:
                fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if target.exists():
                continue
            start = time.monotonic()
            r = rows[k]
            lab = array(VP/'private/REAL/labels'/(r['key']+'.npz'),r['truth'])
            y,w = lab['y'].astype(int),int(lab['w'])
            assert lab['w']==w and w>0
            with np.load(check(CPU/'pred'/f'{k}.npz',r['pred']),allow_pickle=False) as z:
                if mode=='quick':
                    val = quick(dict(z),y,w,store,pin,r,cache)
                elif mode=='full':
                    v,status,_ = store.score(z[a],y,w,pin,native=fn)
                    val = dict(**v,state=status)
                else:
                    val = {'VUS-PR':native(y,z[a],w,cache.basic_metrics.generate_curve)}
            if a in BASE:
                assert abs(val['VUS-PR']-r['refs'][a])<=1e-9
            tmp = target.with_suffix(f'.{os.getpid()}.tmp')
            write(tmp,dict(pin=pin,k=k,a=a,mode=mode,value=val,seconds=time.monotonic()-start))
            os.link(tmp,target)
            tmp.unlink()
            done += 1
            if done==1 or done%50==0:
                print(mode,done,flush=True)
    store.close()
    print('DONE',mode,done)


if __name__=='__main__':
    if sys.argv[1]=='open':
        prepare(sys.argv[2])
    else:
        work(sys.argv[2],sys.argv[1])
