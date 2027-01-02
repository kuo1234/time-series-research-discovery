"""Private native queue. One globally budgeted CPU slot per process, no nested pool."""
import os
from pathlib import Path as P
import sys
import time
import numpy as np
from opening14 import load, PRIOR, HISTORY, OLD, VP, CPU, OUT, get, digest, io13, array
from curves14 import RANK, BASE
from supplement14 import EXTRAS

ARMS = RANK+EXTRAS
FULL = ('P1_CORE','J14','C_SHORT','M2','W2','R7','LOCAL','C_JOINT','PERM')
VERSUS = ('P1_RANDOM','P1_CAP','P1_ALL','P1_TAPER','J_STRONG','J_WEAK','J_SHIFT')
OUTPUT = P('native')


def tasks(rows):
    keys = sorted((k for k,r in rows.items() if not r['clean']),key=lambda k:-rows[k]['n'])
    for group in (FULL,VERSUS,('C_LONG','CAP240'),EXTRAS):
        for key in keys:
            for a in group:
                yield key,a


def normalized(x):
    s = np.ptp(x)
    return (x-x.min())/s if s else np.zeros_like(x)


def check_metrics(v,prior):
    for field in ('VUS-PR','AP','Standard-F1'):
        assert 0<=v[field]<=1
    if prior is not None:
        assert abs(v['VUS-PR']-prior)<=1e-9


def historical(k,a,old,hist):
    if a in ('M2','W2','R7'):
        return old[k]['refs'][a]
    if a in BASE:
        mode = 'full' if a in ('PERM','C_JOINT') else 'vus'
        f = OLD/mode/f'{k}_{a}.json'
        item = get(f,hist[mode][f.name])
        assert (item['pin'],item['mode'],item['k'],item['a'])==(PRIOR,mode,k,a)
        return item['value']['VUS-PR']
    return None


def evaluate(x,y,w,pin,a,prior,store,fn,cache):
    from judge13 import native
    if a in FULL:
        v,state,_ = store.score(x,y,w,pin,native=fn)
        assert state in ('MISS','HIT')
    else:
        # Retain signed identical-curve controls. Use the native namespace for
        # any other exact repeats; never put partial results in that namespace.
        key = cache.key_for(store.ns,cache.truth(y,w),w,len(x),cache.digest(cache.as_curve(x)))
        match = store.get(key)
        if match:
            v,state = match[0],'HIT'
        else:
            vus = prior if prior is not None else native(y,x,w,cache.basic_metrics.generate_curve)
            z = normalized(x)
            v = {'VUS-PR':vus,'AP':float(cache.average_precision_score(y,z)),
                 'Standard-F1':float(cache.basic_metrics.basic_metricor().metric_PointF1(y,z,preds=None))}
            state = 'HISTORY' if prior is not None else 'NATIVE'
    check_metrics(v,prior)
    return v,state


def run(pin):
    import fcntl
    import score14, rankwork, cache
    book = load(pin)
    io13.check(P(cache.__file__),rankwork.CACHE)
    io13.check(P(cache.basic_metrics.__file__),score14.UPSTREAM)
    fn = rankwork.evaluator(cache)
    old = get(OLD/'roster.json',PRIOR)['rows']
    hist = get(OLD/'report_complete_private.json',HISTORY)['files']
    store = cache.Store('native')
    sig = digest(__file__)
    OUTPUT.mkdir(mode=0o700,exist_ok=True)
    count,last = 0,None
    for k,a in tasks(book['rows']):
        out = OUTPUT/f'{k}_{a}.json'
        if out.exists():
            continue
        with out.with_suffix('.lock').open('a') as guard:
            try:
                fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if out.exists():
                continue
            start = time.monotonic()
            row = book['rows'][k]
            if last!=k:
                lab = array(VP/'private/REAL/labels'/f"{row['key']}.npz",row['truth'])
                y,w = lab['y'].astype(int),int(lab['w'])
                assert w==lab['w'] and w>0 and np.array_equal(y,lab['y'])
                last = k
            path,h = ((OUT/f'{k}.npz',row['extra']['sha']) if a in EXTRAS else
                      (CPU/'pred'/f'{k}.npz',row['cpu']['sha']))
            with np.load(io13.check(path,h),allow_pickle=False) as z:
                x = z[a]
            assert x.shape==y.shape and x.dtype==np.float64
            prior = historical(k,a,old,hist)
            val,state = evaluate(x,y,w,pin,a,prior,store,fn,cache)
            tmp = out.with_suffix(f'.{os.getpid()}.tmp')
            io13.write(tmp,dict(pin=pin,key=k,arm=a,code=sig,curve=cache.digest(x),value=val,
                       seconds=time.monotonic()-start,state=state,prior=prior))
            os.link(tmp,out)
            tmp.unlink()
            count += 1
            if count==1 or count%100==0:
                print('NATIVE',count,a)
    store.close()
    assert sig==digest(__file__)
    print('DONE',count)


if __name__=='__main__':
    run(sys.argv[1])
