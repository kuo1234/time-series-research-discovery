"""Additional post-opening LOCAL get_metrics audit, separate from the frozen queues."""
from pathlib import Path as P
import sys
import time
import numpy as np
import rankwork as rw
from ranktables import save
from finish13 import PIN

FULL = '9e54a4248cc24caeace8edaaf5c9f5ebaaabb6c5e89ceb1ef3a4ff206deb46fe'
OUT = P('local_full')


def compare(v,q,native):
    assert abs(v['VUS-PR']-native)<=1e-9 and abs(v['VUS-PR']-q['fast250'])<=1e-9
    assert abs(v['AP']-q['AP'])<=1e-9 and abs(v['AUC-PR']-q['AP'])<=1e-9
    assert abs(v['Standard-F1']-q['standard'])<=1e-9


def work(rows,i):
    import cache
    rw.check(P(cache.__file__),rw.CACHE)
    rw.check(P(cache.basic_metrics.__file__),rw.UPSTREAM)
    assert 0<=i<6
    store = cache.Store('native')
    fn = rw.evaluator(cache)
    OUT.mkdir(mode=0o700,exist_ok=True)
    for k in sorted(rows,key=lambda k:-rows[k]['n'])[i::6]:
        f = OUT/(k+'.json')
        if f.exists():
            continue
        t = time.monotonic()
        r = rows[k]
        lab = rw.array(rw.VP/'private/REAL/labels'/(r['key']+'.npz'),r['truth'])
        with np.load(rw.check(rw.CPU/'pred'/f'{k}.npz',r['pred']),allow_pickle=False) as z:
            v,state,_ = store.score(z['LOCAL'],lab['y'].astype(int),int(lab['w']),PIN,native=fn)
        assert state in ('HIT','MISS')
        tmp = f.with_suffix('.tmp')
        rw.write(tmp,dict(k=k,pin=PIN,arm='LOCAL',value=v,state=state,seconds=time.monotonic()-t))
        tmp.rename(f)
    store.close()


def report(rows):
    quick = rw.get(P('report_full_private.json'),FULL)['files']['quick']
    files,values,errors = {},[],[]
    hits = seconds = 0
    for k in rows:
        f = OUT/(k+'.json')
        b = P('vus')/f'{k}_LOCAL.json'
        files[k] = dict(full=rw.sha(f),vus=rw.sha(b))
        r = rw.get(f,files[k]['full'])
        raw = rw.get(b,files[k]['vus'])
        assert r['pin']==raw['pin']==PIN and r['k']==raw['k']==k
        assert r['arm']==raw['a']=='LOCAL' and raw['mode']=='vus'
        q = P('quick')/f'{k}_ALL.json'
        v = r['value']
        native = raw['value']['VUS-PR']
        compare(v,rw.get(q,quick[q.name])['value']['LOCAL'],native)
        errors.append(abs(v['VUS-PR']-native))
        values.append(v)
        hits += int(r['state']=='HIT')
        seconds += r['seconds']
    assert len(files)==350
    h = rw.write(P('local_private.json'),dict(files=files,pin=PIN,code=rw.sha(P(__file__)),prior=FULL))
    dest = P('local_metrics.csv')
    save(dest,[dict(panel='U350',arm='LOCAL',reference='NONE',policy='get_metrics',n=350,status='OK',
                    **{t:np.mean([v[t] for v in values]) for t in rw.METRICS},
                    max_check=max(v['check'] for v in values),hits=hits,seconds=seconds,max_diff=max(errors))])
    print('LOCAL',h,rw.sha(dest))
    print(dest.read_text())


if __name__=='__main__':
    rec = rw.get(P('roster.json'),PIN)
    assert rec['code']==rw.sha(P(rw.__file__))
    if sys.argv[1]=='report':
        report(rec['rows'])
    else:
        work(rec['rows'],int(sys.argv[1]))
