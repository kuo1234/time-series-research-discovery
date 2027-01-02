"""Score host only. The argument to open_run is the published commitment SHA."""
from collections import Counter
from pathlib import Path as P
import sys
import time
import numpy as np
from record14 import verify, CPU, CACHE, OUT, get, io13, digest, manifest
from curves14 import RANK, r, threshold

VP = P('../vit_parallel2')
OLD = P('../night13')
PRIOR = '00fd26fc9c44d6a792e6fc7f67aa70d6e40675b06021d886b925f38fd9f1e486'
HISTORY = '73f7a652da2c125dc9e7e8646859ce87864231cb697fefeb39d2e7ca352c8998'
EXPECTED = dict(points=18160361,boxes=1902,alarms=1908840,normal=1488905,empty=960,
                total=16308,short=13640,single=11536,long=2668,covered_short=1907,
                covered_single=1312,covered_long=1101,centers=5551,d0_short=449,
                d0_single=72,d0_long=619,windows_checked=350)


def baseline(y,boxes,d0):
    ids = np.cumsum(np.diff(y.astype(int),prepend=0)>0)*y
    sizes = np.bincount(ids)
    mask = np.zeros_like(y)
    for a,b in boxes:
        mask[a:b] = True
    assert mask[d0].all() and len(d0)==len(set(d0))
    out = dict(points=len(y),boxes=len(boxes),alarms=int(mask.sum()),normal=int((mask&~y).sum()),
               empty=sum(not y[a:b].any() for a,b in boxes),total=len(sizes)-1,centers=len(d0))
    for name,values in [('',sizes[1:]),('covered_',sizes[list(set(ids[mask])-{0})]),
                        ('d0_',sizes[list(set(ids[d0])-{0})])]:
        for key,hit in [('single',values==1),('short',values<=60),('long',values>60)]:
            out[name+key] = int(hit.sum())
    return out


def validate_alias(a,b):
    assert set(a)==set(b)
    for k,x in a.items():
        z = b[k]
        assert x.dtype==z.dtype and x.shape==z.shape and x.tobytes()==z.tobytes()


def array(path,h):
    with np.load(io13.check(path,h),allow_pickle=False) as f:
        return dict(f)


def blind(book,k):
    return io13.load(CACHE/'blind'/f'{k}.npz',book['rows'][k]['blind'])


def extra(book,k):
    return get(OUT/f'{k}.json',book['rows'][k]['extra']['meta'])


def curves(book,k):
    z = array(CPU/'pred'/f'{k}.npz',book['rows'][k]['cpu']['sha'])
    assert tuple(z)==RANK
    return z


def supplement(book,k):
    return array(OUT/f'{k}.npz',book['rows'][k]['extra']['sha'])


def load(pin):
    book = get(P('book.json'),pin)
    assert book['code']==digest(__file__) and book['counts']==EXPECTED
    assert len(book['rows'])==366 and len({v['source'] for v in book['rows'].values() if not v['clean']})==23
    io13.check(P('opened.json'),book['opening'])
    return book


def cases(book):
    import score14
    rows = book['rows']
    seen = set()
    for k,prior,y in score14.score12.labels(book['meta']):
        rec = rows[k]
        assert k not in seen and prior['clean']==rec['clean'] and y.shape==(rec['n'],)
        seen.add(k)
        meta = get(CPU/'meta'/f'{k}.json',rec['cpu']['meta'])
        yield k,prior,y.astype(bool),meta,rec['d0'],rec['quota']
    assert seen==rows.keys()


def open_run(public):
    import score14, marks13
    from batch14 import LINKS
    rec = get(P('commitment/seal_public.json'),public)
    assert rec['record_code']==digest(P('record14.py'))
    cfg,seal,xcfg,more,tg,batch = verify(*(rec[k] for k in ('cpu','extra','roster','batch')))
    assert rec['targets']==more['targets'] and rec['at']<time.time()
    sig = digest(__file__)
    op = io13.write(P('opened.json'),dict(at=time.time(),public=public,code=sig,
              adapters={m.__name__:digest(m.__file__) for m in (score14,score14.score12,marks13)}))
    print('OPENED',op)
    files = seal['files']
    links = get(CACHE/'links.json',LINKS)
    origin = get(P('../night10u/links.json'),score14.ORIGIN)
    real = score14.compatible(CPU,files,links,origin)
    assert real==set(get(P('roster.json'),rec['roster'])) and links.keys()==files.keys()
    m = manifest(CACHE)
    pilot = {j:k for k,(folder,j) in links.items() if folder=='night10'}
    rows = {k:dict(blind=m[k],cpu=f,extra=more['files'][k]) for k,f in files.items()}
    allrows = dict(rows=rows)
    aliases = set()
    for k in real:
        j = origin[links[k][1]]['pilot']
        if j:
            h = pilot[j]
            assert h not in aliases and extra(allrows,k)==extra(allrows,h)
            aliases.add(h)
            for fn in (blind,curves,supplement):
                validate_alias(fn(allrows,k),fn(allrows,h))
    assert len(aliases)==30
    history = get(OLD/'roster.json',PRIOR)['rows']
    assert real==history.keys()
    pred = get(VP/'out/REAL_pred.json','a0d75e2940354e9b711d78ea2828ac7b6742214e289f6afa9bd6046824aa6519')['files']
    truth = get(VP/'out/REAL_opened.json',score14.TRUTH)['truth']
    selected,counts = {},Counter()
    meta_hash = {k:f['meta'] for k,f in files.items()}
    for k,p,y in score14.score12.labels(meta_hash):
        assert k not in selected and bool(p['clean'])==(k not in real)
        y = y.astype(bool)
        z = curves(allrows,k)
        meta = get(CPU/'meta'/f'{k}.json',meta_hash[k])
        assert y.shape==z['M2'].shape==(meta['short']['n'],)
        b = r.bi(z['M2'],max(1,len(y)//100))
        assert r.runs(b>threshold(b)).tolist()==meta['boxes']
        row = dict(rows[k],n=len(y),clean=bool(p['clean']),source=p.get('source'),d0=[],quota={})
        if k in real:
            old = history[k]
            parent = origin[links[k][1]]
            key,d0 = parent['key'],parent['D']
            assert key==old['key'] and truth[key]==old['truth'] and row['source']==old['source']
            assert old['blind']==m[k] and old['n']==len(y) and bool(p['pilot'])==old['pilot']
            assert p['outside']==old['outside']
            with np.load(io13.check(OLD/'cpu/pred'/f'{k}.npz',old['pred']),allow_pickle=False) as past:
                for a in score14.RANK[:9]:
                    assert z[a].tobytes()==past[a].tobytes()
            windows,status = marks13.old_windows(key,blind(allrows,k),d0,pred)
            assert status=='ok' and len(windows)==len(d0)
            counts.update(baseline(y,meta['boxes'],d0))
            counts['windows_checked'] += 1
            row.update(d0=d0,windows=windows,key=key,truth=truth[key],
                       quota={a:v[k] for a,v in batch['counts'].items()},
                       **{t:old[t] for t in ('outside','pilot','group','singles')})
        selected[k] = row
    assert set(selected)==set(files)-aliases and len(selected)==366 and counts==EXPECTED,counts
    assert len({selected[k]['source'] for k in real})==23 and digest(__file__)==sig
    print('BOOK',io13.write(P('book.json'),dict(opening=op,code=sig,rows=selected,meta=meta_hash,
                      counts=counts,duplicates=len(aliases),at=time.time())))
    print(dict(counts))


if __name__=='__main__':
    open_run(sys.argv[1])
