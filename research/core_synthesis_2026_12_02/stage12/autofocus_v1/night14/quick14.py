"""Independent file-level comparison for debugging. Never supplies a native score."""
from pathlib import Path as P
import sys
import time
from opening14 import load, curves, supplement, array, VP, OLD, PRIOR, HISTORY, get, digest, io13
from rank14 import ARMS, normalized, historical


def run(pin):
    import score14, rankwork, cache
    book = load(pin)
    io13.check(P(cache.__file__),rankwork.CACHE)
    io13.check(P(cache.basic_metrics.__file__),score14.UPSTREAM)
    old = get(OLD/'roster.json',PRIOR)['rows']
    hist = get(OLD/'report_complete_private.json',HISTORY)['files']
    dest = P('quick')
    dest.mkdir(mode=0o700)
    store = cache.Store('quick')
    files = {}
    for k,row in book['rows'].items():
        if row['clean']:
            continue
        start = time.monotonic()
        lab = array(VP/'private/REAL/labels'/f"{row['key']}.npz",row['truth'])
        y,w = lab['y'].astype(int),int(lab['w'])
        z = dict(curves(book,k),**supplement(book,k))
        assert tuple(z)==ARMS
        values = {}
        for a,x in z.items():
            v,state,_ = store.score(x,y,w,pin)
            prior = historical(k,a,old,hist)
            if prior is not None:
                assert abs(v['fast250']-prior)<=1e-9
            f = cache.basic_metrics.basic_metricor().metric_PointF1(y,normalized(x),preds=None)
            values[a] = dict(v,standard=float(f),state=state,curve=cache.digest(x))
        files[k] = io13.write(dest/f'{k}.json',dict(pin=pin,values=values,seconds=time.monotonic()-start))
    store.close()
    assert len(files)==350
    print('QUICK',io13.write(dest/'receipt.json',dict(pin=pin,code=digest(__file__),files=files,at=time.time())))


if __name__=='__main__':
    run(sys.argv[1])
