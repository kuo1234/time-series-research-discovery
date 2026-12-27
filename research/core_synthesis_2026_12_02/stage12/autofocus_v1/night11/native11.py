"""Independent upstream VUS-PR for the two predeclared arms, resumable per file."""
import sys
import time
import json
from pathlib import Path as P
import numpy as np
from open11 import opened, read_one, file, put, get
import cache

UPSTREAM = '1fcddedf5ada1d5221f39ee568c7fddb9e7181bd7e1c19636c2cbecf40c97707'
assert file(cache.basic_metrics.__file__) == UPSTREAM
ARMS = ('N2','U2')


def run(pin, shard, workers):
    rows,_,_ = opened(pin)
    root = P('native')
    root.mkdir(exist_ok=True)
    keys = sorted(rows,key=lambda k: -(P('pred')/f'{k}.npz').stat().st_size)
    # Split each pair across workers, balance by descending curve size.
    tasks = [(k,a) for k in keys for a in ARMS]
    for k,a in tasks[int(shard)::int(workers)]:
        target = root/f'{k}_{a}.json'
        if target.exists():
            continue
        y,w,z = read_one(k,rows[k])
        x = z[a]
        norm = (x-x.min())/np.ptp(x) if np.ptp(x) else np.zeros_like(x)
        t = time.monotonic()
        vus = float(cache.basic_metrics.generate_curve(y,norm,w,'opt',250)[-1])
        out = dict(arm=a,k=k,opening=pin,code=file(__file__),vus=vus,seconds=time.monotonic()-t)
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps(out,allow_nan=False))
        tmp.rename(target)
    print('DONE',shard)


def verify(receipt):
    r = get('receipt.json',receipt)
    q = get('rows.json',r['rows'])
    rows,_,_ = opened(r['opening'])
    out,hashes = {},{}
    for a in ARMS:
        vals,err = [],[]
        for k in rows:
            p = P('native')/f'{k}_{a}.json'
            hashes[p.name] = file(p)
            v = get(p,hashes[p.name])
            assert (v['k'],v['arm'],v['opening'],v['code']) == (k,a,r['opening'],file(__file__))
            vals.append(v['vus'])
            err.append(abs(v['vus']-q[k]['rank'][a]['fast250']))
        assert len(vals) == 350 and max(err) <= 1e-9
        out[a] = dict(files=len(vals),vus=float(np.mean(vals)),max_error=max(err))
    print(out,put('native.json',dict(arms=out,code=file(__file__),upstream=UPSTREAM,
                                     receipt=put('native_receipt.json',hashes))))


if __name__ == '__main__':
    {'run':run,'verify':verify}[sys.argv[1]](*sys.argv[2:])
