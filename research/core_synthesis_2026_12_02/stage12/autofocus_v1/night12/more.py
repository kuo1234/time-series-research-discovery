"""Post-hoc add-only review and multi-mark decisions. No labels or file metadata."""
import time
import numpy as np
from seal12 import N,MANIFEST,signature,get,file,put,array
from shared import strength

SEAL = 'd9a331ae0ffb57421a810a2a3fbbad2cba5b91e60fe2ea317e0533b91745dfef'
SUMMARY = '28bdde9f77a1ab85f8a2dc325cf077b113d2134f5e8df37b0d541153003d95e8'


def marks(v):
    out = []
    for p in np.argsort(-v,kind='stable'):
        if all(abs(p-q)>=3 for q in out):
            out.append(int(p))
            if len(out)==10:
                return out
    raise ValueError('short window')


def supplement(x,arms):
    keep = arms['m2'][:5]
    limit = min(10,len(arms['m2']))
    sharp = (x['ink']>0) & (x['ink']>=np.quantile(x['ink'],.95))
    for k in ('fine','local'):
        sharp &= x[k]>=np.quantile(x[k],.90)
    score = .325*(strength(x['fine'])+strength(x['local'])) + .35*strength(x['ink'])*(x['ink']>0)
    local = np.lib.stride_tricks.sliding_window_view(np.pad(score,4,constant_values=-np.inf),9)
    sharp &= (local.argmax(1)==4) & (score>=2)
    out = {}
    for a in ('group','context','strict'):
        windows = keep.copy()
        for l,p in arms['group' if a=='strict' else a]:
            if len(windows)==limit:
                break
            if any(abs(l-i)<61 for i,_ in keep):
                continue
            if a=='strict' and sharp[l:l+61].sum()<3:
                continue
            windows.append([l,p])
        out[a] = windows
    return out


def predict(x,arms):
    pts = {}
    for a in ('group','context','m2','single'):
        pts[a] = [marks(x['ink'][l:l+61]) for l,p in arms[a][:5]]
    return dict(arms=supplement(x,arms),marks=pts)


def main():
    m = get(N/'manifest.json',MANIFEST)['files']
    s = get('sealed.json',SEAL)
    assert get('freeze.json',s['freeze'])['code']==signature()
    sig = {p:file(p) for p in ('more.py','SECOND.md')}
    out = {}
    for replay in (False,True):
        for k in sorted(m,reverse=replay):
            z = array(N/'blind'/f'{k}.npz',m[k])
            r = predict({a:z[a] for a in ('ink','local','fine')},s['files'][k]['arms'])
            if replay:
                assert r == out[k]
            else:
                out[k] = r
    assert len(out)==396 and all(file(p)==h for p,h in sig.items())
    print('SEALED',put('more_seal.json',dict(files=out,parent=SEAL,prior=SUMMARY,code=sig,at=time.time())))


if __name__ == '__main__':
    main()
