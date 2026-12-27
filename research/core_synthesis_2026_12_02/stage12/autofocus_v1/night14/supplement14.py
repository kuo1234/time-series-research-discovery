"""Blind supplement to the unchanged plan: span/context, interaction and prefixes."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path as P
import sys
import time
import numpy as np
from scipy.ndimage import maximum_filter1d

sys.path.insert(0,str(P(__file__).resolve().parents[1]/'night14_plan'))
from seal14 import preflight, manifest, get, io13, digest
from curves14 import old, r, weak, by_window

EXTRAS = ('P1_FILE_S','P1_BAND_CAP','LOCAL_STRONG','LOCAL_MIX')
CPU, OUT, CACHE = P('cpu'),P('extra'),P('../night11')


def supplement(x,z,m,t):
    score,_,fine = old.singleton(x)
    ink,w = x['ink'],z['W2']
    lock = (fine>=.975)&(fine==maximum_filter1d(fine,9,mode='nearest'))
    cap = min(240,max(1,len(w)//100))
    file_s,band_cap = z['LOCAL'].copy(),z['LOCAL'].copy()
    actual = different = 0
    for a,b,s,_,n in m['smooth']['bands']:
        valid = maximum_filter1d(lock[a:b].astype('u1'),2*s+1,mode='constant')==0
        ids = np.flatnonzero(valid[s:b-a-s])+a+s
        assert len(ids)==n
        actual += n
        if not n:
            continue
        if s==cap:
            file_s[ids],band_cap[ids] = z['P1_CAP'][ids],z['P1_CORE'][ids]
        else:
            different += n
            file_s[ids] = r.bi(w,s)[ids]
            band_cap[ids] = r.bi(w[a:b],cap)[ids-a]
    assert actual==m['smooth']['core']
    extra = dict(P1_FILE_S=file_s,P1_BAND_CAP=band_cap,
                 LOCAL_STRONG=z['LOCAL']+(z['C_JOINT']-z['C_LONG']),
                 LOCAL_MIX=z['LOCAL']+(z['J14']-z['P1_CORE']))
    assert all(v.shape==w.shape and np.isfinite(v).all() for v in extra.values())
    u,_ = weak(ink)
    d = m['short']
    methods = ('S','U','mix','ink','fine')
    n = min(len(d['outside'][a]) for a in methods)
    matched = {a:d['outside'][a][:n] for a in methods}
    prefix = {'1':{},'3':{}}
    controls = {}
    for kind,g in m['windows'].items():
        for count,rows in prefix.items():
            starts = g['starts'][:int(count)]
            arms = {f'{name}_g{gap}_r{res}':by_window(v,starts,gap,res)
                    for name,v in [('S',score),('U',u),('ink',ink)]
                    for gap in (2,3) for res in (0,2,5)}
            arms['old_ink3'] = g['arms']['old_ink3'][:5*len(starts)]
            rows[kind] = dict(starts=starts,arms=arms)
        controls[kind] = dict(even=[l+j for l in g['starts'] for j in (6,18,30,42,54)],
                              shift=by_window(np.roll(ink,len(ink)//2),g['starts'],3,0))
    return extra,dict(prefix=prefix,matched=matched,grid_controls=controls,diff_span=different,
                      calibrated=[p for p in d['dynamic'] if u[p]>t])


def task(job):
    k,h,f,t,prev = job
    x = io13.load(CACHE/'blind'/f'{k}.npz',h)
    m = get(CPU/'meta'/f'{k}.json',f['meta'])
    with np.load(io13.check(CPU/'pred'/f'{k}.npz',f['sha']),allow_pickle=False) as z:
        ext,meta = supplement(x,z,m,t)
    p,q = OUT/f'{k}.npz',OUT/f'{k}.json'
    if prev:
        assert meta==get(q,prev['meta'])
        with np.load(io13.check(p,prev['sha']),allow_pickle=False) as prior:
            assert tuple(prior.files)==EXTRAS
            for a,v in ext.items():
                assert v.dtype==prior[a].dtype and v.tobytes()==prior[a].tobytes()
        return k,prev
    with p.open('xb') as stream:
        np.savez(stream,**ext)
    p.chmod(0o400)
    return k,dict(sha=digest(p),meta=io13.write(q,meta))


def main(pin,cal):
    assert __debug__
    m = manifest(CACHE)
    files = preflight(CPU,pin)
    assert files.keys()==m.keys()
    rec = get(P('normal/result.json'),cal)
    cuts = get(P('normal/cut.json'),rec['cut'])
    assert get(P('normal/freeze.json'),cuts['frozen'])['code']==digest('calibrate14.py')
    t = cuts['cuts']['0.95']
    OUT.mkdir(mode=0o700)
    cfg = dict(cpu=pin,calibration=cal,t=t,code=digest(__file__),arms=EXTRAS,at=time.time())
    frozen = io13.write(OUT/'freeze.json',cfg)
    print('EXTRA_FREEZE',frozen)
    keys = sorted(m)
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = dict(pool.map(task,((k,m[k],files[k],t,None) for k in keys)))
        assert list(rows)==keys
        check = dict(pool.map(task,((k,m[k],files[k],t,rows[k]) for k in reversed(keys))))
        assert check==rows and list(check)==keys[::-1]
    assert digest(__file__)==cfg['code']
    gpu = {k:get(CPU/'meta'/f'{k}.json',f['meta'])['gpu'] for k,f in files.items()}
    targets = io13.write(OUT/'targets.json',dict(cpu=pin,at=time.time(),targets=gpu))
    print('TARGETS',targets)
    print('EXTRA',io13.write(OUT/'sealed.json',dict(at=time.time(),freeze=frozen,
                           targets=targets,files=rows,replayed=len(check))))


if __name__=='__main__':
    main(*sys.argv[1:])
