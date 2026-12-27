"""Bind the complete blind run to a public digest. No score or identity imports."""
import time
import sys
from pathlib import Path as P
from supplement14 import CPU, CACHE, OUT, EXTRAS, preflight, manifest, io13, digest, get
from batch14 import allocate
from curves14 import RANK


def check_batch(b,keys):
    assert len(set(keys))==len(keys) and set(keys)==set(b['rows'])
    # Construct the input in the reverse insertion order, including exact ties.
    cap = {k:b['rows'][k]['capacity'] for k in reversed(keys)}
    plans = {'fixed':{k:min(c,25) for k,c in cap.items()}}
    n = sum(plans['fixed'].values())
    assert n==b['spend']<=b['limit']==8750
    for rule,floor in [('n',0),('peaks',0),('peaks',3),('strict',3)]:
        demand = {k:b['rows'][k][rule] for k in cap}
        plans[f'{rule}_{floor}'] = allocate(cap,demand,n,floor)
    assert plans==b['counts'] and all(sum(p.values())==n for p in plans.values())


def verify(pin,supp,roster,batch):
    assert __debug__
    files = preflight(CPU,pin)
    seal = get(CPU/'sealed.json',pin)
    cfg = get(CPU/'freeze.json',seal['freeze'])
    more = get(OUT/'sealed.json',supp)
    xcfg = get(OUT/'freeze.json',more['freeze'])
    tg = get(OUT/'targets.json',more['targets'])
    assert xcfg['cpu']==tg['cpu']==pin and xcfg['code']==digest(P(__file__).with_name('supplement14.py'))
    assert tuple(xcfg['arms'])==EXTRAS and tuple(cfg['arms'])==RANK
    assert seal['at']<=xcfg['at']<=tg['at']<=more['at']<=time.time()
    assert more['replayed']==396 and files.keys()==more['files'].keys()==tg['targets'].keys()
    keys = get(P('roster.json'),roster)
    b = get(P('batch.json'),batch)
    assert b['cpu']==pin and b['roster']==roster and len(keys)==350 and set(keys)<=files.keys()
    check_batch(b,keys)
    m = manifest(CACHE)
    assert files.keys()==m.keys()
    for k,f in files.items():
        io13.check(CACHE/'blind'/f'{k}.npz',m[k])
        for ext,field in (('npz','sha'),('json','meta')):
            io13.check(OUT/f'{k}.{ext}',more['files'][k][field])
        meta = get(CPU/'meta'/f'{k}.json',f['meta'])
        assert tg['targets'][k]==meta['gpu']
        if k in b['rows']:
            d = meta['short']
            assert b['rows'][k]==dict(capacity=len(d['batch_prefix']),n=d['n'],
                                      peaks=d['supply'],strict=d['dynamic_n'])
    return cfg,seal,xcfg,more,tg,b


def record(pin,supp,roster,batch):
    cfg,seal,xcfg,more,tg,b = verify(pin,supp,roster,batch)
    dest = P('commitment')
    dest.mkdir(mode=0o700)
    cal = get(P('normal/result.json'),xcfg['calibration'])
    cuts = get(P('normal/cut.json'),cal['cut'])
    frozen = get(P('normal/freeze.json'),cuts['frozen'])
    assert frozen['at']<=cuts['at']<=cal['at']<=xcfg['at']
    assert xcfg['t']==cuts['cuts']['0.95']
    fh = io13.write(dest/'freeze_public.json',dict(cpu=cfg,supplement=xcfg,calibration=frozen,
                    cuts=cuts,validation=cal,freeze=seal['freeze'],extra_freeze=more['freeze']))
    rec = dict(freeze_public=fh,cpu=pin,extra=supp,roster=roster,batch=batch,targets=more['targets'],
               record_code=digest(__file__),replay=seal['replayed'],extra_replay=more['replayed'],
               reversed_allocations=len(b['counts']),roster_size=len(b['rows']),spend=b['spend'],
               cpu_at=seal['at'],targets_at=tg['at'],extra_at=more['at'],batch_at=b['at'],
               roster_mtime=P('roster.json').stat().st_mtime,at=time.time())
    print('PUBLIC',io13.write(dest/'seal_public.json',rec))


if __name__=='__main__':
    record(*sys.argv[1:])
