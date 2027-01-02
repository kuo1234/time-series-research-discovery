"""Score-only geometry, activation, length and rank-change diagnostics."""
from collections import Counter, defaultdict
from pathlib import Path as P
import sys
import time
import numpy as np
from scipy.ndimage import maximum_filter1d
from opening14 import load, curves, extra, cases, supplement, blind, digest, io13
from curves14 import old, r, LONG
from stats14 import top, geometry, region_moves, prior

ARMS = LONG+('P1_FILE_S','P1_BAND_CAP','J14','J_STRONG','J_WEAK','J_SHIFT','LOCAL_STRONG','LOCAL_MIX')


def mask(x,meta):
    f = np.minimum(r.midrank(x['fine']),r.midrank(x['local']))
    lock = (f>=.975)&(f==maximum_filter1d(f,9,mode='nearest'))
    band = r.eligible(np.minimum.reduce([r.midrank(x[k]) for k in ('c','c2','deep')]))
    core = np.zeros(len(f),bool)
    assert int(band.sum())==meta['eligible'] and int(lock.sum())==meta['locked']
    assert r.runs(band).tolist()==[q[:2] for q in meta['bands']]
    for l,h,s,free,active in meta['bands']:
        prefix = np.r_[0,lock[l:h].cumsum()]
        core[l+s:h-s] = prefix[2*s+1:]==prefix[:-2*s-1]
        assert int(core[l:h].sum())==active and int((~lock[l:h]).sum())==free
    assert int(core.sum())==meta['core']
    return core,band,lock


def run(pin):
    book = load(pin)
    act,moves,refusal = (defaultdict(Counter) for _ in range(3))
    all_files = {}
    for k,p,y,m,d0,quota in cases(book):
        ext = extra(book,k)
        n = len(y)
        d = m['short']
        split = 'shorter' if n<2400 else 'equal' if n==2400 else 'longer'
        panel = 'CLEAN16' if p['clean'] else 'U350'
        for key,pts in [('fixed',d['dynamic']),('calibrated',ext['calibrated'])]:
            assert set(pts)<=set(d['dynamic'])
            refusal[panel,split,key].update(n=1,sent=len(pts),triggered=int(bool(pts)),
                      normal=int((~y[pts]).sum()),points=n)
        if p['clean']:
            continue
        x = blind(book,k)
        z = dict(curves(book,k),**supplement(book,k))
        core,band,lock = mask(x,m['smooth'])
        g = geometry(y)
        sub = np.array_equal(x['c'],x['c2'])
        assert sub==(n<2640)
        panels = ('U350','substitute' if sub else 'two_scales',book['rows'][k]['group'])
        baseline = top(z['LOCAL'])
        cutoffs = {'1pct':(n+99)//100,'5pct':(n+19)//20,'10pct':(n+9)//10,
                   'B':sum(h-l for l,h in m['boxes'])}
        changed = {}
        for a in ARMS:
            v = z[a]
            diff = v!=z['LOCAL']
            changed[a] = int(diff.sum())
            if a in ('P1_FILE_S','P1_BAND_CAP','P1_CORE','P1_CAP'):
                assert not diff[~core].any()
            if a in LONG:
                assert changed[a]==m['smooth']['changed'][a]
            for label in panels:
                act[label,a].update(n=1,active=int(diff.any()),inactive=int(not diff.any()),
                    core_active=int(core.any()),bands=len(m['smooth']['bands']),locks=int(lock.sum()),
                    eligible=int(band.sum()),core=int(core.sum()),diff_span=ext['diff_span'],
                    changed=changed[a],core_changed=int((diff&core).sum()),points=n,
                    short_points=int((g[1]==4).sum()),long_core=int((g[1]==3).sum()),
                    supported_long_core=int(((g[1]==3)&band).sum()),
                    eligible_long_core=int(((g[1]==3)&core).sum()),
                    changed_long_core=int(((g[1]==3)&diff).sum()),
                    changed_short=int(((g[1]==4)&diff).sum()))
            pos = top(v)
            for name,num in cutoffs.items():
                moves[a,name].update(region_moves(y,baseline,pos,num,g))
        all_files[k] = dict(active=changed,core=int(core.sum()),diff_span=ext['diff_span'])
    assert len(all_files)==350
    receipt = io13.write(P('movement_private.json'),dict(pin=pin,files=all_files,code=digest(__file__)))
    dest = P('movement_pub')
    dest.mkdir(mode=0o700)
    prior.save(dest/'activation.csv',[dict(panel=g,arm=a,reference='LOCAL',mode='NONE',
                    policy='mask',status='OK',**v) for (g,a),v in act.items()])
    prior.save(dest/'exchange.csv',[dict(panel='U350',arm=a,reference='LOCAL',mode='NONE',
                    policy=cut,n=350,status='OK',**v) for (a,cut),v in moves.items()])
    prior.save(dest/'length.csv',[dict(panel=p,arm=a,reference='dynamic',mode='outside',
                    policy=s,status='OK',**v) for (p,s,a),v in refusal.items()])
    print('MOVEMENT',receipt,io13.write(dest/'movement.json',dict(at=time.time(),receipt=receipt,
           files={f.name:digest(f) for f in dest.glob('*.csv')})))


if __name__=='__main__':
    run(sys.argv[1])
