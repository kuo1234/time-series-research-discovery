"""After opening: measure simultaneous changes on the same files, using native receipts only."""
from pathlib import Path
import sys
import numpy as np
from summary14 import get, FIELDS, prior, digest, OUTPUT


def tally(d,tolerance):
    assert d.shape==(len(d),3) and len(d)%10==0 and np.isfinite(d).all()
    up,down = d>tolerance,d < -tolerance
    decile = len(d)//10
    ranked = np.sort(d[:,0])
    out = dict(all_up=up.all(1).sum(),all_down=down.all(1).sum(),no_drop=(~down.any(1)).sum(),
               up_but_hurt=(up[:,0] & down[:,1:].any(1)).sum(),decile_n=decile,
               top_decile=ranked[-decile:].sum()/len(d),bottom_decile=ranked[:decile].sum()/len(d),
               middle=ranked[decile:-decile].sum()/len(d))
    for j,key in enumerate(('vus','AP','standard')):
        out[key+'_positive'] = up[:,j].sum()
        out[key+'_negative'] = down[:,j].sum()
        out[key+'_tie'] = (~(up[:,j]|down[:,j])).sum()
    return out


def run(pin,receipt):
    rec = get(Path('rank_private.json'),receipt)
    assert rec['pin']==pin and rec['code']==digest('rank14.py') and len(rec['files'])==7700
    arms = ('J14','P1_CORE','LOCAL')
    vectors = {}
    for a in arms:
        records = {}
        for name,h in rec['files'].items():
            if name.endswith('_'+a+'.json'):
                row = get(OUTPUT/name,h)
                assert row['arm']==a and row['pin']==pin and row['code']==rec['code']
                records[row['key']] = [row['value'][k] for k in FIELDS]
        keys = sorted(records)
        assert len(keys)==350
        if a==arms[0]:
            common = keys
        assert keys==common
        vectors[a] = np.array([records[k] for k in keys])
    dest = Path('concordance.csv')
    prior.save(dest,[dict(panel='U350',arm=a,reference=b,mode='NONE',policy='get_metrics',
                   status='diagnostic',n=350,tolerance=t,**tally(vectors[a]-vectors[b],t))
                   for a,b in [(arms[0],arms[1]),(arms[0],arms[2]),(arms[1],arms[2])]
                   for t in (0.,1e-9)])
    print('CONCORDANCE',digest(dest),digest(__file__))


if __name__=='__main__':
    run(*sys.argv[1:])
