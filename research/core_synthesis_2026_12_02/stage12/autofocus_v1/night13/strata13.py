"""Read-only score-side diagnostics on the pinned 350 files after opening."""
from pathlib import Path as P
import numpy as np
import rankwork as rw
from finish13 import PIN
from local13 import FULL
from ranktables import save


def geometry(base,long,short,joint):
    span = np.ptp(base)
    assert span>0 and np.allclose(long-base+short,joint,rtol=1e-13,atol=1e-13)
    for x,b in [(long,.05),(short,.05),(joint,.10)]:
        assert np.all(x>=base) and np.max(x-base)/span<=b+1e-12
    return dict(upper_tail=(base.max()-np.quantile(base,.99))/span,
                joint_max=np.max(joint-base)/span,
                overlap=int(np.count_nonzero((long>base)&(short>base))))


def masks(rows,tails):
    short = np.array([r['n']<2640 for r in rows])
    result = dict(U350=np.ones(len(rows),bool),substitute=short,two_scales=~short)
    for i,indices in enumerate(np.array_split(np.argsort(tails,kind='stable'),4),1):
        result[f'tail_q{i}'] = np.isin(np.arange(len(rows)),indices)
    return result


def main():
    rec = rw.get(P('roster.json'),PIN)
    assert rec['code']==rw.sha(P(rw.__file__))
    prior = rw.get(P('report_full_private.json'),FULL)['files']
    arms = ('PERM','LOCAL','C_JOINT')
    rows = rec['rows']
    assert len(rows)==350
    attrs,values = [],[]
    for k,r in rows.items():
        with np.load(rw.check(rw.CPU/'pred'/f'{k}.npz',r['pred']),allow_pickle=False) as z:
            assert np.ptp(z['W2'])==np.ptp(z['PERM'])
            g = geometry(z['PERM'],z['C_LONG'],z['C_SHORT'],z['C_JOINT'])
        assert g['overlap']==r['diag']['joint_sites']
        attrs.append(g)
        quick = P('quick')/f'{k}_ALL.json'
        q = rw.get(quick,prior['quick'][quick.name])['value']
        vs = r['refs'].copy()
        for a in arms:
            mode = 'vus' if a=='LOCAL' else 'full'
            f = P(mode)/f'{k}_{a}.json'
            v = rw.get(f,rw.sha(f) if a=='LOCAL' else prior[mode][f.name])
            assert (v['pin'],v['a'],v['mode'],v['k'])==(PIN,a,mode,k)
            vs[a] = v['value']['VUS-PR']
            assert abs(q[a]['fast250']-vs[a])<1e-9
        values.append(vs)
    tails,peaks,both = (np.array([r[t] for r in attrs]) for t in ('upper_tail','joint_max','overlap'))
    out = []
    for name,idx in masks(list(rows.values()),tails).items():
        for a in arms:
            x = np.array([v[a]-v['W2'] for v in values])[idx]
            out.append(dict(panel=name,arm=a,reference='W2',policy='native250',n=len(x),status='OK',
                            delta=x.mean(),contribution=x.sum()/350,
                            wins=int((x>0).sum()),losses=int((x<0).sum()),worst=x.min(),
                            tail_mean=tails[idx].mean(),max_joint_lift=peaks[idx].max(),
                            overlap=int(both[idx].sum())))
    dest = P('strata.csv')
    save(dest,out)
    print(dest,rw.sha(dest))


if __name__=='__main__':
    main()
