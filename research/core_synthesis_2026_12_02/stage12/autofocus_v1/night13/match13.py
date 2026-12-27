"""Post-opening review of the precommitted independent short-site lists."""
import sys
import numpy as np
from collections import Counter,defaultdict
from pathlib import Path as P
from prefix13 import CPU, prefix, check, sha
from ranktables import save
from rankwork import get, preflight, runs, N, array

PREFIX = 'e1e1309a87bc8f74cec13c29b5fe812f987f923d50e18fc1e4c773d976b53e51'


def compare(y,arms):
    edges = runs(y>0)
    ids = np.cumsum(np.diff(y.astype(int),prepend=0)>0)*y
    sizes = np.r_[0,edges[:,1]-edges[:,0]]
    result = {}
    for policy,m in [('own',25),('common',min(map(len,arms.values())))]:
        ref = set(ids[arms['C_JOINT'][:m]])-{0}
        for a,pts in arms.items():
            vals = ids[pts[:m]]
            found = set(vals)-{0}
            r = dict(files=1,active=int(bool(len(vals))),sent=len(vals),normal=int((vals==0).sum()),
                     duplicates=int(np.count_nonzero(vals))-len(found))
            for name,ev in [('',found),('gain_',found-ref),('lost_',ref-found)]:
                lengths = sizes[list(ev)]
                r.update({name+'single':int((lengths==1).sum()),name+'short':int((lengths<=60).sum()),
                          name+'long':int((lengths>60).sum())})
            result[policy,a] = r
    return result


def main():
    files,m = preflight(P('cpu'),CPU)
    p = get(P('prefix.json'),PREFIX)
    assert p['replay']==396 and p['cpu']==CPU and p['code']==sha(P('prefix13.py'))
    sys.path.insert(0,str(P('../night12').resolve()))
    from score12 import labels
    stats = defaultdict(Counter)
    for k,r,y in labels(p['files']):
        x = array(N/'blind'/f'{k}.npz',m['files'][k])
        meta = files[k]['meta']
        assert prefix(x,meta)==p['files'][k]
        lists = dict(p['files'][k]['independent'],C_JOINT=meta['targets']['short'])
        with np.load(check(P('cpu/pred')/f'{k}.npz',files[k]['sha'])) as z:
            base = z['C_LONG']
            for a,points in lists.items():
                if not meta['diag']['constant']:
                    assert sorted(points)==np.flatnonzero(z[a]!=base).tolist()
        panel = 'CLEAN' if r['clean'] else 'U350'
        for (policy,a),vals in compare(y.astype(int),lists).items():
            stats[panel,policy,a].update(vals)
    assert all(v['files']==(350 if k[0]=='U350' else 16) for k,v in stats.items())
    save(P('matched.csv'),[dict(panel=panel,arm=a,policy=t,reference='C_JOINT',n=r['files'],status='OK',**r)
                           for (panel,t,a),r in stats.items()])
    print('MATCHED',sha(P('matched.csv')))


if __name__=='__main__':
    main()
