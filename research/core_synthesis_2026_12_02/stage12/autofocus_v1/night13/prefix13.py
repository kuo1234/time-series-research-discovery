"""Blind deterministic projections of the 5-window seal; no label or score imports."""
import sys
import time
from pathlib import Path as P
import json
import numpy as np
from scipy.ndimage import maximum_filter1d
sys.path.insert(0,str(P(__file__).resolve().parents[1]/'night13_plan'))
from branches13 import singleton, top
from rank13 import midrank
from seal13 import PIN,sha,check,write,code

CPU = 'e7afa8197a6187bd1ac5c1260ebb569c9980d695907bf38732f26b36ce6fdb74'


def independent(x,m,fine=None):
    if fine is None:
        fine = singleton(x)[2]
    out = {}
    for name,v in [('C_FONLY',fine),('C_IONLY',midrank(x['ink']))]:
        mask = (v>=.975)&(v==maximum_filter1d(v,3,mode='nearest'))
        if name=='C_IONLY':
            mask &= x['ink']>0
        out[name] = top(v,mask,25,2)
        assert len(out[name])==m['diag'][name+'_sites']
    return out


def prefix(x,m):
    s,active,fine = singleton(x)
    out = {'independent':independent(x,m,fine)}
    for kind,ref in [('direct','free_reject'),('joint','all_reject')]:
        v = m['review'][kind]
        out[kind+'_5'] = {**v,**{'budget_'+a:p[:len(v[ref])] for a,p in v.items() if a not in (ref,'split')}}
    for kind,r in m['review']['windows'].items():
        for n in (1,3):
            starts = r['starts'][:n]
            mask = np.zeros(len(s),bool)
            for l in starts:
                mask[l:l+61] = True
            k = len(starts)*5
            v = {a:r['marks'][a][:k] for a in ('clip3','ink3','s3','s2','s1','uniform','shift')}
            v['pool'] = top(s,mask,k,2)
            v['reject'] = top(s,mask&active,k,2)
            q = len(v['reject'])
            v.update(budget_s=v['pool'][:q],budget_ink=top(x['ink'],mask,q,2),budget_clip=top(fine,mask,q,2))
            out[f'{kind}_{n}'] = v
        out[kind+'_5'] = r['marks']
    return out


def main():
    seal = json.loads(check(P('cpu/sealed.json'),CPU).read_bytes())
    cfg = json.loads(check(P('cpu/freeze.json'),seal['freeze']).read_bytes())
    assert cfg['code']==code() and cfg['manifest']==PIN and not cfg['smoke']
    src = P('../night11')
    m = json.loads(check(src/'manifest.json',PIN).read_bytes())['files']
    assert seal['files'].keys()==m.keys() and len(m)==seal['replay']==396
    sig = sha(P(__file__))
    files = {}
    for replay in (False,True):
        for k in sorted(m,reverse=replay):
            with np.load(check(src/'blind'/f'{k}.npz',m[k]),allow_pickle=False) as z:
                v = prefix({a:z[a] for a in ('fine','local','ink')},seal['files'][k]['meta'])
            if replay:
                assert files[k]==v
            else:
                files[k]=v
    assert sig==sha(P(__file__))
    print('PREFIX',write(P('prefix.json'),dict(at=time.time(),cpu=CPU,code=sig,files=files,replay=len(m))))


if __name__=='__main__':
    main()
