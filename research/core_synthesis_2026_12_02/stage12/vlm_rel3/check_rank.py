"""Second pass over all selected/unchanged pairs, committed curves and native receipts."""
from collections import Counter
import numpy as np
import pandas as pd
from opening import s,read,setup,W,H,B,sha256


def midrank(x):
    return (pd.Series(x).rank(method='average').to_numpy()-.5)/len(x)


def exchange(case,u,v):
    paid=set(case['keep'])
    candidates=[]
    for l,r in case['boxes']:
        free=[i for i in range(l,r) if i not in paid]
        if len(free)<2:
            continue
        a=max(free,key=lambda i:v[i]-u[i])
        b=min(free,key=lambda i:v[i]-u[i])
        if v[a]>u[a] and v[b]<u[b] and 0<u[b]-u[a]<=.04 and v[b]<v[a]:
            candidates.append(((v[a]-u[a])-(v[b]-u[b]),-l,[a,b]))
    return max(candidates)[2] if candidates else []


def main():
    src,items,_=setup()
    log=read(W/'receipts.json','32d89c92d9ef83136bac055404a4045024e528a4e44087808442c514c91474f4')
    assert log.keys()==items.keys()
    counts=Counter()
    errors=[]
    for k,d in items.items():
        slate=read(W/'slates'/(k+'.json'),d['slate'])
        row=read(W/'native'/(k+'.json'),log[k])
        assert d['truth']==row['truth'] and d['slate']==row['slate']
        with np.load(s.check(B/d['lane']/(k+'.npz'),d['pred'])) as z:
            score=z['J14']
        with np.load(s.check(H/'night17/rank'/(k+'.npz'),d['rank']['pred'])) as z:
            short=z['R17_SHORT']
        u,v=map(midrank,(score,short))
        case=slate['strict']['case']
        j=len(v)-len(v)//2
        pairs=[exchange(case,u,a) for a in (v,np.r_[v[j:],v[:j]])]
        assert pairs==slate['swaps']
        for pair,h in zip([[],*pairs],slate['hashes'],strict=True):
            x=score.copy()
            if pair:
                a,b=pair
                x[a],x[b]=x[b],x[a]
                assert set(np.flatnonzero(x!=score))==set(pair)
            assert np.array_equal(score[case['keep']],x[case['keep']])
            assert sha256(x.tobytes()).hexdigest()==h
            counts['actions']+=1
        for result in row['scores'].values():
            src.cache.validate('native',result['metrics'])
            counts[result['state']]+=1
            errors.append(result['metrics']['check'])
    assert counts==dict(actions=2610,N17=870,native=629) and max(errors)<1e-9
    print(dict(counts),'max check',max(errors))


if __name__=='__main__':
    main()
