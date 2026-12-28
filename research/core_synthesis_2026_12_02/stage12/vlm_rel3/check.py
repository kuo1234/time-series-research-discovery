"""Independent real-data regression, interval scheduling and negative checks."""
from collections import Counter
from hashlib import sha256
import os
import sys
import numpy as np
from opening import W,H,B,read,s,load,setup,bridge18
from judge3 import decide,VIEWS,unique

MEASURE='c369a4c7c2b2d3e56f258a89f5245f7ea9b7ad964b5afaa8b8340f94c4d99f02'


def schedule(pos,ids,required,singles):
    """Earliest finishing witness for each cardinality. Non-overlapping events."""
    groups={}
    for i in pos:
        if ids[i] in required or ids[i] in singles:
            groups.setdefault(ids[i],[]).append(i)
    if not required<=groups.keys():
        return None
    dp={0:()}
    for e,points in groups.items():
        force=e in required
        nxt={} if force else dp.copy()
        for n,paid in dp.items():
            p=next((p for p in points if not paid or p-paid[-1]>=3),None)
            if n<25 and p is not None and (n+1 not in nxt or p<nxt[n+1][-1]):
                nxt[n+1]=paid+(p,)
        dp=nxt
    if not dp:
        return None
    paid=list(dp[max(dp)])
    for p in pos:
        if len(paid)==25:
            break
        if all(abs(p-j)>=3 for j in paid):
            paid.append(p)
    hit=set(ids[paid])
    assert required<=hit and len(paid)==25 and min(np.diff(sorted(paid)))>=3
    assert len(hit&singles)==max(dp)-len(required-singles)
    return len(hit&singles)


def expect_error(fn,*args):
    try:
        fn(*args)
    except (ValueError,AssertionError):
        return
    raise AssertionError('invalid record passed')


def main():
    src,items,c=setup()
    results=read(W/'measured.json',MEASURE)
    cfg=read(W/'opening.json',os.environ['OPEN'])
    baseline=read(W/'d0.json','b374c56be5cb562ef4237d5c4c29450a8107caff6224b13c4e75877a58e8ddf2')
    keys=sorted(items)
    checks=Counter()
    tests={}
    for k in keys:
        d=items[k]
        v,y,w=load(src,k,d)
        r=results[k]
        case=v['strict']['case']
        assert np.array_equal(y,y[::-1][::-1])
        with np.load(s.check(B/d['lane']/(k+'.npz'),d['pred'])) as z:
            j,m=z['J14'],z['M2']
        assert v['hashes'][0]==sha256(j.tobytes()).hexdigest()
        assert baseline[k]==v['d0'] and np.array_equal(m,m[::-1][::-1])
        mask,peaks=src.alarm13.runs,src.alarm13.bi(m,max(1,len(y)//100))
        fired=peaks>peaks.mean()+src.alarm13.ALPHAS['a0.1']*peaks.std()
        assert mask(fired).tolist()==case['boxes'] and v['smooth']==[int(a+peaks[a:b].argmax()) for a,b in case['boxes']]
        assert int(fired.sum())==r['base']['points'] and int(fired[y==0].sum())==r['base']['normal']
        assert int(sum(not any(y[a:b]) for a,b in case['boxes']))==r['base']['empty']
        assert all(a<=p<b and p==a+m[a:b].argmax() for (a,b),p in zip(case['boxes'],case['anchors'],strict=True))
        ref=read(H/'night17/native'/(k+'.json'),d['native'])
        assert ref['key']==k and ref['truth']==d['truth'] and ref['data']['J14']['curve']==v['hashes'][0]
        checks['native_and_geometry']+=1
        ids=y*np.cumsum(np.diff(np.r_[0,y])==1)
        lengths=np.bincount(ids)
        old=fired.copy()
        old[v['first']:v['first']+61]=True
        ignore=set(ids[old])|{0}
        singles=set(np.flatnonzero(lengths==1))-ignore
        paid=set(ids[v['options'][0]['marks']])-{0}
        full={}
        for mode in ('free','long','all','absolute_long','absolute_all'):
            required=paid if mode.startswith('absolute') else paid-ignore
            if mode.endswith('long'):
                required={e for e in required if lengths[e]>60}
            if mode=='free':
                required=set()
            by_window=[]
            fixed=[]
            for t in v['options']:
                positions=sorted(i for a in t['starts'] for i in range(a,a+61))
                assert not old[positions].any()
                hit=set(ids[t['marks']])
                if required<=hit:
                    fixed.append(len(singles&hit))
                bound=schedule(positions,ids,required,singles)
                if bound is not None:
                    by_window.append(bound)
                checks['window_bounds']+=1
            summary=dict(fixed=max(fixed),flexible=max(by_window),ctx_flexible=by_window[0],
                         fixed_valid=len(fixed),flexible_valid=len(by_window))
            if mode.startswith('absolute'):
                full[mode]=summary
            else:
                assert all(r['outer'][mode][a]==x for a,x in summary.items())
        stay=set(ids[case['keep']])-{0}
        for lane in ('strict','alt'):
            choices=v[lane]['choices']
            top=v[lane]['case']['options']
            competition=same_long=second=0
            if top:
                a,b=(ids[choices[side]] for side in ('stay','other'))
                competition=int(bool(a and b and ((lengths[a]>60)!=(lengths[b]>60)) and {a,b}-stay))
                same_long=int(bool(a and a==b and lengths[a]>60))
                second=int(bool(ids[top[0]['anchor']] and b and b not in stay and lengths[b]<=60 and (not a or a in stay)))
            assert second==r[lane]['funnel']['opportunity']
            full[lane]=dict(competing=competition,same_long_pair=same_long)
        tests[k]=full
        if not case['k'] and not checks['empty']:
            expect_error(bridge18.apply,case,'other',bridge18.seal(case))
            checks['empty']=1
        if case['k'] and not checks['faults']:
            pin=bridge18.seal(case)
            for field,bad in [('n',case['n']+1),('k',0),('anchors',[case['anchors'][0]+1]),
                              ('boxes',[[0,case['n']+1]]),('keep',case['keep'][::-1])]:
                expect_error(bridge18.apply,dict(case,**{field:bad}),'stay',pin)
            expect_error(bridge18.coordinates,[case['n']],case['n'])
            expect_error(bridge18.apply,case,'CAP240',pin)
            other=next(d for d in items.values() if d['slate']!=items[k]['slate'])
            expect_error(s.check,W/'slates'/(k+'.json'),other['slate'])
            checks['faults']=8
    assert checks['empty'] and checks['faults']
    expect_error(unique,[('A',1),('A',2)])
    expect_error(unique,[('receipt',1),('receipt',1)])
    assert decide({v:('timeout',None) for v in VIEWS},0)==('stay','unfinished')
    assert decide({v:('stop','{"pick":"U","A":"U","B":"U","pair":"U"}') for v in VIEWS},0)==('stay','abstain')
    print(dict(checks))
    print('checked',s.save(W/'check.json',tests))


if __name__=='__main__':
    main()
