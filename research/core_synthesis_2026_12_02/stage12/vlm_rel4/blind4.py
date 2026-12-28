"""Sealed, anonymous Q4/E4 prediction. No identity registry or scoring imports."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import os
import sys
import time
import numpy as np
from scipy.special import ndtri

assert __debug__ and os.nice(0)==19 and os.environ['CUDA_VISIBLE_DEVICES']==''
D=Path.cwd()
W=D/'private'
H=Path(os.environ['PARENT'])
T=D/'plan/relation_v4'
OLD=Path(os.environ['REL3'])
sys.path[:0]=[str(T),str(H/'night17'),str(H/'night18_plan')]
from bind17 import B,s,read
import outside18
import rank13
import slate4 as q

PINS={'plan':'1e575a0c14c73059af8f6a4a3f74618b0dcab3f36064ef011e124b18b70a3b84',
      'kernel':'0c1541542696584966728db9450a935307af5dc07d0f62c8e50cfde565c88be5',
      'release':'7c9f1e50d369f2e59736067efb68df141cb2974d1170da3eb02292ff25114650',
      'rel3':'e9c55df72b03f54f7c5ffa1c0c887d93535b3860e8bbaaf9ee16544f30a646b5',
      'night18':'829ded3de2a4ff39f7fe38092a09da1eb891c1e6af7711565966c09e660408ec',
      'd0':'b374c56be5cb562ef4237d5c4c29450a8107caff6224b13c4e75877a58e8ddf2'}


def digest(obj):
    return sha256(s.encode(obj)).hexdigest()


def config():
    s.check(D/'plan.zip',PINS['plan'])
    s.check(T/'slate4.py',PINS['kernel'])
    s.check(OLD/'vlm_rel3_results_v1.zip',PINS['release'])
    s.check(Path(outside18.__file__),'c9ff3edb8998308ff3138ab5be3d3001faad3a51bfe92160728dd43002e0c263')
    s.check(Path(rank13.__file__),'853d9e897d813fefccd1074cae1ac1db036dc6265bc259664e4bb619f73f0956')
    return dict(pins=PINS,code={n:s.digest(D/n) for n in ('blind4.py','test_blind.py','protocol.md')},
                primary='Full822/V-O/exact_single',k=25,edits_per_window=2,requests=0,
                view_seed=4218432,drop_seed=4218431,bootstrap_seed=4218430)


def inputs():
    config()
    old=read(OLD/'private/candidates.json',PINS['rel3'])['files']
    peer=read(H/'night18/batch2/sealed.json',PINS['night18'])['files']
    d0=read(H/'night18/d0.json',PINS['d0'])
    first=read(B/'centers.json',read(B/'visual.json',s.PINS['visual'])['d0'])
    roster=s.roster(B)
    assert old.keys()==peer.keys()==d0.keys()==roster.keys()==first.keys()
    for k,v in roster.items():
        assert all(d0[k][a]==first[k][a] for a in ('centers','windows'))
        v.update(old=old[k],peer=peer[k]['meta'],d0=d0[k])
    return roster


def one(k,d):
    r=read(OLD/'private/slates'/(k+'.json'),d['old'])
    peer=read(H/'night18/batch2'/(k+'.json'),d['peer'])
    outside=read(B/d['lane']/(k+'.json'),d['meta'])['outside']
    with np.load(s.check(B/'visual'/(k+'.npz'),d['visual'])) as z:
        ink,fine,local,m,boxes=(z[name] for name in ('ink','fine','local','d','boxes'))
    with np.load(s.check(B/d['lane']/(k+'.npz'),d['pred'])) as z:
        assert np.array_equal(m,z['M2']) and sha256(z['J14'].tobytes()).hexdigest()==r['hashes'][0]
    smooth=rank13.bi(m,max(1,len(m)//100))
    mask=smooth>smooth.mean()+ndtri(.9)*smooth.std()
    assert rank13.runs(mask).tolist()==boxes.tolist()==r['strict']['case']['boxes']
    assert r['d0']==d['d0'] and r['first']==outside['first']
    assert [int(a+m[a:b].argmax()) for a,b in boxes]==d['d0']['p0']
    assert peer['h']['case']==r['strict']['case'] and peer['h']['tracks']==r['tracks']
    pool=outside['pools']['CTX']
    assert pool==peer['ctx']['old']
    plans=outside18.propose(pool,[],ink,fine,local)
    ctx=plans['W0_M0']
    assert ctx==outside['output']['CTX/5']==r['options'][0]
    assert all(plans[n]==peer['ctx']['plans'][n] for n in ('W0_M0','W0_M1'))
    args=dict(**ctx,ink=ink,fine=fine,local=local)
    rows=q.build(**args)
    locked=q.build(**args,lock=True)
    joint=np.minimum.reduce([(q.rankdata(v)-.5)/len(m) for v in (ink,fine,local)])
    out={}
    for prefix,table in [('',rows),('lock_',locked)]:
        votes={'V':[v['vit'] for v in table],'L':[v['local'] for v in table],
               'joint':[int(np.argmax([sum(joint[list(ps)]) for ps in v['choices']])) for v in table]}
        if not prefix:
            votes['O']=[0]*5
        for name,ix in votes.items():
            ids,points=q.project(table,ix)
            out[prefix+name]=dict(votes=ix,ids=ids,points=points)
    assert list(out['O']['points'])==sorted(ctx['marks'])
    starts=ctx['starts']
    def weakest(values,indices):
        return min(indices,key=lambda j:(max(values[starts[j]:starts[j]+61]),-j))
    drop=weakest(joint,range(5))
    nums=[sum(a<=p<a+61 for p in ctx['marks']) for a in starts]
    matched=[i for i,n in enumerate(nums) if n==nums[drop]]
    out['skip']=dict(joint=drop,ink=weakest(ink,matched),last=max(matched))
    out['W0_M1']=sorted(plans['W0_M1']['marks'])
    assert q.valid(out['W0_M1'])
    return dict(rows=rows,locked=locked,ctx=ctx,matched=matched,parent=d['old'],n=len(m),
                mask=sha256(mask.tobytes()).hexdigest()),out,args


def order(rows,rng,tag):
    views=[]
    for j,row in enumerate(rows):
        size=len(row['choices'])
        ix=list(map(int,rng.permutation(size)))
        rotated=ix[1:]+ix[:1]
        ticks=[[p-row['start'] for p in points] for points in row['choices']]
        reverse=[[60-i for i in ps] for ps in ticks]
        assert [[60-i for i in ps] for ps in reverse]==ticks
        maps={n:dict(order=a,ticks=[v[i] for i in a]) for n,a,v in
              [('F0',ix,ticks),('F1',rotated,ticks),('R0',ix,reverse),('R1',rotated,reverse)]}
        views.append(dict(indices=ix,seal=digest([tag,j,maps]),eligible=size>1))
    return views


def run(mode,pin):
    f=read(W/'freeze.json',pin)
    assert f['config']==config()
    files=inputs()
    if mode=='blind':
        (W/'slates').mkdir()
    hashes={}
    choices={}
    for k in sorted(files,reverse=mode=='reverse'):
        v,choices[k],_=one(k,files[k])
        hashes[k]=digest(v)
        path=W/'slates'/(k+'.json')
        if mode=='blind':
            assert s.save(path,v)==hashes[k]
        else:
            s.check(path,hashes[k])
    rng=np.random.default_rng(4218432)
    drops=np.random.default_rng(4218431)
    views={}
    stats=Counter()
    for k in sorted(files):
        v=read(W/'slates'/(k+'.json'),hashes[k])
        choices[k]['skip']['uniform']=int(drops.choice(v['matched']))
        views[k]=order(v['rows'],rng,hashes[k])
        for prefix,rows in [('',v['rows']),('lock_',v['locked'])]:
            orders=views[k] if not prefix else order(rows,rng,hashes[k]+'lock')
            for arm,j in [('first',0),('last',-1)]:
                votes=[u['indices'][j] for u in orders]
                ids,points=q.project(rows,votes)
                choices[k][prefix+arm]=dict(votes=votes,ids=ids,points=points)
            stats[prefix+'windows']+=sum(len(r['choices'])>1 for r in rows)
            stats[prefix+'zero']+=sum(not r['choices'][0] for r in rows)
    candidates=dict(files=hashes,views=views,queue=[],freeze=pin,stats=stats)
    if mode=='blind':
        cp=s.save(W/'candidates.json',dict(**candidates,utc=time.time()))
        dp=s.save(W/'decisions.json',dict(choices=choices,candidates=cp,utc=time.time()))
        print('candidates',cp,'decisions',dp,dict(stats))
    else:
        cp,dp=sys.argv[2:]
        c=read(W/'candidates.json',cp)
        c.pop('utc')
        assert c==candidates
        d=read(W/'decisions.json',dp)
        assert d['candidates']==cp and digest(d['choices'])==digest(choices)
        print('replayed',len(hashes),'decisions and slates')


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='freeze':
        print(s.save(W/'freeze.json',dict(config=config(),utc=time.time())))
    else:
        assert mode in ('blind','reverse')
        run(mode,os.environ['F4'])
