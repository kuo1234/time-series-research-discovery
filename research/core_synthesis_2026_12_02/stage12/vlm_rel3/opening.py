"""Opening only. Authenticate the posted decisions and the native scoring chain."""
import os
import sys
import time
from pathlib import Path as P
from hashlib import sha256
import numpy as np

D=P.cwd()
W=D/'private'
H=P(os.environ['PARENT'])
sys.path[:0]=[str(D/'plan/relation_v3'),str(H/'night17')]
from bind17 import s,read,B
import open18
import bridge18

LEDGER='cf775b2a787e0fbca40862557c5aa68f40e653951de44498d8b86eb95d369122'
OPENED='320068e9b472db75821bd257a4fd3117d214e4b0517dadaccd543fb6190e3ce3'
PUB=D/'vlm_rel3_results_v1'


def setup():
    assert __debug__ and os.nice(0)==19 and os.environ['CUDA_VISIBLE_DEVICES']==''
    opened=read(W/'opening.json',os.environ['OPEN'])
    f=read(W/'freeze.json',opened['freeze'])
    c=read(W/'candidates.json',opened['candidates'])
    a=read(W/'choices.json',opened['decisions'])
    assert f['utc']<c['utc']<a['utc']<opened['post']<=opened['utc']<=time.time()
    assert c['freeze']==opened['freeze'] and a['candidates']==opened['candidates']
    assert c['queue']==a['votes']==a['receipts']==[] and len(set(c['qids'].values()))==870
    assert s.digest(D/'blind.py')==f['blind'] and s.digest(D/'protocol.md')==f['rules']
    os.chdir(H/'night17')
    import score17 as src
    ledger=read(H/'night17/public3_ledger.json',LEDGER)
    assert ledger['pin']==OPENED
    items=src.setup(OPENED)
    reg=src.prior.registry()
    assert reg.keys()==items.keys()==a['choices'].keys()==c['files'].keys()==c['qids'].keys()
    for k,d in items.items():
        d.update(slate=c['files'][k],choices=a['choices'][k],source=reg[k]['source'],
                 scope=reg[k]['scope'],native=ledger['files']['native'][k])
    return src,items,c


def load(src,k,d):
    r=read(W/'slates'/(k+'.json'),d['slate'])
    assert all(r[m]['choices']==d['choices'][m] for m in ('strict','alt'))
    case=r['strict']['case']
    assert case['n']==d['n'] and r['d0']['centers']==d['centers']
    assert case['anchors']==r['raw']==r['d0']['p0']
    assert case['keep']==sorted(set(d['centers']+r['options'][0]['marks']))
    data=src.op.array(src.op.VP/f"private/REAL/labels/{d['name']}.npz",d['truth'])
    y=data['y'].astype(int)
    assert len(y)==d['n'] and np.array_equal(y,data['y']) and np.isin(y,[0,1]).all()
    assert 0<int(data['w'])==data['w'] and 0<y.sum()<len(y)
    return r,y,int(data['w'])


def native():
    src,items,_=setup()
    fn=src.rankwork.evaluator(src.cache)
    out=W/'native'
    out.mkdir(exist_ok=True)
    keys=sorted(items,key=lambda k:(-items[k]['n'],k))
    for k in keys[int(sys.argv[1])::int(sys.argv[2])]:
        dest=out/(k+'.json')
        d=items[k]
        if dest.exists():
            assert read(dest,s.digest(dest))['slate']==d['slate']
            continue
        r,y,w=load(src,k,d)
        with np.load(s.check(B/d['lane']/(k+'.npz'),d['pred'])) as z:
            j=z['J14']
        prior=read(H/'night17/native'/(k+'.json'),d['native'])['data']['J14']
        assert prior['curve']==sha256(j.tobytes()).hexdigest()==r['hashes'][0]
        values={prior['curve']:dict(metrics=prior['metrics'],state='N17')}
        for ix,h in zip(r['swaps'],r['hashes'][1:],strict=True):
            x=j.copy()
            x[ix]=j[ix[::-1]]
            assert not set(ix)&set(r['strict']['case']['keep']) and sha256(x.tobytes()).hexdigest()==h
            if h in values:
                continue
            m=fn(x,y,w,False)
            assert m.pop('status')=='OK'
            duration=m.pop('seconds')
            src.cache.validate('native',m)
            assert abs(m['VUS-PR']-m['fast250'])<1e-9 if 'fast250' in m else m['check']<=1e-9
            values[h]=dict(metrics=m,state='native',seconds=duration)
        s.save(dest,dict(slate=d['slate'],truth=d['truth'],scores=values))
    print('finished native shard',sys.argv[1])


if __name__=='__main__':
    native()
