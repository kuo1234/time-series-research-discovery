"""Blind replay and W22 with original slot order and payment counts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import *
from payment22 import l,challenge,READY,JOINT,S0

def one(k):
    r=idx[k]
    v=load(OLD/'geometry'/(k+'.json'),r['geometry'])
    o=v['o']
    f=l.File(r['n'],tuple(sorted(o['starts'])),tuple(sorted(o['marks'])),tuple(sorted(v['case']['anchors'])))
    z=arrays(JOINT/k/'maps.npz',joint[k]['maps'])
    maps={a:np.stack([z['z21'][i],z['z15'][i]]) for i,a in enumerate(f.starts)}
    assert o['starts']==v['ctx'][:5]
    for a in v['ctx'][5:]:
        i=loc.zoom_start(a,r['n'])
        name=digest(encode([r['signal'],i]))
        rec=load(src/(name+'.json'),files[name])
        assert rec['signal']==r['signal'] and rec['job'][1]==i and rec['pin']==recipe
        bank=arrays(src/(name+'.npz'),rec['out'])
        assert set(bank)=={f't{w}' for w in s.ZOOM}|{f'w{w}_l{j}' for w in s.ZOOM for j in s.LAYERS}
        zoom={w:(bank[f't{w}'],{j:bank[f'w{w}_l{j}'] for j in s.LAYERS}) for w in s.ZOOM}
        assert (rec['log']['real'],rec['log']['pad'])==(25,7)
        assert rec['log']['descriptor']==[digest(np.concatenate([zoom[w][1][j] for w in s.ZOOM])) for j in s.LAYERS]
        view,_=s.read(120,zoom,True)
        maps[a]=np.stack([view[tag][a-i:a-i+61] for tag in ('Z21','Z15')])
    assert set(maps)==set(v['ctx'])
    for t in maps.values():
        assert t.shape==(2,61) and np.isfinite(t).all()
    h=stash(root/(k+'.npz'),{str(a):x for a,x in maps.items()})
    return check(root/(k+'.json'),dict(views=h,**challenge(f,o['starts'],maps)))

def run(pin,workers):
    global src,root,idx,joint,files,recipe
    env()
    cfg=frozen(S0)
    idx=roster(cfg)
    joint=load(JOINT/'done.json',load(JOINT/'READY.json',READY)['book'])['files']
    src=H/'windows'
    book=load(src/'done.json',pin)
    recipe=book['pin']
    assert load(src/'recipe.json',recipe)['s0']==S0
    files=book['files']
    assert len(files)==4231
    root=H/'W22'
    root.mkdir(exist_ok=True)
    seal=check(root/'recipe.json',dict(s0=S0,gpu=pin,code=sha(__file__),pay=sha(H/'payment22.py')))
    restrict([root,src,JOINT,OLD/'geometry',Path(__file__).resolve()],[OLD/'render',OLD/'alarm',OLD/'rank'])
    batch('W22',seal,sorted(idx),workers,one)

if __name__=='__main__':run(*sys.argv[1:])
