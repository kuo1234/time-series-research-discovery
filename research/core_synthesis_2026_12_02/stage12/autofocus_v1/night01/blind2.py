from base import *
from refine import trial
from multiprocessing import get_context

def one(args):
    j,k,h=args
    x=array(P('in')/(k+'.npz'),h);assert set(x)==set('d fine local dual starts p0 boxes pts'.split())
    z=trial(x,j);assert len(z['arms'])==98
    return k,put(P('output2')/(k+'.json'),z)
if __name__=='__main__':
    pin=sys.argv[1];freeze=get('freeze2.json',pin);cfg=freeze['config'];assert all(file(p)==h for p,h in cfg['code'].items())
    m=get('inputs.json',freeze['inputs'])['files'];assert len(m)==20
    start=time.time();P('output2').mkdir()
    with get_context('fork').Pool(4) as pool:archive=dict(pool.map(one,[(j,k,m[k]) for j,k in enumerate(sorted(m,key=lambda k:sha(("n02:"+k).encode())))]))
    assert len(archive)==20 and all(file(p)==h for p,h in cfg['code'].items())
    print(put('seal2.json',dict(freeze=pin,start=start,end=time.time(),files=archive)))
