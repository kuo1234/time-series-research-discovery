"""Reconstruct the phase panel on the common time axis, retaining all ties."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import *
from receive22 import S0
import read21,phase21

def nulls():
    for w in s.GLOBAL:
        ids,col=phase21.aligned(w)
        pixels=np.minimum(239,240*ids//(w-1))
        for peaks in ([],[120],[96,144]):
            signal=np.zeros(240)
            for j in peaks:
                signal[j-4:j+5]=1.
            a=signal[pixels]
            for delta in (-8,8):
                b=np.roll(signal,delta)[pixels+delta]
                assert np.array_equal(a,b)
                assert bg.peak_report(a,b)==dict(first=True,overlap=1.,center=0.,nearest=0,rank_mae=0.)
        assert np.array_equal(col,(pixels+np.array([-8,0,8])[:,None])//16)

def one(k):
    rec=load(OLD/'phase21'/(k+'.json'),gpu[k])
    old=arrays(OLD/'phase21_read'/(k+'.npz'),phase[k]['output'])
    raw=arrays(OLD/'phase21'/(k+'.npz'),rec['out'])
    rebuilt=read21.phased(raw)
    assert old.keys()==rebuilt.keys() and all(np.array_equal(old[u],rebuilt[u]) for u in old)
    result={}
    for w in s.GLOBAL:
        ids,col=phase21.aligned(w)
        t=s.starts(idx[k]['n'],w)
        assert np.array_equal(t[sorted({0,len(t)//2,len(t)-1})],old[f't{w}'])
        for l in s.LAYERS:
            for arm in s.MAIN:
                prefix=f'{arm}_{w}_{l}_'
                for tag in ('aligned','wrong','left','right','shuffle','dup','repeat'):
                    rows=[]
                    for a,x,y in zip(old[f't{w}'],old[prefix+'base'],old[prefix+tag]):
                        r=bg.peak_report(x,y)
                        ix,iy=[ids[z==z.max()] for z in (x,y)]
                        assert r['nearest']==int(np.min(abs(ix[:,None]-iy))) and np.all(np.diff(ids)==1)
                        if tag in ('dup','repeat'):
                            assert r['first'] and r['overlap']==1.
                        rows.append(dict(r,position=int(a),base=ix.tolist(),after=iy.tolist(),
                                         common=len(ids),intersection=int(np.intersect1d(ix,iy).size)))
                    result[f'{arm}/{w}/{l}/{tag}']=rows
    return check(H/'G22'/(k+'.json'),result)

def run(workers):
    global idx,gpu,phase
    env()
    cfg=frozen(S0)
    nulls()
    idx=roster(cfg)
    gpu=load(OLD/'phase21/done.json',cfg['books']['phase21'])['files']
    phase=load(OLD/'phase21_read/done.json',cfg['books']['phase21_read'])['files']
    assert len(gpu)==42 and gpu.keys()==phase.keys()==set(load(OLD/'render/sample.json',cfg['sample']))
    root=H/'G22'
    root.mkdir(exist_ok=True)
    pin=check(root/'recipe.json',dict(s0=S0,code=sha(__file__),reader=sha(read21.__file__),
                                     axis=sha(phase21.__file__),sample=cfg['sample']))
    restrict([root,Path(__file__).resolve(),OLD/'phase21',OLD/'phase21_read'],[OLD/'rank',OLD/'render',OLD/'geometry'])
    book=batch('G22',pin,sorted(gpu),workers,one)
    rows=[load(root/(k+'.json'),h) for k,h in load(root/'done.json',book)['files'].items()]
    for arm,count in zip(('P21','T21'),(3,5)):
        subset=[z for v in rows for z in v[arm+'/60/4/aligned']]
        assert len(subset)==126 and sum(z['first'] for z in subset)==count
        print(arm,count,len(subset),sum(z['intersection']>0 for z in subset))

if __name__=='__main__':run(*sys.argv[1:])
