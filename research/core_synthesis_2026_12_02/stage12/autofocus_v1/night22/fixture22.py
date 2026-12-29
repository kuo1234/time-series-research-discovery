"""Generate the isolated, paired synthetic inputs. No real samples or ranking curves."""
import os,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent
PREV=H.parent/'exp21/night21'
sys.path[:0]=[str(H),str(PREV)]
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1',NUMPY_MADVISE_HUGEPAGE='0',CUDA_VISIBLE_DEVICES='')
from common21 import s,np,env,sha,digest,encode,save,write,arrays,load
import phase21

S0='f0bbf60ab8097029c83e2eca58201737447b7b4054108950b09af7d8736566a9'
BG=('wave','step','drift')
TYPES=('clean','periodic','single','pair','short','long','mixed')
STRESS=tuple(range(22000,22600,30))

def fixtures():
    for seed in range(22000,22600):
        cases=list(phase21.fixtures(seed))
        assert [v[0] for v in cases]==[(seed,b,k) for b in BG for k in TYPES]
        for key,x,spans in cases:
            yield ('main',*key),x,spans
        if seed not in STRESS:
            continue
        for j,b in enumerate(BG):
            block=cases[j*7][1]
            # A fixed 1440-point query block. Only the appended background changes.
            pool=[list(phase21.fixtures(seed+10000+i))[j*7][1] for i in range(15)]
            for lane in ('copy','diverse'):
                background=np.concatenate([block]+([block]*15 if lane=='copy' else pool))
                for size in (11520,23040):
                    x=background[:size].copy()
                    x[600]+=.20
                    assert np.array_equal(x[:1440],block+np.eye(1,1440,600).ravel()*.2)
                    yield ('length',seed,b,lane+str(size)),x,[(600,601)]
            # The interior of each plateau contains an entire W960 frame.
            for name,lo,width in [('left',0,1),('right',11519,1),('platform_left',0,2880),
                                   ('platform_mid',4320,2880),('platform_right',8640,2880)]:
                x=np.concatenate([block,*pool[:7]])
                x[lo:lo+width]+=.20 if width==1 else .12
                yield ('position',seed,b,name),x,[(lo,lo+width)]

def build():
    env()
    start=time.time()
    assert sha(phase21.__file__)=='13a6201a7c02c79b8455bb764debf16ee9719aef6dbc64217d5c89fb9780999e'
    root=H/'fixture_data'
    root.mkdir(exist_ok=True)
    assert not (root/'index.json').exists()
    order=np.random.Generator(np.random.PCG64(22063))
    by_size={}
    for key,x,spans in fixtures():
        assert x.ndim==1 and x.dtype==np.float64 and np.all((x>=0)&(x<=1))
        assert all(0<=l<h<=len(x) for l,h in spans)
        by_size.setdefault(len(x),[]).append((key,x,spans))
    assert {k:len(v) for k,v in by_size.items()}=={1440:12600,11520:420,23040:120}
    truth=[]
    jobs={}
    for n,items in sorted(by_size.items()):
        indices=order.permutation(len(items))
        for i in range(0,len(indices),32):
            tag=f'{len(jobs):04}'
            group=[items[j] for j in indices[i:i+32]]
            x=np.stack([v for _,v,_ in group])
            path=root/(tag+'.npz')
            if path.exists():
                assert np.array_equal(arrays(path,sha(path))['x'],x)
            else:
                save(path,dict(x=x))
            jobs[tag]=dict(n=n,rows=len(group),h=sha(path))
            for j,(key,v,spans) in enumerate(group):
                truth.append(dict(key=key,hash=digest(v),tag=tag,row=j,spans=spans))
    assert len({t['key'] for t in truth})==len(truth)==13140
    index=write(root/'index.json',jobs)
    labels=write(H/'fixture_truth.json',truth)
    print('FIXTURES',write(H/'fixture_lock.json',dict(index=index,truth=labels,code=sha(__file__),
          parent=sha(phase21.__file__),s0=S0,start=start,utc=time.time(),seeds=[22000,22599],
          stress=STRESS,order=22063,parts=len(jobs),rows=len(truth))),index,len(jobs),len(truth))

if __name__=='__main__':build()
