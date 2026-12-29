"""Independent public-replica CPU readout, using only the supplied numerical prototype."""
import os,sys,time,json,hashlib,ctypes
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',NUMPY_MADVISE_HUGEPAGE='0')
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H.parent/'exp21/night21')]
from common21 import sha,load,arrays,write,save,encode,digest,np,s,env
import background22 as bg

PIN='4f9c69177b4953c833fa29b2ced58c9d648ae90a5c515c5d999336cbcc7f12f0'
src=H/'bank'
root=H/'replica_maps'

def item(name):
    env()
    t=time.process_time()
    rec=src/(name+'.json')
    h=sha(rec)
    r=load(rec,h)
    assert r['pin']==PIN and len(r['signal'])==64
    dest=root/(name+'.npz')
    report=root/(name+'.json')
    if report.exists():
        prior=load(report,sha(report))
        assert prior['source']==h and prior['out']==sha(dest) and prior['code']==sha(__file__)
        return name,sha(report)
    n=r['n']
    z=arrays(src/(name+'.npz'),r['output'])
    assert len(z)==12
    for w in s.GLOBAL:
        axis=z[f't{w}']
        assert axis.dtype==np.int64 and np.array_equal(axis,s.starts(n,w))
        assert len(r['blocks'][str(w)])==(len(axis)+31)//32
        for j,b in enumerate(r['blocks'][str(w)]):
            sl=slice(j*32,(j+1)*32)
            assert b['axis']==digest(axis[sl]) and len(axis[sl])==b['real']==32-b['pad']
            for field,tag in (('signed','main'),('second','second'),('energy','energy')):
                values=z[f'{field}{w}'][sl]
                assert values.dtype==np.float32 and values.shape==(b['real'],15,30)
                assert b[tag]==digest(values)
    out={}
    for field in ('signed','second','energy'):
        bank={w:(z[f't{w}'],z[f'{field}{w}']) for w in s.GLOBAL}
        views=bg.context(n,bank)
        for w,(v,c) in views.items():
            out[f'{field}{w}']=v
            if field=='signed':
                out[f'support{w}']=c.astype(np.int64)
            else:
                assert np.array_equal(out[f'support{w}'],c)
        rules=('both','240','960','no_short') if field=='signed' else ('both',)
        for rule in rules:
            # Strength depends only on the maps. No baseline curve or truth on this device.
            _,strength=bg.revise(np.zeros(n),views,rule=rule)
            out[f'{field}_{rule}']=strength
    if dest.exists():
        old=arrays(dest,sha(dest))
        assert old.keys()==out.keys() and all(digest(old[f])==digest(v) for f,v in out.items())
    else:
        save(dest,out)
    pin=write(report,dict(code=sha(__file__),source=h,out=sha(dest),fields={k:digest(v) for k,v in out.items()},
                          utc=time.time(),cpu=time.process_time()-t,n=n))
    return name,pin

def consume(pool,names):
    t=time.time()
    result={}
    for k,h in pool.map(item,names):
        result[k]=h
        if len(result)==1 or len(result)%25==0:
            print('MAP',len(result),len(names),round(time.time()-t,2),flush=True)
    return result

def run(pid,n):
    env()
    assert 0<n<=4 and n<=os.cpu_count()-2
    start=time.time()
    cfg=load(src/'recipe.json',PIN)
    assert cfg['code']['background22.py']==sha(bg.__file__)
    assert sha(s.__file__)=='89569246e0f8937af3d43d27bf8ce777706305c534610df018fc6b8f6a335f9e'
    root.mkdir(exist_ok=True)
    assert not (root/'done.json').exists()
    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.restype=ctypes.c_void_p
    handle=ctypes.c_void_p(kernel.OpenProcess(0x100000,False,pid))
    assert handle.value or (src/'done.json').exists()
    initial=sorted(p.stem for p in src.glob('[0-9][0-9][0-9][0-9].json'))
    initial_pin=write(root/f'start_{time.time_ns()}.json',dict(bank=PIN,code=sha(__file__),workers=n,
                       start=start,pid=pid,first=initial,prototype=sha(bg.__file__)))
    with ProcessPoolExecutor(n) as pool:
        done=consume(pool,initial)
        print('PREVIEW VERIFIED',len(done),initial_pin,flush=True)
        if handle.value:
            assert kernel.WaitForSingleObject(handle,0xffffffff)==0
            kernel.CloseHandle(handle)
        book=load(src/'done.json',sha(src/'done.json'))
        assert book['pin']==PIN and len(book['files'])==852
        assert all(sha(src/(k+'.json'))==v for k,v in book['files'].items())
        done.update(consume(pool,sorted(set(book['files'])-set(done))))
    assert done.keys()==book['files'].keys()
    print('ALL MAPS',write(root/'done.json',dict(start=start,utc=time.time(),pin=initial_pin,
                           files=done,parent=sha(src/'done.json'),code=sha(__file__))))

if __name__=='__main__':run(*map(int,sys.argv[1:]))
