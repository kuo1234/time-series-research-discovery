"""Blind synthetic replay: use no annotations, raw samples, case keys or real baselines."""
import os,sys,time,ctypes
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
                  NUMEXPR_NUM_THREADS='1',NUMPY_MADVISE_HUGEPAGE='0',CUDA_VISIBLE_DEVICES='')
H=Path(__file__).resolve().parent
sys.path[:0]=[str(H),str(H.parent/'exp21/night21'),str(H.parent/'night21'),str(H.parent/'night22_plan')]
from common21 import s,np,env,load,sha,digest,save,arrays,write,encode
import background22 as bg
from context22 import choices

PLAN='219d03bd5db172a5a0f4024717d90a1d8ded4d43d0b0081f48d77d954fb9a033'
SRC=H/'synthetic'
DEST=H/'fixture_read'
CROPS=(540,600,660)

def readout(z,i,n):
    result={}
    for field in ('energy','signed'):
        bank={w:(z[f't{w}'],z[f'{field}{w}'][i]) for w in s.GLOBAL}
        for w,(t,x) in bank.items():
            assert t.dtype==np.int64 and np.array_equal(t,s.starts(n,w))
            assert x.shape==(len(t),15,30) and x.dtype==np.float32 and np.isfinite(x).all()
        for name,seg in [('P',False),('T',True)]:
            result[f'{field}_{name}']=np.maximum.reduce([s.views(n,w,x,seg)[0] for w,(_,x) in bank.items()])
        for cap in ((64,) if n==1440 else (8,16,64)):
            views=bg.context(n,bank,cap=cap)
            for w,(v,count) in views.items():
                result[f'{field}_{w}_{cap}']=v
                if field=='energy':
                    result[f'count{w}_{cap}']=count.astype(np.int64)
                else:
                    assert np.array_equal(count,result[f'count{w}_{cap}'])
            # No synthetic J14 exists. Only the penalty strength is identifiable.
            result[f'{field}_penalty_{cap}']=bg.revise(np.zeros(n),views)[1]
        if n==1440:
            assert not result[f'{field}_penalty_64'].any()
            for a in CROPS:
                for w in (15,30):
                    t=z[f'z{a}_t{w}']
                    x=z[f'z{a}_{field}{w}'][i]
                    assert t.dtype==np.int64 and np.array_equal(t,s.starts(120,w))
                    assert x.shape==(len(t),15,30) and x.dtype==np.float32 and np.isfinite(x).all()
                    result[f'{field}_z{a}_{w}']=s.views(120,w,x)[0]
                result[f'{field}_z{a}_both']=np.minimum(result[f'{field}_z{a}_15'],result[f'{field}_z{a}_30'])
    assert all(np.isfinite(v).all() for v in result.values())
    return result

def controls(z,indices,rec):
    seen=set()
    for i in indices:
        for w in s.GLOBAL:
            for j,donors in choices(z[f't{w}'],w,z[f'energy{w}'][i]):
                key=f'{i}/{w}/{j}'
                seen.add(key)
                cell=rec[key]
                assert cell['index']==j and cell['donors']==donors
                if not donors:
                    assert set(cell)=={'index','donors'}
                    continue
                assert len(cell['center'])==len(cell['batch'])==64 and len(cell['brightness'])==11
                assert set(cell['rows'])=={f'{l}/{c}' for l in (4,8) for c in (1,3,5,'edge')}
                for r in cell['rows'].values():
                    v=np.asarray(r['values'])
                    assert v.shape==(3,3) and np.isfinite(v).all() and v.min()>=-1e-4 and v.max()<=2.0001
                    assert abs(r['base'])<1e-4 and r['base']==r['repost']
                    assert np.array_equal(np.median(v,axis=0),r['medians'])
    assert seen==rec.keys()

def part(job):
    env()
    tag,pin,h,source,indices,reverse=job
    start=time.process_time()
    rec=load(SRC/(tag+'.json'),h)
    n,rows=source['n'],source['rows']
    assert (rec['pin'],rec['input'],rec['width'],rec['rows'])==(pin,source['h'],n,rows)
    z=arrays(SRC/(tag+'.npz'),rec['output'])
    names=[('',w) for w in s.GLOBAL]
    if n==1440:
        names.extend((f'z{a}_',w) for a in CROPS for w in (15,30))
    assert set(z)=={f'{name}{f}{w}' for name,w in names for f in ('t','energy','signed')}
    assert len(rec['images'])==sum(len(z[f'{name}t{w}']) for name,w in names)
    assert all(len(v)==64 for v in rec['images'])
    for name,w in names:
        assert all(z[f'{name}{f}{w}'].shape[0]==rows for f in ('energy','signed'))
    controls(z,indices,rec['controls'])
    order=range(rows-1,-1,-1) if reverse else range(rows)
    parts={i:readout(z,i,n) for i in order}
    data={key:np.stack([parts[j][key] for j in range(rows)]) for key in parts[0]}
    p=DEST/(tag+'.npz')
    if not reverse and not p.exists():
        save(p,data)
    out=sha(p)
    expected=arrays(p,out)
    assert expected.keys()==data.keys()
    for key,v in data.items():
        old=expected[key]
        assert v.dtype==old.dtype and v.shape==old.shape and digest(v)==digest(old)
    return tag,dict(source=h,output=out,rows=rows,fields={a:digest(v) for a,v in data.items()}),time.process_time()-start

def run(tag,workers):
    env()
    assert tag=='synthetic1' and 0<workers<=min(4,os.cpu_count()-2)
    plan=load(H/'synthetic_plan.json',PLAN)
    assert all(sha(H/k)==v for k,v in plan['code'].items())
    inputs=load(H/'fixture_data/index.json',plan['index'])
    assert len(inputs)==412 and sum(v['rows'] for v in inputs.values())==13140
    DEST.mkdir(exist_ok=True)
    assert not (DEST/'done.json').exists()
    req=H/(tag+'.request')
    assert load(req,sha(req))['args'][-1]==PLAN
    pin=write(DEST/f'start_{time.time_ns()}.json',dict(plan=PLAN,workers=workers,utc=time.time(),
        script=sha(__file__),reader=sha(s.__file__),request=sha(req)))
    exitfile=H/(tag+'.exit')
    if not exitfile.exists():
        api=ctypes.windll.kernel32
        api.OpenProcess.restype=ctypes.c_void_p
        handle=ctypes.c_void_p(api.OpenProcess(0x100000,False,int((H/(tag+'.pid')).read_text())))
        print('QUEUED',tag,workers,pin,flush=True)
        assert handle and api.WaitForSingleObject(handle,0xffffffff)==0
        api.CloseHandle(handle)
    start=time.time()
    ex=load(exitfile,sha(exitfile))
    assert ex['code']==0 and ex['log']==sha(H/(tag+'.log'))
    parent=sha(SRC/'done.json')
    book=load(SRC/'done.json',parent)
    assert load(SRC/'recipe.json',book['pin'])['plan']==PLAN
    assert inputs.keys()==book['files'].keys()
    cpu=0
    result={}
    with ProcessPoolExecutor(workers) as pool:
        for reverse in (False,True):
            jobs=((k,book['pin'],book['files'][k],inputs[k],plan['panel'].get(k,[]),reverse)
                  for k in sorted(inputs,reverse=reverse))
            for j,(k,rec,seconds) in enumerate(pool.map(part,jobs),1):
                cpu+=seconds
                if reverse:
                    assert result[k]==rec
                else:
                    result[k]=rec
                if j==1 or j%25==0:
                    print('READ',reverse,j,len(inputs),round(time.time()-start,2),flush=True)
    assert set(result)=={p.stem for p in DEST.glob('*.npz')}
    print('SEALED',write(DEST/'done.json',dict(start=start,utc=time.time(),cpu=cpu,files=result,
          parent=parent,pin=pin,code=sha(__file__),plan=PLAN,reverse=True)))

if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
