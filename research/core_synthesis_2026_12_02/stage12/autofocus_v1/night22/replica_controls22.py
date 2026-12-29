"""Offline controls using the existing public replica only. No transfer or private roster."""
import ctypes,io,sys,tarfile,time
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from public22 import (H,BASE,PREV,S0,PROBE,ARCHIVES,INPUTS,sha,load,write,encode,digest,
                      np,arrays,save,s,g,render,init,Device,signals,bg)
import phase21
from context22 import choices,intervene

BANK='4f9c69177b4953c833fa29b2ced58c9d648ae90a5c515c5d999336cbcc7f12f0'
TUNE='a5a0cdd45b79fa60558258ca707cfd5a9fa3232f25ac78141ce994919851bce4'
PANEL='b884b7685a86b25260e5a2b9e14d8aad07fc5bc43787abbb82c3842eb42136f0'
SYN='219d03bd5db172a5a0f4024717d90a1d8ded4d43d0b0081f48d77d954fb9a033'

def tuning():
    p=BASE/'vit_parallel2/data/TUNE/x.tar'
    assert sha(p)==TUNE
    keys=[]
    with tarfile.open(p,'r:') as t:
        for f in t:
            if f.isfile() and f.name.endswith('.npy'):
                keys.append(digest(np.load(io.BytesIO(t.extractfile(f).read()),allow_pickle=False)))
    assert len(keys)==len(set(keys))==48 and digest(encode(sorted(keys)))==PANEL
    return set(keys)

def code():
    return {p.name:sha(p) for p in (Path(__file__),H/'context22.py',H/'public22.py',
            H/'background22.py',Path(s.__file__),Path(phase21.__file__),PREV/'device21.py')}

def preflight():
    from common21 import env
    env()
    data=signals()
    tune=tuning()
    assert tune<=data.keys()
    cfg=load(H/'bank/recipe.json',BANK)
    assert cfg['inputs']==INPUTS and cfg['archive']==ARCHIVES and cfg['s0']==S0
    assert load(H/'synthetic_plan.json',SYN)['code']['context22.py']==sha(H/'context22.py')
    counts=Counter()
    for k,x in data.items():
        n=len(x)
        valid=np.ones(n,bool)
        for w in s.GLOBAL:
            t,a,b=bg.axes(n,w)
            assert np.array_equal(t,s.starts(n,w))
            counts['frames']+=len(t)
            counts['batches']+=(len(t)+31)//32
            counts['phase_frames']+=min(3,len(t))
            for sub in (a,b):
                pool=sub[np.linspace(0,len(sub)-1,min(len(sub),67),dtype=int)]
                m=np.minimum(64,len(pool)-np.searchsorted(pool,sub+w)+np.searchsorted(pool,sub-w,'right'))
                _,support=bg.paint(n,sub,w,np.zeros((len(sub),15)),m)
                valid&=support>=8
        counts['supported_rows']+=int(valid.any())
        counts['supported_points']+=int(valid.sum())
        counts['points']+=n
    assert counts['frames']==1446795 and counts['batches']==46575 and counts['points']==33107231
    plan=dict(utc=time.time(),s0=S0,code=code(),bank=BANK,after=SYN,tune=TUNE,panel=PANEL,
              seed=22063,widths=list(s.GLOBAL),sample='first-middle-last',counts=counts,
              only_report_original_sample=True,device=cfg['device'])
    print('CONTROLS',write(H/'controls_plan.json',plan),dict(counts))

def phase_pair(dev,x,w,t,energy):
    ix=sorted({0,len(t)//2,len(t)-1})
    q=t[ix]
    samples=g.torch.as_tensor(x[q[:,None]+np.arange(w)].astype('f'),device='cuda')
    plain=g.eng.raster(samples,box=False)
    boxed=render(x,w,q)
    assert g.torch.equal(g.torch.minimum(plain,g.eng.frame()),boxed)
    views={mode+tag:phase21.shift(im,dx,g.torch)
           for mode,im in [('axis_',boxed),('plain_',plain)]
           for tag,dx in [('base',0),('dup',0),('left',-8),('right',8)]}
    layers,rec=dev.batch(g.torch.cat(list(views.values())))
    out={f't{w}':q}
    for l,vals in layers.items():
        parts=dict(zip(views,np.split(vals,len(views))))
        for mode in ('axis_','plain_'):
            assert np.array_equal(parts[mode+'base'],parts[mode+'dup'])
        out.update({tag+f'{w}_{l}':v for tag,v in parts.items()})
    rec.update(axis=digest(q),max_abs=float(np.max(abs(out[f'axis_base{w}_4']-energy[ix]))))
    assert rec['max_abs']<=.001
    return out,rec

def wait(tag):
    pid=int((H/(tag+'.pid')).read_text())
    api=ctypes.windll.kernel32
    api.OpenProcess.restype=ctypes.c_void_p
    handle=ctypes.c_void_p(api.OpenProcess(0x100000,False,pid))
    if not (H/(tag+'.exit')).exists():
        print('QUEUED after',tag,pid,flush=True)
        assert handle and api.WaitForSingleObject(handle,0xffffffff)==0
    if handle:
        api.CloseHandle(handle)
    p=H/(tag+'.exit')
    result=load(p,sha(p))
    assert result['log']==sha(H/(tag+'.log'))
    return result

def run(plan,tag):
    cfg=load(H/'controls_plan.json',plan)
    assert cfg['code']==code() and cfg['bank']==BANK
    req=H/(tag+'.request')
    assert load(req,sha(req))['args'][-1]==SYN
    prior=wait(tag)
    bank=H/'bank'
    book=load(bank/'done.json',sha(bank/'done.json'))
    assert book['pin']==BANK and len(book['files'])==852
    data=signals()
    tune=tuning()
    order=sorted(data,key=lambda k:(-len(data[k]),k))
    assert digest(encode(order))==load(bank/'recipe.json',BANK)['order']
    root=H/'controls'
    root.mkdir(exist_ok=True)
    assert not (root/'done.json').exists()
    start=time.time()
    assert init([])==cfg['device']
    with g.torch.inference_mode():
        dev=Device()
        assert dev.blank==load(PREV/'smoke1/done.json',PROBE)['blank']
        recipe=dict(plan=plan,bank=sha(bank/'done.json'),code=code(),blank=dev.blank)
        p=root/'recipe.json'
        if not p.exists():
            write(p,recipe)
        pin=sha(p)
        assert load(p,pin)==recipe
        receipts={}
        for i in sorted(range(len(order)),key=lambda j:order[j] not in tune):
            name=f'{i:04}'
            k=order[i]
            x=data[k]
            src=book['files'][name]
            r=load(bank/(name+'.json'),src)
            assert r['signal']==k and r['pin']==BANK
            meta=root/(name+'.json')
            path=root/(name+'.npz')
            if meta.exists():
                row=load(meta,sha(meta))
                assert row['pin']==pin and row['parent']==src and row['output']==sha(path)
            else:
                wall=time.monotonic()
                cpu=time.process_time()
                z=arrays(bank/(name+'.npz'),r['output'])
                out,phase,ctx={},{},{}
                rng=np.random.Generator(np.random.PCG64(cfg['seed']))
                for w in s.GLOBAL:
                    t=z[f't{w}']
                    assert np.array_equal(t,s.starts(len(x),w))
                    e=z[f'energy{w}']
                    part,phase[w]=phase_pair(dev,x,w,t,e)
                    out.update(part)
                    if k in tune:
                        for j,donors in choices(t,w,e):
                            cell=dict(index=j,donors=donors)
                            if donors:
                                cell.update(intervene(render(x,w,t[[j,*donors]]),dev,g,rng))
                            ctx[f'{w}/{j}']=cell
                if path.exists():
                    old=arrays(path,sha(path))
                    assert old.keys()==out.keys() and all(digest(v)==digest(old[a]) for a,v in out.items())
                else:
                    save(path,out)
                write(meta,dict(pin=pin,parent=src,output=sha(path),phase=phase,controls=ctx,
                    utc=time.time(),cpu=time.process_time()-cpu,wall=time.monotonic()-wall,
                    vram=g.torch.cuda.max_memory_allocated()))
            receipts[name]=sha(meta)
            if len(receipts) in (1,48) or len(receipts)%100==0:
                print('controls',len(receipts),len(data),round(time.time()-start,2),flush=True)
        assert receipts.keys()==book['files'].keys()
        print('DONE',write(root/'done.json',dict(pin=pin,files=receipts,start=start,utc=time.time(),prior=prior)))

if __name__=='__main__':
    if len(sys.argv)==1:
        preflight()
    else:
        run(*sys.argv[1:])
