"""Synthetic L4 banks. The process reads anonymous rows and a fixed context panel."""
import sys,ctypes,time,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from public22 import (H,PREV,PROBE,s,init,g,np,digest,encode,sha,write,load,save,arrays,
                      render,Device,fp,project,layer4)
from context22 import choices,intervene

def axes(n):
    for w in s.GLOBAL:
        yield '',0,w,s.starts(n,w).astype('<i8')
    if n==1440:
        for start in (540,600,660):
            for w in (15,30):
                yield f'z{start}_',start,w,s.starts(120,w).astype('<i8')

def extract(dev,x):
    rows,n=x.shape
    result={}
    logs=[]
    for prefix,a,w,t in axes(n):
        result[prefix+f't{w}']=t
        e=np.empty((rows,len(t),15,30),'f')
        u=np.empty_like(e)
        for j,i in enumerate(t):
            pixels=g.torch.as_tensor(x[:,a+i:a+i+w].astype('f'),device='cuda')
            im=g.torch.cat([g.eng.raster(pixels),dev.white[rows:]])
            z=layer4(g,im)
            strength=s.describe(z[:rows],dev.ref[0],g.torch)
            e[:,j]=strength.cpu().numpy()
            u[:,j]=project(z[:rows].contiguous().cpu().numpy(),dev.blank_cpu)[0]
            logs.append(fp(im))
            if j==0 and a==0:
                assert g.torch.equal(z,g.encode(im)[0])
        result[prefix+f'energy{w}']=e
        result[prefix+f'signed{w}']=u
    return result,logs

def controls(x,z,indices,dev):
    out={}
    for i in indices:
        rng=np.random.Generator(np.random.PCG64(22063))
        for w in s.GLOBAL:
            t=z[f't{w}']
            for j,donors in choices(t,w,z[f'energy{w}'][i]):
                cell=dict(index=j,donors=donors)
                if donors:
                    images=render(x[i],w,t[[j,*donors]])
                    cell.update(intervene(images,dev,g,rng))
                out[f'{i}/{w}/{j}']=cell
    return out

def run(pid,plan):
    cfg=load(H/'synthetic_plan.json',plan)
    assert cfg['device']==PROBE and all(sha(H/k)==v for k,v in cfg['code'].items())
    root=H/'synthetic'
    src=H/'fixture_data'
    jobs=load(src/'index.json',cfg['index'])
    root.mkdir(exist_ok=True)
    assert len(jobs)==412 and not (root/'done.json').exists()
    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.restype=ctypes.c_void_p
    job=kernel.OpenProcess(0x100000,False,int(pid))
    if job and not (H/'bank/done.json').exists():
        print('QUEUED after public GPU',pid,plan,flush=True)
        assert kernel.WaitForSingleObject(ctypes.c_void_p(job),0xffffffff)==0
    if job:
        kernel.CloseHandle(ctypes.c_void_p(job))
    prior=load(H/'bank/done.json',sha(H/'bank/done.json'))
    assert len(prior['files'])==852
    assert prior['pin']=='4f9c69177b4953c833fa29b2ced58c9d648ae90a5c515c5d999336cbcc7f12f0'
    assert shutil.disk_usage(H).free>45_000_000_000
    print('Starting synthetic controls',flush=True)
    start=time.time()
    device=init([])
    prev=load(PREV/'smoke1/done.json',PROBE)
    assert device==prev['device']
    with g.torch.inference_mode():
        dev=Device()
        dev.blank_cpu=dev.ref[0].contiguous().cpu().numpy()
        assert dev.blank==prev['blank']
        recipe=dict(plan=plan,bank=sha(H/'bank/done.json'),device=device,blank=dev.blank)
        path=root/'recipe.json'
        if not path.exists():
            write(path,recipe)
        pin=sha(path)
        assert load(path,pin)==recipe
        receipts={}
        # Include a control and a long case early for operational validation.
        order=sorted(jobs,key=lambda k:(k not in cfg['panel'],-jobs[k]['n'],k))
        for key in order:
            meta=jobs[key]
            r=root/(key+'.json')
            output=root/(key+'.npz')
            if r.exists():
                v=load(r,sha(r))
                assert v['pin']==pin and v['input']==meta['h'] and v['output']==sha(output)
            else:
                x=arrays(src/(key+'.npz'),meta['h'])['x']
                assert x.shape==(meta['rows'],meta['n'])
                t0=time.monotonic()
                cpu=time.process_time()
                z,images=extract(dev,x)
                if output.exists():
                    old=arrays(output,sha(output))
                    assert old.keys()==z.keys() and all(digest(old[k])==digest(v) for k,v in z.items())
                else:
                    save(output,z)
                ctl=controls(x,z,cfg['panel'].get(key,[]),dev)
                write(r,dict(pin=pin,input=meta['h'],output=sha(output),controls=ctl,images=images,
                             rows=len(x),width=meta['n'],cpu=time.process_time()-cpu,
                             wall=time.monotonic()-t0,utc=time.time(),vram=g.torch.cuda.max_memory_allocated()))
            receipts[key]=sha(r)
            if len(receipts)==1 or len(receipts)%10==0:
                print('synthetic',len(receipts),len(jobs),round(time.time()-start,2),flush=True)
        print('SYNTHETIC',write(root/'done.json',dict(start=start,utc=time.time(),pin=pin,files=receipts)))

if __name__=='__main__':run(*sys.argv[1:])
