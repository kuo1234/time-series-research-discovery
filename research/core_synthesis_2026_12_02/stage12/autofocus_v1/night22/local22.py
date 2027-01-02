"""GB10 only: missing local windows, axis control, and the sealed tuning panel."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common22 import *
from receive22 import S0
from device21 import Device,init,g,render,fp
from context22 import choices,intervene
import phase21

def jobs(rows):
    plan={}
    for k,d in sorted(rows.items()):
        for a in d['extra']:
            assert 0<=a<=d['n']-120
            name=digest(encode([d['signal'],a]))
            plan.setdefault(name,[k,a])
    assert len(plan)==4231
    return plan

def zoom(dev,x):
    axes={w:s.starts(120,w) for w in s.ZOOM}
    im=g.torch.cat([render(x,w,t) for w,t in axes.items()])
    assert len(im)==25
    layers,rec=dev.batch(im)
    out={}
    offset=0
    for w,t in axes.items():
        out[f't{w}']=t
        for l,v in layers.items():
            out[f'w{w}_l{l}']=v[offset:offset+len(t)]
        offset+=len(t)
    return out,rec

def noaxis(dev,x):
    out,logs={},{}
    for w in s.GLOBAL:
        t=s.starts(len(x),w)
        q=t[sorted({0,len(t)//2,len(t)-1})]
        out[f't{w}']=q
        samples=g.torch.as_tensor(x[q[:,None]+np.arange(w)].astype('f'),device='cuda')
        im=g.eng.raster(samples,box=False)
        assert g.torch.equal(g.torch.minimum(im,g.eng.frame()),render(x,w,q))
        for tag,d in (('left',-8),('right',8),('base',0),('dup',0)):
            z,logs[f'{w}/{tag}']=dev.batch(phase21.shift(im,d,g.torch))
            for l,v in z.items():
                out[f'{tag}{w}_{l}']=v
    return out,logs

def context(dev,x,row):
    z=arrays(OLD/'g21'/(row['key']+'.npz'),row['energy'])
    rng=np.random.Generator(np.random.PCG64(22063))
    out={}
    for w in s.GLOBAL:
        t=z[f't{w}']
        assert np.array_equal(t,s.starts(len(x),w))
        for i,donors in choices(t,w,z[f'w{w}_l4']):
            rec=dict(index=i,donors=donors)
            if donors:
                rec.update(intervene(render(x,w,t[[i,*donors]]),dev,g,rng))
            out[f'{w}/{i}']=rec
    return out

def run(stage):
    assert stage in ('windows','context','noaxis')
    cfg=frozen(S0)
    idx=roster(cfg)
    data=load(OLD/"render/index.json",cfg['render'])
    if stage=='windows':
        plan=jobs(idx)
    else:
        panel=load(H/'context_keys.json',cfg['tuning']) if stage=='context' else load(OLD/'render/sample.json',cfg['sample'])
        assert len(panel)==len(set(panel))==(48 if stage=='context' else 42)
        plan={k:[k,None] for k in panel}
    start=time.time()
    root=H/stage
    root.mkdir(exist_ok=True)
    assert not (root/'done.json').exists()
    code={p:sha(H/p) for p in ('local22.py','context22.py','receive22.py')}
    allow=[OLD/'render',root]
    if stage=='context':
        allow.append(OLD/'g21')
    parent=load(OLD/'g21/done.json',cfg['books']['g21'])
    ref=load(OLD/'g21/recipe.json',parent['recipe'])
    assert ref['device']==cfg['device'] and ref['index']==cfg['render']
    device=init(allow)
    assert device==cfg['device']
    with g.torch.inference_mode():
        dev=Device()
        assert dev.blank==ref['blank']
        pin=check(root/'recipe.json',dict(code=code,s0=S0,stage=stage,plan=digest(encode(plan)),
                  render=cfg['render'],device=device,blank=dev.blank))
        receipts={}
        last=None
        for name,(k,a) in plan.items():
            m=root/(name+'.json')
            p=root/(name+'.npz')
            d=data[k]
            if m.exists():
                r=load(m,sha(m))
                assert r['pin']==pin and r['signal']==d['signal'] and r['job']==[k,a]
                assert stage=='context' or sha(p)==r['out']
            else:
                t0=time.monotonic()
                cpu=time.process_time()
                if k!=last:
                    x=arrays(OLD/'render'/(k+'.npz'),d['raster'])['x']
                    assert digest(x)==d['signal']==idx[k]['signal'] and x.shape==(d['n'],)
                    last=k
                result=None
                if stage=='context':
                    log=context(dev,x,dict(idx[k],key=k))
                elif stage=='noaxis':
                    out,log=noaxis(dev,x)
                    result=stash(p,out)
                else:
                    out,log=zoom(dev,x[a:a+120])
                    if not receipts:
                        out2,log2=zoom(dev,x[a:a+120])
                        assert log==log2 and all(digest(v)==digest(out2[f]) for f,v in out.items())
                    result=stash(p,out)
                write(m,dict(pin=pin,signal=d['signal'],job=[k,a],out=result,log=log,utc=time.time(),
                     vram=g.torch.cuda.max_memory_allocated(),cpu=time.process_time()-cpu,wall=time.monotonic()-t0))
            receipts[name]=sha(m)
            if len(receipts)==1 or len(receipts)%100==0:
                print(stage,len(receipts),len(plan),round(time.time()-start,2),flush=True)
        print('GPU',stage,write(root/'done.json',dict(start=start,utc=time.time(),pin=pin,files=receipts)))

if __name__=='__main__':run(*sys.argv[1:])
