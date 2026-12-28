"""No-label smoke test: hook axes, pixel geometry, slot sensitivity and long-file I/O."""
import sys,time,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from device21 import H,init,Device,render,g,s,np,PEER,digest
from common21 import load,write,arrays,save,check_bank,sha

def independent(x,ref):
    z=x.double().cpu().numpy()-ref.double().cpu().numpy()
    v=np.empty((len(z),15,30))
    for i in range(15):
        for j in range(15):
            v[:,i,j]=np.linalg.norm(z[:,j,i],axis=-1)
            near=[np.linalg.norm(z[:,j,i]-z[:,j,k],axis=-1) for k in [i-1,i+1] if 0<=k<15]
            v[:,i,j+15]=np.mean(near,axis=0)
    return v

def layout(x,dev,root):
    t=g.torch
    im=render(x,60,np.arange(32)*30)
    captured={}
    def capture(l):
        def hook(module,inputs,out):
            assert tuple(out.shape) in ((32,226,896),(226,32,896))
            captured[l]=out.transpose(0,1) if len(out)==226 else out
        return hook
    blocks=g.net.visual.transformer.resblocks
    hooks=[blocks[l-1].register_forward_hook(capture(l)) for l in s.LAYERS]
    zs=g.encode(im)
    for h in hooks:
        h.remove()
    slow={}
    for l,z,b in zip(s.LAYERS,zs,dev.ref):
        raw=captured[l][:,1:]
        idx=t.arange(15,device=z.device)
        ref=g.F.normalize(raw,dim=-1)[:,idx[:,None]*15+idx]
        assert t.equal(z,ref)
        actual=s.describe(z,b,t).cpu().numpy()
        err=float(abs(independent(z[:2],b)-actual[:2]).max())
        assert err<2e-6
        slow[str(l)]=err
    save(root/"tokens.npz",{**{str(l):z[:2].cpu().numpy() for l,z in zip(s.LAYERS,zs)},
                           **{f"blank{l}":z.cpu().numpy() for l,z in zip(s.LAYERS,dev.ref)}})
    diff={}
    for batch in (32,7,1):
        ref=g.encode(dev.white[:batch])
        by=[g.encode(m) for m in im.split(batch)]
        for i,l in enumerate(s.LAYERS):
            z=t.cat([a[i] for a in by])
            v=s.describe(z,ref[i][:1],t).cpu().numpy()
            base=s.describe(zs[i],dev.ref[i],t).cpu().numpy()
            a,c=s.depth(base),s.depth(v)
            order=lambda u:np.argsort(u.ravel(),kind="stable")
            diff[f"{batch}/{l}"]=dict(token=float((z-zs[i]).abs().max()),profile=float(abs(v-base).max()),
                ranks=int((order(a)!=order(c)).sum()),peaks=int((a.argmax(1)!=c.argmax(1)).sum()))
            if batch==32:
                assert t.equal(z,zs[i]) and np.array_equal(v,base)
        del by
    print("HOOK",slow,diff,flush=True)
    return dict(slow=slow,batch=diff,sample=sha(root/"tokens.npz"))

def pixels():
    rows={}
    for w in (15,30,60,240,960):
        probes=[0,w//2,w-1]
        x=np.full((4,w),.25,"f")
        x[np.arange(3),probes]=.75
        y=g.eng.raster(g.torch.as_tensor(x,device="cuda")).cpu().numpy()
        assert (y[3,179:181,5:-5]<.4).all() and (y[3,175:178,5:-5]>.99).all()
        cols=[]
        for i,p in enumerate(probes):
            c=np.flatnonzero((y[i,58:90]<y[3,58:90]).any(axis=0))
            # The axes can obscure a subpixel pulse at the extreme edge.
            x0=min(239,240*p//(w-1))
            if len(c):
                assert min(abs(c-x0))<=2
            else:
                assert i!=1
            cols.append(len(set(c//16)))
        rows[str(w)]=cols
    return rows

def run(name,idx):
    root=H/name
    root.mkdir()
    paths=[root,H/"probe.npz"]
    if not PEER:
        paths.append(H/"render")
    device=init(paths)
    start=time.time()
    with g.torch.inference_mode():
        dev=Device()
        x=arrays(H/"probe.npz",idx[0])["x"]
        test=layout(x,dev,root)
        cross=pixels()
        print("PULSE",cross)
        for local,x0 in [(True,x[:120]),(False,x)]:
            w=s.ZOOM if local else s.GLOBAL
            b,_=dev.bank(x0,local)
            proto=s.extract(g,x0,w)
            assert check_bank(b,len(x0),local)==check_bank(proto,len(x0),local)
            # All three zoom widths may share one forward only with a fixed new slot rule.
            im=g.torch.cat([render(x0,v,s.starts(len(x0),v)) for v in w])
            if local:
                z,_=dev.batch(im)
                packed=all(np.array_equal(z[l],np.concatenate([b[v][1][l] for v in w])) for l in s.LAYERS)
            save(root/("zoom.npz" if local else "global.npz"),
                 {f"{v}_{l}":a for v,(_,d) in b.items() for l,a in d.items()})
        print("PROTO exact; packed zoom equality",packed)
        longest={}
        if not PEER:
            index=load(H/"render/index.json",idx[1])
            k=max(sorted(index),key=lambda a:index[a]["n"])
            d=index[k]
            x=arrays(H/"render"/(k+".npz"),d["raster"])["x"]
            assert len(x)==900000 and digest(x)==d["signal"]
            import resource
            for w in s.GLOBAL:
                t=s.starts(len(x),w)
                g.torch.cuda.reset_peak_memory_stats()
                t0=time.monotonic()
                z={l:np.empty((len(t),15,30),"f") for l in s.LAYERS}
                for j in range(0,len(t),32):
                    q=t[j:j+32]
                    out,r=dev.batch(render(x,w,q))
                    for l,v in out.items():
                        z[l][j:j+len(q)]=v
                t1=time.monotonic()
                p=root/f"long{w}.npz"
                h=save(p,{str(l):a for l,a in z.items()})
                assert all(np.array_equal(v,z[int(l)]) for l,v in arrays(p,h).items())
                longest[str(w)]=dict(frames=len(t),wall=t1-t0,io=time.monotonic()-t1,size=p.stat().st_size,
                    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,vram=g.torch.cuda.max_memory_allocated(),pin=h)
                print("LONG",w,longest[str(w)],flush=True)
    print("SMOKE",write(root/"done.json",dict(device=device,blank=dev.blank,probe=idx[0],test=test,
            cross=cross,packed=packed,longest=longest,start=start,utc=time.time())))

if __name__=="__main__":
    run(sys.argv[1],sys.argv[2:])
