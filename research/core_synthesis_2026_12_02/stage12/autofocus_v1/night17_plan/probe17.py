"""G17 synthetic data only. Use the original G16 module on the host for GPU slicing."""
import numpy as np
from rank17 import need

SEEDS = {"smoke":range(17000,17001), "dev":range(17001,17009), "holdout":range(17101,17141)}


def fixtures(seed):
    """Also supplies opening metadata separately. Do not pass either key or labels to inference."""
    n=2884
    t=np.arange(n)
    rng=np.random.default_rng(seed)
    p=int(60*rng.integers(12,36)+(0,1,2,3,17,30,58,59)[(seed-1)%8])
    gap=(2,3,6,16,59)[(seed-1)%5]
    phase=rng.uniform(0,2*np.pi)
    noise=rng.normal(0,.004,n)
    for period in (67,101):
        a=phase+2*np.pi*t/period
        base=.50+.080*np.sin(a)+noise
        for sign in (-1,1):
            one=(t==p)
            long=(p-160<=t)&(t<p-40)
            short=(p<=t)&(t<p+13)
            two=one|(t==p+gap)
            for name,delta,truth in (
                ("clean",0.,np.zeros(n,bool)),("drift",.6*t/n,np.zeros(n,bool)),
                ("repeat",((t-p)%period==0),np.zeros(n,bool)),
                ("single",one,one),("pair",two,two),("short",.55*short,short),
                ("long",.45*long,long),("mixed",one+.45*long,one|long)):
                x=base+sign*.20*delta
                need(x.min()>=0 and x.max()<=1,"synthetic range")
                yield (seed,period,sign,name),x,truth,p,gap


def residual(z):
    """Leave the central three token columns out of visual neighbour selection.
    Input one layer of row-pooled CLIP tokens [48 images,15 columns,D].
    """
    z=np.asarray(z,dtype=np.float64)
    need(z.ndim==3 and z.shape[:2]==(48,15) and np.isfinite(z).all(),"feature grid")
    norms=np.linalg.norm(z,axis=-1,keepdims=True)
    need((norms>0).all(),"zero feature")
    z=z/norms
    idx=np.arange(len(z))
    far=np.abs(idx[:,None]-idx[None,:])>=2
    dots=np.einsum("icd,jcd->cij",z,z)
    outputs={a:np.empty((48,15)) for a in ("match","wrong","global","leaky")}
    for col in range(15):
        other=np.abs(np.arange(15)-col)>1
        sim=dots[other].mean(0)
        def donors(scores):
            return np.argsort(-np.where(far,scores,-np.inf),axis=1,kind="stable")[:,:4]
        near=donors(sim)
        rows=idx[:,None]
        cost=1.-dots[col]
        outputs["match"][:,col]=cost[rows,near].mean(1)
        outputs["wrong"][:,col]=cost[rows,donors(-sim)].mean(1)
        outputs["global"][:,col]=(cost*far).sum(1)/far.sum(1)
        outputs["leaky"][:,col]=cost[rows,donors(dots[col])].mean(1)
    return outputs


def infer(x,g16,engine,encode,device):
    """Compute both original G16 tensors and matched token distances on identical renders."""
    import torch
    parts=[]
    need(x.shape==(2884,),"synthetic only")
    with torch.inference_mode():
        for phase in range(4):
            starts=np.arange(phase,len(x)-59,60)
            need(len(starts)==48,"phase")
            bank=[]
            for a in range(0,48,8):
                crop=x[starts[a:a+8,None]+np.arange(60)]
                layers=encode(engine.raster(torch.as_tensor(crop,dtype=torch.float32,device=device)))
                bank.append(torch.stack([v.mean(1) for v in layers]))
            raw=torch.cat(bank,dim=1)
            need(raw.shape[:3]==(3,48,15),"layers")
            i=torch.arange(48,device=device)
            far=(i[:,None]-i[None,:]).abs()>=2
            ref=torch.einsum("ij,ljcd->licd",far.float(),raw)
            dist=(1-torch.nn.functional.cosine_similarity(raw,ref,dim=-1)).cpu().numpy()
            maps={"G16":dist}
            for j,layer in enumerate(raw.cpu().numpy()):
                for arm,arr in residual(layer).items():
                    maps.setdefault(arm,np.empty((3,48,15)))[j]=arr
            parts.append({name:np.array([g16.project(starts,layer,len(x))[3:2880]
                          for layer in grid]) for name,grid in maps.items()})
    data={name:np.stack([v[name] for v in parts]) for name in parts[0]}
    need(all(v.shape==(4,3,2877) and np.isfinite(v).all() for v in data.values()),"projection")
    return data
