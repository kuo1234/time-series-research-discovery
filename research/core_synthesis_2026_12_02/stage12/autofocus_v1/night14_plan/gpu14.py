"""Frozen CLIP P3 synthetic pilot and blind reference kernel. No real-series loader."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import numpy as np
from deps14 import cf, digest

PINS = {"eng.py":"e094cead6ac3a0bba3a764b2433219b34688133d61d85bf688bf9fa83b748bee",
        "frame.npy":"276b3d28a66870ae179373a3cb4f602c1a9fe638b6f2722756e4f4e51a3b4ae9",
        "weights":"f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840"}


def references(images,starts,i,col,width,boxes):
    """Use the same disjoint candidate set for all arms. Caller supplies CPU rasters."""
    st = np.asarray(starts,dtype=int)
    if (images.shape!=(len(st),240,240) or not 0<=i<len(st) or not 0<=col<15
            or width not in (60,240) or not np.isfinite(images).all() or (np.diff(st)<=0).any()):
        raise ValueError("grid")
    pool = []
    for j,a in enumerate(st):
        if (abs(int(a-st[i]))<width or (pool and a<st[pool[-1]]+width)
                or any(a<b and a+width>l for l,b in boxes)):
            continue
        pool.append(j)
    # Split physical time, not the list of surviving nearest neighbors.
    thirds = np.array_split(np.arange(len(st)),3)
    groups = [[int(j) for j in g if j in pool] for g in thirds]
    if any(len(g)<2 for g in groups):
        return None
    flank = np.abs(np.arange(240)//16-col)>1
    center = np.arange(240)//16==col
    def distance(j,mask):
        return float(np.mean((images[j][:,mask].astype(float)-images[i][:,mask])**2))
    flank_d = {j:distance(j,flank) for j in pool}
    center_d = {j:distance(j,center) for j in pool}
    def near(j):
        return flank_d[j],int(st[j])
    choices = dict(early=sorted(pool,key=near)[:6],
                   late=sorted(pool,key=lambda j:(flank_d[j],-int(st[j])))[:6],
                   random=np.random.default_rng(14).permutation(pool)[:6].tolist(),
                   spread=[],recall=[])
    for g in groups:
        order = sorted(g,key=near)
        choices["spread"].extend(order[:2])
        shortlist = order[1:max(2,(len(order)+1)//2)]
        copy = min(shortlist,key=lambda j:(center_d[j],*near(j)))
        choices["recall"].extend([order[0],copy])
    return choices,center_d,flank_d


def probe(images,starts,i,col,width,boxes,encode,device):
    """Batch of two pairs per call, compatible with the frozen NIGHT13 hooks."""
    import torch
    groups = references(images,starts,i,col,width,boxes)
    if groups is None:
        return dict(status="NO_SIX",forward_images=0)
    choices,dc,df = groups
    arms = {}
    for name,js in choices.items():
        votes,nets = [],[]
        for j in range(0,6,2):
            target = torch.from_numpy(images[[i,i]]).to(device)
            donor = torch.from_numpy(images[js[j:j+2]]).to(device)
            pair = cf.paired(target,donor,col,encode)
            checks = pair["passed"]
            route = checks[:,0] if width==60 else checks[:,1:].all(axis=1)
            votes.extend(route.tolist())
            nets.extend(pair["net"].tolist())
        central = np.array([dc[j] for j in js])
        repeated = int((central<=max(1e-12,.1*float(np.median(central)))).sum())
        passed = sum(votes)>=4
        arms[name] = dict(donors=js,flank=[df[j] for j in js],central=central.tolist(),
                          votes=votes,net=nets,near_copies=repeated,pass4=passed,
                          pass_veto=passed and repeated<2)
    return dict(status="OK",arms=arms,forward_images=5*6*8)


def setup(engfile,weight,device):
    os.environ.update(NX_DEV=device,HF_HUB_OFFLINE="1")
    for name,path in (("eng.py",engfile),("frame.npy",engfile.with_name("frame.npy")),("weights",weight)):
        if digest(path)!=PINS[name]:
            raise ValueError("check "+name)
    import torch
    import open_clip
    spec = importlib.util.spec_from_file_location("eng",engfile)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    torch.manual_seed(14)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = open_clip.create_model("ViT-B-16-plus-240",pretrained=str(weight),device=device,
                                 precision="fp32").requires_grad_(False).eval()
    net.visual.output_tokens = True
    store = {}
    blocks = net.visual.transformer.resblocks
    if len(blocks)!=12:
        raise ValueError("model")
    for layer in (4,8,12):
        blocks[layer-1].register_forward_hook(lambda m,x,y,k=layer:store.__setitem__(k,y.detach()))
    def encode(images):
        if images.shape!=(8,240,240) or not torch.is_inference_mode_enabled():
            raise ValueError("FP32 8-view batches required")
        net.encode_image(images[:,None].expand(-1,3,-1,-1))
        result = []
        for layer in (4,8,12):
            h = store.pop(layer)
            if h.shape[0]==226:
                h = h.transpose(0,1)
            if h.shape!=(8,226,896):
                raise ValueError("token shape")
            result.append(torch.nn.functional.normalize(h[:,1:],dim=-1).reshape(8,15,15,896))
        return result
    return engine,encode


def fixtures(sign,offset):
    # Synthetic image generator only. The predictor never sees these arrays.
    t = np.arange(2880)
    cycle = np.arange(60)
    b = np.tile(.5+.062*np.sin(2*np.pi*cycle/60)+.018*np.cos(2*np.pi*cycle/15),48)
    p = 25*60+offset
    pulse = sign*.36
    repeated = (t-p)%120==0
    step = b+sign*.15*(abs(t-p)<=40)
    for name,z in [("flat_control",b),("single",b+pulse*(t==p)),
                   ("double",b+pulse*((t==p)|(t==p+2))),
                   ("regular",b+pulse*repeated),("late_regular",b+pulse*(repeated&(t>=120))),
                   ("changed_regular",b+.5*pulse*repeated+.5*pulse*(t==p)),
                   ("regular83",b+pulse*((t-p)%83==0)),
                   ("seam",b+sign*.20*((t>=p)&(t<p+30))),
                   ("background",b+sign*.12*(abs(t-p)<30)),
                   ("mixed_short",step+sign*.24*(t==p))]:
        yield name,z,p,60
    yield "step",step,p,240
    yield "mixed_long",step+sign*.24*(t==p),p,240


def main():
    p = argparse.ArgumentParser()
    p.add_argument("engine",type=Path)
    p.add_argument("weights",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--all-columns",action="store_true")
    p.add_argument("--reverse",action="store_true")
    args = p.parse_args()
    eng,encode = setup(args.engine,args.weights,args.device)
    import torch
    cases = [(sign,off,*case) for sign in (-1,1)
             for off in (range(2,60,4) if args.all_columns else (30,))
             for case in fixtures(sign,off)]
    with args.out.open("x") as stream,torch.inference_mode():
        for sign,off,name,z,p,w in cases[::-1] if args.reverse else cases:
            st = eng.starts_of(len(z),w,60,tail=True)
            eligible = [i for i,a in enumerate(st) if a<=p<a+w]
            i = min(eligible,key=lambda j:(abs(2*(p-st[j])-w+1),st[j]))
            col = cf.column(int(p-st[i]),w)
            pixels = eng.raster(torch.as_tensor(z[st[:,None]+np.arange(w)].astype("f"),
                                                 device=args.device)).cpu().numpy()
            # Same exclusion for every case, no true event boundaries in the selector.
            ans = probe(pixels,st,i,col,w,[],encode,args.device)
            row = dict(case=name,sign=sign,offset=off,width=w,column=col,**ans)
            stream.write(json.dumps(row,allow_nan=False,sort_keys=True)+"\n")
    print("SYNTHETIC_ONLY",len(cases),digest(args.out))


if __name__=="__main__":
    main()
