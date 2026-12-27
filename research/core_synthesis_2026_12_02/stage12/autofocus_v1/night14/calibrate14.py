"""Independent synthetic normals for P2c. No study data, no model fitting."""
import importlib.util
import os
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'night14_plan'))
from curves14 import old, weak, priority, greedy
from deps14 import io13, digest
from gpu14 import PINS


def measure(ink):
    u, valid = weak(ink)
    ids = greedy(priority(u,valid & (u>=.995) & (old.s.strength(ink)>=3)),2)
    return u[ids]


def cutoff(maxima, q):
    if not len(maxima):
        raise ValueError('empty calibration set')
    return float(np.quantile(maxima,q,method='higher'))


def background(seed,kind):
    rng = np.random.default_rng(seed)
    t = np.arange(2400)
    period = int(rng.integers(37,121))
    x = .5+.11*np.sin(2*np.pi*t/period+rng.uniform(-3,3))
    if kind=='drift':
        x += .20*(t/t.size-.5)+.025*rng.normal(size=len(t))
    elif kind=='periodic':
        x += .21*(t%period==0)
    return x+rng.normal(0,.012,size=len(t))


def setup(root):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(1)
    os.environ.update(NX_DEV='cpu', HF_HUB_OFFLINE='1')
    eng,weight = root/'code/eng.py',root/'clip.safetensors'
    for k,p in [('eng.py',eng),('frame.npy',eng.with_name('frame.npy')),('weights',weight)]:
        io13.check(p,PINS[k])
    spec = importlib.util.spec_from_file_location('eng',eng)
    renderer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(renderer)
    with safe_open(weight,framework='pt',device='cpu') as f:
        conv = f.get_tensor('visual.conv1.weight').float()
    # VP2 stripe projection, CPU float32 convolution with half-storage rounding.
    g = conv.double().sum(1).reshape(896,256).numpy()
    basis = np.tile(np.eye(16),(16,1))
    dual,_,rank,_ = np.linalg.lstsq(g.T,basis,rcond=1e-9)
    assert rank==256 and abs(g.T@dual-basis).max()<1e-6
    pitch = 240/59
    c = np.arange(60)[:,None]*pitch
    px = np.arange(240)
    box = np.maximum(0,np.minimum(px+1,c+pitch)-np.maximum(px,c-pitch))
    box /= box.sum(1,keepdims=True)

    @torch.inference_mode()
    def ink(x):
        images = renderer.raster(torch.tensor(renderer.own(x).reshape(-1,60),dtype=torch.float32))
        maps = torch.nn.functional.conv2d(images[:,None].expand(-1,3,-1,-1),conv,stride=16)
        col = maps.half().double().sum(2).transpose(1,2).numpy()
        loads = ((15*g.sum(1)-col)@dual).reshape(-1,240)@box.T
        out = np.zeros_like(loads)
        for i in range(60):
            d = abs(np.arange(60)-i)
            out[:,i] = loads[:,i]-np.median(loads[:,(d>=3)&(d<=8)],axis=1)
        return out.ravel()
    return ink


def main():
    root, = Path.home().glob('second-look-*/phase3070')
    kinds = ('smooth','periodic','drift')
    sig = digest(__file__)
    dest = Path('normal')
    dest.mkdir(mode=0o700)
    frozen = io13.write(dest/'freeze.json',dict(at=time.time(),code=sig,pins=PINS,
                        families=kinds,train=14200,holdout=14300,count=30,quantile=.95))
    print('CAL_FREEZE',frozen)
    ink = setup(root)
    panels = {}
    for name,start in [('calibration',14200),('holdout',14300)]:
        data = {kind:[measure(ink(background(start+30*i+j,kind))) for j in range(30)]
                for i,kind in enumerate(kinds)}
        if name=='calibration':
            maxima = [float(v.max(initial=0)) for group in data.values() for v in group]
            cuts = {str(q):cutoff(maxima,q) for q in (.9,.95,.99)}
            lock = io13.write(dest/'cut.json',dict(at=time.time(),cuts=cuts,frozen=frozen))
        panels[name] = {kind:{k:dict(triggered=sum(int((v>t).any()) for v in vs),
                            sent=sum(int((v>t).sum()) for v in vs),n=len(vs))
                        for k,t in dict(fixed=0,**cuts).items()} for kind,vs in data.items()}
    assert digest(__file__)==sig
    print('CAL',io13.write(dest/'result.json',dict(cut=lock,panels=panels,at=time.time())),cuts)


if __name__=='__main__':
    main()
