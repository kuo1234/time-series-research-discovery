"""Fixed-pixel intervention for the host, not a new ranking arm.
Use a presealed image batch, e.g. W60, at exactly batch=32 with external white padding.
"""
import numpy as np
from space21 import check, describe, LAYERS


def shift(images, delta, torch):
    check(delta in (-8,0,8),'phase offset')
    out = torch.ones_like(images)
    out[:,:,max(0,delta):240+min(0,delta)] = images[:,:,max(0,-delta):240-max(0,delta)]
    return out


def aligned(w):
    """Same sample on all three renderings. Avoid changed edge patches and their neighbours."""
    px = np.minimum(239,240*np.arange(w)//(w-1))
    cols = np.stack([(px+d)//16 for d in (-8,0,8)])
    valid = np.all((cols>=2)&(cols<=12),axis=0)
    return np.flatnonzero(valid),cols[:,valid]


def intervene(g,images):
    """Return four probes by layer. No decoding or label-dependent image choice."""
    torch = g.torch
    check(tuple(images.shape)==(32,240,240) and images.dtype==torch.float32
          and torch.isfinite(images).all().item() and not g.hidden and not g.net.training,
          'preflight')
    result = {}
    with torch.inference_mode():
        blank = [h[:1].clone() for h in g.encode(torch.ones_like(images))]
        for tag,dx in [('left',-8),('right',8),('base',0),('dup',0)]:
            view = shift(images,dx,torch)
            layers = g.encode(view)
            check(len(layers)==len(blank)==3 and not g.hidden,'phase hooks')
            result[tag] = {l:describe(h,b,torch).cpu().numpy() for l,h,b in zip(LAYERS,layers,blank)}
            del layers
    return result


def fixtures(seed):
    """Synthetic controls only. The caller must separate keys/truth from images."""
    rng = np.random.default_rng(seed)
    n = 1440
    t = np.arange(n)
    noise = rng.normal(0,.004,n).clip(-.014,.014)
    a = 2*np.pi*t/73 + rng.random()*2*np.pi
    p = 600 + seed%60
    gap = (2,3,6,16,59)[(seed//60)%5]
    sign = (-1)**(seed//300)
    for name,base in [('wave',.5+.065*np.sin(a)+noise),
                      ('step',.42+.12*(t>=630)+noise),
                      ('drift',.41+.17*t/n+.035*np.cos(a)+noise)]:
        for kind in ('clean','periodic','single','pair','short','long','mixed'):
            x = base.copy()
            spans = []
            if kind=='periodic':
                x[(t-p)%73==0] += sign*.20
            if kind in ('single','pair','mixed'):
                spans.append((p,p+1))
            if kind=='pair':
                spans.append((p+gap,p+gap+1))
            if kind=='short':
                spans.append((p,p+13))
            if kind in ('long','mixed'):
                spans.append((p-255,p-74))
            for lo,hi in spans:
                x[lo:hi] += sign*(.20 if hi-lo==1 else .12)
            check(x.min()>=0 and x.max()<=1,'fixture range')
            yield (seed,name,kind),x,sorted(spans)
