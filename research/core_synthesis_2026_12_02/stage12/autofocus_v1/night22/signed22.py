"""FP32 L4 hook and two independently pinned signed projections."""
import numpy as np

def directions(seed):
    rng=np.random.Generator(np.random.PCG64(seed))
    return (2*rng.integers(2,size=(2,896))-1).astype('f')

D=np.concatenate([directions(seed) for seed in (2207,2209)])

def project(x,b):
    assert x.ndim==4 and x.shape[1:]==(15,15,896) and b.shape==(1,15,15,896)
    assert x.dtype==b.dtype==np.float32
    # The device checks finiteness and unit lengths before copying.
    y=np.einsum('nrck,dk->ncdr',x-b,D,optimize=False)
    assert np.isfinite(y).all()
    return tuple(np.ascontiguousarray(z.reshape(len(x),15,30)) for z in np.split(y,2,axis=2))

class ReachedL4(Exception):
    pass

def stop(module,args):
    raise ReachedL4

def layer4(g,images):
    assert not g.hidden and not g.net.training and not g.torch.is_autocast_enabled()
    assert images.shape==(32,240,240) and images.dtype==g.torch.float32
    h=g.net.visual.transformer.resblocks[4].register_forward_pre_hook(stop)
    try:
        g.net.encode_image(images[:,None].expand(-1,3,-1,-1))
        raise RuntimeError('missed layer 4')
    except ReachedL4:
        z=g.hidden.pop(4)
        assert not g.hidden
    finally:
        h.remove()
    if z.shape[0]==226:
        z=z.transpose(0,1)
    assert tuple(z.shape)==(32,226,896)
    return g.F.normalize(z[:,1:],dim=-1).reshape(32,15,15,896)
