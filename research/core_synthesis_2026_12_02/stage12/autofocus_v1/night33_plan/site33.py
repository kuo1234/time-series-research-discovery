"""Batch bridge for the original night10 cache host. No dataset or credentials."""
import numpy as np

from experts33 import check
from io33 import digest
from multiscale import requests, split_requests


def describe(z, blank, torch):
    """z is the FP32 unit patch tensor after CLS removal, [batch,row,col,896]."""
    check(z.ndim == 4 and tuple(z.shape[1:]) == (15,15,896)
          and tuple(blank.shape) == (1,15,15,896), 'patch layout')
    for v in (z,blank):
        check(v.dtype == torch.float32 and not v.requires_grad and torch.isfinite(v).all().item(),
              'invalid tokens')
        check((torch.linalg.vector_norm(v,dim=-1)-1).abs().max().item() < 1e-4,'unit tokens')
    # Remove the blank response *at each token*. Keep the row profile of
    # visual strength and horizontal changes. Edges have just one neighbour.
    u = z-blank
    e = torch.linalg.vector_norm(u,dim=-1)
    dx = torch.linalg.vector_norm(u[:,:,1:]-u[:,:,:-1],dim=-1)
    h = torch.cat((dx[:,:,:1],(dx[:,:,1:]+dx[:,:,:-1])*.5,dx[:,:,-1:]),dim=2)
    return torch.cat((e.transpose(1,2),h.transpose(1,2)),dim=2).contiguous()



def grids(n):
    return tuple(np.arange(start, n-239, 240, dtype=np.int64) for start in (0, 120))


def global_input(n, get):
    # get(w,start) returns a sealed [3,15,30] descriptor in L4,L8,L12 order.
    data = dict(n=np.int64(n))
    for j, t in enumerate(grids(n)):
        data[f'phase{j}'] = (np.stack([get(240, int(i)) for i in t], axis=1)
                             if len(t) else np.empty((3,0,15,30), np.float32))
    return data


def packet(parent, policy, get):
    starts = split_requests(parent) if policy == 'SPLIT' else requests(parent, policy)
    views = np.empty((len(starts),starts.shape[1]-1,3,15,30), np.float32)
    for i, (w,*group) in enumerate(starts):
        for j, a in enumerate(group):
            x = get(int(w), int(a))
            check(x.shape == (3,15,30) and x.dtype == np.float32, 'G21 layout')
            views[i,j] = x
    return dict(parent=np.array(digest(parent)), starts=starts, views=views)


def extract(g, batches, debit, emit):
    """Site pre-packs missing authorized keys across files, grouped by width.
    batches yields lists of (opaque key, normalized crop) of length 1..32.
    debit(real, pad, white) is called BEFORE each forward, including failures.
    emit(key, raster, G21) publishes successful private outputs and provenance.
    """
    torch = g.torch
    check(not g.net.training and not any(p.requires_grad for p in g.net.parameters())
          and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
          and not g.hidden and not torch.is_autocast_enabled(), 'frozen FP32')
    device = next(g.net.parameters()).device
    check(device.type == 'cuda', 'device')
    with torch.inference_mode():
        white = torch.ones((32,240,240), device=device, dtype=torch.float32)
        ref = None
        for batch in batches:
            m = len(batch)
            check(1 <= m <= 32, 'batch')
            keys, crops = zip(*batch)
            x = np.stack(crops).astype(np.float32)
            check(x.ndim == 2 and x.shape[1] in (60,90,120,180,240)
                  and np.isfinite(x).all(), 'crop')
            if ref is None:
                debit(0, 0, 32)
                ref = [v[:1].clone() for v in g.encode(white)]
                check(len(ref) == 3 and not g.hidden, 'white')
            images = g.eng.raster(torch.as_tensor(x, device=device))
            check(tuple(images.shape) == (m,240,240) and images.dtype == torch.float32
                  and torch.isfinite(images).all().item(), 'raster')
            debit(m, 32-m, 0)
            layers = g.encode(torch.cat((images, white[m:]), dim=0))
            check(len(layers) == 3 and not g.hidden, 'layers')
            features = torch.stack([describe(z[:m], b, torch) for z,b in zip(layers,ref)],
                                   dim=1).cpu().numpy()
            pixels = images.cpu().numpy()
            for key, im, view in zip(keys, pixels, features):
                emit(key, im.copy(), view.copy())
            del layers
