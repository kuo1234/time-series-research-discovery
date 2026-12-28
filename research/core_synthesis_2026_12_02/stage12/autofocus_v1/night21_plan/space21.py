"""NIGHT21 spatial CLIP prototype. No old scores, reference files or labels.
Only extract() receives normalized samples, solely to pass crops to the original raster.
"""
import numpy as np

LAYERS = (4, 8, 12)
GLOBAL = (60, 240, 960)
ZOOM = (15, 30, 60)
MAIN = ('P21', 'T21')
ARMS = MAIN + tuple(a+'_'+s for s in ('ONE','MIS','POOL','60','8','12') for a in MAIN)
MICRO = ('Z21','Z_ONE','Z_MIS','Z_POOL','Z15','Z30','Z60','Z8','Z12')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def starts(n, w):
    """Regular half-strides, plus a single tail if needed. Tail belongs to A."""
    check(w in set(GLOBAL+ZOOM) and n >= w, 'width')
    step = w//2
    # Each lattice has period w, including at odd w=15.
    a = np.arange(0, n-w+1, w, dtype=np.int64)
    b = np.arange(step, n-w+1, w, dtype=np.int64)
    # A always covers the end. If B already has this frame, render it once.
    return np.unique(np.r_[a, b, np.int64(n-w)])


def geometry(n, w):
    t = starts(n,w)
    a = np.flatnonzero((t % w == 0) | (t == n-w))
    b = np.flatnonzero(t % w == w//2)
    # The exact same tail cannot count as two independent phases.
    if len(b) and b[-1] == a[-1]:
        b = b[:-1]
    return t,a,b


def columns(w):
    i = np.arange(w, dtype=np.int64)
    return np.minimum(14, (240*i//(w-1))//16)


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


def extract(g, normalized, widths=GLOBAL, batch=32, on_batch=None):
    """Host adapter for the initialized night10/gpu/cache.py module, as in NIGHT19.
    on_batch(w, starts, raster, descriptors) may hash private buffers immediately.
    """
    torch = g.torch
    x = np.asarray(normalized)
    check(x.ndim==1 and x.dtype.kind=='f' and np.isfinite(x).all(), 'renderer input')
    check(tuple(widths) in (GLOBAL,ZOOM) and 0<batch<=32, 'recipe')
    check(not g.net.training and not any(p.requires_grad for p in g.net.parameters())
          and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
          and not g.hidden,'freeze model and clear hooks')
    device = next(g.net.parameters()).device
    check(device.type=='cuda' and not torch.is_autocast_enabled(), 'FP32 CUDA only')
    bank = {}
    with torch.inference_mode():
        # Use the same batch size even for the all-white baseline and final block.
        white = torch.ones((batch,240,240),device=device,dtype=torch.float32)
        ref = [v[:1].clone() for v in g.encode(white)]
        check(len(ref)==3 and not g.hidden,'blank hooks')
        for w in widths:
            if w>len(x):
                continue
            t = starts(len(x),w)
            arrays = {l:np.empty((len(t),15,30),np.float32) for l in LAYERS}
            for j in range(0,len(t),batch):
                u = t[j:j+batch]
                samples = x[u[:,None]+np.arange(w)].astype(np.float32)
                im = g.eng.raster(torch.as_tensor(samples,device=device))
                check(tuple(im.shape)==(len(u),240,240) and im.dtype==torch.float32
                      and torch.isfinite(im).all().item(),'raster')
                complete = torch.cat((im,white[len(u):]),dim=0)
                layers = g.encode(complete)
                check(len(layers)==3 and not g.hidden,'patch hooks')
                for l,z,b in zip(LAYERS,layers,ref):
                    arrays[l][j:j+len(u)] = describe(z[:len(u)],b,torch).cpu().numpy()
                if on_batch is not None:
                    on_batch(w,u.copy(),im.cpu().numpy().copy(),
                             {l:a[j:j+len(u)].copy() for l,a in arrays.items()})
                del layers, z, complete
            bank[w] = (t,arrays)
    return bank


def depth(x):
    """Mean negative log two-sided empirical tail over fixed, non-fitted directions."""
    check(x.ndim==3 and x.shape[1:]==(15,30) and np.isfinite(x).all() and len(x),'profiles')
    z = x.reshape(-1,30).astype(np.float64)
    rng = np.random.Generator(np.random.PCG64(2101))
    directions = 2*rng.integers(0,2,size=(24,30))-1
    directions = np.vstack((np.repeat(np.eye(2),15,axis=1),directions))
    out = np.zeros(len(z),np.float64)
    for d in directions:
        value = np.round(np.einsum('ij,j->i',z,d,optimize=False),6)
        order = np.argsort(value,kind='stable')
        v = value[order]
        split = np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1,len(v)]
        q = (split[:-1]+split[1:])/(2.*len(v))
        out[order] += np.repeat(-np.log(2*np.minimum(q,1-q)),np.diff(split))
    return (out/len(directions)).reshape(x.shape[:2])


def profile(x, segment=False, pool=False):
    """No time-domain padding. Five adjacent columns stay in their own image."""
    if pool:
        x = np.repeat(x.reshape(len(x),15,2,15).mean(-1, dtype=np.float64),15,axis=2)
    if segment:
        idx = np.clip(np.arange(15)-2,0,10)
        v = np.lib.stride_tricks.sliding_window_view(x,5,axis=1)
        x = np.median(v,axis=-1)[:,idx]
    return x


def paint(n,w,t,which,score):
    """Nearest frame center wins a tail overlap. Exact ties go to earlier starts."""
    y = np.full(n,np.nan)
    if not len(which):
        return y
    s = t[which]
    # Midpoint of centers, expressed in sample units, floor included on the left.
    cuts = (s[:-1]+s[1:]+w-1)//2
    x = np.arange(w)
    dest = s[:,None]+x
    keep = (dest>np.r_[-1,cuts][:,None]) & (dest<=np.r_[cuts,n-1][:,None])
    y[dest[keep]] = score[:,columns(w)][keep]
    return y


def views(n,w,x,segment=False,pool=False):
    """Calibrate the two tilings separately. Missing B leaves A untouched."""
    t,ia,ib = geometry(n,w)
    v = profile(x,segment,pool)
    a = paint(n,w,t,ia,depth(v[ia]))
    check(np.isfinite(a).all(),'A coverage')
    if not len(ib):
        return a,a.copy(),a.copy(),np.zeros(n,bool)
    scores = depth(v[ib])
    b = paint(n,w,t,ib,scores)
    wrong = paint(n,w,t,ib,np.roll(scores,1,axis=1))
    mask = np.isfinite(b)
    check(np.array_equal(mask,np.isfinite(wrong)), 'support')
    return np.fmin(a,b),a,np.fmin(a,wrong),mask


def read(n,bank,local=False):
    """Returns unsmoothed point curves and per-width support. No J14 input."""
    widths = ZOOM if local else GLOBAL
    check(n>=60 and (not local or n==120),'length')
    check(set(bank)=={w for w in widths if w<=n},'incomplete scales')
    maps, support = {},{}
    for w in widths:
        if w>n:
            continue
        t,arr = bank[w]
        check(t.dtype==np.int64 and np.array_equal(t,starts(n,w)) and set(arr)==set(LAYERS),'axis/layers')
        for l in LAYERS:
            x = arr[l]
            check(x.dtype==np.float32 and x.shape==(len(t),15,30) and np.isfinite(x).all()
                  and x.min()>=0 and x.max()<=4.001, 'fingerprint')
            for name,segment in [('P21',False)] if local else zip(MAIN,(False,True)):
                both,one,mis,mask = views(n,w,x,segment)
                support[w] = mask
                if l==4:
                    maps[name,w,'BOTH'] = both
                    maps[name,w,'ONE'] = one
                    maps[name,w,'MIS'] = mis
                    maps[name,w,'POOL'] = views(n,w,x,segment,True)[0]
                else:
                    maps[name,w,str(l)] = both
    result = {}
    if local:
        # Conditional zoom: both resolutions have to support the exact same sample.
        for a,s in zip(('Z21','Z_ONE','Z_MIS','Z_POOL','Z8','Z12'),('BOTH','ONE','MIS','POOL','8','12')):
            result[a] = np.minimum(maps['P21',15,s],maps['P21',30,s])
        for w in ZOOM:
            result['Z'+str(w)] = maps['P21',w,'BOTH']
        names = MICRO
    else:
        for arm in ARMS:
            a,_,s = arm.partition('_')
            result[arm] = (maps[a,60,'BOTH'] if s=='60' else
                           np.maximum.reduce([maps[a,w,s or 'BOTH'] for w in support]))
        names = ARMS
    check(set(result)==set(names) and all(
        x.dtype==np.float64 and x.shape==(n,) and np.isfinite(x).all() for x in result.values()),
        'incomplete score')
    return {k:result[k] for k in names},support


def save(path,bank):
    """Private transport. Host seals bytes and metadata independently."""
    arrays = {}
    for w,(t,bylayer) in bank.items():
        arrays[f't{w}'] = t
        arrays.update({f'w{w}_l{l}':v for l,v in bylayer.items()})
    with open(path,'xb') as f:
        np.savez(f,**arrays)


def load(path,n,local=False):
    ws = [w for w in (ZOOM if local else GLOBAL) if w<=n]
    with np.load(path,allow_pickle=False) as data:
        keys = {f't{w}' for w in ws} | {f'w{w}_l{l}' for w in ws for l in LAYERS}
        check(set(data.files)==keys and len(data.files)==len(keys),'unexpected keys')
        return {w:(data[f't{w}'],{l:data[f'w{w}_l{l}'] for l in LAYERS}) for w in ws}
