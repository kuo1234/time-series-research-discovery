"""Host prototype for full-scene CLIP sequences. No raw-series or metadata inputs."""
import numpy as np
from scipy.stats import rankdata

WIDTHS = (60, 240, 960)
NAMES = ("ORDER", "SEGMENT", "FREQ", "BROKEN", "S_SHIFT")
BINS = 8


def mid(x):
    return (rankdata(x, method="average") - .5) / len(x)


def schedule(n, width):
    if width not in WIDTHS or n < 1:
        raise ValueError("geometry")
    # Use regular frames for descriptive counts. No irregular overlapping tail.
    return np.arange(0, n-width+1, width//2, dtype=int)


def cls_batch(engine, images):
    """Use the same gcache setup on the host. Images must be the original raster."""
    torch = engine.torch
    if images.ndim != 3 or images.shape[1:] != (240,240) or not torch.isfinite(images).all():
        raise ValueError("raster")
    with torch.inference_mode():
        engine.net.encode_image(images[:, None].expand(-1,3,-1,-1))
        out = {}
        for layer in (4,8,12):
            h = engine.hidden.pop(layer)
            if h.shape[0] == 226 and len(images) != 226:
                h = h.transpose(0,1)
            if len(images)==226 or tuple(h.shape)!=(len(images),226,896):
                raise ValueError("ambiguous token layout")
            if not torch.isfinite(h).all():
                raise ValueError("tokens")
            out[layer] = h[:,0].float().cpu().numpy().copy()
    return out


def states(z, seed=19):
    """32 fixed random projections into eight visual states, per file and scale."""
    proj = np.random.default_rng(seed).standard_normal((z.shape[1],96))
    response = z @ proj
    bits = (response > np.median(response,axis=0)).reshape(len(z),32,3)
    return bits.astype(np.int64) @ np.array([1,2,4])


def rarity(key, bins):
    # Candidate transitions use frames t-2,t,t+2. Exclude every triple whose
    # footprint can share pixels' time support with the current triple.
    n = len(key)
    count = np.bincount(key, minlength=bins)[key]-1
    total = np.full(n,n-1,dtype=int)
    for lag in range(1,6):
        hit = (key[lag:]==key[:-lag])
        count[lag:] -= hit
        count[:-lag] -= hit
        total[lag:] -= 1
        total[:-lag] -= 1
    if (count<0).any() or (total<1).any():
        raise ValueError("insufficient comparison support")
    return count, total


def transitions(q):
    # Condition on the left and right separately. Keep the queried center fixed.
    m = len(q)-4
    center = q[2:-2]
    links = [q[:-4],q[4:]]
    marginal = np.zeros(m)
    surprise = np.zeros(m)
    for j,y in enumerate(center.T):
        freq, n = rarity(y,BINS)
        base = (freq+.5)/(n+.5*BINS)
        marginal -= np.log(base)
        for side in links:
            x = side[:,j]
            den,_ = rarity(x,BINS)
            num,_ = rarity(x*BINS+y,BINS**2)
            p = (num+8*base)/(den+8)
            surprise -= .5*np.log(p)
    return surprise/center.shape[1], marginal/center.shape[1]


def contrast(z):
    """Inside vs both flanks, evaluated at several durations via prefix sums."""
    cs = np.vstack((np.zeros(z.shape[1]),z.cumsum(0)))
    out = np.zeros(len(z))
    for radius in (0,2,8,32):
        w = 2*radius+1
        i = np.arange(w+1,len(z)-2*w,dtype=int)
        if not i.size:
            continue
        def mean(t):
            return (cs[t+w]-cs[t])/w
        a,b,c = mean(i-w-1),mean(i),mean(i+w+1)
        def square(t):
            return np.einsum("ij,ij->i",t,t)
        s = np.minimum(square(b-a),square(b-c))-.5*square(a-c)
        out[i+radius] = np.maximum(out[i+radius],s)
    return out[2:-2]


def scenes(n, frames):
    """frames maps each eligible width to an [images,896] raw CLS array, one layer."""
    tracks = {k:np.zeros(n) for k in NAMES}
    count = np.zeros(n)
    for w in WIDTHS:
        starts = schedule(n,w)
        if len(starts) < 24:
            continue
        z = np.asarray(frames[w],dtype=float)
        if z.shape!=(len(starts),896) or not np.isfinite(z).all():
            raise ValueError("cache or shape")
        norm = np.linalg.norm(z,axis=1)
        if (norm<=0).any():
            raise ValueError("empty CLS")
        z = z/norm[:,None]
        q = states(z)
        order, freq = transitions(q)
        broken = freq + np.roll(order-freq,len(order)//2)
        seg = contrast(z)
        centers = starts[2:-2]+(w-1)/2
        ids = np.arange(int(np.ceil(centers[0])),int(np.floor(centers[-1]))+1)
        count[ids] += 1
        for k,t in zip(NAMES,(order,seg,freq,broken,np.roll(seg,len(seg)//2))):
            if np.ptp(t)>1e-12:
                tracks[k][ids] += np.interp(ids, centers, mid(t)-.5)
    return {k:.5+v/np.maximum(count,1) for k,v in tracks.items()}, count


def predict(j14, frames):
    j = np.asarray(j14,dtype=float)
    if j.ndim!=1 or not j.size or not np.isfinite(j).all():
        raise ValueError("J14")
    t,n = scenes(len(j),frames)
    u = mid(j)
    curves = {"J_RANK":u, "O_ONLY":t["ORDER"], "S_ONLY19":t["SEGMENT"]}
    for tag,k in zip(("O19","S19","F19","B19","SX19"),NAMES):
        curves[tag] = .75*u+.25*t[k]
    return curves,n
