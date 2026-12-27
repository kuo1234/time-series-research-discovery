"""Frozen-image counterfactual kernel. Original renderer and weights stay on the lab GPU."""
import numpy as np


def column(offset, width):
    if width < 2 or not 0 <= offset < width:
        raise ValueError('point must belong to its view')
    return min(14, (int(offset)*240//(width-1))//16)


def donors(images, starts, index, col, width, boxes):
    """Candidate grid already rendered. Two non-overlapping matches by visible flanks."""
    st = np.asarray(starts)
    if (images.shape != (len(st),240,240) or not 0 <= col < 15
            or not 0 <= index < len(st) or width < 2):
        raise ValueError('invalid grid')
    keep = np.abs(np.arange(240)//16-col) > 1
    allowed = [j for j,a in enumerate(st) if abs(int(a)-int(st[index])) >= width
               and not any(int(a) < b and int(a)+width > l for l,b in boxes)]
    def dist(j):
        delta = images[j][:,keep].astype(float)-images[index][:,keep].astype(float)
        return float(np.mean(delta**2)), int(st[j])
    chosen = []
    for j in sorted(allowed,key=dist):
        if all(abs(int(st[j])-int(st[i]))>=width for i in chosen):
            chosen.append(j)
            if len(chosen)==2:
                return chosen
    return []


def exchange(target, donor, col, encode, *, paste=None):
    """Two equal Bx240x240 torch batches, same column. encode returns 3 Bx15x15x896 tensors.
    All four composites are evaluated in one call. First letter = center.
    paste overrides the replaced patch for the sham, while readout remains col.
    """
    import torch
    p = col if paste is None else paste
    if (target.shape!=donor.shape or target.ndim!=3 or target.shape[1:]!=(240,240)
            or not 0<=p<15 or not 0<=col<15 or target.dtype!=torch.float32
            or target.dtype!=donor.dtype or not len(target)
            or not torch.isfinite(target).all() or not torch.isfinite(donor).all()):
        raise ValueError('bad image pair')
    with torch.inference_mode():
        s = slice(16*p,16*(p+1))
        dt,td = target.clone(),donor.clone()
        dt[:,:,s],td[:,:,s] = donor[:,:,s],target[:,:,s]
        h = encode(torch.cat([target,dt,td,donor]))
        if len(h)!=3:
            raise ValueError('need L4, L8 and L12')
        records = []
        for tokens in h:
            if tokens.shape!=(4*len(target),15,15,896) or not torch.isfinite(tokens).all():
                raise ValueError('check hook layout')
            tt,dt,td,dd = torch.nn.functional.normalize(tokens[:,:,col,:].float(),dim=-1).chunk(4)
            def distance(x,y):
                return .5*(x-y).square().sum(-1).mean(-1)
            first,second = distance(tt,dt),distance(td,dd)
            context = .5*(distance(tt,td)+distance(dt,dd))
            direction = ((tt-dt)*(td-dd)).sum(-1).mean(-1)
            records.append(torch.stack([first,second,context,direction],dim=-1))
        return torch.stack(records,dim=1).cpu().numpy()


def paired(target, donor, col, encode):
    real = exchange(target,donor,col,encode)
    sham = exchange(target,donor,col,encode,paste=(col+7)%15)
    def contrast(v):
        return np.minimum(v[...,0], v[...,1])-v[...,2]
    net = contrast(real)-np.maximum(0,contrast(sham))
    return dict(real=real, sham=sham, net=net, passed=(net>0)&(real[...,3]>0))


def apply(curves, targets, short_ok, long_ok, bands):
    """Only veto pre-existing boosts. Each long band [a,b) must contain its anchor.
    bands is the ordered list of bands corresponding to targets['long'].
    """
    base = curves['PERM']
    ds = curves['C_SHORT']-base
    dl = curves['C_LONG']-base
    keep_s,keep_l = np.zeros(len(base),bool),np.zeros(len(base),bool)
    if (len(short_ok)!=len(targets['short']) or len(long_ok)!=len(targets['long'])
            or len(long_ok)!=len(bands)):
        raise ValueError('target count')
    for p,ok in zip(targets['short'],short_ok):
        keep_s[p] = bool(ok)
    for p,(a,b),ok in zip(targets['long'],bands,long_ok):
        if not 0<=a<=p<b<=len(base):
            raise ValueError('long anchor mismatch')
        keep_l[a:b] = bool(ok)
    # Unexamined long bands receive no lift; compare to a same-list all-pass.
    return base+np.where(keep_l,dl,0.)+np.where(keep_s,ds,0.)


def accept(pair, route):
    """One anchor, two donors, L4/L8/L12. Conservative two-donor intersection."""
    passed = np.asarray(pair['passed'])
    if passed.shape!=(2,3) or passed.dtype!=bool or route not in ('long','short'):
        raise ValueError('need two donors and three layers')
    if route=='short':
        return bool(passed[:,0].all())
    return bool(passed[:,1:].all())
