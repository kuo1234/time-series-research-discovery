"""Frozen-pixel context comparisons, separate from ranking."""
import numpy as np
import hashlib

def pin(x):
    return hashlib.sha256(x.contiguous().cpu().numpy()).hexdigest()

def choices(t,w,z):
    assert z.shape==(len(t),15,30) and np.isfinite(z).all() and np.all(np.diff(t)>0)
    x=z[:,[4,5,9,10]].astype(float)
    for i in sorted({0,len(t)//2,len(t)-1}):
        ids=np.flatnonzero(abs(t-t[i])>=w)
        if len(ids)<3:
            yield i,[]
            continue
        d=np.mean((x[ids]-x[i])**2,axis=(1,2))
        yield i,ids[np.argsort(d,kind='stable')[:3]].tolist()

def intervene(im,dev,g,rng):
    t=g.torch
    assert im.shape==(4,240,240) and im.dtype==t.float32
    images=[im[0],im[0].clone()]
    pixels=pin(im[0,:,80:160])
    for donor in im[1:]:
        change=donor.clone()
        change[:,80:160]=im[0,:,80:160]
        shuffle=change.clone()
        ix=t.as_tensor(rng.permutation([0,1,2,3,4,10,11,12,13,14]),device=im.device)
        order=t.cat([ix[:5],t.arange(5,10,device=im.device),ix[5:]])
        shuffle[:]=change.view(240,15,16)[:,order].reshape(240,240)
        seam=im[0].clone()
        seam[:,[79,160]]=donor[:,[79,160]]
        images.extend([change,shuffle,seam])
    assert all(pin(x[:,80:160])==pixels for x in images)
    batch=t.cat((t.stack(images),dev.white[len(images):]))
    layers=g.encode(batch)
    rows={}
    for l,x in zip((4,8),layers[:2]):
        assert t.equal(x[0],x[1])
        delta=(1-(x[:len(images)]*x[0]).sum(-1)).double().cpu().numpy()
        assert np.isfinite(delta).all() and abs(delta[:2]).max()<1e-4
        for field,cols in [('1',[7]),('3',[6,7,8]),('5',[5,6,7,8,9]),('edge',[4,5,9,10])]:
            a=delta[:,:,cols].mean((1,2))
            by=a[2:].reshape(3,3)
            rows[f'{l}/{field}']=dict(base=float(a[0]),repost=float(a[1]),values=by.tolist(),
                medians=np.median(by,axis=0).tolist())
    return dict(center=pixels,batch=pin(batch),rows=rows,
                brightness=batch[:len(images)].double().mean((1,2)).cpu().tolist())
