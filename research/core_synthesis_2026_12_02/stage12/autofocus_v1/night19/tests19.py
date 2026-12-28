"""Independent temporal and integrity checks, without evaluation data."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blind19 as b
from blind19 import scene, digest, validate, check_time


def rejects(fn,*args):
    try:
        fn(*args)
    except (AssertionError,ValueError,KeyError):
        return
    raise AssertionError("accepted corrupt input")


def direct(q):
    out=[]
    for i in range(2,len(q)-2):
        ix=np.array([j for j in range(2,len(q)-2) if abs(i-j)>=6])
        match=q[ix]==q[i]
        base=(match.sum(0)+.5)/(len(ix)+4)
        side=[]
        for k in (-2,2):
            same=q[ix+k]==q[i+k]
            side.append(-np.log(((same&match).sum(0)+8*base)/(same.sum(0)+8)))
        out.append((np.mean(side),-np.log(base).mean()))
    return np.array(out).T


def run():
    rng=np.random.default_rng(19)
    for n in (1,749,750,751,1000,2999,3000,11999,12000,12017):
        frames={}
        for w in scene.WIDTHS:
            t=scene.schedule(n,w)
            assert list(t)==list(range(0,n-w+1,w//2))
            if len(t)<24:
                continue
            z=rng.normal(size=(len(t),896)).astype("f")
            frames[w]=z
            b.check_cls(n,w,t,z,digest(z))
            for tt,v in ((t+1,z),(t[::-1],z),(t,z[:-1]),(t,z[::-1].copy())):
                rejects(b.check_cls,n,w,tt,v,digest(z))
            bad=z.copy()
            bad[0,0]=np.nan
            rejects(b.check_cls,n,w,t,bad,digest(bad))
        j=rng.integers(8,size=n).astype(float)
        d,mask=b.predict(j,{l:frames for l in b.LAYERS})
        validate(d,mask,n)
        assert np.array_equal(mask,scene.predict(j,frames)[1])
        assert np.array_equal(d["O19"],d["O19_L8"])
        assert np.all(d["O_ONLY"][mask==0]==.5)
        assert np.array_equal(d["S_ONLY19"][::-1][::-1],d["S_ONLY19"])
        rejects(validate,dict(list(d.items())[1:]),mask,n)
        rejects(validate,d,mask,n+1)
        rejects(validate,dict(d,S19=j+np.inf),mask,n)
    for n in (24,25,66,197):
        q=rng.integers(8,size=(n,32))
        assert np.max(np.abs(scene.transitions(q)-direct(q)))<1e-12
        z=rng.normal(size=(n,12))
        check=[]
        for i in range(2,n-2):
            scores=[0.]
            for r in (0,2,8,32):
                w=r*2+1
                if i-r-w-1<0 or i+r+w+1>=n:
                    continue
                a,c,d=(z[j-r:j+r+1].mean(0) for j in (i-w-1,i,i+w+1))
                sq=lambda y:y@y
                scores.append(min(sq(c-a),sq(c-d))-.5*sq(a-d))
            check.append(max(scores))
        assert np.allclose(scene.contrast(z),check,atol=1e-12,rtol=0)
    rejects(check_time,2,1)
    rejects(check_time,2,2)
    rejects(check_time,2,float("inf"))
    print("PASS geometry, independent 32-group counts and contrast, time, layers, missing frames, mask, finite, digest")


if __name__=="__main__":
    assert __debug__
    run()
