"""Freeze position hashes before event scoring. Permutations are nuisance interventions."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0,str(Path(__file__).resolve().parent))
from panels import (np, OUT, HERE, prev, pack, digest, atomic, pins, read, SCENES, DENSE)
from allocate import trial, fit, RATES, MAIN, BASE

PANELS = (*SCENES, "mixture", "rare_shift", *DENSE)


def fixture(work):
    pin = prev.load((OUT/"panels.json").read_bytes())
    assert pin["sources"]==pins()
    h,z = read(work,"null",pin)
    assert len(set(h[:,0]))==len(h)==8192
    return pin,fit(z)


def data(work,name,pin):
    if name not in ("rare_shift","mixture"):
        return read(work,name,pin)
    rng = np.random.default_rng(120041)
    h,z = read(work,"base",pin)
    # Each pair sees the same nuisance draw, independent of which version is used.
    idx = np.repeat(rng.integers(0,6 if name=="mixture" else 32,len(h)//2),2)
    for i,s in enumerate(SCENES):
        if not i or (name=="rare_shift" and i!=5):
            continue
        hh,zz = read(work,s,pin)
        assert np.array_equal(hh[:,:3],h[:,:3])
        h[idx==i],z[idx==i] = hh[idx==i],zz[idx==i]
    return h,z


def permute(n,seed):
    rng = np.random.default_rng(seed)
    roots = rng.permutation(n)
    ix = (16*roots[:,None]+rng.permuted(np.tile(np.arange(16),(n,1)),axis=1))
    return rng.permuted(ix.reshape(-1,128,16).transpose(0,2,1).reshape(-1,128),axis=1)


def workload(h,rate):
    batch = permute(len(h)//32,120013)
    rng = np.random.default_rng(120014)
    switches = rng.permuted(np.tile(np.arange(128),(len(batch),1)),axis=1)
    ids = batch*2+(switches<rate)
    assert ((h[ids,1]%4>0).sum(1)==rate).all()
    assert all(len(set(a))==128 for a in h[ids,0])
    # Same images, other peers. Injected count fixed globally, not within the new group.
    oth = permute(len(h)//32,120015)
    reindex = np.argsort(batch.ravel())[oth.ravel()]
    assert all(len(set(a))==128 for a in h[ids.ravel()[reindex],0].reshape(-1,128))
    return ids.ravel(),reindex


def identity(h,z,actions,cap):
    fixed = np.column_stack((np.tile([14,42],(len(h),1)),h[:,6:]))
    locs = np.column_stack(list(actions.values()))
    r,c = np.nonzero(locs>=0)
    extra = np.full(locs.shape,-1,np.int32)
    extra[r,c] = z[r,locs[r,c],0].astype(int)
    p = extra[r,c]
    assert np.all((p>=30)&(p+30<h[r,2])&(p%60>=2)&(p%60<=57))
    assert np.all(p-30>=50)
    assert ((fixed[r]<0) | ((p[:,None]//60!=fixed[r]//60)&(abs(p[:,None]-fixed[r])>=5))).all()
    assert ((h[r,4]==0)|(abs(p-h[r,6])>=61)).all()
    assert ((extra>=0).sum(0)==(locs>=0).sum(0)).all()
    assert ((extra.reshape(-1,128,extra.shape[1])>=0).sum(1)<=cap[:,None]).all()
    return digest(pack([list(actions),cap.tolist()])+locs.tobytes()+extra.astype("<i4").tobytes())


def decisions(h,z,rate,cal):
    ids,other = workload(h,rate)
    x,w = h[ids],z[ids]
    cap,actions,flags = trial(w,x[:,5],cal)
    cap2,peer,_ = trial(w[other],x[other,5],cal,True)
    token = digest(pack([ids.tolist(),other.tolist(),identity(x,w,actions,cap),
                         identity(x[other],w[other],peer,cap2)]))
    return x,w,cap,actions,flags,{k:v[np.argsort(other)] for k,v in peer.items()},token


def code():
    return {n:digest((HERE/n).read_bytes()) for n in
            ("allocate.py","seal.py","results/panels.json")}


def one(work,name,pin,cal):
    tokens = {}
    h,z = data(work,name,pin)
    assert not np.isin(h[:,0],np.arange(65536,73728)).any()
    for rate in RATES:
        *_,actions,flags,peer,token = decisions(h,z,rate,cal)
        tokens[f"{name}.{rate}"] = token
    print(name,len(actions),len(peer),flush=True)
    return tokens,list(actions),list(peer)


def main(work):
    pin,cal = fixture(work)
    tokens = {}
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(one,work,name,pin,cal) for name in PANELS]
        for job in jobs:
            mapping,actions,peer = job.result()
            tokens.update(mapping)
    doc = dict(code=code(),cal=cal,primary=MAIN,base=BASE,policies=list(actions),
               regrouped=list(peer),tokens=tokens)
    atomic(OUT/"blind.json",pack(doc))


if __name__=="__main__":
    main(Path(sys.argv[1]))
