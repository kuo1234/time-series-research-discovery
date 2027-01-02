"""X0: only blind maps, previously sealed predictions and frozen parent curves."""
from pathlib import Path
import os
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/"night16_plan"))
from base16 import old, io, shared, require, pins
import rank16 as r
import supply16 as s
import seal16

PRIOR = dict(rank="1d0652aa8363c80cc15a67837b32bcf6b1077f4336e19fb4bc2e614a711c8f7e",
             boxes="7027b5d1fafca66f6379d369035bd8a2386e4404b52b9fbc244aeeb51b2e89c1")
SLOTS = (0,4,6,8)


def roster(keys,expected):
    require(len(keys)==len(set(keys))==len(expected) and set(keys)==set(expected),"roster mismatch")


def tiles(n,offset):
    return np.unique(np.r_[0,np.arange(offset,n,61,dtype=int)])


def pick(curves,proxy,library,offset):
    n = len(proxy)
    tile = tiles(n,offset)
    def value(name):
        order = np.argsort(-curves[name],kind="stable")
        score = 0.
        for f in (.01,.05,.10):
            top = order[:max(1,int(n*f))]
            votes = np.zeros(n)
            votes[top] = proxy[top]
            score += float(np.maximum.reduceat(votes,tile).mean())
        return score
    return max(library,key=value)


def routes(x,curves,details):
    q,band = old.support(x)
    f = np.minimum(old.mid(x["fine"]),old.mid(x["local"]))
    proxy = np.maximum(q,f)
    shifted = np.roll(proxy,len(q)//2)
    rng = np.random.default_rng(16)
    result = {}
    for label,lib,field in (("old",r.LIBRARY,"picked"),("new",r.EXTENDED,"picked16")):
        require(pick(curves,proxy,lib,0)==details[field],"selector")
        result[label] = dict(offset=pick(curves,proxy,lib,30),shift=pick(curves,shifted,lib,0),
                             q=pick(curves,q,lib,0),f=pick(curves,f,lib,0),
                             random=lib[int(rng.integers(len(lib)))],baseline="J14")
    result["passes"] = {str(h):int(r.shoulders(x["w2"],q,band,h)[1].sum()) for h in r.SCALES}
    return result


def splice(ctx,fresh,slots=SLOTS):
    new = dict(zip(slots,fresh))
    prior = iter(ctx)
    return [new[i] if i in new else next(prior) for i in range(len(ctx))]


def outside(x,base):
    pools,output = {},{}
    result = dict(pools=pools,output=output,first=base["first"],reason=base["reason"])
    if not base["pools"]:
        return result
    ctx = base["pools"]["CTX"]
    legal,_ = shared.outside(len(x["d"]),x["boxes"],base["first"])
    for w in ctx:
        legal = legal[np.abs(legal-w)>=61]
    require(len(legal)==base["novel"],"search geometry")
    orig = set(ctx)
    def fresh(name):
        return [w for w in base["pools"][name] if w not in orig]
    proposed = fresh("B16")
    for suffix in ("RANDOM","SHIFT"):
        other = fresh("B_"+suffix)
        count = min(len(proposed),len(other))
        pools["MATCH_"+suffix] = splice(ctx,proposed[:count])
        pools["CTRL_"+suffix] = splice(ctx,other[:count])
    pools["B_FIFTH"] = splice(ctx,proposed[:1],(4,))
    a,b,ink = (shared.strength(x[k]) for k in ("fine","local","ink"))
    residual = shared.context(.65*.5*(a+b)+.35*np.where(x["ink"]>0,ink,0.))
    mass = shared.shared_score(residual)[0]
    order = legal[np.lexsort((legal,-residual[legal+30],-mass[legal]))]
    _,token = s.signals(x)
    limit = min(4,len(ctx))
    pools["B_CONTEXT"] = splice(ctx,s.alternate([order],limit))
    pools["B_NOINK"] = splice(ctx,s.alternate([s.tops(token,legal,g) for g in (True,False)],limit))
    for name,pool in pools.items():
        require(len(pool)==len(ctx) and np.all(np.diff(sorted(pool))>=61),"pool")
        for k in s.KSET:
            starts = pool[:k]
            score = token if name=="B_NOINK" else x["ink"]
            output[f"{name}/{k}"] = dict(starts=starts,marks=s.marks(score,starts))
    return result


def one(k,x,parents,history):
    curves,details = r.predict(x,parents)
    for a in ("M2","J14"):
        require(np.array_equal(curves[a],parents[a]),"parent")
    with np.load(io.check(ROOT/f"night15/rank/{k}.npz",history["rank"][k]["pred"]),
                 allow_pickle=False) as prev:
        for a in r.NAMES[2:8]:
            require(curves[a].tobytes()==prev[a].tobytes(),"historical curve")
    require(all(v.dtype==np.float64 for v in curves.values()),"precision")
    base = s.propose(x)
    prior = io.read(ROOT/f"night15/boxes/{k}.json",history["boxes"][k]["meta"])["outside"]
    if base["output"]:
        require(base["first"]==prior["first"] and all(base["output"][f"CTX/{j}"]==
                prior["output"][f"CTX/{j}"] for j in s.KSET),"historical CTX")
    else:
        require(not prior,"historical absence")
    return dict(routes=routes(x,curves,details),outside=outside(x,base),
                rank_meta=io.hashlib.sha256(io.encode(details)).hexdigest(),
                supply=base)


def main(smoke):
    os.umask(0o077)
    require(__debug__,"assertions required")
    cache,cpu = ROOT/"night11",ROOT/"night14/cpu"
    keys = io.blind(cache)
    parents = io.read(cpu/"sealed.json",io.N14)["files"]
    history = {name:io.read(ROOT/f"night15/{name}/sealed.json",pin)["files"] for name,pin in PRIOR.items()}
    for files in [parents,*history.values()]:
        roster(files,keys)
    ordered = sorted(keys)[:4 if smoke else None]
    dest = HERE/("smoke_x" if smoke else "controls")
    dest.mkdir()
    sig = dict(code=seal16.code(),driver=io.sha(Path(__file__)),n11=io.N11,n14=io.N14,
               prior=PRIOR,lane="controls",smoke=smoke,at=time.time())
    pin = io.save(dest/"freeze.json",sig)
    print("FREEZE",pin,flush=True)
    files = {}
    for repeat in (False,True):
        for k in (reversed(ordered) if repeat else ordered):
            data = one(k,io.load(cache,k,keys[k]),io.parents(cpu,k,parents[k]["sha"]),history)
            path = dest/(k+".json")
            if repeat:
                require(io.check(path,files[k]["meta"]).read_bytes()==io.encode(data),"replay")
            else:
                files[k] = dict(meta=io.save(path,data))
    pins()
    require(sig["code"]==seal16.code(),"plan drift")
    io.check(Path(__file__),sig["driver"])
    io.check(dest/"freeze.json",pin)
    print("SMOKE" if smoke else "SEALED",io.save(dest/"sealed.json",
          dict(freeze=pin,replayed=len(files),files=files,at=time.time())))


if __name__=="__main__":
    require(sys.argv[1:] in ([],["--smoke"]),"arguments")
    main(bool(sys.argv[1:]))
