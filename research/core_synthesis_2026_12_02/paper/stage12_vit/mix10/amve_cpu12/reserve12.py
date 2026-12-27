"""Fill only unused per-batch seats. No event inputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from return_floor import TESTS, readback, version, np, pack, digest, atomic, prev, OUT
from answer import MAIN, BASE, choose, workload, identity, RATES, pol, NEG
from islands import AREA, POS

LOCKS = ("old","main","strict","width","adaptive","selective")
GATES = {"any":(1,.15),"v4":(4,.15),"v8":(8,.15),"v16":(16,.15),
         "loose":(8,.35),"deep":(8,0.),"raw":(8,100.),"deep4":(4,0.)}
PICK = "old.v8"
AUX = "adaptive.v8"


def calibrations():
    return [prev.load((OUT/f).read_bytes())[field] for f,field in
            (("blind.json","cal"),("additional.json","cals"))]


def build(z,count,g,cost,cal):
    cap,old = choose(z,count,g,*cal)
    batch = np.arange(len(z)).reshape(-1,128)
    upper = np.quantile(z[:,:5,AREA].max(1)[batch],.9,axis=1)
    votes = ((g>=3)&(cost<=.15)).any(1)[batch].sum(1)
    # All switches operate on complete batches; no quota changes.
    def switch(cond,yes,no):
        return np.where(np.repeat(cond,128),yes,no).astype(np.int8)
    hard = switch(upper>=8.9,old["area.solo"],old[MAIN])
    prudent = switch(votes>=8,old[BASE],hard)
    locks = dict(old=old[BASE],main=old[MAIN],strict=old["area.solo"],width=old["breadth.solo"],
                 adaptive=prudent,selective=switch(votes>=8,old[BASE],old["growth.solo"]))
    out = {"vote8":old["growth.vote8"]}
    for name,prior in locks.items():
        out[name+".off"] = prior
        free = cap-(prior[batch]>=0).sum(1)
        assert (free>=0).all()
        for gate,(min_votes,maximum) in GATES.items():
            ok = (g>=3)&(cost<=maximum)
            enough = ok.any(1)[batch].sum(1)>=min_votes
            allow = (prior<0)&np.repeat(enough,128)
            merit = np.where(ok&allow[:,None],g+.1*z[:,5:10,AREA],NEG)
            add = pol.allocate(merit,batch,free)
            ix = np.where(add>=0,add+5,prior).astype(np.int8)
            assert (ix[prior>=0]==prior[prior>=0]).all()
            assert ((ix[batch]>=0).sum(1)<=cap).all()
            out[name+"."+gate] = ix
    return cap,out


def replay(h,z,g,c,rate,cal):
    idx = workload(h,rate)[0]
    x,w,depth,cost = h[idx],z[idx],g[idx],c[idx]
    cap,actions = build(w,x[:,5],depth,cost,cal)
    signature = digest(pack([idx.tolist(),identity(x,w,actions,cap)]))
    return x,w,cap,actions,signature


def code():
    return [version(),digest(Path(__file__).read_bytes()),
            *[digest((OUT/q).read_bytes()) for q in ("blind.json","additional.json")]]


def main(work):
    cal = calibrations()
    records = {}
    for name in TESTS:
        h,z,g,c,rec = readback(work/"third",name)
        rec["tokens"] = {}
        for rate in RATES:
            *_,actions,sig = replay(h,z,g,c,rate,cal)
            rec["tokens"][str(rate)] = sig
        records[name] = rec
    atomic(OUT/"final_blind.json",pack(dict(code=code(),pick=PICK,aux=AUX,panels=records,
                                           policies=list(actions))))


if __name__=="__main__":
    main(Path(sys.argv[1]))
