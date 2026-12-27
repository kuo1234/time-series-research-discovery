"""Second round exploratory decisions. No label imports."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from challenge import TESTS, CAL, collect, token, DENSE
from seal import workload, identity, fixture, read, RATES, MAIN, BASE
from islands import np, prev, digest, atomic, pack, OUT, HERE, AREA, WIDTH, POS, BLOCK
from allocate import trial, pol, NEG

MODES = ("area","extend","growth","breadth")
PICK = "growth.vote8"
GATES = ("solo","strict","always","vote4","vote8","vote16","only","votes_only","floor","first")
MIX = "rare_shift"


def scores(z,mode):
    a = z[:,5:10]
    width = np.log2(np.maximum(1.,a[:,:,WIDTH]/61))
    extension = np.maximum(0.,width-4.)
    bonus = {"area":0.,"extend":.8*extension,"growth":.8*(extension+width),
             "breadth":.8*extension+1.6*width}[mode]
    return np.where((a[:,:,POS]>=0)&(a[:,:,BLOCK]==0),np.round(a[:,:,AREA]+bonus,8),NEG)


def calibration(work):
    pin,primary = fixture(work)
    old = read(work,"null",pin)[1]
    h,new,_,hashes = collect(work/"post",CAL)
    assert len(set(h[:,0]))==2048 and np.all(h[:,1]%4==0)
    cals = {}
    for mode in MODES:
        sample = np.concatenate((scores(old,mode),scores(new,mode))).max(1).reshape(5,2048)
        cals[mode] = dict(high=max(float(x.max()) for x in sample),
                          low=max(pol.threshold(x,5) for x in sample),
                          loose=max(pol.threshold(x,20) for x in sample))
    return primary,cals,hashes


def mix(work,name):
    if name!=MIX:
        return collect(work/"post",name)
    h,z,g,pins = collect(work/"post","base")
    d,e,f,q = collect(work/"post","double")
    assert np.array_equal(h[:,:3],d[:,:3])
    mask = np.repeat(np.random.default_rng(120033).integers(32,size=len(h)//2)==0,2)
    h[mask],z[mask],g[mask] = d[mask],e[mask],f[mask]
    return h,z,g,pins+q


def choose(z,count,witness,primary,cals):
    cap,old,_ = trial(z,count,primary,True)
    out = {k:old[k] for k in (BASE,MAIN,"extent.dynamic")}
    batch = np.arange(len(z)).reshape(-1,128)
    slots = (old[BASE][batch]>=0).sum(1)
    for mode in MODES:
        a = scores(z,mode)
        valid = (witness>=3.) & (a>NEG/2)
        votes = valid.any(1)[batch].sum(1)
        high,low,loose = (cals[mode][k] for k in ("high","low","loose"))
        strong = (a.max(1)[batch]>high).sum(1)
        cut = np.where(strong>=4,low,high)
        for kind in GATES:
            rank = a.copy()
            pay = cap
            if kind in ("strict","floor","first"):
                level = {"strict":high,"floor":loose,"first":low}[kind]
                admitted = rank>level
            else:
                admitted = rank>np.repeat(cut,128)[:,None]
            if kind in ("only","votes_only"):
                admitted[:] = False
            if kind.startswith("vote") or kind in ("always","only"):
                need = 8 if kind=="votes_only" else 1 if kind in ("always","only") else int(kind[4:])
                extra = valid & np.repeat(votes>=need,128)[:,None]
                admitted |= extra
                # Trough strength breaks ties between corroborated neighbours.
                rank = np.where(extra,24.+witness+.1*a,a)
            rank = np.where(admitted,rank,NEG)
            key = mode+"."+kind
            ix = pol.allocate(rank,batch,pay)
            out[key] = np.where(ix>=0,ix+5,-1).astype(np.int8)
        for suffix,v in (("matched",a),("matched_pair",np.where(valid,24.+witness+.1*a,a))):
            ix = pol.allocate(v,batch,slots,True)
            out[mode+"."+suffix] = np.where(ix>=0,ix+5,-1).astype(np.int8)
    return cap,out


def replay(h,z,g,rate,primary,cals):
    ids = workload(h,rate)[0]
    x,w,depth = h[ids],z[ids],g[ids]
    cap,actions = choose(w,x[:,5],depth,primary,cals)
    signature = digest(pack([ids.tolist(),identity(x,w,actions,cap)]))
    return x,w,depth,cap,actions,signature


def source():
    return [token(),digest(Path(__file__).read_bytes()),digest((OUT/"blind.json").read_bytes())]


def main(work):
    primary,cals,hashes = calibration(work)
    claims = {CAL:hashes}
    for name in (*TESTS,MIX):
        h,z,g,parts = mix(work,name)
        tokens = {}
        for rate in RATES:
            *_,actions,signature = replay(h,z,g,rate,primary,cals)
            tokens[str(rate)] = signature
        claims[name] = dict(parts=parts,tokens=tokens)
        print(name,len(actions),flush=True)
    doc = dict(code=source(),cals=cals,pick=PICK,policies=list(actions),claims=claims)
    atomic(OUT/"additional.json",pack(doc))


if __name__=="__main__":
    main(Path(sys.argv[1]))
