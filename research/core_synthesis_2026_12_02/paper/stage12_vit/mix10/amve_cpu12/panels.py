"""Deterministic paired synthetic panels. No evaluation here."""
from pathlib import Path
import sys
import io
import concurrent.futures as futures

sys.path.insert(0, str(Path(__file__).resolve().parent))
from islands import np, prev, atomic, pack, digest, extract, HERE, OLD, OUT
import generate as gen
import additional as ad

SCENES = dict(base=0, gain=1, wide=2, echo=3, random=5, double=6)
DENSE = dict(twins=0, twinsgain=1, joined=0)
SETS = dict(null=(310,65536,8192), **{s:(311,75008,256) for s in SCENES},
            **{s:(312,76032,128) for s in DENSE})


def pins():
    return dict(parent=gen.lock(), inherited={n:digest((OLD/n).read_bytes()) for n in
                ("additional.py","policy.py","events.py","results/extra_cuts.json")},
                code={n:digest((HERE/n).read_bytes()) for n in ("PLAN.md","islands.py","panels.py")})


def views(name, stage, r, b, first):
    if name == "null":
        yield 0, next(ad.make(stage,r,b,(0,1,2,5)[(r-first)//2048],False,True))
        return
    twin = name in DENSE
    t = (DENSE if twin else SCENES)[name]
    rng = np.random.default_rng([120000,r,b])
    i = int(rng.integers(1 if twin else 2,4))
    for j,x in enumerate(ad.make(stage,r,b,t,twin,False)):
        if j not in (0,i):
            continue
        if t == 6:
            # Unseen: another independent bright normal island and different visual gain.
            extra = np.random.default_rng([120001,r,b])
            n = x.shape[1]
            w = int(extra.integers(60,min(n//2,1400)))
            p = int(extra.integers(65,n-w))
            x[4:,p:p+w] += extra.uniform(4.,8.5)
            x[4:] *= 1.15
        if name == "joined" and j:
            _,a,d,_ = gen.pair_layout(r,b)
            # Extend the injected plateau without duplicating background noise.
            sizes = np.random.default_rng([110012,r,b])
            sizes.permutation([0,1])
            amp = sizes.choice([3.5,4.7,6.3,8.1],2)[0]
            x[4:,a[1]:d[0]] += amp
            x[:4,a[1]:d[0]] += .22*amp
        yield j,x
        if j == i:
            break


def create(path, name, start, stride, pin):
    stage, first, _ = SETS[name]
    headers, data = [], []
    for r in range(start,start+stride):
        for b in ([(r//8+3*r)%16] if name=="null" else range(16)):
            for j,x in views(name, stage, r, b, first):
                h,z = extract(x, not headers or len(headers)==1)
                headers.append([r,4*b+j,*h])
                data.append(z)
    f = io.BytesIO()
    f.write(pack([name,start,pin])+b"\n")
    for x in (np.array(headers,dtype="<i4"), np.array(data,dtype="<f8")):
        np.save(f,x,allow_pickle=False)
    atomic(path, f.getvalue())
    return name,start


def shards(work, name):
    _,first,n = SETS[name]
    stride = 256 if name=="null" else 16
    return [(work/name/f"{r}.bin",name,r,stride) for r in range(first,first+n,stride)]


def read(work, name, pin):
    hs,zs = [],[]
    for path,_,r,stride in shards(work,name):
        data = path.read_bytes()
        assert digest(data) == pin["shards"][name][str(r)]
        f = io.BytesIO(data)
        assert prev.load(f.readline()) == [name,r,digest(pack(pin["sources"]))]
        h,z = [np.load(f,allow_pickle=False) for _ in range(2)]
        assert len(h)==stride*(1 if name=="null" else 32)
        assert h.shape==(len(h),8) and z.shape==(len(h),15,10)
        assert not f.read() and np.isfinite(z).all()
        assert np.array_equal(np.unique(h[:,0]),np.arange(r,r+stride))
        hs.append(h)
        zs.append(z)
    return np.concatenate(hs),np.concatenate(zs)


def main(work):
    pin = pins()
    files = {}
    with futures.ProcessPoolExecutor(4) as pool:
        jobs = []
        for name in SETS:
            (work/name).mkdir(parents=True,exist_ok=True)
            for args in shards(work,name):
                if not args[0].exists():
                    jobs.append(pool.submit(create,*args,digest(pack(pin))))
        for j in futures.as_completed(jobs):
            print(*j.result(), flush=True)
    for name in SETS:
        files[name] = {str(r):digest(path.read_bytes()) for path,_,r,_ in shards(work,name)}
    atomic(OUT/"panels.json",pack(dict(sources=pin,shards=files)))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
