"""Recompute the untouched HARD route from each fresh map; do not use stored features."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parent))
from retention import bundle, np, rules, gen, ten
from challenge import stream, parts, collect, CAL, TESTS, OUT, digest, pack, atomic


def replay(work,name):
    expected = []
    for _,_,start,stride in parts(work,name):
        for r in range(start,start+stride):
            for b in ([(r//8+3*r)%16] if name==CAL else range(16)):
                for j,x in stream(name,r,b):
                    mu,s = rules.location(x)
                    pair = rules.route((x-mu)/s)
                    points = rules.choose(pair)
                    p = [*gen.world.D,*points,*([-1]*(2-len(points)))]
                    expected.append([r,4*b+j,x.shape[1],int(pair[0].max()>=3.5),len(points),
                                     *p,*(rules.seed(c) if c>=0 else -1 for c in p)])
    h,z,_,hashes = collect(work,name)
    a = np.array(expected,dtype="<i4")
    b = bundle(h)
    assert np.array_equal(a,b)
    for row,f in zip(h.tolist(),z):
        _,_,n,_,k,m,*old = row
        valid = f[:,0]>=0
        assert np.isin(f[valid,0],ten.allowed(n,(old[:m],k))[1]).all()
    return dict(rows=len(h),short=int((h[:,5]-h[:,4]).sum()),hard=int(h[:,5].sum()),
                original=digest(a.tobytes()),prefix=digest(b.tobytes()),parts=hashes)


if __name__=="__main__":
    with ProcessPoolExecutor(4) as pool:
        jobs = {s:pool.submit(replay,Path(sys.argv[1])/"post",s) for s in (CAL,*TESTS)}
        receipts = {s:j.result() for s,j in jobs.items()}
    atomic(OUT/"more_replay.json",pack(receipts))
