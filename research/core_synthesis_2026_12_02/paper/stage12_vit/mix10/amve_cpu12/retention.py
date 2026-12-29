"""Independent original-route replay. Check all original positions, not just event counts."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0,str(Path(__file__).resolve().parent))
from panels import SETS, pins, prev, OUT, pack, digest, atomic, views, np, read, gen
from islands import rules, ten


def bundle(h):
    n = len(h)
    points = np.column_stack((np.tile(gen.world.D,(n,1)),h[:,6:]))
    centres = np.where(points<0,-1,np.maximum(2,np.minimum(57,points%60))+60*(points//60))
    return np.column_stack((h[:,[0,1,2,4,5]],points,centres)).astype("<i4")


def audit(work,name,pin):
    h,z = read(work,name,pin)
    stage,first,n = SETS[name]
    expected = []
    for r in range(first,first+n):
        for b in ([(r//8+3*r)%16] if name=="null" else range(16)):
            for j,x in views(name,stage,r,b,first):
                mu,s = rules.location(x)
                original = rules.route((x-mu)/s)
                pts = rules.choose(original, mode="HARD")
                k = int(original[0].max()>=3.5)
                p = [*gen.world.D,*pts,*([-1]*(2-len(pts)))]
                expected.append([r,b*4+j,x.shape[1],k,len(pts),*p,
                                 *(rules.seed(c) if c>=0 else -1 for c in p)])
                loc = z[len(expected)-1,:,0]
                assert np.isin(loc[loc>=0],ten.allowed(x.shape[1],(pts,k))[1]).all()
    a = np.array(expected,dtype="<i4")
    b = bundle(h)
    assert np.array_equal(a,b)
    assert (h[:,4]<=h[:,5]).all()
    return dict(rows=len(h),hard=int(h[:,5].sum()),short=int((h[:,5]-h[:,4]).sum()),
                original=digest(a.tobytes()),prefix=digest(b.tobytes()),
                candidates=int((z[:,:,0]>=0).sum()))


def main(work):
    pin = prev.load((OUT/"panels.json").read_bytes())
    assert pin["sources"]==pins()
    with ProcessPoolExecutor(4) as pool:
        jobs = {s:pool.submit(audit,work,s,pin) for s in SETS}
        records = {s:j.result() for s,j in jobs.items()}
    atomic(OUT/"legacy_replay.json",pack(records))


if __name__=="__main__":
    main(Path(sys.argv[1]))
