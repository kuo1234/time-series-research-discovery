"""Last falsification, fresh roots. Return to the visual background before offering idle seats."""
from pathlib import Path
import sys
import io
from concurrent.futures import ProcessPoolExecutor,as_completed
sys.path.insert(0,str(Path(__file__).resolve().parent))
from challenge import (TESTS,DENSE,stream,witness,extract,smooth,valleys,token,np,atomic,
                       pack,digest,prev,HERE,OUT,POS)
from islands import rules,vi
from retention import bundle,gen


def gap_cost(y,points,z,g):
    cost = np.full(5,99.)
    if g.max()<3:
        return cost
    image = y.mean(0)
    ridge = smooth(image,19)
    bg = np.quantile(ridge,.20)+.35
    lows = valleys(image,ridge,3)
    for j in np.flatnonzero(g>=3):
        c = int(z[5+j,POS])
        for p in points:
            l,r = sorted((p,c))
            if min(ridge[l],ridge[r])<3 or (ridge[l:r]>2).mean()<.82:
                continue
            for t in lows[(lows>l+10)&(lows<r-10)]:
                if t<44 or t+44>=len(image):
                    continue
                side = np.minimum(y[:,t-44:t-11].mean(1),y[:,t+11:t+44].mean(1))
                bottom = y[:,t-1:t+2].mean(1)
                if side.min()<2 or (side-bottom).min()<1.6 or bottom.mean()>.45*side.mean():
                    continue
                if min(side.mean(),(side-bottom).mean())<3 or side.mean()-bg<2.:
                    continue
                # Reconstruct one contiguous low trough, then inspect its mean return.
                cut = bg+.60*(side.mean()-bg)
                a,b = t,t+1
                while a>l and image[a-1]<cut:
                    a -= 1
                while b<=r and image[b]<cut:
                    b += 1
                if not 3<=b-a<=24:
                    continue
                ratio = (image[a:b].mean()-bg)/(side.mean()-bg)
                cost[j] = min(cost[j],round(float(ratio),8))
    return cost


def pieces(work,name):
    start = 94208 if name in DENSE else 92160
    return [(work/name/f"{r}.bin",name,r) for r in range(start,start+128,16)]


def version():
    return digest(pack([token(),digest(Path(__file__).read_bytes()),digest((HERE/"RESERVE.md").read_bytes())]))


def piece(path,name,start,pin):
    xs,ys,gs,cs,original = [],[],[],[],[]
    for r in range(start,start+16):
        for b in range(16):
            for j,x in stream(name,r,b):
                mu,s = rules.location(x)
                old = rules.route((x-mu)/s)
                pts = rules.choose(old)
                p = [*gen.world.D,*pts,*([-1]*(2-len(pts)))]
                original.append([r,4*b+j,x.shape[1],int(old[0].max()>=3.5),len(pts),
                                 *p,*(rules.seed(c) if c>=0 else -1 for c in p)])
                h,z = extract(x,len(xs)<2)
                g = witness(x[4:],pts,z)
                xs.append([r,4*b+j,*h])
                ys.append(z)
                gs.append(g)
                cs.append(gap_cost(x[4:],pts,z,g))
    f = io.BytesIO()
    f.write(pack([name,start,pin])+b"\n")
    assert np.array_equal(bundle(np.array(xs)),np.array(original))
    for q,typ in zip((xs,ys,gs,cs,original),("<i4","<f8","<f8","<f8","<i4")):
        np.save(f,np.array(q,dtype=typ),allow_pickle=False)
    atomic(path,f.getvalue())
    return name,start


def readback(work,name):
    arrays,hashes = [],[]
    sig = version()
    for path,_,start in pieces(work,name):
        data = path.read_bytes()
        hashes.append(digest(data))
        f = io.BytesIO(data)
        assert prev.load(f.readline())==[name,start,sig]
        arrays.append([np.load(f,allow_pickle=False) for _ in range(5)])
        assert not f.read()
    h,z,g,c,a = [np.concatenate(v) for v in zip(*arrays)]
    assert np.array_equal(bundle(h),a) and len(h)==4096
    receipt = dict(parts=hashes,rows=len(h),short=int((h[:,5]-h[:,4]).sum()),hard=int(h[:,5].sum()),
                   original=digest(a.tobytes()),prefix=digest(bundle(h).tobytes()))
    return h,z,g,c,receipt


if __name__=="__main__":
    work = Path(sys.argv[1])/"third"
    sig = version()
    with ProcessPoolExecutor(4) as pool:
        jobs = []
        for name in TESTS:
            (work/name).mkdir(exist_ok=True,parents=True)
            for args in pieces(work,name):
                if not args[0].exists():
                    jobs.append(pool.submit(piece,*args,sig))
        for job in as_completed(jobs):
            print(*job.result(),flush=True)
