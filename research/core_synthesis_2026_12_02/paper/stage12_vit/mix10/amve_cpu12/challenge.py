"""Post-primary new roots. Independent image-only witness for two neighbouring islands."""
from pathlib import Path
import sys
import io
from concurrent.futures import ProcessPoolExecutor, as_completed
sys.path.insert(0,str(Path(__file__).resolve().parent))

from panels import views, gen, np, pack, prev, atomic, digest, OUT, HERE, pins
from islands import smooth, valleys, POS, BLOCK, B, extract

TESTS = ("base","random","double","long_noise","twins","twinsgain","joined","dent")
DENSE = TESTS[4:]
CAL = "double_null"


def witness(y,pts,z):
    result = np.zeros(5)
    if not pts:
        return result
    image = y.mean(0)
    ridge = smooth(image,19)
    fine = smooth(image,3)
    cuts = valleys(image,ridge,3)
    if not len(cuts):
        return result
    for j,a in enumerate(z[5:10]):
        c = int(a[POS])
        if c<0 or a[BLOCK] or a[B]<1.5 or ridge[c]<2.5:
            continue
        for p in pts:
            if ridge[p]<2.5:
                continue
            l,r = sorted((p,c))
            low = cuts[(cuts>l+10)&(cuts<r-10)]
            if not len(low) or (ridge[l:r]>2.).mean()<.82:
                continue
            # Check for an actual short trough, with evidence on each side on every lane.
            for g in low:
                if g<44 or g+44>=len(image):
                    continue
                side = np.minimum(y[:,g-44:g-11].mean(1),y[:,g+11:g+44].mean(1))
                depth = side-y[:,g-1:g+2].mean(1)
                if side.min()<2. or depth.min()<1.6 or fine[g]>.45*side.mean():
                    continue
                strength = min(float(side.mean()),float(depth.mean()),float(ridge[c]),float(ridge[p]))
                result[j] = max(result[j],round(strength,8))
    return result


def stream(name,r,b):
    twin = name in DENSE
    stage = 320 if name==CAL else 322 if twin else 321
    source = {"dent":"twins","long_noise":"random",CAL:"double"}.get(name,name)
    for j,x in views(source,stage,r,b,0):
        if name=="dent" and j:
            _,a,d,_ = gen.pair_layout(r,b)
            rng = np.random.default_rng([110012,r,b])
            rng.permutation([0,1])
            amp = rng.choice([3.5,4.7,6.3,8.1],2).min()
            x[4:,a[1]:d[0]] += .40*amp
            x[:4,a[1]:d[0]] += .40*.22*amp
        if name=="long_noise":
            rng = np.random.default_rng([120501,r,b])
            n = x.shape[1]
            w = int(rng.integers(n//5,2*n//3))
            start = int(rng.integers(64,n-w))
            x[4:,start:start+w] += rng.uniform(3.4,8.)
        yield j,x
        if name==CAL:
            break


def parts(work,name):
    start,stride = (81920,256) if name==CAL else (88064 if name in DENSE else 86016,16)
    return [(work/name/f"{r}.bin",name,r,stride) for r in range(start,start+8*stride,stride)]


def token():
    return digest(pack([pins(),digest((HERE/"SECOND.md").read_bytes()),digest(Path(__file__).read_bytes())]))


def extract_part(path,name,r0,stride,signature):
    headers, features, gaps = [],[],[]
    for r in range(r0,r0+stride):
        for b in ([(r//8+3*r)%16] if name==CAL else range(16)):
            for j,x in stream(name,r,b):
                h,z = extract(x,not headers or len(headers)==1)
                headers.append([r,b*4+j,*h])
                gaps.append(witness(x[4:],h[4:4+h[3]],z))
                features.append(z)
    f = io.BytesIO()
    f.write(pack([name,r0,signature])+b"\n")
    for arr in [np.asarray(headers,dtype="<i4"),np.asarray(features,dtype="<f8"),np.asarray(gaps,dtype="<f8")]:
        np.save(f,arr,allow_pickle=False)
    atomic(path,f.getvalue())
    return name,r0


def collect(work,name):
    arrays = []
    hashes = []
    key = token()
    for path,_,r,stride in parts(work,name):
        raw = path.read_bytes()
        hashes.append(digest(raw))
        f = io.BytesIO(raw)
        assert prev.load(f.readline())==[name,r,key]
        h,z,g = [np.load(f,allow_pickle=False) for _ in range(3)]
        n = stride*(1 if name==CAL else 32)
        assert h.shape==(n,8) and z.shape==(n,15,10) and g.shape==(n,5)
        assert np.isfinite(z).all() and np.isfinite(g).all() and not f.read()
        arrays.append((h,z,g))
    return [np.concatenate(a) for a in zip(*arrays)]+[hashes]


def main(work):
    sig = token()
    with ProcessPoolExecutor(4) as pool:
        tasks = []
        for name in (CAL,*TESTS):
            (work/name).mkdir(exist_ok=True,parents=True)
            for args in parts(work,name):
                if not args[0].exists():
                    tasks.append(pool.submit(extract_part,*args,sig))
        for j in as_completed(tasks):
            print(*j.result(),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
