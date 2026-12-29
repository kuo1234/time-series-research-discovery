"""Secondary transport stress. Compute clean-reference and fixed long gate decisions only."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict as pr
from predict import (np, OUT, HERE, rules, world, prev, atomic, pack, digest,
                     concurrent, gzip, os, time)
TYPES = ("base", "gain", "wide")
GROUPS = ("all", "texture", "floor", "halves", "length")
WATCH = "halves.0.5.5"
CHUNKS = list(range(12288, 20480, 512))+list(range(22528, 22656, 8))


def disturb(x, r, b, t):
    if not t:
        return x
    y = x.copy()
    n = y.shape[1]
    rng = np.random.default_rng([10190101+t, r, b])
    gain, lo, hi, width = (1.25, -.5, 1.5, 150) if t == 1 else (1.12, .9, -.3, 240)
    j = int(rng.integers(68, n-width-30))
    y[4:] *= gain
    y[4:] += np.linspace(lo, hi, n)
    y[4:, j:j+width] += rng.uniform(4., 7.)
    return y


def simple(x, ref, crosscheck):
    mu, s = rules.location(x)
    g = rules.route((x-mu)/s)
    lock = (rules.choose(g), int(g[0].max() >= 3.5))
    n = x.shape[1]
    seen = pr.allowed(n, lock)[1]
    y = x[4:]
    sigma = pr.texture(y)
    points, values = [], []
    for j, z in enumerate(pr.backgrounds(y,ref,sigma)):
        z = np.clip(z,0,12)
        c = np.minimum(z[0],z[1]) if n >= 2640 else z[0]
        a = np.maximum(pr.sustained(c),pr.sustained(z[2]))[seen-30]
        p = a.argmax()
        points.append(int(seen[p]))
        values.append(round(float(a[p]),8))
        if j == 1:
            break
    category = int(np.searchsorted([1.15,1.45], np.median(sigma)))
    halves = [np.median(pr.texture(z)) for z in np.split(y,2,axis=1)]
    low = int(np.searchsorted([1.13,1.35,1.61], min(halves)))
    extended = low*2 + int(max(halves) > 1.3*min(halves))
    if crosscheck:
        locks = pr.frozen(x)
        pp, ss, group = pr.long_maps(y,ref,locks)
        assert locks[0] == lock and category == group
        assert points == pp[1,:2].tolist() and values == ss[1,:2].tolist()
    return [n, [0,category,low,extended,n], lock, points, values]


def shard(folder, start, pin, ref):
    out = folder/f"{start}.gz"
    rows = []
    normal = start < 22528
    count = 512 if normal else 8
    for r in range(start, start+count):
        for b in ([(r//8+3*r)%16] if normal else range(16)):
            for i, x in enumerate(world.views(117 if normal else 118, r,b,normal)):
                for t in ([int(r>=16384)] if normal else range(3)):
                    y = disturb(x,r,b,t)
                    rows.append([r, 4*b+i, t, *simple(y,ref, r==start and i==0 and (normal or b==0))])
    atomic(out, gzip.compress(pack([pin,start,rows]), compresslevel=3, mtime=0))
    return start


def read(work, create=False):
    pin = digest(pack([pr.validate(), digest(Path(__file__).read_bytes()),
                       digest((HERE/"SHIFT.md").read_bytes()),digest((OUT/"choice.json").read_bytes())]))
    folder = work/"transport"
    folder.mkdir(exist_ok=True)
    def file(s):
        return folder/f"{s}.gz"
    if create:
        ref = pr.fit()
        todo = [s for s in CHUNKS if not file(s).exists()]
        cp, unit = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        workers = min(4, len(os.sched_getaffinity(0)), (4 if cp=="max" else max(1,int(cp)//int(unit))))
        with concurrent.futures.ProcessPoolExecutor(workers) as pool:
            futures = [pool.submit(shard,folder,s,pin,ref) for s in todo]
            for f in concurrent.futures.as_completed(futures):
                print("transport", f.result(), flush=True)
    assert set(folder.glob("*.gz")) == {file(s) for s in CHUNKS}
    rows, hashes = [], {}
    for s in CHUNKS:
        blob = file(s).read_bytes()
        hashes[str(s)] = digest(blob)
        k, start, batch = prev.load(gzip.decompress(blob))
        assert k == pin and s == start
        if s < 22528:
            assert [x[:3] for x in batch] == [[r,4*((r//8+3*r)%16),int(r>=16384)] for r in range(s,s+512)]
        else:
            assert [x[:3] for x in batch] == [[r,v,t] for r in range(s,s+8) for v in range(64) for t in range(3)]
        rows.extend(batch)
    return pin, hashes, rows[:8192], rows[8192:]


def decision(work, create=False):
    pin, hashes, cal, rows = read(work, create)
    cuts = prev.load((OUT/"thresholds.json").read_bytes())
    prior = {(g,i,q):z[1] for g,i,q,n,a,z in cuts}
    f,b = np.array([x[-1] for x in rows]).T
    f0,b0 = np.array([x[-1] for x in cal]).T
    group, ref = [np.array([x[4] for x in y]) for y in (rows,cal)]
    initial = b > np.array([prior["NOISE",int(g),5][1] for g in group[:,1]])
    actions = {"FILE": f > prior["ALL",0,10][0], "BANK": initial}
    gates = []
    for i, name in enumerate(GROUPS):
        for beta in [0., .5, 1.]:
            for alpha in (1,5,10,20):
                tag = f"{name}.{beta}.{alpha}"
                after = np.zeros(len(rows), bool)
                for k in np.union1d(group[:,i],ref[:,i]):
                    a = np.sort((b0-beta*f0)[ref[:,i]==k])
                    n = len(a)
                    rank = min(n, ((n+1)*(1000-alpha)+999)//1000)
                    cut = float(a[rank-1]) if n else None
                    if n:
                        mask = group[:,i]==k
                        after[mask] = initial[mask] & (b[mask] > cut+beta*f[mask])
                    gates.append([tag,int(k),n,rank,(n+1-rank)/(n+1),cut])
                actions[tag] = after
                assert (after <= initial).all()
    assert WATCH in actions and len(actions)==62
    positions = np.array([x[-2] for x in rows], dtype="<i4")
    decisions = {k:digest(np.where(v,positions[:,int(k!="FILE")],-1).tobytes()) for k,v in actions.items()}
    record = pack(dict(pin=pin, shards=hashes, gates=gates, predictions=decisions))+b"\n"
    path = OUT/"transport.json"
    if create:
        atomic(path,record)
    else:
        assert path.read_bytes()==record
    return rows, actions


if __name__ == "__main__":
    t = time.monotonic()
    rows, actions = decision(Path(sys.argv[1]),True)
    print("sealed transport",len(rows),len(actions),time.monotonic()-t)
