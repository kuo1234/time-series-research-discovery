"""Final fixed-center falsification on new synthetic roots."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import shift_trial as st
from shift_trial import np, pr, prev, world, rules, atomic, digest, pack, gzip, OUT, HERE, concurrent, time, os

START = 24576
STARTS = range(START,START+512,16)


def make(dest, start, pin, ref):
    batch = []
    for r in range(start,start+16):
        for j in range(16):
            for k,x in enumerate(world.views(119,r,j)):
                for t in range(3 if r < START+128 else 1):
                    z = st.disturb(x,r,j,t)
                    n,cats,lock,pts,vals = st.simple(z,ref,False)
                    long = z[4:]
                    yy = np.clip((long-np.median(long,axis=1,keepdims=True))/pr.texture(long),0,12)
                    a = np.minimum(yy[0],yy[1]) if n>=2640 else yy[0]
                    support = np.maximum(pr.sustained(a),pr.sustained(yy[2]))
                    score = round(float(support[pr.allowed(n,lock)[1]-30].max()),8)
                    if r==start and j==k==0:
                        locks = pr.frozen(z)
                        pp,ss,group = pr.long_maps(long,ref,locks)
                        assert group==cats[1] and locks[0]==lock and pts==pp[1,:2].tolist()
                        assert vals==ss[1,:2].tolist() and score==ss[1,5]
                    batch.append([r,4*j+k,t,n,lock,pts[0],*vals,score])
    atomic(dest,gzip.compress(pack([start,pin,batch]),compresslevel=3,mtime=0))
    return start


def predictions(work,create=False):
    pin = digest(pack([pr.validate(),digest((HERE/"BRIDGE.md").read_bytes()),digest(Path(__file__).read_bytes()),
                       digest((OUT/"transport.json").read_bytes()),digest((OUT/"thresholds.json").read_bytes())]))
    _, seals, clean, _ = st.read(work)
    assert seals==prev.load((OUT/"transport.json").read_bytes())["shards"]
    limits = {n:max(row[-1][1]-row[-1][0] for row in clean if row[3]==n) for n in world.LENS}
    a = {q:x[1] for g,k,q,n,h,x in prev.load((OUT/"thresholds.json").read_bytes()) if g=="ALL"}
    root = work/"last"
    root.mkdir(exist_ok=True)
    paths = {s:root/f"{s}.gz" for s in STARTS}
    if create:
        ref = pr.fit()
        cp, unit = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        jobs = min(4,len(os.sched_getaffinity(0)),4 if cp=="max" else max(1,int(cp)//int(unit)))
        with concurrent.futures.ProcessPoolExecutor(jobs) as pool:
            tasks = [pool.submit(make,p,s,pin,ref) for s,p in paths.items() if not p.exists()]
            for task in concurrent.futures.as_completed(tasks):
                print("last",task.result(),flush=True)
    assert set(root.glob("*.gz"))==set(paths.values())
    hashes, rows = {}, []
    for start,p in paths.items():
        blob = p.read_bytes()
        hashes[str(start)] = digest(blob)
        s, token, batch = prev.load(gzip.decompress(blob))
        assert s==start and token==pin
        assert [x[:3] for x in batch] == [[r,v,t] for r in range(s,s+16) for v in range(64)
                                           for t in range(3 if r<START+128 else 1)]
        rows.extend(batch)
    pos = np.array([x[5] for x in rows],dtype="<i4")
    raw,bank,texture = np.array([x[6:] for x in rows]).T
    f = raw>a[10][0]
    t = texture>a[0][5]
    b = bank>a[100][1]
    r = bank-raw>np.array([limits[x[3]] for x in rows])
    actions = dict(F=f,T=t,keep=f|t,observed=(f&b)|t,conservative=f|(t&r),veto=(f&b)|(t&r))
    stamps = {k:digest(np.where(mask,pos,-1).tobytes()) for k,mask in actions.items()}
    record = pack(dict(pin=pin,shards=hashes,actions=stamps,limits=limits,
                       thresholds=[a[10][0],a[0][5],a[100][1]]))+b"\n"
    out = OUT/"last.json"
    if create:
        atomic(out,record)
    else:
        assert record==out.read_bytes()
    return rows, actions


if __name__=="__main__":
    t = time.monotonic()
    records, arms = predictions(Path(sys.argv[1]),True)
    print("sealed last",len(records),len(arms),time.monotonic()-t)
