"""DEV2 only. No confirmation roots, GPU or new U inference."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
import synth1 as S

ROOT = 7622601
P = Path("dev2")
G = S.G


def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def replay_maps(root):
    for row in (root/"SEAL.sha256").read_text().splitlines():
        h,name = row.split(maxsplit=1)
        if name in ("code/af350.py","code/eng.py","code/readout.py","code/official.py","roster.csv"):
            assert checksum(root/name)==h
    sys.path.insert(0,str(root/"code"))
    import readout as R
    assert Path(R.__file__).resolve()==(root/"code/readout.py").resolve()
    with (root/"roster.csv").open() as inp:
        rows = sorted(csv.DictReader(inp),key=lambda r:r["key"])
    assert len(rows)==350
    baseline = Path.home()/"m2_n0_cpu_v1"
    sealed = json.loads((baseline/"out/pred_seal.json").read_text())["files"]
    receipts = []
    for r in rows:
        k = r["key"]
        p = baseline/"private"/(k+".npz")
        assert checksum(p)==sealed[k]
        widths = (480,240,60) if int(r["T"])>=2640 else (240,60)
        d = R.fuse([R.curve(root/"maps",r["file"],w) for w in widths])
        with np.load(p) as z:
            np.testing.assert_array_equal(d,z["M2_NONE"])
        receipts.append((k,G.digest(d)))
    print("M2 map fusion identical:",len(receipts),hashlib.sha256(json.dumps(receipts).encode()).hexdigest())


def generate(extension=False):
    assert not P.exists()
    old = [p for p in (S.W/"inputs/synth").glob("*/T/*.npy")]
    assert len(old)>=1568
    past = {G.digest(x,n) for p in old for x in [np.load(p)] for n in [None,6]}
    # Also check the unmodified bases of the previous three batches.
    for stage in ("dev","check","shift"):
        for f in range(4):
            for b in range(S.BATCH[stage][1]):
                for length in (20,60):
                    u,noise,*_ = S.mother(stage,f,b,length)
                    past.update(G.digest(u["mother"]+noise,n) for n in (None,6))
    root = ROOT
    if extension:
        previous = Path("../dev2")
        assert checksum(previous/"inputs.json")=="07263e96c430335509db5c707ac3867bb0703cccdf2f44eff5058000ff4fb23c"
        for name in ("bases","roster"):
            path = previous/"truth"/(name+".csv")
            assert checksum(path)==json.loads((previous/"inputs.json").read_text())["hashes"]["truth/"+path.name]
            with path.open() as f:
                for row in csv.DictReader(f):
                    past.update((row["exact"],row["rounded"]))
        root = 7622611
    S.BATCH = {"dev":(root,4,"dev")}
    xdir,truth = P/"inputs",P/"truth"
    xdir.mkdir(parents=True)
    truth.mkdir()
    seen,rows,events,bases = set(),[],[],[]
    rng = G.rng(root,255,255,255,2)
    for f in range(4):
        for b in range(4):
            data,pairs,mothers = S.series("dev",f,b)
            assert set(data)==set(G.VARIANTS)|{f"D{i}" for i in range(6)}
            assert len(pairs)>=12
            for index,n in enumerate((20,60)):
                u,noise,*_ = S.mother("dev",f,b,n)
                m = u["mother"]+noise
                exact,rounded = G.digest(m),G.digest(m,6)
                assert mothers[index]==exact and not {exact,rounded} & past
                bases.append(dict(family=f,base=b,cycles=n,exact=exact,rounded=rounded))
            for v,(x,ev) in data.items():
                key = "d2-"+rng.bytes(8).hex()
                assert np.isfinite(x).all() and len(x)>=480
                exact,rounded = G.digest(x),G.digest(x,6)
                assert not {exact,rounded} & (past|seen)
                seen.update((exact,rounded))
                labels = np.zeros(len(x),bool)
                for a,z,k in ev:
                    assert 0<=a<z<=len(x)
                    labels[a:z] = True
                    events.append(dict(key=key,start=int(a),end=int(z),kind=k))
                assert list(map(tuple,G.runs(labels)))==[(a,z) for a,z,_ in ev]
                np.save(xdir/(key+".npy"),x)
                rows.append(dict(key=key,family=f,base=b,variant=v,T=len(x),
                                 mother=mothers[int(v.startswith("D"))],exact=exact,rounded=rounded))
    assert len(rows)==len({r["key"] for r in rows})==224
    assert len({r["rounded"] for r in bases})==32
    for name,t in [("roster",rows),("events",events),("bases",bases)]:
        with (truth/(name+".csv")).open("x") as f:
            w = csv.DictWriter(f,fieldnames=list(t[0]))
            w.writeheader()
            w.writerows(t)
    seal = dict(root=root,files=len(rows),events=len(events),past_files=len(old),
                hashes={str(p.relative_to(P)):checksum(p) for p in sorted(P.rglob("*")) if p.is_file()})
    (P/"inputs.json").write_text(json.dumps(seal,sort_keys=True))
    print("DEV2",len(rows),len(events),len(old),checksum(P/"inputs.json"))


if __name__=="__main__":
    assert __debug__ and os.nice(0)==19 and os.environ["CUDA_VISIBLE_DEVICES"]==""
    if sys.argv[1:]==["generate"]:
        generate()
    elif sys.argv[1:]==["extension"]:
        generate(True)
    elif len(sys.argv)==3 and sys.argv[1]=="maps":
        replay_maps(Path(sys.argv[2]))
    else:
        raise SystemExit("generate | maps ROOT")
