"""QUIET95. Select normal IDs first; never open an injected NPZ."""
import argparse
from collections import defaultdict
import csv
import hashlib
import itertools
import json
from math import isfinite
from pathlib import Path

PATH = Path(__file__).resolve().parents[1]/"calibration/calibration.csv"


def digest(path=PATH):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def rank(n):
    return (95*(n+1)+99)//100


def load(path=PATH):
    import detect as d
    if path is None:
        return None
    table,seen = {},set()
    with Path(path).open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = int(r["T"]),r["method"],r["direction"]
            n,k = int(r["n"]),int(r["k"])
            if (key in seen or key[0] not in (1440,2880,5760) or float(r["alpha"])!=.1
                    or key[1] not in d.QUIET or key[2] not in d.DIRECTIONS
                    or n<0 or k!=rank(n)):
                raise ValueError("invalid calibration cell")
            seen.add(key)
            if k>n or r["status"]=="INSUFFICIENT":
                if r["status"]!="INSUFFICIENT" or r["c"]!="NA":
                    raise ValueError("invalid missing calibration")
                continue
            table[key] = float(r["c"])
            if r["status"]!="PASS" or not isfinite(table[key]):
                raise ValueError("invalid calibration threshold")
    return table


def one(job):
    import numpy as np
    import detect as d
    p,r = job
    assert digest(p)==r["npz_sha256"]
    with np.load(p,allow_pickle=False) as f:
        v = dict(f)
    assert {k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in v.items()}==r["scores"]
    result = d.predict(v,r["T"],None)
    return {(r["T"],m,direction):max((x["strength"] for x in result["alarms"]
            if x["method"]==m and x["direction"]==direction and x["alpha"]==.1),default=-float("inf"))
            for m,direction in itertools.product(d.QUIET,d.DIRECTIONS)}


def run(path,workers=1):
    from multiprocessing import Pool
    import detect as d
    from regress_old import COVERAGE,root,legacy
    cohorts = legacy("cohorts")
    values,inputs,seals = defaultdict(list),defaultdict(list),{}
    jobs = []
    for batch in ("S4","S5","S6"):
        work = root(batch)
        seals[batch] = digest(work/"seal.json")
        assert seals[batch]==COVERAGE[batch]["seal_sha256"]
        seal = json.loads((work/"seal.json").read_bytes())
        # Select by the generator's normal-side ID before opening any NPZ.
        normal = {key for _,key,_,info in cohorts._cases(batch) if info["side"]=="normal"}
        assert len(normal)==288
        for meta,r in zip(seal["manifest"],seal["receipts"],strict=True):
            key,T = meta["key"],meta["T"]
            if key not in normal:
                continue
            normal.remove(key)
            assert key==r["key"] and T==r["T"] and meta["input_sha256"]==r["input_sha256"]
            jobs.append((work/"local"/(key+".npz"),r))
            inputs[T].append((batch,key,meta["input_sha256"],r["npz_sha256"]))
        assert not normal
    with Pool(workers) as pool:
        for result in pool.imap(one,jobs):
            for key,value in result.items():
                values[key].append(value)
    rows = []
    for T,arm,direction in itertools.product((1440,2880,5760),d.QUIET,d.DIRECTIONS):
        x = sorted(values[T,arm,direction])
        n,k = len(x),rank(len(x))
        assert n==len(inputs[T])==288
        ok = k<=n and isfinite(x[k-1])
        listing = json.dumps(sorted(inputs[T]),separators=(",",":")).encode()
        rows.append(dict(T=T,method=arm,direction=direction,alpha=.1,n=n,k=k,c=x[k-1] if ok else "NA",
                         no_alarm=x.count(-float("inf")),status="PASS" if ok else "INSUFFICIENT",
                         seal_sha256=json.dumps(seals,sort_keys=True),
                         input_manifest_sha256=hashlib.sha256(listing).hexdigest()))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("cells",len(rows),"INSUFFICIENT",len(rows)-len(load(path)),"SHA256",digest(path))


if __name__=="__main__":
    import os
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise RuntimeError("CPU only, assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("path",type=Path,nargs="?",default=PATH)
    p.add_argument("--workers",type=int,default=1)
    run(**vars(p.parse_args()))
