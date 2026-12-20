"""C6: one order statistic per detector, direction and series length."""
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
    table,seen = {},set()
    with Path(path).open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = int(r["T"]),r["arm"],r["direction"]
            n,k = int(r["n"]),int(r["k"])
            if (key in seen or key[1] not in d.MAIN or key[2] not in d.DIRECTIONS
                    or n<0 or k!=rank(n)):
                raise ValueError("invalid calibration cell")
            seen.add(key)
            if k>n:
                if r["status"]!="INSUFFICIENT" or r["c"]!="NA":
                    raise ValueError("invalid missing calibration")
                continue
            table[key] = float(r["c"])
            if r["status"]!="PASS" or not isfinite(table[key]):
                raise ValueError("invalid calibration threshold")
    return table


def run(path):
    import detect as d
    import cohorts
    from evaluate import read_points
    from regress_old import COVERAGE, root
    values,inputs,seals = defaultdict(list),defaultdict(list),{}
    for batch in ("S1","S2","S3"):
        work = root(batch)/batch
        seals[batch] = digest(work/"seal.json")
        assert seals[batch]==COVERAGE[batch]["seal_sha256"]
        seal = json.loads((work/"seal.json").read_bytes())
        # Select by the generator's normal-side ID before opening any NPZ.
        normal = {key for _,key,_,info in cohorts.old._cases(batch) if info["side"]=="normal"}
        assert len(normal)==288
        for meta,r in zip(seal["manifest"],seal["receipts"],strict=True):
            key,T = meta["key"],meta["T"]
            if key not in normal:
                continue
            normal.remove(key)
            assert key==r["key"] and digest(work/"local"/(key+".npz"))==r["npz_sha256"]
            v = read_points(work,meta,r)
            inputs[T].append((batch,key,meta["input_sha256"],r["npz_sha256"]))
            for direction,sm in d.smooth(v,d.MAIN):
                for arm in d.MAIN:
                    values[T,arm,direction].append(float(d.Z(sm[arm]).max()))
        assert not normal
    rows = []
    for T,arm,direction in itertools.product((1440,2880,5760),d.MAIN,d.DIRECTIONS):
        x = sorted(values[T,arm,direction])
        n,k = len(x),rank(len(x))
        assert all(map(isfinite,x)) and n==len(inputs[T])
        listing = json.dumps(sorted(inputs[T]),separators=(",",":")).encode()
        rows.append(dict(T=T,arm=arm,direction=direction,n=n,k=k,c=x[k-1] if k<=n else "NA",
                         status="PASS" if k<=n else "INSUFFICIENT",
                         seal_sha256=json.dumps(seals,sort_keys=True),
                         input_manifest_sha256=hashlib.sha256(listing).hexdigest()))
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("cells",len(rows),"INSUFFICIENT",len(rows)-len(load(path)),"SHA256",digest(path))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser()
    p.add_argument("path",type=Path,nargs="?",default=PATH)
    run(p.parse_args().path)
