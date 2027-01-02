"""Lab-only prediction stage. No links, official windows or truth files."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re
import time
import numpy as np

from deps14 import HERE, PINS, digest, io13, verify
from curves14 import predict, BASE, RANK

OLD_PIN = "e7afa8197a6187bd1ac5c1260ebb569c9980d695907bf38732f26b36ce6fdb74"


def get(path,h):
    return json.loads(io13.check(path,h).read_bytes())


def signature():
    verify()
    return {"plan":{p.name:digest(p) for p in HERE.iterdir() if p.suffix in (".py",".md")},
            "dependencies":PINS}


def manifest(cache):
    files = get(cache/"manifest.json",io13.PIN)["files"]
    if len(files)!=396 or any(not re.fullmatch("[0-9a-f]{32}",s) for s in files):
        raise ValueError("unexpected manifest")
    return files


def task(job):
    cache,out,old,key,source,old_meta,replay = job
    x = io13.load(cache/"blind"/f"{key}.npz",source)
    previous = None
    if old is not None:
        path = io13.check(old/"pred"/f"{key}.npz",old_meta["sha"])
        with np.load(path,allow_pickle=False) as z:
            previous = ({k:z[k] for k in BASE},old_meta["meta"])
    curves,meta = predict(x,previous)
    path = out/"pred"/f"{key}.npz"
    record = out/"meta"/f"{key}.json"
    if replay:
        if meta!=get(record,replay["meta"]):
            raise ValueError("replay metadata mismatch")
        with np.load(io13.check(path,replay["sha"]),allow_pickle=False) as z:
            if tuple(z.files)!=RANK:
                raise ValueError("arm mismatch")
            for arm,value in curves.items():
                prior = z[arm]
                if prior.shape!=value.shape or prior.dtype!=value.dtype or prior.tobytes()!=value.tobytes():
                    raise ValueError("replay curve mismatch")
        return key,replay
    with path.open("xb") as stream:
        np.savez(stream,**curves)
    path.chmod(0o400)
    return key,dict(sha=digest(path),meta=io13.write(record,meta))


def preflight(root,pin):
    """Verify the complete prediction seal before a separate score process opens any data."""
    seal = get(root/"sealed.json",pin)
    cfg = get(root/"freeze.json",seal["freeze"])
    if (cfg["smoke"] or cfg["code"]!=signature() or cfg["manifest"]!=io13.PIN
            or len(seal["files"])!=396 or seal["replayed"]!=396 or cfg["at"]>seal["at"]):
        raise ValueError("incomplete or inconsistent seal")
    for k,row in seal["files"].items():
        if not re.fullmatch("[a-f0-9]{32}",k):
            raise ValueError("key format")
        io13.check(root/"pred"/f"{k}.npz",row["sha"])
        io13.check(root/"meta"/f"{k}.json",row["meta"])
    return seal["files"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache",type=Path,help="NIGHT11 blind cache")
    ap.add_argument("out",type=Path)
    ap.add_argument("--old-cpu",type=Path,help="optional NIGHT13 cpu snapshot")
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--workers",type=int,default=1)
    a = ap.parse_args()
    if not __debug__ or a.workers<1:
        raise ValueError("enable assertions and use positive workers")
    os.umask(0o077)
    m = manifest(a.cache)
    prev = {}
    if a.old_cpu:
        prev = get(a.old_cpu/"sealed.json",OLD_PIN)["files"]
        if prev.keys()!=m.keys():
            raise ValueError("mismatched old roster")
    keys = sorted(m)[:4 if a.smoke else None]
    a.out.mkdir(parents=True)
    for name in ("pred","meta"):
        (a.out/name).mkdir()
    cfg = dict(code=signature(),manifest=io13.PIN,previous=OLD_PIN if prev else None,
               arms=RANK,smoke=a.smoke,count=len(keys),workers=a.workers,at=time.time())
    freeze = io13.write(a.out/"freeze.json",cfg)
    print("FREEZE",freeze,flush=True)
    records = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for repeat in (False,True):
            order = keys[::-1] if repeat else keys
            jobs = [(a.cache,a.out,a.old_cpu,k,m[k],prev.get(k),records.get(k)) for k in order]
            for i,(key,row) in enumerate(pool.map(task,jobs),1):
                if key!=order[i-1]:
                    raise ValueError("roster order")
                records[key] = row
                if i%25==0:
                    print("REPLAY" if repeat else "PRED",i,flush=True)
    io13.check(a.out/"freeze.json",freeze)
    if signature()!=cfg["code"] or set(records)!=set(keys):
        raise ValueError("signature drift")
    for name in ("pred","meta"):
        (a.out/name).chmod(0o500)
    print("SMOKE" if a.smoke else "SEALED",io13.write(a.out/"sealed.json",
        dict(freeze=freeze,files=records,replayed=len(keys),at=time.time())))


if __name__=="__main__":
    main()
