"""Trusted join only after replay; VP2 identities never enter the predictor."""
from pathlib import Path as P
import sys
import time
import numpy as np
sys.path.insert(0,str(P(__file__).resolve().parent))
from blind870 import HERE,ROOT,io,signature,rank16

PUBLIC = "0b47e72a353970a33786b89207a51b5fb1613dafc584cb8d8e793415fb554d3d"
INPUT = "a1be8e695956ec8be1b2d9d825c23e2778eaa86ab6a88ce3db6750fd60fe06d6"


def registry():
    jobs = io.read(HERE/"jobs.json",INPUT)
    return io.read(HERE/"registry.json",jobs["registry"])


def check(lane,pin,visual,n):
    path = HERE/lane
    rec = io.read(path/"sealed.json",pin)
    cfg = io.read(path/"freeze.json",rec["freeze"])
    assert cfg["code"]==signature() and cfg["lane"]==lane and cfg["visual"]==visual
    assert rec["replayed"]==len(rec["files"])==n and cfg["at"]<rec["at"]
    for k,f in rec["files"].items():
        io.check(path/f"{k}.npz",f["pred"])
        io.check(path/f"{k}.json",f["meta"])
    return rec["files"]


def prior_keys():
    links = io.read(ROOT/"night11/links.json","595afcedf47e733aa2629e98f4a9ae72a25b664996508cd45a13938c265ed3b1")
    return {j:k for k,(s,j) in links.items() if s=="night10u"}


def verify(pin,visual):
    assert __debug__
    files = check("overlap",pin,visual,350)
    names = registry()
    remap = prior_keys()
    prior = ROOT/"night16"
    hist = io.read(prior/"freeze_public.json",PUBLIC)
    old = {a:io.read(prior/a/"sealed.json",hist["lanes"][a])["files"] for a in ("rank","outside")}
    assert set(files)=={k for k,r in names.items() if r["prior"]}
    for token,f in files.items():
        k = remap[names[token]["prior"]]
        detail = io.read(HERE/f"overlap/{token}.json",f["meta"])
        for a in old:
            assert io.encode(detail[a])==io.check(prior/f"{a}/{k}.json",old[a][k]["meta"]).read_bytes(),a
        with np.load(HERE/f"overlap/{token}.npz") as z,np.load(io.check(
                prior/f"rank/{k}.npz",old["rank"][k]["pred"])) as original:
            assert tuple(z)==rank16.NAMES
            for a in z:
                assert z[a].dtype==original[a].dtype and z[a].tobytes()==original[a].tobytes(),a
    print("MATCHED",io.save(HERE/"matched.json",dict(overlap=pin,visual=visual,public=PUBLIC,
          files=len(files),curves=5950,at=time.time(),code=io.sha(P(__file__)))))


if __name__=="__main__":
    verify(*sys.argv[1:])
