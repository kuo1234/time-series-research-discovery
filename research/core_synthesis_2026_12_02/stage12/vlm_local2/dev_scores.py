"""Isolated, offline DEV2 scoring. Never open the synthetic truth or any real series."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def guard():
    if not (Path(os.environ["VWORK"])/"GPU_OK").is_file():
        raise RuntimeError("GPU release flag missing")
    users = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader"],text=True)
    if any(x.strip() and x.strip()!=str(os.getpid()) for x in users.splitlines()):
        raise RuntimeError("GPU busy; stopping at a file boundary")


def m2(root):
    sys.path.insert(0,str(root/"code"))
    import af350 as A
    import readout as R
    import torch
    for row in (root/"SEAL.sha256").read_text().splitlines():
        h,name = row.split(maxsplit=1)
        if name in ("code/af350.py","code/eng.py","code/readout.py","code/frame.npy"):
            assert digest(root/name)==h
    assert Path(A.eng.__file__).resolve()==(root/"code/eng.py").resolve()
    assert torch.backends.cuda.matmul.allow_tf32
    A.eng.model()
    def project(x):
        z = A.eng.own(x)
        widths = [(480,120),(240,60),(60,60)] if len(z)>=2640 else [(240,60),(60,60)]
        cs = []
        for w,step in widths:
            starts = A.eng.starts_of(len(z),w,step,tail=True)
            tok,tmp = A.store(len(starts),None)
            assert tmp is None
            A.encode(z,starts,w,tok)
            maps = A.maps(tok,starts,w)["x30"]
            assert np.isfinite(maps).all()
            cs.append(R.stitch(R.columns(maps,w),starts,len(z),w))
            del tok
            torch.cuda.empty_cache()
        return R.fuse(cs)
    return project


def n0(renderer):
    import n0 as N
    old = N.load_old()
    weights = N.C.env("VIT_MODEL")
    assert digest(weights)==N.WEIGHTS
    eu = old.trial.load_eu(N.C.env("NF_EU"))
    old.predict.cuda_setup()
    state = old.encode.load(weights,"cuda")
    def project(x):
        raw = N.encode_series(old,x,state,renderer)
        return N.n0_a(old,eu,raw,len(x))
    return project


def main(arm):
    assert __debug__ and os.nice(0)==19 and arm in ("M2","N0")
    assert os.environ["HF_HUB_OFFLINE"]=="1" and os.environ["GPU_FRAC"]==".08"
    guard()
    import torch
    import score_u as U
    inp = Path("dev2/inputs.json")
    seal = json.loads(inp.read_text())
    data = sorted(k for k in seal["hashes"] if k.startswith("inputs/"))
    assert seal["root"]==(7622611 if sys.argv[3:]==["extension"] else 7622601) and len(data)==224
    out = inp.parent/arm
    out.mkdir(exist_ok=True)
    assert not (out/"seal.json").exists()
    hashes = {}
    with ThreadPoolExecutor(1) as renderer, torch.inference_mode():
        project = m2(Path(sys.argv[2])) if arm=="M2" else n0(renderer)
        for i,key in enumerate(data):
            guard()
            path = inp.parent/key
            assert digest(path)==seal["hashes"][key]
            x = np.load(path)
            result = out/(path.stem+".npz")
            if not result.exists():
                d = project(x)
                assert d.shape==x.shape and np.isfinite(d).all()
                b = U.readout(U.smooth(d,"Bi"),d,(),"Bi",{})["0.1"]
                with result.with_suffix(".tmp").open("wb") as f:
                    np.savez(f,d=d,P0=np.asarray(b,dtype="<i8").reshape(-1,3))
                result.with_suffix(".tmp").rename(result)
            with np.load(result) as f:
                d = f["d"]
                assert d.shape==x.shape and np.isfinite(d).all()
                boxes = U.readout(U.smooth(d,"Bi"),d,(),"Bi",{})["0.1"]
                assert f["P0"].tolist()==[list(b) for b in boxes]
            hashes[path.stem]=digest(result)
            if i%32==0:
                print(arm,i+1,flush=True)
    U.save(out/"seal.json",arm=arm,inputs=digest(inp),code=digest(Path(__file__)),files=hashes)
    print(arm,len(hashes),digest(out/"seal.json"))


if __name__=="__main__":
    main(sys.argv[1])
