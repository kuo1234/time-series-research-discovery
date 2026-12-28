"""Original-machine CPU only. Private blind replays from REL1 DEV and LOCAL2 H."""
import csv
import gzip
import json
import os
import sys
from pathlib import Path
from hashlib import sha256
from statistics import NormalDist
import numpy as np

from blind import factorial, full
from legacy import digest, load, predictions, require, supply, write

DEV = "cdc9bc198704ad443d5e829d93f0925752257e1e1e797d908bcfe958b4ace252"
LOCAL = "688201e1e080cc9f9b2168a89241ce982dee95428bf09298b85a9cf670e2bfda"
BASE = "447127dea5180f1942bb14d5b16a4e731c0d6d5169d9fe3a5a2355cabfa0955a"
ROSTER = "079af8f9d3cc85c5c96bbc619d41dc083a1f84cea5392f69a20a0e5fea13cd58"


def fingerprint(v, dtype="<i8"):
    a = np.ascontiguousarray(v, dtype=dtype)
    return sha256(f"{a.shape}|{a.dtype.str}|".encode()+a.tobytes()).hexdigest()


def verify(d, mode, parents, expected=None):
    import pandas as pd
    require(d.ndim == 1 and len(d) and np.isfinite(d).all(), "scores")
    span = max(1,len(d)//100)
    if mode == "CAP240":
        span = min(span,240)
    def smooth(x):
        return pd.Series(x).ewm(span=span).mean().to_numpy()
    h = (smooth(d)+smooth(d[::-1])[::-1])/2
    mask = h > h.mean()+NormalDist().inv_cdf(.9)*h.std()
    edges = np.flatnonzero(np.diff(np.r_[0,mask,0])).reshape(-1,2)
    peaks = [int(l+np.argmax(d[l:r])) for l,r in edges]
    require(parents == [[int(l),int(r),p] for (l,r),p in zip(edges,peaks)], "parents")
    hashes = dict(d_hash=fingerprint(d,"<f8"), H_hash=fingerprint(h,"<f8"),
                  mask_hash=fingerprint(mask,"?"), interval_hash=fingerprint(edges),
                  p0_hash=fingerprint(peaks))
    if expected is not None:
        require(all(expected[k] == v for k,v in hashes.items()), "baseline drift")
    return hashes


def replay(root):
    pred = load(root/"predictions.json", DEV)
    queues = load(root/"queues.json", pred["queue"])
    freeze = load(root/"freeze.json", queues["freeze"])
    results = []
    for sm in ("Bi","CAP240"):
        sealed = load(root/(sm+".pred"), pred["pins"][sm])
        require(sealed["queue"] == queues["pins"][sm], "stale answers")
        index = load(root/(sm+".json"), freeze["blind_index_sha256"][sm])
        require(len(index)==len(sealed["files"])==4 and
                {v["key"] for v in index} == sealed["files"].keys(), "DEV roster")
        for item in index:
            key = item["key"]
            r = sealed["files"][key]
            plan = r["plan"]
            votes = {int(i):v for i,v in r["votes"].items()}
            old = {a:{int(i):x for i,x in xs.items()} for a,xs in r["arms"].items()}
            require(predictions(plan,votes) == old, "REL1 readout")
            path = root/item["file"]
            require(digest(path) == item["sha256"], "DEV NPZ")
            with np.load(path,allow_pickle=False) as z:
                d = z["d"]
                parents = z["parents"].tolist()
            hashes = verify(d,sm,parents)
            rebuilt = supply(d,parents)
            reduced = dict(plan,pool=[{k:v for k,v in row.items() if k!="sham_ok"}
                                       for row in plan["pool"]])
            require(rebuilt == reduced, "candidate drift")
            arms, orders = factorial(plan,votes)
            for code, name in zip(("000","001","010","011","111"),
                                  ("HEIGHT_GRID","MICRO","true_score","true_micro","V4")):
                require(arms["true_"+code] == old[name], "factor mismatch "+name)
            arms.update({a:old[a] for a in ("NEAR","DIVERSE")})
            results.append(dict(key=key, mode=sm, parents=parents, n=len(d), arms=arms,
                                hashes=hashes, plan=plan, orders=orders,
                                sham_ok=all(r["sham_ok"] for r in plan["pool"])))
    return results


def history(root, base, roster):
    local = load(root/"public/pred_seal.json",LOCAL)["files"]
    bases = load(base/"out/pred_seal.json",BASE)["files"]
    require(digest(base/"out/roster.csv")==ROSTER, "roster pin")
    with roster.open() as f:
        keys = sorted(t["key"] for t in csv.DictReader(f) if t["split"]=="u")
    require(len(keys)==len(set(keys))==350, "U350 roster")
    results = []
    for key in keys:
        path = root/"private"/(key+".json.gz")
        require(digest(path)==local[key], "local seal")
        with gzip.open(path) as f:
            data = json.load(f)
        path = base/"private"/(key+".npz")
        require(digest(path)==bases[key], "M2 seal")
        with np.load(path,allow_pickle=False) as z:
            d = z["M2_NONE"]
        for sm in ("Bi","CAP240"):
            rec, = [r for r in data["records"] if r["smooth"]==sm and r["alpha"]=="0.1"]
            parents, arms = full(rec,len(d))
            hashes = verify(d,sm,parents,rec["hashes"])
            results.append(dict(key=key, mode=sm, n=len(d), parents=parents, arms=arms,
                                hashes=hashes))
    return results


if __name__ == "__main__":
    os.umask(0o077)
    task, *paths, target = sys.argv[1:]
    require(task in ("DEV1","H"), "DEV1 PRIVATE OUT | H LOCAL2 BASE U_ROSTER OUT")
    fn = replay if task=="DEV1" else history
    print("PRIVATE PIN",write(Path(target),dict(stage=task,cases=fn(*map(Path,paths)))))
