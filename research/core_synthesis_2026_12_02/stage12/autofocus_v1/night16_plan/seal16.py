"""Separate blind CPU lanes, lab only. Do not mount the opening book or labels."""
import argparse
import os
from pathlib import Path
import time
import numpy as np
from base16 import io, require, pins, HERE
import rank16
import supply16
import local16
import rel16


def code():
    return {p.name:io.sha(p) for p in HERE.iterdir()
            if p.suffix in (".py", ".md", ".csv", ".json", ".sha256")}


def verify(directory, pin, lane, keys):
    pins()
    receipt = io.read(directory/"sealed.json", pin)
    cfg = io.read(directory/"freeze.json", receipt["freeze"])
    require(cfg["code"] == code() and cfg["lane"] == lane and not cfg["smoke"]
            and cfg["n11"] == io.N11 and cfg["n14"] == (io.N14 if lane == "rank" else None)
            and receipt["replayed"] == len(keys) == 396 and set(receipt["files"]) == set(keys),
            "not a production seal")
    return receipt["files"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lane", choices=("rank","outside"))
    ap.add_argument("cache", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cpu", type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)
    rank = args.lane == "rank"
    require(__debug__ and rank == bool(args.cpu), "--cpu only for rank, do not use -O")
    roster = io.blind(args.cache)
    if rank:
        rec = io.read(args.cpu/"sealed.json", io.N14)["files"]
        require(set(rec) == set(roster), "wrong N14 roster")
    keys = sorted(roster)
    if args.smoke:
        keys = keys[:4]
    dest = args.out
    dest.mkdir(parents=True, exist_ok=False)
    sig = code()
    pin = io.save(dest/"freeze.json", dict(code=sig, n11=io.N11, n14=io.N14 if rank else None,
                                           lane=args.lane, smoke=args.smoke, at=time.time()))
    print("FREEZE", pin, flush=True)
    files = {}
    for repeat in (False, True):
        for key in (reversed(keys) if repeat else keys):
            x = io.load(args.cache, key, roster[key])
            path = dest/(key+".npz")
            meta = dest/(key+".json")
            row = {}
            if rank:
                y, details = rank16.predict(x, io.parents(args.cpu, key, rec[key]["sha"]))
                if repeat:
                    with np.load(io.check(path, files[key]["pred"]), allow_pickle=False) as f:
                        require(tuple(f.files) == rank16.NAMES, "arms")
                        for name, v in y.items():
                            z = f[name]
                            require(z.shape == v.shape and z.dtype == v.dtype
                                    and z.tobytes() == v.tobytes(), "rank drift")
                else:
                    with path.open("xb") as stream:
                        np.savez(stream, **y)
                    row["pred"] = io.sha(path)
            else:
                details = local16.extend(x, supply16.propose(x))
                details["handoff"] = rel16.handoff(x)
            if repeat:
                require(io.check(meta, files[key]["meta"]).read_bytes() == io.encode(details),
                        "decision drift")
            else:
                files[key] = dict(row, meta=io.save(meta, details))
    pins()
    io.check(dest/"freeze.json", pin)
    require(sig == code(), "code drift")
    print("SMOKE" if args.smoke else "SEALED", io.save(dest/"sealed.json",
          dict(freeze=pin, replayed=len(files), files=files, at=time.time())))


if __name__ == "__main__":
    main()
