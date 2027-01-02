"""Trusted re-keying only, separate from prediction. No sequence or label files."""
import argparse
import os
from pathlib import Path
import re
import numpy as np
from seal15 import blind, read, check, save, load, sha
from boxes15 import prepare

LINKS = "595afcedf47e733aa2629e98f4a9ae72a25b664996508cd45a13938c265ed3b1"
ORIGIN = "d5301981b60f7d21f09b96cd5ff5e373b2595a9b94d2915009e06e8d37855f81"


def ink(st, dual, n):
    # Alignment check only, reproduces NIGHT10U stage. Never enters the bank.
    dual = dual.astype(float)
    t = np.arange(n)
    i = np.searchsorted(st+60, t, side="right")
    col = t-st[i]
    z = np.empty(n)
    for c in range(60):
        ids = np.flatnonzero(col == c)
        dist = abs(np.arange(60)-c)
        flank = np.flatnonzero((dist >= 3) & (dist <= 8))
        z[ids] = dual[i[ids], c]-np.median(dual[i[ids, None], flank], axis=1)
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path, help="autofocus_v1")
    ap.add_argument("maps_pin", help="trusted pre-existing digest of VP2 out/REAL_maps.json")
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    os.umask(0o077)
    cache, vp = a.root/"night11", a.root/"vit_parallel2"
    m = blind(cache)
    links = read(cache/"links.json", LINKS)
    origin = read(a.root/"night10u/links.json", ORIGIN)
    records = read(vp/"out/REAL_maps.json", a.maps_pin)["files"]
    source = {j:k for k, (f, j) in links.items() if f == "night10u"}
    pilot = {j:k for k, (f, j) in links.items() if f == "night10"}
    if set(m) != set(links) or set(source) != set(origin) or (len(source), len(pilot)) != (350, 46):
        raise ValueError("roster")
    a.out.mkdir(parents=True)
    files = dict.fromkeys(m)
    copied = aliases = 0
    for j, k in sorted(source.items()):
        row = origin[j]
        key = row["key"]
        if not re.fullmatch("u[0-9]+", key):
            raise ValueError("unexpected key")
        ids = [k]
        if row["pilot"]:
            ids.append(pilot[row["pilot"]])
            aliases += 1
        path = vp/"private/REAL/maps"/(key+".npz")
        if not path.exists():
            continue
        with np.load(check(path, records[key]["sha"]), allow_pickle=False) as z:
            st, raw = z["s60"], z["embed"]
            x = load(cache, k, m[k])
            prepare(st, raw, len(x["d"]))
            if not np.array_equal(ink(st, z["dual"], len(x["d"])), x["ink"]):
                raise ValueError("VP2 alignment drift; audit upstream map conversion")
        dest = a.out/(k+".npz")
        with dest.open("xb") as f:
            np.savez(f, s60=st, embed=raw)
        files[k] = sha(dest)
        copied += 1
        if len(ids) == 2:
            other = ids[1]
            if files[other] or not np.array_equal(x["d"], load(cache, other, m[other])["d"]):
                raise ValueError("alias mismatch")
            os.link(dest, a.out/(other+".npz"))
            files[other] = files[k]
    if aliases != 30:
        raise ValueError("alias count")
    print("BANK", save(a.out/"index.json", dict(files=files, maps=a.maps_pin)),
          "REAL", copied, "of 350; CLEAN16 has no VP2 REAL embedding")


if __name__ == "__main__":
    main()
