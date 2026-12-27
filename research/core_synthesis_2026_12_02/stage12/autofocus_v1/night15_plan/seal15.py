"""Lab: one blind lane per process. No downstream scoring or label imports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
import numpy as np
import boxes15 as b
import rank15 as r

N11 = "7c6400768f33ebe15a8c9c1abfb0ecdea1315bd2f0607657f55749bf98003ef5"
N14 = "766e53933cdb39ce0bf453fb01c66d55aa2b92c72939bf245852d6768de83b5b"
HERE = Path(__file__).resolve().parent
FIELDS = set("d w2 c c2 deep fine local ink R6 R7 boxes".split())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(p, pin):
    if sha(p) != pin:
        raise ValueError(f"digest mismatch: {p.name}")
    return p


def read(p, pin):
    return json.loads(check(p, pin).read_bytes())


def encode(x):
    return json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def save(p, x):
    with p.open("xb") as f:
        f.write(encode(x))
    return sha(p)


def code():
    return {p.name:sha(p) for p in HERE.iterdir() if p.suffix in (".py", ".md")}


def blind(cache):
    m = read(cache/"manifest.json", N11)["files"]
    if len(m) != 396 or any(not re.fullmatch("[0-9a-f]{32}", k) for k in m):
        raise ValueError("blind roster")
    return m


def load(cache, k, pin):
    with np.load(check(cache/"blind"/(k+".npz"), pin), allow_pickle=False) as z:
        if set(z.files) != FIELDS:
            raise ValueError("blind fields")
        x = dict(z)
    n = len(x["d"])
    if n < 61 or any(x[a].shape != (n,) or not np.isfinite(x[a]).all() for a in FIELDS-{"boxes"}):
        raise ValueError("blind shapes")
    if x["boxes"].dtype.kind not in "iu" or not np.array_equal(r.runs(r.alarm(x["d"], False)), x["boxes"]):
        raise ValueError("M2 alarm drift")
    return x


def parents(cpu, k, pin):
    with np.load(check(cpu/"pred"/(k+".npz"), pin), allow_pickle=False) as z:
        return {name:z[name] for name in r.BASE}


def verify(root, seal, lane, keys):
    receipt = read(root/"sealed.json", seal)
    cfg = read(root/"freeze.json", receipt["freeze"])
    if (cfg["code"] != code() or cfg["lane"] != lane or cfg["smoke"] or cfg["cache"] != N11
            or (lane == "rank" and cfg["input"] != N14)
            or receipt["replayed"] != 396 or set(receipt["files"]) != set(keys)):
        raise ValueError("not a complete production seal")
    for k, pins in receipt["files"].items():
        check(root/(k+".json"), pins["meta"])
        if lane == "rank":
            check(root/(k+".npz"), pins["pred"])
    return receipt["files"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lane", choices=("rank", "boxes"))
    ap.add_argument("cache", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--cpu", type=Path)
    ap.add_argument("--bank", type=Path)
    ap.add_argument("--bank-pin")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.umask(0o077)
    m = blind(a.cache)
    keys = sorted(m)
    if a.lane == "rank":
        if a.cpu is None or a.bank or a.bank_pin:
            ap.error("rank requires --cpu only")
        pin = N14
        inputs = read(a.cpu/"sealed.json", pin)["files"]
    else:
        if a.cpu or bool(a.bank) != bool(a.bank_pin):
            ap.error("boxes takes --bank with --bank-pin or neither")
        pin = a.bank_pin
        inputs = read(a.bank/"index.json", pin)["files"] if a.bank else dict.fromkeys(keys)
    if set(inputs) != set(m):
        raise ValueError("roster drift")
    if a.smoke:
        keys = sorted(keys, key=lambda k: inputs[k] is None)[:4]
    sig = code()
    a.out.mkdir(parents=True)
    freeze = save(a.out/"freeze.json", dict(code=sig, lane=a.lane, cache=N11, input=pin,
                                          smoke=a.smoke, at=time.time()))
    print("FREEZE", freeze, flush=True)
    records = {}
    for replay in (False, True):
        for k in (reversed(keys) if replay else keys):
            x = load(a.cache, k, m[k])
            rec, path = a.out/(k+".json"), a.out/(k+".npz")
            info = {}
            if a.lane == "rank":
                z, row = r.rank(x, parents(a.cpu, k, inputs[k]["sha"]))
                if replay:
                    with np.load(check(path, records[k]["pred"]), allow_pickle=False) as saved:
                        if tuple(saved.files) != r.NEW or any(
                            saved[t].shape != v.shape or saved[t].dtype != v.dtype
                            or saved[t].tobytes() != v.tobytes() for t, v in z.items()):
                            raise ValueError("rank replay")
                else:
                    with path.open("xb") as f:
                        np.savez(f, **z)
                    info["pred"] = sha(path)
            elif inputs[k] is not None:
                with np.load(check(a.bank/(k+".npz"), inputs[k]), allow_pickle=False) as bank:
                    if set(bank.files) != {"embed", "s60"}:
                        raise ValueError("bank fields")
                    row = b.select(x, bank["s60"], bank["embed"])
            else:
                row = b.select(x)
            if replay:
                if check(rec, records[k]["meta"]).read_bytes() != encode(row):
                    raise ValueError("decision drift")
            else:
                records[k] = dict(info, meta=save(rec, row))
    check(a.out/"freeze.json", freeze)
    if sig != code():
        raise ValueError("code changed")
    print("SMOKE" if a.smoke else "SEALED", save(a.out/"sealed.json",
          dict(freeze=freeze, files=records, replayed=len(keys), at=time.time())))


if __name__ == "__main__":
    main()
