"""Lab-only step. Run inside a fresh PERIOD10 sibling of S12_PERIOD via bash run.sh lab.py."""

import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

# Exactly the six dependencies used in PERIOD9 plus the same run.sh.
FROZEN = {
    "run8.py": "d02f2108abd60f9bb5f8a0ca3d505bcc728f2083aa9a817c314ed2c806a5e7b3",
    "run.sh": "7e4e97c51820c32bdf2a3e6f7cd1c94d6ebd8475ae80b63b5d70de53003ffaae",
    "score.py": "407ab8f2afe57abcf8e1e3df28b000d4e6a3cc4a2d873c8d65b803dc8063668f",
    "validate7.py": "f3221157193570422e73665c55487894499a8b9ead1d1c71ebfda7272394ed7a",
    "encode.py": "eb807d0b728f3a9ad2a9d1509c4036d7921cc7619caccd01e9127282a2c9793a",
    "visual.py": "f4d74b2ae9dc312ae33051aa7a377f35b0c6749699a80f8fd0de97f978b5af96",
    "s4_vit4ts.py": "a775695c02a523eee2b13f1a552d5b1d7a4c631bd88739be11ebd3c7261115fc",
}
SEED = 1002017
N = 200


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def starts():
    s = np.arange(77) * 60
    s[1:-1] += 4 * np.random.default_rng(SEED).integers(-6, 7, 75)
    return s


def keys(data):
    ids = sorted(data.files)
    require(
        len(ids) == len(set(ids)) == N
        and all(re.fullmatch("[0-9a-f]{64}", k) for k in ids),
        "bad anonymous roster",
    )
    return ids


def encode():
    import matplotlib
    import run8
    import scipy
    import torch

    old, e = run8.old, run8.e
    paths = [
        Path("run.sh"),
        *[Path(m.__file__) for m in (run8, old, e, sys.modules["score"], e.v, e.v.s4)],
    ]
    code = {p.name: sha(p) for p in paths}
    require(code == FROZEN, "encoder code differs from PERIOD9")
    require(not Path("lab.json").exists(), "output already complete")
    s = old.starts(SEED)
    require(np.array_equal(s, starts()), "starts")
    model = e.load()
    # A previously released synthetic sentinel, independent of the real data.
    args, example = next(pair for pair in run8.cases() if pair[0][0] == 36)
    require(args[2] == 40, "wrong sentinel")
    sample_starts = old.starts(82193)
    smoke = run8.curves(
        old.columns(model, e.v.prefix_normalize(example, 4800), sample_starts),
        sample_starts,
    )
    import harmonic

    require(
        sha(harmonic.__file__)
        == "fc286e32ee60a7b81d5bf88f7ee8037e3a3fc6cf7215f7edda1e0feab414d178",
        "sentinel reader",
    )
    values = np.array(
        [list(map(float, smoke[b].split())) for b in ("full", "left", "right")]
    )
    require(
        smoke["original"] == 80 and harmonic.estimate(values) == 40, "sentinel mismatch"
    )
    print("PERIOD8 #36 sentinel ok", flush=True)
    curves = {}
    begin = time.monotonic()
    with np.load("inputs.npz", allow_pickle=False) as data:
        for k in keys(data):
            x = data[k]
            require(
                x.shape == (4800,) and x.dtype == np.float64 and np.isfinite(x).all(),
                "input",
            )
            z = e.v.prefix_normalize(x, len(x))
            columns = old.columns(model, z, s)
            r = run8.curves(columns, s)
            a = np.asarray(
                [list(map(float, r[b].split())) for b in ("full", "left", "right")],
                dtype=np.float32,
            )
            require(a.shape == (3, 144) and np.isfinite(a).all(), "curves")
            curves[k] = a
            if len(curves) % 10 == 0:
                print(len(curves), flush=True)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - begin
    np.savez_compressed("curves.npz", **curves)
    report = {
        "sentinel": [36, 80, 40],
        "encoder": code,
        "lab": sha(__file__),
        "inputs": sha("inputs.npz"),
        "curves": sha("curves.npz"),
        "lag": list(range(28, 601, 4)),
        "parts": ["full", "left", "right"],
        "starts": s.tolist(),
        "views": N * len(s),
        "seconds": elapsed,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "device": torch.cuda.get_device_name(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "torch": str(torch.__version__),
        "python": sys.version.split()[0],
    }
    Path("lab.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    print("complete", N, report["curves"])


if __name__ == "__main__":
    require(__debug__, "do not use -O")
    encode()
