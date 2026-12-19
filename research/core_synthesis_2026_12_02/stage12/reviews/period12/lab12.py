"""Lab-only preparation, CUDA smoke check and one result bundle. No scoring."""

import os
import secrets
import sys
import time
from pathlib import Path

import frozen10
import gpu11
import numpy as np
from design11 import digest, dump, starts
from reader11 import REPS, check

import design12
import reader12
from contract12 import ROOT, fingerprint, lock_line, manifest, verify_draw


def save(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def collect(draw, raw, common, encode, peak):
    begin = time.monotonic()
    cache = Path("cache12")
    cache.mkdir(exist_ok=True)
    arrays = []
    inputs = []
    timings = []
    reused = 0
    for i, row in enumerate(draw["rows"]):
        x = design12.signal(row)
        check(x.shape == (4800,) and np.isfinite(x).all(), "input")
        h = digest(x.astype("<f8").tobytes())
        inputs.append(h)
        seal = digest(dump([common, i, h]))
        dest = cache / f"{i:04d}.npz"
        if dest.exists():
            reused += 1
        else:
            t = time.monotonic()
            curve = encode(x, starts(row["grid"]))
            tmp = dest.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    curve=curve,
                    seal=seal,
                    sha=digest(curve.tobytes()),
                    seconds=time.monotonic() - t,
                )
            tmp.replace(dest)
        with np.load(dest, allow_pickle=False) as f:
            y = f["curve"]
            check(
                f["seal"].item() == seal
                and f["sha"].item() == digest(y.tobytes())
                and y.shape == (len(REPS), 3, 144)
                and y.dtype == "<f4"
                and np.isfinite(y).all(),
                "cache",
            )
            arrays.append(y)
            timings.append(float(f["seconds"]))
        if (i + 1) % 32 == 0:
            print(
                "DONE",
                i + 1,
                "of",
                design12.N,
                "elapsed",
                round(time.monotonic() - begin),
                flush=True,
            )
    check(len(set(inputs)) == design12.N, "duplicate input")
    curves = np.stack(arrays)
    outputs = reader12.predict(curves)
    names = sorted(outputs)
    pred = np.column_stack([outputs[k] for k in names]).astype("<f4")
    check(
        fingerprint() == draw["code"] and digest(raw) == common["lock"], "files changed"
    )
    meta = dict(
        common,
        inputs=inputs,
        seconds=timings,
        reused=reused,
        names=names,
        views=len(inputs) * 77,
        wall_last=time.monotonic() - begin,
        peak_cuda_bytes=int(peak()),
        curve_sha=digest(curves.tobytes()),
        pred_sha=digest(pred.tobytes()),
    )
    path = Path("period12.npz")
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            curves=curves,
            pred=pred,
            draw=np.frombuffer(raw, dtype="u1"),
            meta=np.frombuffer(dump(meta), dtype="u1"),
        )
    check(not path.exists(), "output already present")
    tmp.replace(path)
    print(
        "PERIOD12 RESULT",
        draw["pin"],
        "LOCK",
        common["lock"],
        "N",
        len(inputs),
        "VIEWS",
        meta["views"],
        "SHA256",
        digest(path.read_bytes()),
        flush=True,
    )


def gpu(mode, draw, raw, lock):
    import harmonic
    import matplotlib
    import open_clip
    import run8
    import scipy
    import torch

    old, e = run8.old, run8.e
    paths = [
        Path("run.sh"),
        *[Path(m.__file__) for m in (run8, old, e, sys.modules["score"], e.v, e.v.s4)],
    ]
    frozen = {p.name: digest(p.read_bytes()) for p in paths}
    check(frozen == frozen10.FROZEN, "upstream files")
    for seed in draw["grids"]:
        check(np.array_equal(starts(int(seed)), old.starts(int(seed))), "starts")
    model = e.load()

    def encode(x, s):
        z = e.v.prefix_normalize(x, 4800)
        c = gpu11.columns(model, e.v.render(z, 240, s), "cuda")
        check(c.shape == (len(REPS), 77, 15, 896), "column geometry")
        return np.stack([gpu11.curves(v, s) for v in c])

    args, x = next(pair for pair in run8.cases() if pair[0][0] == 36)
    s = old.starts(82193)
    base = run8.curves(old.columns(model, e.v.prefix_normalize(x, 4800), s), s)
    parts = ["full", "left", "right"]
    ref = np.array([list(map(float, base[k].split())) for k in parts])
    sentinel = encode(x, s)
    diff = float(abs(sentinel[-1] - ref).max())
    check(
        args[2] == 40
        and base["original"] == 80
        and harmonic.estimate(ref) == 40
        and diff <= 2e-6
        and gpu11.predict(sentinel[None])["N12.H"][0] == 40,
        "sentinel",
    )
    common = {
        "pin": draw["pin"],
        "lock": lock,
        "encoder": frozen,
        "weights": gpu11.WEIGHT,
        "reps": list(REPS),
        "parts": parts,
        "lags": list(range(28, 601, 4)),
        "sentinel": [36, 80, 40],
        "sentinel_max_abs": diff,
        "sentinel_sha": digest(sentinel.tobytes()),
        "env": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "matplotlib": matplotlib.__version__,
            "open_clip": getattr(open_clip, "__version__", "unknown"),
        },
    }
    smoke = Path("smoke.json")
    if mode == "smoke" and not smoke.exists():
        check(not Path("cache12").exists(), "original smoke missing")
        save(smoke, dump(common))
    check(smoke.read_bytes() == dump(common), "smoke mismatch")
    print("SENTINEL OK", mode, diff, flush=True)
    if mode == "run":
        collect(draw, raw, common, encode, torch.cuda.max_memory_allocated)


def main():
    os.umask(0o077)
    mode = os.environ["P12_MODE"]
    check(
        __debug__ and Path.cwd() == ROOT and not Path("period12.npz").exists(),
        "execution context",
    )
    pin = Path("PIN").read_text().strip()
    path = Path("draw.json")
    stamp = Path("period12.lock")
    if mode == "prepare":
        check(
            not any(
                p.exists() for p in (path, stamp, Path("cache12"), Path("smoke.json"))
            ),
            "existing draw",
        )
        raw = dump(manifest(pin, secrets.token_hex(16)))
        line = lock_line(pin, digest(raw))
        save(path, raw)
        save(stamp, line.encode())
        print(line, end="", flush=True)
        return
    check(mode in ("run", "smoke"), "mode")
    lock = os.environ["P12_LOCK"]
    raw = path.read_bytes()
    draw = verify_draw(raw, pin, lock)
    check(stamp.read_text() == lock_line(pin, lock), "wrong commitment")
    gpu(mode, draw, raw, lock)


if __name__ == "__main__":
    main()
