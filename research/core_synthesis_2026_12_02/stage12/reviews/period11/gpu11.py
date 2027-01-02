"""Lab only. Start with P11_MODE=smoke, then P11_MODE=run using frozen run.sh."""

import os
import re
import sys
import time
from pathlib import Path

import numpy as np

import design11 as design
from design11 import digest, dump
from reader11 import REPS, check, predict

ROOT = Path(__file__).resolve().parent
FILES = ("design11.py", "reader11.py", "gpu11.py", "summary11.py", "PLAN.md")
ROSTER = "690c9c5b9b7b6c5485b4be2bc7de0c02640431f84d8c66610897e277149662e2"
WEIGHT = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"


def fingerprint():
    return {p: digest((ROOT / p).read_bytes()) for p in FILES}


def columns(model, batches, device):
    import torch

    vis = model.model.visual
    cap = {}
    hooks = []

    def hook(layer):
        def store(module, args, out):
            check(layer not in cap, "duplicate block")
            cap[layer] = out.detach()

        return store

    chunks = []
    try:
        for k in range(1, 13):
            hooks.append(
                vis.transformer.resblocks[k - 1].register_forward_hook(hook(k))
            )
        with torch.no_grad():
            for _, images in batches:
                cap.clear()
                n = len(images)
                native = model.encode_image(
                    torch.from_numpy(images).to(device), 16, use_mask=False
                )[2].squeeze(2)
                check(
                    native.shape == (n, 225, 896)
                    and native.dtype == torch.float32
                    and len(cap) == 12,
                    "native or hooks",
                )
                by_rep = {}
                for k in range(1, 13):
                    t = cap.pop(k)
                    if t.shape == (226, n, 896):
                        t = t.transpose(0, 1)
                    check(
                        t.shape == (n, 226, 896) and t.dtype == torch.float32,
                        "block geometry",
                    )
                    by_rep[f"X{k}"] = t[:, 1:]
                    if k in (3, 6, 9, 12):
                        normalized = vis.ln_post(t)[:, 1:]
                        if k == 12:
                            check(
                                torch.equal(normalized, native),
                                "ln_post(X12) != native",
                            )
                            normalized = native
                        by_rep[f"N{k}"] = normalized
                chunks.append(
                    torch.stack(
                        [by_rep[r].reshape(n, 15, 15, 896).mean(1) for r in REPS]
                    )
                    .cpu()
                    .numpy()
                )
                del by_rep
    finally:
        for handle in hooks:
            handle.remove()
    return np.concatenate(chunks, axis=1)


def curves(c, s):
    # Same positional template, assembly and cosine as run8, one Gram for all parts.
    check(c.shape == (77, 15, 896) and np.isfinite(c).all(), "columns")
    check(
        len(s) == 77
        and s[0] == 0
        and s[-1] == 4560
        and (s % 4 == 0).all()
        and (np.diff(s) > 0).all(),
        "starts",
    )
    z = np.zeros((1200, 896), np.float32)
    count = np.zeros(1200, np.float32)
    for start, block in zip(s // 4, c - c.mean(0)):
        z[start : start + 60] += block.repeat(4, axis=0)
        count[start : start + 60] += 1
    check(count.min() > 0, "coverage")
    z /= count[:, None]
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    check(norm.min() > 1e-10, "zero column norm")
    z /= norm
    gram = z @ z.T
    return np.array(
        [
            [part.diagonal(i).mean() for i in range(7, 151)]
            for part in (gram, gram[:600, :600], gram[600:, 600:])
        ],
        dtype="<f4",
    )


def main():
    import frozen10
    import harmonic
    import matplotlib
    import open_clip
    import run8
    import scipy
    import torch

    os.umask(0o077)
    mode = os.environ["P11_MODE"]
    pin = Path("PIN").read_text().strip()
    check(
        __debug__ and mode in ("smoke", "run") and re.fullmatch("[0-9a-f]{40}", pin),
        "mode or PIN",
    )
    check(
        Path.cwd() == ROOT and not Path("period11.npz").exists(), "cwd or completed run"
    )
    old, e = run8.old, run8.e
    paths = [
        Path("run.sh"),
        *[Path(m.__file__) for m in (run8, old, e, sys.modules["score"], e.v, e.v.s4)],
    ]
    frozen = {p.name: digest(p.read_bytes()) for p in paths}
    check(
        frozen == frozen10.FROZEN
        and frozen10.sha(frozen10.__file__)
        == "40de00a671f095c3df099789f101442f44eab5667e1301555212f76232daeff3"
        and frozen10.sha(harmonic.__file__)
        == "fc286e32ee60a7b81d5bf88f7ee8037e3a3fc6cf7215f7edda1e0feab414d178",
        "dependencies",
    )
    rows = design.roster()
    check(len(rows) == design.N and digest(dump(rows)) == ROSTER, "design version")
    for seed in {r["grid"] for r in rows if r["grid"]}:
        check(np.array_equal(design.starts(seed), old.starts(seed)), "start table")
    model = e.load()
    env = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "open_clip": getattr(open_clip, "__version__", "unknown"),
    }
    code = fingerprint()
    common = {
        "pin": pin,
        "code": code,
        "encoder": frozen,
        "weights": WEIGHT,
        "roster": ROSTER,
        "env": env,
        "reps": list(REPS),
        "parts": ["full", "left", "right"],
        "lags": list(range(28, 601, 4)),
    }

    def encode(x, s):
        z = e.v.prefix_normalize(x, 4800)
        c = columns(model, e.v.render(z, 240, s), "cuda")
        check(c.shape == (len(REPS), 77, 15, 896), "column stack")
        return np.stack([curves(v, s) for v in c])

    args, x = next(pair for pair in run8.cases() if pair[0][0] == 36)
    s = old.starts(82193)
    baseline = run8.curves(old.columns(model, e.v.prefix_normalize(x, 4800), s), s)
    ref = np.array([list(map(float, baseline[k].split())) for k in common["parts"]])
    sentinel = encode(x, s)
    diff = float(np.max(abs(sentinel[-1] - ref)))
    check(
        args[2] == 40
        and baseline["original"] == 80
        and harmonic.estimate(ref) == 40
        and diff <= 2e-6
        and predict(sentinel[None])["N12.H"][0] == 40,
        "sentinel",
    )
    common.update(
        sentinel=[36, 80, 40],
        sentinel_max_abs=diff,
        sentinel_sha=digest(sentinel.tobytes()),
    )
    print("SENTINEL OK", diff, env["gpu"], flush=True)
    smoke = Path("smoke.json")
    if mode == "smoke":
        smoke.write_bytes(dump(common))
        return
    check(
        smoke.read_bytes() == dump(common),
        "run smoke in the identical environment first",
    )
    collect(rows, common, encode, harmonic.estimate, torch.cuda.max_memory_allocated)


def collect(rows, common, encode, reference, peak_memory):
    code = common["code"]
    pin = common["pin"]
    cache = Path("cache11")
    cache.mkdir(exist_ok=True)
    start = time.monotonic()
    arrays = []
    timings = []
    inputs = []
    grids = {}
    reused = 0
    for i, row in enumerate(rows):
        s = design.starts(row["grid"])
        grids[str(row["grid"])] = s.tolist()
        x = design.signal(row)
        h = digest(x.astype("<f8").tobytes())
        inputs.append(h)
        seal = digest(dump([common, row, h]))
        dest = cache / f"{i:04d}.npz"
        if dest.exists():
            reused += 1
        else:
            begin = time.monotonic()
            y = encode(x, s)
            tmp = dest.with_suffix(".part")
            with tmp.open("wb") as f:
                np.savez(
                    f,
                    seal=seal,
                    curve=y,
                    sha=digest(y.tobytes()),
                    seconds=time.monotonic() - begin,
                )
            tmp.replace(dest)
        with np.load(dest, allow_pickle=False) as f:
            y = f["curve"]
            check(
                f["seal"].item() == seal
                and f["sha"].item() == digest(y.tobytes())
                and y.dtype == "<f4"
                and y.shape == (len(REPS), 3, 144)
                and np.isfinite(y).all(),
                "cache",
            )
            arrays.append(y)
            timings.append(float(f["seconds"]))
        if (i + 1) % 16 == 0:
            print(
                "DONE",
                i + 1,
                "of",
                len(rows),
                "elapsed",
                round(time.monotonic() - start),
                flush=True,
            )
    check(
        len(set(zip(inputs, [r["grid"] for r in rows]))) == len(rows), "duplicate case"
    )
    curves_all = np.stack(arrays)
    # This reader receives only the curve matrix. No labels, raw samples, seeds or wave IDs.
    result = predict(curves_all)
    names = sorted(result)
    pred = np.column_stack([result[k] for k in names]).astype("<f4")
    # Check a fixed sample of the reference implementation for cross-checking.
    for i in range(0, len(rows), 32):
        check(
            (reference(curves_all[i, -1]) or 0) == result["N12.H"][i],
            "reader parity",
        )
    check(code == fingerprint(), "code changed")
    common.update(
        grids=grids,
        inputs=inputs,
        names=names,
        views=len(rows) * 77,
        seconds=timings,
        reused=reused,
        wall_last=time.monotonic() - start,
        peak_cuda_bytes=peak_memory(),
        curve_sha=digest(curves_all.tobytes()),
        pred_sha=digest(pred.tobytes()),
    )
    tmp = Path("period11.part")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            curves=curves_all,
            pred=pred,
            meta=np.frombuffer(dump(common), dtype=np.uint8),
        )
    path = Path("period11.npz")
    tmp.replace(path)
    print(
        "PERIOD11",
        pin,
        "N",
        len(rows),
        "views",
        common["views"],
        "SHA256",
        digest(path.read_bytes()),
    )


if __name__ == "__main__":
    main()
