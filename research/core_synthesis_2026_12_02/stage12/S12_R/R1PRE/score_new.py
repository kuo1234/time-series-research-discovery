"""Blind batch. Input directory contains only ID.npz; units JSON maps ID to unit."""
import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import windows


def inputs(path):
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as f:
        if sorted(f.files) != ["train_end", "x"]:
            raise ValueError("only x, train_end allowed")
        x, cut = f["x"], f["train_end"]
    if cut.ndim or cut.dtype.kind not in "iu" or x.dtype.kind not in "iuf":
        raise ValueError("expected integer scalar cut and real signal")
    x = x.squeeze().astype(float)
    if x.ndim != 1 or not np.isfinite(x).all() or not 0 < int(cut) <= len(x)//60*60-240:
        raise ValueError("expected finite univariate input and nonempty grid")
    return x, int(cut), hashlib.sha256(raw).hexdigest()


def main():
    import scipy.linalg
    import threadpoolctl
    import run_part_v as v

    p = argparse.ArgumentParser()
    for name in ("inputs", "units", "output", "period"):
        # S4 load_source changes cwd.
        p.add_argument(name, type=lambda s: Path(s).resolve())
    p.add_argument("--profile", action="store_true",
                   help="synthetic 900k only: time 1500 uniformly sampled views, no scores saved")
    p.add_argument("--a1", action="store_true", help="MGH A1 §4.4: omit redundant S7")
    a = p.parse_args()
    if a.a1 and a.profile:
        p.error("A1 requires full scoring")
    pairs = json.loads(a.units.read_text(), object_pairs_hook=list)
    units = dict(pairs)
    if len(units) != len(pairs) or any(not i or Path(i).name != i for i in units):
        raise ValueError("duplicate or unsafe IDs")
    if not units or set(i+".npz" for i in units) != {f.name for f in a.inputs.iterdir()}:
        raise ValueError("unit map mismatch")
    if any(not isinstance(g, str) or not g for g in units.values()):
        raise ValueError("unit names required")
    a.output.mkdir()
    torch, enc, s4, b0, lib, om, cost = v.load_runtime()
    harness = Path(s4.__file__).parent
    args = SimpleNamespace(harness_dir=harness, expected_commit="0be0fc5",
                           upstream_src=a.period/"src", weights=a.period/"model.pt")
    _, _, _, model, preprocess, *_ = enc.load_encoder(args)
    model.eval()
    code = {Path(m.__file__).name: v.sha256(m.__file__)
            for m in (v, enc, s4, b0, lib, om, cost, windows)}
    code["score_new.py"] = v.sha256(__file__)
    if a.a1 and code["encode_s7_tokens.py"] != "8f02eb0209c4f5edf9c73649faf0afded65b4e31b856dbaf675d59f7c2673d67":
        raise RuntimeError("A1 S7 loader mismatch")
    manifest = dict(code=code, weights=v.sha256(args.weights), python=platform.python_version(),
                    numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                    torch_threads=torch.get_num_threads(), host=platform.node(),
                    threads={k: os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                       "MKL_NUM_THREADS")}, rows={})
    for sid, unit in sorted(units.items()):
        x, c, digest = inputs(a.inputs/(sid+".npz"))
        n = len(x)
        if a.a1 and (c != 60*(n//600) or n > 900000 or unit != sid):
            raise ValueError("A1 person, cut or length mismatch")
        s = np.arange(0, n-239, 60)
        refs = b0.reference_ids(len(s))
        disk = int(3.2*len(s)*225*896*4)
        if shutil.disk_usage(a.output).free < disk:
            raise RuntimeError(f"need {disk} scratch bytes plus output space")
        if a.profile:
            if (n, c) != (900000, 90000) or len(units) != 1:
                raise ValueError("synthetic profile requires T=900000, cut=90000")
            # Exercise full grid and masks separately from sampled readouts.
            trial, valid = windows.select(x, -x, c)
            print("capacity", len(s), len(refs), valid.shape[1], len(trial["B0"]), disk)
            s = s[refs]
            refs = b0.reference_ids(len(s))
        torch.cuda.reset_peak_memory_stats()
        times = {}
        tick = time.monotonic()

        def mark(key):
            nonlocal tick
            torch.cuda.synchronize()
            now = time.monotonic()
            times[key] = now-tick
            tick = now

        with tempfile.TemporaryDirectory(dir=a.output) as tmp:
            raw = np.memmap(Path(tmp)/"l12", mode="w+", dtype="f4", shape=(len(s), 225, 896))
            lib.encode(model, np.asarray(preprocess(x), dtype=float), 240, s, raw)
            mark("encode")
            f = b0.fit_pcw_official(raw, harness_dir=harness, scratch_dir=Path(tmp))
            del raw
            mark("pcw")
            grids, _ = lib.knn_unrestricted(f, s, refs, 240, b0)
            # Profile measures grid readouts only; sparse views cannot be stitched.
            if not a.profile:
                B = cost.points_from_grids(grids, s, n, harness, b0, torch)
            mark("B0")
            if not a.a1:
                ref = b0.score_patch_grid_variants(f, s, refs, schemes=["B0"], query_batch=16,
                                                   ref_batch=128, device="cuda", query_start=0)["B0"]
                if not a.profile and not np.array_equal(
                        B, cost.points_from_grids(ref, s, n, harness, b0, torch), equal_nan=True):
                    raise RuntimeError("S7 B0 parity")
                mark("S7")
            grids = cost.om_perm_grids(f, s, refs, lib, torch, om)
            if not a.profile:
                O = cost.points_from_grids(grids, s, n, harness, b0, torch)
            mark("OM")
            del f
        peak = torch.cuda.max_memory_allocated()
        if a.profile:
            print(json.dumps(dict(profile_seconds=times, peak_cuda_bytes=peak, input_sha=digest,
                                  code=code, gpu=manifest["gpu"])))
            return
        B, O = B.astype("f4"), O.astype("f4")
        picks, valid = windows.select(B, O, c)
        if any(not np.isfinite(z[:c]).any() for z in (B, O)):
            raise ValueError("no p99 reference")
        out = a.output/(sid+".npz")
        np.savez(out, B=B, O=O, valid=valid, train_end=c, **picks)
        manifest["rows"][sid] = dict(unit=unit, input_sha=digest, T=n, train_end=c,
                                     seconds=times, peak_cuda_bytes=peak,
                                     x_sha=hashlib.sha256(x.tobytes()).hexdigest(),
                                     output_sha=v.sha256(out), K=len(picks["B0"]))
        print(sid, n, len(picks["B0"]), flush=True)
    manifest["pools"] = threadpoolctl.threadpool_info()
    path = a.output/"manifest.json"
    v.atomic_json(path, manifest)
    print(v.sha256(path))


if __name__ == "__main__":
    main()
