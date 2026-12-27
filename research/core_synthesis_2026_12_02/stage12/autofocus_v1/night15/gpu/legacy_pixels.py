"""Supplementary independent CPU raster check on NIGHT14 synthetic fixtures only.

Recompute each stored choice's MSE. Do not reselect donors on CPU rasters:
the historical selector saw CUDA rounding. This step has no role in any gate.
"""
import importlib.util
import os
from pathlib import Path
import sys
import json
import time

from launch import gpu15, read, check, save, utc
from legacy import RECEIPT, near
import numpy as np

P3 = "94bd371fc8200d50573b9a094f8ba5488626c15086bce4b3ea0454523900d22b"


def module(name, path, pin):
    spec = importlib.util.spec_from_file_location(name, check(path, pin))
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def distance(images, ids, col, center):
    mask = np.abs(np.arange(240)//16-col)
    area = mask == 0 if center else mask > 1
    t = images[0][:, area]
    return [float(np.mean(np.square(images[j][:, area].astype(float)-t))) for j in ids]


def run(root, script, engine, dest):
    rec = read(root/"receipt.json", RECEIPT)
    path = check(root/"forward.jsonl", rec["orders"]["forward"]["sha256"])
    p3 = module("p3", script, P3)
    os.environ.update(NX_DEV="cpu", CUDA_VISIBLE_DEVICES="")
    import torch
    torch.set_num_threads(1)
    check(engine.with_name("frame.npy"), gpu15.PINS["frame.npy"])
    eng = module("eng", engine, gpu15.PINS["eng.py"])
    assert eng.DEV == "cpu"
    start = utc()
    t = time.perf_counter()
    renders = comparisons = near_diff = veto_diff = valid = 0
    max_c = max_f = 0.
    with torch.inference_mode(), path.open("rb") as f:
        for job, line in zip(p3.jobs(), f, strict=True):
            panel, seed, sign, kind, z, p, w = job
            row = json.loads(line)
            assert (panel, seed, sign, kind, w) == tuple(row[k] for k in ("panel", "seed", "sign", "case", "width"))
            if not row["arms"]:
                assert panel == "short_grid"
                continue
            valid += 1
            starts = eng.starts_of(len(z), w, 60, tail=True)
            i, col = p3.select(starts, p, w)
            assert col == row["column"]
            used = sorted({j for arm in row["arms"].values() for j in arm["donors"]})
            assert i not in used
            windows = torch.from_numpy(z[starts[[i]+used, None]+np.arange(w)].astype("f"))
            images = torch.cat([eng.raster(x) for x in windows.split(8)])
            renders += len(windows)
            if kind == "seam_sham":
                strip = slice(16*col, 16*(col+1))
                images[0, :, strip] = eng.raster(windows[:1].roll(sign*11, 1))[0, :, strip]
                renders += 1
            images = images.numpy()
            for arm in row["arms"].values():
                ix = [1+used.index(j) for j in arm["donors"]]
                # The three null controls force central=0, retaining the original selection flank.
                c = [0.]*6 if panel == "null" else distance(images, ix, col, True)
                fvals = distance(images, ix, col, False)
                comparisons += len(ix)
                max_c = max(max_c, float(np.abs(np.subtract(c, arm["central"])).max()))
                max_f = max(max_f, float(np.abs(np.subtract(fvals, arm["flank"])).max()))
                count = sum(near(c)[-1])
                near_diff += count != arm["near_copies"]
                veto_diff += (arm["pass4"] and count < 2) != arm["pass_veto"]
    assert valid == 1418 and comparisons == 1418*30 and not torch.cuda.is_initialized()
    result = dict(panel="G2_old", arm="pixels", reference="NIGHT14", policy="cpu_redraw", n=valid,
                  status="DIAGNOSTIC", start=start, end=utc(), seconds=time.perf_counter()-t,
                  images=0, renders=renders, central_pairs=comparisons, flank_pairs=comparisons,
                  max_c=max_c, max_f=max_f, near_diff=near_diff, veto_diff=veto_diff)
    print("CPU", result, save(dest, result))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
