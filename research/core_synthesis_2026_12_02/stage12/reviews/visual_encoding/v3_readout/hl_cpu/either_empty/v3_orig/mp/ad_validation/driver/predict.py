"""Value-only GPU prediction. Supply a separate WORK for each batch."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
from time import monotonic

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["MPLBACKEND"] = "Agg"
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import cohorts
import scores
from signals import trial
import encode
import matplotlib
from matplotlib import font_manager
import numpy as np
import pandas as pd
import scipy


def cuda_setup():
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    assert torch.cuda.get_per_process_memory_fraction(0) == 0.25
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.get_default_dtype() == torch.float32


def config(args, roster):
    font = Path(font_manager.findfont(font_manager.FontProperties()))
    code = scores.code_hashes()
    if args.impl_sha and not re.fullmatch("[0-9a-f]{40}(?:[0-9a-f]{24})?", args.impl_sha):
        raise ValueError("Expected full Git SHA or source SHA-256")
    return dict(
        plan_sha=scores.PLAN_SHA, impl_sha=args.impl_sha or scores.sha(scores.dump(code)),
        batch=args.cohort, seed=cohorts.SEEDS[args.cohort], window=240, stride=60,
        batch_size=args.batch, views=["full", "v3"], dtype="float32", tf32=False,
        memory_fraction=0.25, device=args.device, device_name=torch.cuda.get_device_name(0),
        cuda=torch.version.cuda, driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"],
            text=True).strip(),
        python=platform.python_version(), architecture=platform.machine(),
        packages={m.__name__: str(m.__version__) for m in (torch, np, scipy, pd, matplotlib)},
        backend=matplotlib.get_backend(), font=font.name, font_sha256=scores.digest(font),
        weights=encode.WEIGHTS, evaluator=trial.EVALUATOR, code=code,
        manifest_sha256=scores.manifest_hash(roster),
    )


@torch.inference_mode()
def compute(key, x, weights, eu, scratch, batch):
    # Legacy encode prints a source field. Never give it a family or pair ID.
    meta = dict(key=key, source="series", windows=1 + (len(x)-240)//60)
    out = {}
    for view in ("full", "v3"):
        encode.encode(meta, x, view, weights, scratch, batch)
        path = scratch / f"{key}_{view}.npy"
        out.update(scores.project(path, meta["windows"], len(x), eu, view == "v3"))
    scores.validate(out, len(x))
    return out


def log(work, event, **fields):
    row = dict(utc=datetime.now(timezone.utc).isoformat(), event=event, **fields)
    with (work / "predict.log").open("ab") as f:
        f.write(scores.dump(row))
    print(scores.dump(row).decode().strip(), flush=True)


@torch.inference_mode()
def run(args):
    work = args.work
    work.mkdir(exist_ok=True, parents=True)
    if (work / "seal.json").exists():
        raise FileExistsError("Already sealed")
    roster = cohorts.manifest(args.cohort)
    eu = trial.load_eu(args.eu)
    weights = encode.load(args.model, args.device)
    assert all(v.dtype == torch.float32 for v in weights.values() if v.is_floating_point())
    spec = config(args, roster)
    cfg = work / "predict_config.json"
    if cfg.exists():
        if cfg.read_bytes() != scores.dump(spec):
            raise ValueError("Configuration changed; cannot resume")
    else:
        if (work / "local").exists() or (work / "predict.log").exists():
            raise ValueError("No configuration for existing run")
        scores.atomic(cfg, scores.dump(spec))
    manifest = work / "manifest.csv"
    if manifest.exists():
        saved = pd.read_csv(manifest, dtype={"key": str, "pair": str, "group": str})
        if scores.manifest_hash(saved) != spec["manifest_sha256"]:
            raise ValueError("Manifest changed")
        roster = saved
    scores.atomic(manifest, roster.to_csv(index=False).encode())
    log(work, "start", batch=args.cohort, impl_sha=spec["impl_sha"])
    success, resumed = 0, 0
    try:
        for i, (m, x) in enumerate(cohorts.inputs(args.cohort)):
            start = monotonic()
            key = m["key"]
            assert m == roster.iloc[i].drop("status").to_dict()
            cached = (work / "local" / f"{key}.json").exists()
            try:
                if cached:
                    scores.read(work, m)
                    resumed += 1
                else:
                    with tempfile.TemporaryDirectory(dir=work) as folder:
                        points = compute(key, x, weights, eu, Path(folder), args.batch)
                        scores.store(work, m, points)
                        scores.read(work, m)
                success += 1
                roster.at[i, "status"] = "resumed" if cached else "ok"
            except BaseException as exc:
                roster.at[i, "status"] = "failed:" + type(exc).__name__
                raise
            finally:
                scores.atomic(manifest, roster.to_csv(index=False).encode())
                log(work, "series", key=key, windows=m["windows"], seconds=monotonic()-start,
                    status=roster.at[i, "status"], peak_bytes=torch.cuda.max_memory_allocated(0))
        if spec["code"] != scores.code_hashes():
            raise ValueError("Loaded source set changed during prediction")
        assert success == len(roster)
    finally:
        log(work, "end", success=success, resumed=resumed, expected=len(roster),
            peak_bytes=torch.cuda.max_memory_allocated(0),
            reserved_bytes=torch.cuda.max_memory_reserved(0))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    cuda_setup()
    p = argparse.ArgumentParser()
    p.add_argument("cohort", choices=("SMOKE", *cohorts.FORMAL))
    p.add_argument("work", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--eu", type=Path, required=True)
    p.add_argument("--device", choices=["cuda"], default="cuda")
    p.add_argument("--batch", type=int, choices=[16], default=16)
    p.add_argument("--impl-sha")
    run(p.parse_args())
