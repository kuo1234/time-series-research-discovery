"""Value-only GPU prediction. Supply a separate WORK for each batch."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import islice
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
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


def config(args, roster, device_name, driver):
    import calibrate
    font = Path(font_manager.findfont(font_manager.FontProperties()))
    code = scores.code_hashes()
    frozen = args.work.parent/"calibration.csv"
    calibration = args.calibration or (frozen if frozen.exists() else calibrate.PATH)
    cal_hash = calibrate.digest(calibration) if args.calibration or calibration.exists() else None
    if args.impl_sha and not re.fullmatch("[0-9a-f]{40}(?:[0-9a-f]{24})?", args.impl_sha):
        raise ValueError("Expected full Git SHA or source SHA-256")
    return dict(
        plan_sha=scores.PLAN_SHA, impl_sha=args.impl_sha or scores.sha(scores.dump(code)),
        protocol_sha256=scores.digest(cohorts.PROTOCOL), calibration_sha256=cal_hash,
        batch=args.cohort, seed=cohorts.SEEDS[args.cohort], window=240, stride=60,
        batch_size=args.batch, views=["full", "v3"], dtype="float32", tf32=False,
        memory_fraction=0.25, workers=args.workers, device=args.device, device_name=device_name,
        cuda=torch.version.cuda, driver=driver,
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


def full(z):
    # Same Agg figure, axes, margins and data limits as s4.render_views.
    # Reuse the Line2D; clearing and recreating axes dominates full-view drawing.
    fig = encode.Figure(figsize=(2.4, 2.4), dpi=100)
    canvas = encode.FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    line, = ax.plot([], [], linestyle="-", linewidth=1, marker="*", markersize=0.1, color="black")
    ax.set(ylim=(0, 1), xticks=[], yticks=[])
    ax.margins(0, 0)
    for s in range(0, len(z)-239, 60):
        line.set_data(np.arange(s, s+240, dtype=float), z[s:s+240])
        ax.set_xlim(s, s+239)
        canvas.draw()
        yield np.asarray(canvas.buffer_rgba())[:, :, :3].transpose(2, 0, 1).astype("f") / 255


def render(images, n):
    return np.ascontiguousarray(np.stack(list(islice(images, n))))


def tokens(images, windows, batch, weights, renderer):
    out = np.empty((windows, 225, 896), dtype="f")
    pending = renderer.submit(render, images, min(batch, windows))
    for i in range(0, windows, batch):
        a = pending.result()
        if i + batch < windows:
            pending = renderer.submit(render, images, min(batch, windows-i-batch))
        out[i:i+batch] = encode.tokens(torch.from_numpy(a).to("cuda"), weights).cpu().numpy()
    return out


@torch.inference_mode()
def project(raw, T, eu, v3, nonfinite=None):
    return scores.project(raw, len(raw), T, eu, v3, nonfinite)


@torch.inference_mode()
def worker(args, jobs, pipe, device_name):
    current = jobs[0][0]
    try:
        cuda_setup()
        assert torch.cuda.get_device_name(0) == device_name
        eu = trial.load_eu(args.eu)
        weights = encode.load(args.model, args.device)
        assert all(v.dtype == torch.float32 for v in weights.values() if v.is_floating_point())
        pending = deque()

        def finish():
            nonlocal current
            current, m, start, encoded, counts, a, b = pending.popleft()
            scores.store(args.work, m, {**a.result(), **b.result()}, counts)
            scores.read(args.work, m)
            pipe.send((current, "ok", monotonic()-start, encoded,
                       torch.cuda.max_memory_allocated(0), torch.cuda.max_memory_reserved(0)))

        with ThreadPoolExecutor(1) as renderer, ThreadPoolExecutor(1) as cpu:
            for current, m, x in jobs:
                start = monotonic()
                z = encode.normalize(x)
                views, counts, encoded = [], {}, {}
                for v3, images in ((False, full(z)), (True, encode.v3(z))):
                    tick = monotonic()
                    torch.cuda.reset_peak_memory_stats(0)
                    raw = tokens(images, m["windows"], args.batch, weights, renderer)
                    encoded["v3" if v3 else "full"] = dict(seconds=monotonic()-tick,
                        peak_bytes=torch.cuda.max_memory_allocated(0),
                        reserved_bytes=torch.cuda.max_memory_reserved(0))
                    views.append(cpu.submit(project, raw, len(x), eu, v3, counts))
                    del raw
                pending.append((current, m, start, encoded, counts, *views))
                if len(pending) >= 2:
                    finish()
            while pending:
                finish()
    except BaseException as exc:
        pipe.send((current, "failed:" + type(exc).__name__, 0, 0, 0, 0))
        raise
    finally:
        pipe.close()


def run(args):
    if not 1 <= args.workers <= 3 or args.workers * 0.25 > 0.95:
        raise ValueError("Invalid worker count")
    work = args.work
    work.mkdir(exist_ok=True, parents=True)
    if (work / "seal.json").exists():
        raise FileExistsError("Already sealed")
    roster = cohorts.manifest(args.cohort)
    smi = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,utilization.gpu",
                                   "--format=csv,noheader", "-i", "0"], text=True).strip()
    device, driver, _ = smi.split(", ")
    spec = config(args, roster, device, driver)
    registration = work.parent/"registration.json"
    if args.cohort in cohorts.FORMAL or registration.exists():
        reg = json.loads(registration.read_bytes())
        entry = reg["batches"][args.cohort]
        if (work.name != args.cohort or entry != dict(seed=spec["seed"], n=len(roster),
                manifest_sha256=spec["manifest_sha256"]) or
                any(reg[k] != spec[k] for k in ("plan_sha", "impl_sha", "protocol_sha256",
                                                "calibration_sha256", "code")) or
                reg["isolation_sha256"] != scores.digest(work.parent/"isolation.json")):
            raise ValueError("Registration mismatch")
        spec["registration_sha256"] = scores.digest(registration)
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
        saved = scores.read_manifest(manifest)
        if list(saved) != list(roster) or scores.manifest_hash(saved) != spec["manifest_sha256"]:
            raise ValueError("Manifest changed")
    scores.atomic(manifest, roster.to_csv(index=False).encode())
    log(work, "start", batch=args.cohort, impl_sha=spec["impl_sha"], nvidia_smi=smi, workers=args.workers)
    success = resumed = 0
    peaks = [0] * args.workers
    reserved = [0] * args.workers
    ctx = mp.get_context("spawn")
    active = {}

    def record(i, status, elapsed, worker_id=None, encoding=None):
        nonlocal success, resumed
        roster.at[i, "status"] = status
        success += status in ("ok", "resumed")
        resumed += status == "resumed"
        scores.atomic(manifest, roster.to_csv(index=False).encode())
        log(work, "series", key=roster.at[i, "key"], windows=int(roster.at[i, "windows"]),
            worker=worker_id, seconds=elapsed, views=encoding or {},
            encode_seconds=sum(v["seconds"] for v in (encoding or {}).values()), status=status,
            receipt_sha256=scores.digest(work / "local" / (roster.at[i, "key"] + ".json"))
                if status == "ok" else None,
            peak_bytes=peaks[worker_id] if worker_id is not None else 0)

    try:
        jobs = []
        recorded = {}
        for line in (work/"predict.log").read_bytes().splitlines():
            row = json.loads(line)
            if row["event"] == "series" and row["status"] == "ok":
                recorded[row["key"]] = row["receipt_sha256"]
        for i, ((m, x), expected) in enumerate(zip(cohorts.inputs(args.cohort),
                roster.drop(columns="status").to_dict("records"), strict=True)):
            start = monotonic()
            assert m == expected
            sidecar = work / "local" / (m["key"] + ".json")
            if sidecar.exists() or m["key"] in recorded:
                try:
                    if m["key"] in recorded and scores.digest(sidecar) != recorded[m["key"]]:
                        raise ValueError("Receipt mismatch")
                    scores.read(work, m)
                except Exception as exc:
                    record(i, "failed:" + type(exc).__name__, monotonic()-start)
                    raise
                record(i, "resumed", monotonic()-start)
            else:
                jobs.append((i, m, x))
        groups = [[] for _ in peaks]
        loads = [0] * args.workers
        for job in sorted(jobs, key=lambda j: -j[1]["windows"]):
            k = min(range(args.workers), key=loads.__getitem__)
            groups[k].append(job)
            loads[k] += job[1]["windows"]
        for k, group in enumerate(groups):
            if not group:
                continue
            rx, tx = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=worker, args=(args, group, tx, device))
            proc.start()
            tx.close()
            active[rx] = (k, proc, {i for i, _, _ in group})
            log(work, "worker", worker=k, pid=proc.pid, windows=loads[k])
        while active:
            for rx in wait(active):
                k, proc, remaining = active[rx]
                try:
                    i, status, elapsed, enc, peak, reserve = rx.recv()
                    peaks[k] = max(peaks[k], peak, *(v["peak_bytes"] for v in (enc or {}).values()))
                    reserved[k] = max(reserved[k], reserve, *(v["reserved_bytes"] for v in (enc or {}).values()))
                except EOFError:
                    proc.join()
                    if proc.exitcode or remaining:
                        raise RuntimeError(f"worker {k} exited: {proc.exitcode}")
                    rx.close()
                    del active[rx]
                    continue
                remaining.remove(i)
                record(i, status, elapsed, k, enc)
                if status != "ok":
                    raise RuntimeError(f"worker {k} {status}")
        if spec["code"] != scores.code_hashes():
            raise ValueError("Loaded source set changed during prediction")
        assert success == len(roster)
    except BaseException as exc:
        for _, proc, _ in active.values():
            if proc.is_alive():
                proc.terminate()
        for rx, (_, proc, remaining) in active.items():
            proc.join()
            rx.close()
            for i in remaining:
                roster.at[i, "status"] = "failed:" + type(exc).__name__
        scores.atomic(manifest, roster.to_csv(index=False).encode())
        log(work, "failed", error=type(exc).__name__)
        raise
    finally:
        log(work, "end", success=success, resumed=resumed, expected=len(roster),
            peak_bytes=max(peaks), reserved_bytes=max(reserved), worker_peaks=peaks)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    p = argparse.ArgumentParser()
    p.add_argument("cohort", choices=("SMOKE2", *cohorts.FORMAL, "S4"))
    p.add_argument("work", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--eu", type=Path, required=True)
    p.add_argument("--device", choices=["cuda"], default="cuda")
    p.add_argument("--batch", type=int, choices=[16], default=16)
    p.add_argument("--impl-sha")
    p.add_argument("--calibration", type=Path, help="default: calibrate.PATH")
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    run(p.parse_args())
