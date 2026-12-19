"""Frozen L12 extraction only. No ground-truth evaluation or model selection."""

import hashlib
import os
import resource
import shutil
import sys
import tempfile
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np
import s4_vit4ts as s4
import s7_p1 as b0
import torch
import xlib

import bundle as store
from design import (
    WEIGHTS,
    canonical,
    cases,
    digest,
    file_sha,
    inventory,
    require,
    roster,
    signal,
    views,
)
from operators import readout, render, stitch

ROOT = store.ROOT
LAB = Path.home() / "explore_2612"
P = LAB / "S12_PERIOD"
SERIES = LAB / "S7_SRC_RERUN/core/S4_BENCH/data/series"
SCRATCH = Path(os.environ.get("V4_SCRATCH", ROOT)).resolve()


def load_x(row):
    if row["set"] == "D":
        path = SERIES / (xlib.key(row["id"]) + ".npz")
        with np.load(path, allow_pickle=False) as f:
            require(str(f["id"].item()) == row["id"], "ID")
            x = f["x"].ravel().astype(float)
    else:
        x = signal(row)
    require(x.shape == (row["T"],) and np.isfinite(x).all(), "input")
    sha = digest(x.tobytes())
    require(sha == row.get("input_sha", sha), "DEV input SHA")
    return x, sha


def runtime():
    import matplotlib
    import open_clip
    import scipy

    require(torch.cuda.is_available(), "CUDA required for model jobs")
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    try:
        _, clip, preprocess, _, commit = s4.load_source(P / "src", "0be0fc5")
    finally:
        os.chdir(ROOT)
    weights = P / "model.pt"
    require(file_sha(weights) == WEIGHTS, "weight SHA")
    env = {
        "sources": file_sha(ROOT / "SOURCES.sha256"),
        "pins": (ROOT / "PIN").read_text().split(),
        "weights": WEIGHTS,
        "upstream": commit,
        "code": s4.source_sha(P / "src"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0),
        "matplotlib": matplotlib.__version__,
        "open_clip": file_sha(open_clip.__file__),
        "fraction": 0.25,
        "tf32": False,
        "seed": 123,
        "batches": [32, 8, 16, 128, 128],
    }
    create = open_clip.create_model_and_transforms

    def pinned(name, *args, **kwargs):
        require(kwargs.get("pretrained") == "laion400m_e31", "pretrained")
        kwargs["pretrained"] = str(weights)
        return create(name, *args, **kwargs)

    def model():
        with patch.object(
            open_clip, "create_model_and_transforms", side_effect=pinned
        ) as f:
            net = clip(
                model_name="ViT-B-16-plus-240",
                device=torch.device("cuda"),
                image_size=(240, 240),
            ).eval()
            require(f.called, "local weights not used")
        return net

    return env, model, preprocess


def encode(net, z, starts, arm, synthetic, device="cuda"):
    n = len(starts)
    raw = np.empty((n, 225, 896), dtype=np.float32)
    pix = np.empty((n, 240, 240), dtype=np.uint8) if synthetic else None
    sha = hashlib.sha256()
    draw = forward = 0.0
    count = 0
    tick = monotonic()
    for j, images in render(z, starts, arm, xlib):
        draw += monotonic() - tick
        require(j == count and images.dtype == np.float32, "image layout")
        end = j + len(images)
        sha.update(np.ascontiguousarray(images))
        if synthetic:
            require(
                np.array_equal(images[:, 0], images[:, 1])
                and np.array_equal(images[:, 0], images[:, 2]),
                "RGB",
            )
            pix[j:end] = np.rint(images[:, 0] * 255).astype("u1")
        tick = monotonic()
        with torch.no_grad():
            out = net.encode_image(
                torch.from_numpy(images).to(device), 16, use_mask=False
            )[2].squeeze(2)
            require(
                out.dtype == torch.float32
                and tuple(out.shape) == (len(images), 225, 896),
                "L12",
            )
            raw[j:end] = out.cpu().numpy()
        forward += monotonic() - tick
        require(np.isfinite(raw[j:end]).all(), "finite L12")
        count = end
        tick = monotonic()
    require(count == n, "short encoder output")
    return (
        raw,
        pix,
        {
            "pixel_sha": sha.hexdigest(),
            "l12_sha": s4.array_sha256(raw),
            "render_s": draw,
            "encode_s": forward,
        },
    )


def differences(raw, pix, clean):
    baseline, canvas = clean
    changes = (pix != canvas).reshape(-1, 15, 16, 15, 16).sum((2, 4), dtype=np.uint16)
    rms = np.empty(raw.shape[:2], dtype="f")
    for j in range(0, len(raw), 16):
        diff = raw[j : j + 16].astype(float) - baseline[j : j + 16]
        rms[j : j + 16] = np.sqrt(np.mean(diff**2, axis=-1))
    return {"pixel_changed": changes.reshape(-1, 225), "l12_rms": rms}


def normalized(preprocess, x):
    z = np.asarray(preprocess(x), dtype=float)
    require(z.shape == x.shape and np.isfinite(z).all(), "preprocessing")
    return z


def score(net, preprocess, row, arm, clean, clean_info):
    x, xsha = load_x(row)
    z = normalized(preprocess, x)
    t = len(x)
    starts = views(t)
    mem = len(starts) * 225 * 896 * 4
    require(shutil.disk_usage(SCRATCH).free > 2 * mem + 2**30, "PCW scratch space")
    require(s4.host_available_gib() >= 6 + mem / 2**30, "host memory")
    torch.cuda.reset_peak_memory_stats()
    synth = row["set"] != "D"
    raw, pix, log = encode(net, z, starts, arm, synth)
    extra = {}
    if synth:
        if row["variant"] == "clean":
            clean[arm] = (raw, pix)
        if arm not in clean:
            # Resume inside a block. Recreate the clean comparison, never its seal.
            blank = dict(row, variant="clean", injections=[])
            z0 = normalized(preprocess, signal(blank))
            base, canvas, info = encode(net, z0, starts, arm, True)
            require(
                all(info[k] == clean_info[arm][k] for k in ("pixel_sha", "l12_sha")),
                "clean drift",
            )
            clean[arm] = (base, canvas)
            log["resume_clean_views"] = len(starts)
        extra = differences(raw, pix, clean[arm])
    refs, legal, k, _ = store.geometry(len(starts))
    pilot = row.get("pilot", False) and arm == "B0"
    with tempfile.TemporaryDirectory(dir=SCRATCH, prefix="v4v2-") as tmp:
        tick = monotonic()
        feats = b0.fit_pcw_official(raw, harness_dir=ROOT, scratch_dir=Path(tmp))
        del raw
        log["pcw_s"] = monotonic() - tick
        tick = monotonic()
        grid, counts = xlib.knn_unrestricted(feats, starts, refs, 240, b0)
        log["knn_s"] = monotonic() - tick
        require(np.array_equal(legal, counts), "legal references")
        if pilot:
            tick = monotonic()
            other = b0.score_patch_grid_variants(
                feats,
                starts,
                refs,
                schemes=["B0"],
                query_batch=16,
                ref_batch=128,
                device="cuda",
            )["B0"]
            expected = b0.patch_grids_to_official_points(
                other, starts, t, ROOT, device="cuda"
            )
            log["s7_replay_s"] = monotonic() - tick
        del feats
    tick = monotonic()
    vectors = readout(grid, arm, "cuda")
    points = stitch(vectors, t).astype("f")
    log["readout_s"] = monotonic() - tick
    if pilot:
        log["s7_max_abs"] = float(np.max(np.abs(points - expected)))
        require(np.array_equal(points, expected), f"S7 B0 replay {log['s7_max_abs']}")
    log.update(
        max_rss_kib_process=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        gpu_bytes=torch.cuda.max_memory_allocated(),
        scratch_payload_bytes=2 * mem,
    )
    return (
        xsha,
        dict(
            starts=starts,
            refs=refs,
            legal=legal,
            k=k,
            grid=grid,
            vectors=vectors,
            points=points,
            **extra,
        ),
        log,
    )


def run(stage, key):
    manifest = store.read_lock(key)
    rows = manifest["rows"]
    for previous in store.STAGES[: store.STAGES.index(stage)]:
        store.receipt(rows, key, previous)
    env, build, preprocess = runtime()
    require(env == manifest["env"], "environment drift")
    from check_v2 import device_checks

    device_checks("cuda")
    net = build()
    clean, clean_info = {}, {}
    block = None
    hits = 0
    jobs = list(cases(rows, stage))
    for pos, (tag, row, arm) in enumerate(jobs, 1):
        if block != row.get("seed"):
            clean.clear()
            clean_info.clear()
            block = row.get("seed")
        if store.paths(tag)[1].exists():
            log = store.check_score(tag, row, arm, key)
            hits += 1
        else:
            print(stage, pos, len(jobs), tag, "start")
            tick = monotonic()
            xsha, data, log = score(net, preprocess, row, arm, clean, clean_info)
            log["elapsed_s"] = monotonic() - tick
            store.commit_score(tag, row, arm, key, xsha, data, log)
            print(tag, "sealed", round(log["elapsed_s"], 2), "s")
        if row.get("variant") == "clean":
            clean_info[arm] = log
    r = store.receipt(rows, key, stage, create=True)
    print(stage, "PASS", len(jobs), "reused", hits, file_sha(r))


def prepare():
    rows = roster(ROOT / "index.csv")
    require(digest(canonical(rows)) == store.ROSTER, "roster SHA")
    for row in rows:
        if row["set"] == "D":
            load_x(row)
    env, _, _ = runtime()
    store.SCORES.mkdir(parents=True, exist_ok=True)
    store.fixed(
        store.LOCK,
        canonical(
            {
                "env": env,
                "sources": env["sources"],
                "rows": rows,
                "inventory": inventory(rows),
            }
        ),
    )
    key = file_sha(store.LOCK)
    store.fixed(store.OUT / "LOCK.txt", (key + "\n").encode())
    print(inventory(rows))
    print("LOCK", key)


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare()
    else:
        require(len(sys.argv) == 3 and sys.argv[1] in store.STAGES, "stage LOCK")
        run(*sys.argv[1:])
