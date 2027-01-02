#!/usr/bin/env python3
"""ln_post small control (PLAN §6). Run on lab only; every arm (incl. B0) recomputed here.

One forward per window batch captures x6 = resblocks[5] output, x12 = resblocks[11] output
(raw residual stream) and the encoder's native patch tokens (open_clip _pool: ln_post then
drop CLS). Arms (all CLS-dropped, FP32, same S7 reference ids, same U readout x30):
  N12  native tokens  -> per-arm PCW -> U      (lab B0)
  X12  raw x12        -> per-arm PCW -> U
  LN6  ln_post(x6)    -> per-arm PCW -> U
  X6   raw x6         -> per-arm PCW -> U      (lab analogue of LAYER L6)
  LN12 ln_post(x12)   -> verified against N12 first (max |diff|); scored only if not identical
Diagnostics "same rule, no whitening": cos-N12, cos-X12, cos-LN6, cos-X6 (no PCW, U on
L2-normalised raw tokens). Writes per series pts/<key>.npz (float32 points per arm) and meta.
Resumable: a series is skipped when its npz + meta fingerprint already match.
"""
import argparse
import csv
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / "explore_2612/S12_PERIOD"
SERIES = Path.home() / "explore_2612/S7_SRC_RERUN/core/S4_BENCH/data/series"
W, STEP = 240, 60
WEIGHTS = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
VERSION = "S12-X-P0-LNPOST-v1"

import xlib as L  # noqa: E402  (copied S12_X/A/xlib.py; only render/knn helpers used)
import s4_vit4ts as s4  # noqa: E402
import s7_p1 as b0  # noqa: E402
import encode_s7_tokens as enc  # noqa: E402

HARNESS = Path(s4.__file__).parent


def sha(b):
    return hashlib.sha256(b).hexdigest()


def key(sid):
    return sha(sid.encode())[:24]


def load(sid):
    with np.load(SERIES / f"{key(sid)}.npz", allow_pickle=False) as f:
        assert str(f["id"].item()) == sid
        return f["x"].reshape(-1).astype(np.float64)


def sha_file(p):
    return sha(Path(p).read_bytes())


def fingerprint(sid, x, starts):
    return {"version": VERSION, "id": sid, "input_sha256": sha(np.ascontiguousarray(x).tobytes()),
            "starts_sha256": sha(starts.tobytes()), "script_sha256": sha_file(__file__),
            "xlib_sha256": sha_file(L.__file__), "s7_sha256": sha_file(b0.__file__),
            "weights_sha256": WEIGHTS}


def to_bf(t, n):
    if t.shape[0] == 226 and t.shape[1] == n:
        t = t.transpose(0, 1)
    assert t.shape == (n, 226, 896), tuple(t.shape)
    return t


@torch.no_grad()
def encode(model, preprocess, x, starts):
    z = np.asarray(preprocess(x), dtype=np.float64)
    vis = model.model.visual
    n = len(starts)
    out = {k: np.empty((n, 225, 896), np.float32) for k in ("N12", "X12", "X6", "LN6")}
    cap = {}
    hooks = [vis.transformer.resblocks[5].register_forward_hook(lambda m, i, o: cap.__setitem__(6, o)),
             vis.transformer.resblocks[11].register_forward_hook(lambda m, i, o: cap.__setitem__(12, o))]
    maxdiff, identical = 0.0, True
    try:
        for j, images in L.render(z, W, starts):
            cap.clear()
            native = model.encode_image(torch.from_numpy(images).cuda(), 16, use_mask=False)[2].squeeze(2)
            c = len(images)
            x6, x12 = to_bf(cap[6], c), to_bf(cap[12], c)
            ln6, ln12 = vis.ln_post(x6), vis.ln_post(x12)
            maxdiff = max(maxdiff, float((ln12[:, 1:] - native).abs().max()))
            if identical and not torch.equal(ln12[:, 1:], native):
                identical = False
                out["LN12"] = out["N12"].copy()  # earlier batches were bit-identical
            for k, t in (("N12", native), ("X12", x12[:, 1:]), ("X6", x6[:, 1:]), ("LN6", ln6[:, 1:])):
                out[k][j:j + c] = t.float().cpu().numpy()
            if not identical:
                out["LN12"][j:j + c] = ln12[:, 1:].float().cpu().numpy()
        torch.cuda.synchronize()
    finally:
        for h in hooks:
            h.remove()
    return out, maxdiff, identical


def light_gate(*, current_pid=None, s4_vit4ts=None):
    """Deviation (REPORT §0): the shared loader demands >= 20 GiB free host RAM; this job peaks
    near 10 GB, so require >= 12 GiB and <= 6 GPU processes instead. Does not touch others."""
    avail = enc.free_available_gib()
    if avail < 12:
        raise RuntimeError(f"host available memory {avail} GiB < 12 GiB")
    pids = enc.gpu_process_pids()
    pids.discard(current_pid)
    if len(pids) >= enc.MAX_GPU_PROCESSES:
        raise RuntimeError("too many GPU processes")
    return {"light_gate": True, "host_available_gib": avail}


def points_from(feats, starts, refs, T, pcw):
    if pcw:
        with tempfile.TemporaryDirectory(dir=HERE) as td:
            f = b0.fit_pcw_official(feats, harness_dir=HARNESS, scratch_dir=Path(td))
            grids, nlegal = L.knn_unrestricted(f, starts, refs, W, b0)
            del f
    else:
        grids, nlegal = L.knn_unrestricted(feats, starts, refs, W, b0)
    b0.W = W
    p = b0.patch_grids_to_official_points(grids, starts, T, HARNESS, device="cuda").astype(np.float32)
    return p, int(nlegal.min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path, default=HERE / "sample.csv")
    ap.add_argument("--out", type=Path, default=HERE / "out")
    a = ap.parse_args()
    a.out, a.sample = a.out.resolve(), a.sample.resolve()  # load_encoder may chdir
    (a.out / "pts").mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    flags = {"matmul_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_tf32": torch.backends.cudnn.allow_tf32,
             "torch": torch.__version__, "device": torch.cuda.get_device_name(0)}
    import open_clip
    flags["open_clip"] = open_clip.__version__
    rows = list(csv.DictReader(a.sample.open()))
    model = preprocess = None
    for n_done, r in enumerate(rows, 1):
        sid, T = r["id"], int(r["T"])
        x = load(sid)
        assert len(x) == T
        starts = np.arange(0, T - W + 1, STEP, dtype=np.int64)
        fp = fingerprint(sid, x, starts)
        npz, meta_p = a.out / "pts" / f"{key(sid)}.npz", a.out / "pts" / f"{key(sid)}.json"
        if npz.exists() and meta_p.exists():
            m = json.loads(meta_p.read_text())
            if m.get("fingerprint") == fp and m.get("npz_sha256") == sha_file(npz):
                print(n_done, "skip", sid, flush=True)
                continue
        if model is None:
            args = SimpleNamespace(harness_dir=HARNESS, upstream_src=ROOT / "src", expected_commit="0be0fc5",
                                   weights=ROOT / "model.pt")
            enc.assert_runtime_gate, enc.MIN_AVAILABLE_GIB = light_gate, 12
            _, _, _, model, preprocess, *_ = enc.load_encoder(args)
            assert s4.WEIGHTS_SHA256 == WEIGHTS, s4.WEIGHTS_SHA256
            model.eval()
        t0 = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        tok, ln12_diff, ln12_identical = encode(model, preprocess, x, starts)
        enc_s = time.monotonic() - t0
        refs = b0.reference_ids(len(starts))
        pts, legal, secs = {}, {}, {}
        arms = [("N12", True), ("X12", True), ("LN6", True), ("X6", True)]
        if not ln12_identical:
            arms.append(("LN12", True))
        arms += [("N12", False), ("X12", False), ("LN6", False), ("X6", False)]
        for k, pcw in arms:
            t1 = time.monotonic()
            name = k if pcw else f"cos-{k}"
            pts[name], legal[name] = points_from(tok[k], starts, refs, T, pcw)
            secs[name] = time.monotonic() - t1
        del tok
        tmp = npz.with_name(npz.stem + ".tmp.npz")
        np.savez_compressed(tmp, **pts)
        tmp.replace(npz)
        meta = {"fingerprint": fp, "npz_sha256": sha_file(npz), "ln12_vs_native_max_abs": ln12_diff,
                "ln12_identical": ln12_identical, "legal_min": legal, "seconds": secs, "encode_seconds": enc_s,
                "n_views": len(starts), "flags": flags,
                "peak_gpu_bytes": int(torch.cuda.max_memory_allocated())}
        meta_p.write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
        print(n_done, sid, f"views={len(starts)} ln12diff={ln12_diff:.3g} identical={ln12_identical} "
              f"enc={enc_s:.0f}s", flush=True)
    print("DONE", len(rows))


if __name__ == "__main__":
    sys.exit(main())
