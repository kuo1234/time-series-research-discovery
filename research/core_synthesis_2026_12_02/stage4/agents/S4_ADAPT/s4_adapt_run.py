#!/usr/bin/env python3
"""Encode the frozen DEV-A sample once; score BASE and the three frozen P3 seeds."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

W, STEP, SIDE, DIM, GUIDE_DIM, ALPHA = 240, 60, 15, 896, 64, 0.75
MAX_BATCH, FORWARD_CAP = 128, 120_000
EXPECTED_UPSTREAM = "0be0fc5"
WEIGHTS_SHA256 = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
CK_SHA = {
    0: "15dda0a9245d7bd24cc69cd420e2b8ed8ef0da2bf8b5d355194181a27dc3c0c4",
    1: "6da60e28212034e1f502156d9848059022336057153eb654c911db291c523a03",
    2: "df727d3ea7ba32c4fddec649e8ce4072bffa2ad0a864a386ac43d2d8255fb314",
}

HOME = Path.home()
OUT = HOME / "core2612/S4_ADAPT"
BENCH = HOME / "core2612/S4_BENCH"
REMOTE_LEDGER = HOME / "core2612/S4_LEDGER/stage4_ledger.jsonl"
PENDING_LEDGER = OUT / "out/ledger_local_pending.jsonl"
CHECKPOINT_DIR = HOME / "i98_adapter/p3/runs"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def read_free_available_gb() -> int | None:
    try:
        text = subprocess.check_output(["free", "-g"], text=True)
        for line in text.splitlines():
            if line.startswith("Mem:"):
                fields = line.split()
                return int(fields[6])
    except Exception:
        return None
    return None


def package_versions() -> dict[str, str]:
    names = ("torch", "open_clip_torch", "numpy", "pandas", "scipy", "matplotlib", "Pillow")
    out = {}
    for name in names:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not-installed"
    return out


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def max_rss_gb() -> float:
    # Linux reports ru_maxrss in KiB.
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024 * 1024)


def output_key(series_id: str) -> str:
    return hashlib.sha256(series_id.encode()).hexdigest()[:24]


def load_record(vit, data_dir: Path, series_id: str) -> dict:
    path = data_dir / (hashlib.sha256(series_id.encode()).hexdigest()[:24] + ".npz")
    if not path.exists():
        path = data_dir / hashlib.sha256(series_id.encode()).hexdigest()[:24] / "series.npz"
    rec = vit.load_series(path)
    if str(rec["id"].item()) != series_id:
        raise RuntimeError(f"series record ID mismatch: {path}")
    rec["meta"] = json.loads(str(rec["meta_json"].item()))
    return rec


def encode_once(model, imgs: np.ndarray, batch_size: int, token_dir: Path,
                torch, forward_counter: list[int]):
    """Harness-compatible token extraction with an exact attempted-forward counter."""
    n = len(imgs)
    token_dir.mkdir(parents=True, exist_ok=True)
    tokens = {
        "L": np.lib.format.open_memmap(token_dir / "L.npy", mode="w+", dtype=np.float32,
                                       shape=(n, 169, DIM)),
        "M": np.lib.format.open_memmap(token_dir / "M.npy", mode="w+", dtype=np.float32,
                                       shape=(n, 196, DIM)),
        "P": np.lib.format.open_memmap(token_dir / "P.npy", mode="w+", dtype=np.float32,
                                       shape=(n, 225, DIM)),
    }
    masks = None
    with torch.no_grad():
        for i in range(0, n, batch_size):
            pix = np.asarray(imgs[i:i + batch_size], dtype=np.float32)
            batch = torch.from_numpy(np.ascontiguousarray(pix)).to("cuda", dtype=torch.float32)
            forward_counter[0] += len(batch)  # Count at the attempted vision-tower call.
            L, M, P, _, lmask, mmask = model.encode_image(batch, 16)
            tokens["L"][i:i + len(batch)] = L.detach().float().cpu().numpy()
            tokens["M"][i:i + len(batch)] = M.detach().float().cpu().numpy()
            tokens["P"][i:i + len(batch)] = P.squeeze(2).detach().float().cpu().numpy()
            masks = (lmask, mmask)
    torch.cuda.synchronize()
    for arr in tokens.values():
        arr.flush()
    return tokens, masks


def make_adapter(torch):
    import torch.nn as nn
    import torch.nn.functional as F

    class P3Adapter(nn.Module):
        """Exact P3 residual adapter state-dict layout: 896 -> 128 -> 896."""
        def __init__(self):
            super().__init__()
            self.A = nn.Linear(DIM, 128, bias=False)
            self.ln = nn.LayerNorm(GUIDE_DIM)
            self.B = nn.Linear(GUIDE_DIM, 128)
            self.C = nn.Linear(128, 128)
            self.D = nn.Linear(128, DIM)
            self.s = nn.Parameter(torch.ones(()))

        def delta(self, x, zero_guide):
            h = self.B(self.ln(zero_guide)) + self.A(x)
            return self.s * self.D(F.gelu(self.C(F.gelu(h))))

        def n_params(self):
            return sum(p.numel() for p in self.parameters())

    model = P3Adapter()
    if model.n_params() != 255_233:
        raise RuntimeError(f"unexpected P3 adapter size: {model.n_params()}")
    return model


def adapt_and_save(adapter, source: np.ndarray, work_path: Path, saved_path: Path,
                   alpha: float, torch, batch_views: int = 32) -> np.memmap:
    n = source.shape[0]
    work = np.lib.format.open_memmap(work_path, mode="w+", dtype=np.float32,
                                     shape=(n, 225, DIM))
    saved = np.lib.format.open_memmap(saved_path, mode="w+", dtype=np.float16,
                                      shape=(n, 225, DIM))
    adapter.eval()
    with torch.no_grad():
        for i in range(0, n, batch_views):
            j = min(n, i + batch_views)
            x = torch.from_numpy(np.array(source[i:j], dtype=np.float32, copy=True)).to("cuda")
            zero = torch.zeros((j - i, 225, GUIDE_DIM), dtype=x.dtype, device=x.device)
            delta = adapter.delta(x, zero)
            delta = delta - delta.mean(dim=1, keepdim=True)
            xp = x + alpha * delta
            work[i:j] = xp.detach().float().cpu().numpy()
            saved[i:j] = xp.detach().half().cpu().numpy()
    work.flush()
    saved.flush()
    del saved
    return work


def score_views(vit, tokens: dict, masks, starts: np.ndarray, T: int, refs: np.ndarray,
                query_batch: int, ref_batch: int):
    grids, vecs = vit.score_memory_arm(
        tokens, masks, starts, T, 3, refs, query_batch, ref_batch, device="cuda"
    )
    aligned = {}
    for name, raw in (("LMP", vecs["LMP"]), ("P", vecs["PONLY"])):
        stitched = vit.stitch_vectors(raw, starts, T)
        aligned[name] = vit.align_upstream(None, stitched, T, len(starts))
    # `align_upstream`'s current implementation does not use mu.
    views = {"LMP": vecs["LMP"], "P": vecs["PONLY"]}
    del grids, vecs
    return aligned, views


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, default=OUT / "selection_dev_a.csv")
    ap.add_argument("--manifest", type=Path, default=BENCH / "data/dev_series_v1.csv")
    ap.add_argument("--data-dir", type=Path, default=BENCH / "data/series")
    ap.add_argument("--output-dir", type=Path, default=OUT / "out/series")
    ap.add_argument("--scratch-dir", type=Path, default=OUT / "tmp")
    ap.add_argument("--upstream-src", type=Path, default=BENCH / "code/upstream/src")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--query-batch", type=int, default=4)
    ap.add_argument("--ref-batch", type=int, default=32)
    ap.add_argument("--max-forwards", type=int, default=FORWARD_CAP)
    args = ap.parse_args()
    if not (1 <= args.batch_size <= MAX_BATCH):
        raise ValueError("encoder batch size must be in [1,128]")
    for field in ("selection", "manifest", "data_dir", "upstream_src"):
        p = getattr(args, field)
        setattr(args, field, p.expanduser().resolve())
    args.output_dir, args.scratch_dir = args.output_dir.expanduser().resolve(), args.scratch_dir.expanduser().resolve()
    if not args.selection.exists():
        raise FileNotFoundError(args.selection)
    if not args.manifest.exists():
        raise FileNotFoundError(args.manifest)

    # Enforce the latest Stage 4 host-memory gate before importing/allocating CUDA models.
    available = read_free_available_gb()
    if available is None or available < 10:
        raise RuntimeError(f"free -g available must be >=10 GB; observed {available}")
    if args.max_forwards > FORWARD_CAP:
        raise ValueError(f"configured forward cap exceeds {FORWARD_CAP}")

    import torch
    torch.cuda.set_per_process_memory_fraction(0.05)
    torch.set_num_threads(6)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device_name = torch.cuda.get_device_name(0)
    torch.manual_seed(202712060201)
    np.random.seed(202712060201 % (2**32))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    harness_dir = (BENCH / "code/harness").resolve()
    if str(harness_dir) not in sys.path:
        sys.path.insert(0, str(harness_dir))
    import s4_vit4ts as vit
    if not (1 <= args.query_batch <= 128 and 1 <= args.ref_batch <= 128):
        raise ValueError("scoring batches must be <=128")
    adapter = make_adapter(torch)
    if adapter.n_params() != 255_233:
        raise RuntimeError("P3 architecture parameter count mismatch")
    checkpoint_states = {}
    for seed in (0, 1, 2):
        ckpt = CHECKPOINT_DIR / f"R4_s{seed}.pt"
        observed_hash = sha256_file(ckpt)
        if observed_hash != CK_SHA[seed]:
            raise RuntimeError(f"R4_s{seed} checkpoint sha mismatch: {observed_hash}")
        checkpoint_states[seed] = torch.load(ckpt, map_location="cpu", weights_only=True)
        adapter.load_state_dict(checkpoint_states[seed], strict=True)

    split_hashes = pd.read_csv(args.selection)
    manifest = pd.read_csv(args.manifest)
    merged = split_hashes.merge(manifest, on="id", how="left", suffixes=("_sel", "_bench"),
                                validate="one_to_one")
    if merged["T_bench"].isna().any():
        raise ValueError("selected ID absent from the remote S4_BENCH manifest")
    if not np.array_equal(merged["T_sel"].astype(int), merged["T_bench"].astype(int)):
        raise ValueError("selection length differs from remote manifest")
    if not (merged["dataset_sel"].eq("UCR2021") | merged["dataset_sel"].eq("TSB-AD-U")).all():
        raise ValueError("unexpected selected dataset namespace")
    if not np.all(merged["n_views"].astype(int).to_numpy()
                  == np.maximum(0, (merged["T_sel"].astype(int).to_numpy() - W) // STEP + 1)):
        raise ValueError("selected forward count does not match window contract")

    out_rows = []
    planned = 0
    selected_rows = merged.to_dict("records")
    for row in selected_rows:
        key = output_key(row["id"])
        target = args.output_dir / key / "adapt_scores.npz"
        if not target.exists():
            planned += int(row["n_views"])
    prior = 0
    if REMOTE_LEDGER.exists():
        for line in REMOTE_LEDGER.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("agent") == "S4_ADAPT" and r.get("status") in ("ok", "failed"):
                prior += int(r.get("n_forward", 0))
    if prior + planned > args.max_forwards:
        raise RuntimeError(f"planned S4_ADAPT forwards {prior}+{planned} exceed cap {args.max_forwards}")

    upstream = args.upstream_src
    mu, ClipAD, preprocess, draw_image, upstream_head = vit.load_source(upstream, EXPECTED_UPSTREAM)
    if not upstream_head.startswith(EXPECTED_UPSTREAM):
        raise RuntimeError(f"wrong upstream commit: {upstream_head}")
    weight_path = HOME / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
    if not weight_path.exists() or sha256_file(weight_path) != WEIGHTS_SHA256:
        raise RuntimeError("pinned OpenCLIP weights missing or SHA-256 mismatch")
    import open_clip
    original_create = open_clip.create_model_and_transforms

    def create_pinned(model_name, *pos, **kw):
        if model_name == "ViT-B-16-plus-240" and kw.get("pretrained") == "laion400m_e31":
            kw["pretrained"] = str(weight_path)
        return original_create(model_name, *pos, **kw)

    open_clip.create_model_and_transforms = create_pinned
    model = ClipAD(model_name="ViT-B-16-plus-240", device=torch.device("cuda"), image_size=(240, 240))
    model.eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    run_started = time.perf_counter()
    forward_counter = [0]
    gpu_work_wall = 0.0
    status = "ok"
    failure = None
    code_hash = sha256_file(Path(__file__).resolve())
    harness_hash = sha256_file(harness_dir / "s4_vit4ts.py")
    inputs_payload = {
        "selection_sha256": sha256_file(args.selection),
        "manifest_sha256": sha256_file(args.manifest),
        "weights_sha256": sha256_file(weight_path),
        "checkpoint_sha256": CK_SHA,
        "harness_sha256": harness_hash,
    }
    inputs_hash = sha256_json(inputs_payload)
    print(json.dumps({
        "agent": "S4_ADAPT", "n_series": len(selected_rows), "planned_forward": planned,
        "already_recorded_forward": prior, "host_available_gb": available,
        "device": device_name, "memory_fraction": 0.05,
        "encoder_batch": args.batch_size, "query_batch": args.query_batch,
        "ref_batch": args.ref_batch, "alpha": ALPHA, "adapter_seeds": [0, 1, 2],
        "upstream_commit": upstream_head, "weights_sha256": inputs_payload["weights_sha256"],
        "checkpoint_sha256": CK_SHA, "package_versions": package_versions(),
    }, sort_keys=True), flush=True)

    try:
        for idx, row in enumerate(selected_rows):
            sid = str(row["id"])
            key = output_key(sid)
            out_dir = args.output_dir / key
            target = out_dir / "adapt_scores.npz"
            if target.exists():
                print(json.dumps({"completed": idx + 1, "total": len(selected_rows),
                                  "id": sid, "status": "skipped_existing"}), flush=True)
                continue
            rec = load_record(vit, args.data_dir, sid)
            raw_sha = str(rec["sha256"].item())
            if raw_sha != str(row["raw_sha256"]):
                raise RuntimeError(f"selected source hash mismatch for {sid}")
            x = np.asarray(rec["x"], dtype=np.float64)
            if len(x) != int(row["T_sel"]):
                raise RuntimeError(f"series length mismatch for {sid}")
            starts = np.arange(0, len(x) - W + 1, STEP, dtype=np.int64)
            n = len(starts)
            refs = np.arange(n, dtype=np.int64)  # exact all-reference OEWK (all n <= 768)
            out_dir.mkdir(parents=True, exist_ok=True)
            series_t0 = time.perf_counter()
            with tempfile.TemporaryDirectory(prefix=f"{key}-", dir=args.scratch_dir) as tmp:
                scratch = Path(tmp)
                z, images = vit.render_views(x, preprocess, draw_image, 2.0, scratch / "render")
                tokens, masks = encode_once(
                    model, images, args.batch_size, scratch / "base_tokens",
                    torch, forward_counter
                )

                base, base_views = score_views(
                    vit, tokens, masks, starts, len(x), refs,
                    args.query_batch, args.ref_batch
                )
                result = {
                    "score_BASE_LMP": base["LMP"].astype(np.float32),
                    "score_BASE_P": base["P"].astype(np.float32),
                    "view_BASE_LMP": base_views["LMP"].astype(np.float16),
                    "view_BASE_P": base_views["P"].astype(np.float16),
                }
                del base, base_views
                base_token_hash = vit.array_sha256(tokens["P"])

                adapter = adapter.to("cuda")
                for seed in (0, 1, 2):
                    adapter.load_state_dict(checkpoint_states[seed], strict=True)
                    adapted = adapt_and_save(
                        adapter, tokens["P"], scratch / f"P3_s{seed}.npy",
                        out_dir / f"P3_tokens_s{seed}.npy", ALPHA, torch
                    )
                    p3_tokens = {
                        "P": adapted,
                        "L": vit.pool_tokens_from_positions(
                            adapted, masks[0], scratch / f"P3_s{seed}_L.npy"
                        ),
                        "M": vit.pool_tokens_from_positions(
                            adapted, masks[1], scratch / f"P3_s{seed}_M.npy"
                        ),
                    }
                    p3, p3_views = score_views(
                        vit, p3_tokens, masks, starts, len(x), refs,
                        args.query_batch, args.ref_batch
                    )
                    result[f"score_P3_s{seed}_LMP"] = p3["LMP"].astype(np.float32)
                    result[f"score_P3_s{seed}_P"] = p3["P"].astype(np.float32)
                    result[f"view_P3_s{seed}_LMP"] = p3_views["LMP"].astype(np.float16)
                    result[f"view_P3_s{seed}_P"] = p3_views["P"].astype(np.float16)
                    del p3_tokens, p3, p3_views, adapted
                    if max_rss_gb() > 8.0:
                        raise RuntimeError(f"CPU process RSS exceeded 8 GB ({max_rss_gb():.2f} GB)")
                # Reuse the same 255k-parameter module across series; only the
                # checkpoint state changes per seed. Do not delete this object
                # here because the next series reuses it.
                del tokens, images
                torch.cuda.synchronize()
                series_wall = time.perf_counter() - series_t0
            metadata = {
                "id": sid, "dataset": str(row["dataset_sel"]),
                "source_file": str(row["series_id"]),
                "group_id": str(row["group_id"]), "group_family": str(row["group_family"]),
                "source_family": str(row["source_family"]), "T": int(len(x)),
                "n_views": n, "view_starts": starts.tolist(),
                "render": {
                    "contract": "Stage 4 HARNESS_API / s4_vit4ts.render_views",
                    "upstream_commit": upstream_head, "window": W, "stride": STEP,
                    "canvas": [W, W], "marker_size": 2.0,
                    "normalization": "full-series upstream detrend + min-max",
                    "tail": "linear interpolation + slope extrapolation",
                },
                "readout": "OEWK AP_k3_ovl; all references for n_views<=768; abs(start_i-start_j)>=240 excluded",
                "adapter": {
                    "variant": "R4", "candidate": "C1", "alpha": ALPHA,
                    "guide": "zero", "layer": 12, "scale": "P patch tokens, 225x896",
                    "transform": "x + alpha * centre_views(delta(x, 0))",
                    "adapter_params": 255233, "checkpoint_sha256": CK_SHA,
                },
                "raw_sha256": raw_sha, "weights_sha256": WEIGHTS_SHA256,
                "code_sha256": code_hash, "harness_sha256": harness_hash,
                "package_versions": package_versions(),
                "score_wall_seconds": float(series_wall),
                "base_token_sha256": base_token_hash,
                "adapted_token_file_sha256": {
                    f"seed_{s}": sha256_file(out_dir / f"P3_tokens_s{s}.npy") for s in (0, 1, 2)
                },
            }
            result["meta_json"] = np.asarray(json.dumps(metadata, sort_keys=True))
            out_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, **result)
            out_hash = sha256_file(target)
            out_rows.append({"id": sid, "status": "ok", "n_forward": n,
                             "score_sha256": out_hash, "n_views": n,
                             "series_wall_seconds": float(series_wall)})
            gpu_work_wall += float(series_wall)
            print(json.dumps({"completed": idx + 1, "total": len(selected_rows),
                              **out_rows[-1]}, sort_keys=True), flush=True)
    except Exception as exc:
        status = "failed"
        failure = repr(exc)
        raise
    finally:
        # One record for the full execution; count attempted CLIP image forwards.
        ledger = {
            "agent": "S4_ADAPT", "utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "DEV-A UCR<=30000 all + fixed-seed TSB-AD-U group-family sample; BASE/P3 LMP and P-only",
            "n_forward": int(forward_counter[0]),
            "gpu_seconds": float(gpu_work_wall if status == "ok" else max(0.0, time.perf_counter() - run_started)),
            "device": device_name,
            "code_sha256": code_hash, "inputs_sha256": inputs_hash, "status": status,
        }
        if failure:
            ledger["error"] = failure
        append_jsonl(REMOTE_LEDGER, ledger)
        append_jsonl(PENDING_LEDGER, ledger)
        if status == "ok":
            run = {
                "agent": "S4_ADAPT", "utc": ledger["utc"], "status": status,
                "n_series_expected": len(selected_rows), "n_series_written": len(out_rows),
                "n_forward": int(forward_counter[0]), "planned_forward": planned,
                "alpha": ALPHA, "seed_scores": [0, 1, 2], "seed_mean_rule": "pointwise score average in analysis",
                "device": device_name, "memory_fraction": 0.05,
                "host_available_gb_at_start": available,
                "inputs": inputs_payload, "inputs_sha256": inputs_hash,
                "code_sha256": code_hash, "harness_sha256": harness_hash,
                "package_versions": package_versions(), "forward_cap": args.max_forwards,
                "max_rss_gb": max_rss_gb(), "gpu_work_wall_seconds": gpu_work_wall,
                "results": out_rows,
            }
            (OUT / "out/run_manifest.json").parent.mkdir(parents=True, exist_ok=True)
            (OUT / "out/run_manifest.json").write_text(json.dumps(run, indent=2, sort_keys=True) + "\n")
            print(json.dumps({"done": True, "n_series": len(out_rows),
                              "n_forward": forward_counter[0], "status": status}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
