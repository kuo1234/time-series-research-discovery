#!/usr/bin/env python3
"""DEV-A-only ViT4TS anchor runner using shared Stage 4 scoring primitives.

This keeps the pinned M0 and OEWK-k3 arms, avoids exploratory geometry arms,
and writes all artifacts to the agent-owned S4_BLINDT tree.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

W, STEP = 240, 60
SEED = 202712060001
EXPECTED = "0be0fc5"
WEIGHTS_SHA256 = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def versions() -> dict[str, str]:
    result = {}
    for name in ("torch", "open_clip_torch", "numpy", "scipy", "pandas", "matplotlib", "Pillow"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "not-installed"
    return result


def load_record(data_dir: Path, sid: str) -> dict:
    path = data_dir / (hashlib.sha256(sid.encode()).hexdigest()[:24] + ".npz")
    if not path.exists():
        path = data_dir / hashlib.sha256(sid.encode()).hexdigest()[:24] / "series.npz"
    with np.load(path, allow_pickle=False) as z:
        # Deliberately do not read labels: selection and scoring are label-free.
        return {key: z[key] for key in ("id", "x", "sha256", "meta_json")}


def align_score(mu, score, T: int, n_views: int) -> np.ndarray:
    # Keep the pinned 0be0fc5 / historical E-EXPAND interpolation contract.
    return __import__("s4_vit4ts").align_upstream(mu, score, T, n_views)


def main() -> None:
    ap = argparse.ArgumentParser()
    home = Path.home()
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, default=home / "core2612/S4_BENCH/data/series")
    ap.add_argument("--upstream-src", type=Path,
                    default=home / "core2612/S4_BLINDT/code/upstream/src")
    ap.add_argument("--weights", type=Path, default=home / ".claude-science-scratch/weights/"
                    "vit_b_16_plus_240-laion400m_e31-8fb26589.pt")
    ap.add_argument("--out-dir", type=Path, default=home / "core2612/S4_BLINDT/out/vit4ts")
    ap.add_argument("--scratch-dir", type=Path, default=home / "core2612/S4_BLINDT/tmp/vit4ts")
    ap.add_argument("--remote-ledger", type=Path,
                    default=home / "core2612/S4_LEDGER/stage4_ledger.jsonl")
    ap.add_argument("--pending-ledger", type=Path,
                    default=home / "core2612/S4_BLINDT/out/ledger_local_pending.jsonl")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--exact-max-windows", type=int, default=768)
    ap.add_argument("--sample-refs", type=int, default=128)
    ap.add_argument("--max-forwards", type=int, default=40_000)
    args = ap.parse_args()
    if not 1 <= args.batch_size <= 128:
        raise ValueError("batch-size must be in [1,128]")

    # Remote script is colocated with the original helper module.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    import open_clip
    import s4_vit4ts as shared

    code_sha = sha256_file(Path(__file__).resolve())
    selection_sha = sha256_file(args.selection)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_per_process_memory_fraction(0.05)
    free_bytes = torch.cuda.mem_get_info()[0]
    if free_bytes < 10 * (1 << 30):
        error = f"GPU free memory is {free_bytes / (1 << 30):.2f} GiB, below 10 GiB"
        preflight = {
            "agent": "S4_BLINDT",
            "utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "DEV-A ViT4TS anchor preflight stopped before encoding",
            "n_forward": 0,
            "gpu_seconds": 0.0,
            "device": torch.cuda.get_device_name(0),
            "code_sha256": code_sha,
            "inputs_sha256": selection_sha,
            "status": "failed",
            "error": error,
        }
        append_jsonl(args.remote_ledger, preflight)
        append_jsonl(args.pending_ledger, preflight)
        raise RuntimeError(error)
    torch.manual_seed(SEED)
    np.random.seed(SEED % (2**32))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    args.upstream_src = args.upstream_src.expanduser().resolve()
    args.scratch_dir = args.scratch_dir.expanduser().resolve()
    mu, ClipAD, preprocess, draw_image, upstream_head = shared.load_source(
        args.upstream_src, EXPECTED
    )
    if not args.weights.exists() or sha256_file(args.weights) != WEIGHTS_SHA256:
        raise RuntimeError("pinned public CLIP checkpoint is missing or has wrong SHA-256")
    original_create = open_clip.create_model_and_transforms

    def create_pinned(model_name, *pos, **kw):
        # The pinned upstream CLIP_AD constructor hard-codes pretrained="openai".
        # Override that default too, otherwise it may fetch a different checkpoint.
        if model_name == "ViT-B-16-plus-240":
            kw["pretrained"] = str(args.weights)
            # VLM4TS passes only {"output_tokens": True}; current open_clip
            # treats that as a full replacement rather than a partial override.
            # Merge the registered 896-wide architecture first to preserve the
            # checkpoint's exact ViT-B-16-plus-240 dimensions.
            model_cfg = open_clip.get_model_config(model_name)
            vision_cfg = dict(model_cfg["vision_cfg"])
            vision_cfg.update(kw.get("vision_cfg", {}))
            kw["vision_cfg"] = vision_cfg
        return original_create(model_name, *pos, **kw)

    open_clip.create_model_and_transforms = create_pinned
    model = ClipAD(
        model_name="ViT-B-16-plus-240",
        device=torch.device("cuda"),
        image_size=(240, 240),
    )
    if int(model.model.visual.conv1.weight.shape[0]) != 896:
        raise RuntimeError("loaded CLIP visual width is not the pinned 896 dimensions")
    model.eval()

    selection = pd.read_csv(args.selection)
    if "split" in selection and not selection["split"].eq("DEV-A").all():
        raise RuntimeError("refusing any row outside DEV-A")
    planned = int(selection["views"].sum())
    prior = 0
    if args.remote_ledger.exists():
        with args.remote_ledger.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("agent") == "S4_BLINDT" and row.get("status") in ("ok", "failed"):
                    prior += int(row.get("n_forward", 0))
    if prior + planned > args.max_forwards:
        raise RuntimeError(
            f"forward cap exceeded: prior={prior}, planned={planned}, cap={args.max_forwards}"
        )

    weight_sha = sha256_file(args.weights)
    package_versions = versions()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps({
        "agent": "S4_BLINDT", "groups": int(selection["group_id"].nunique()),
        "series": len(selection), "planned_forwards": planned, "prior_forwards": prior,
        "device": torch.cuda.get_device_name(0), "memory_fraction": 0.05,
        "batch_size": args.batch_size, "upstream_commit": upstream_head,
        "weights_sha256": weight_sha, "package_versions": package_versions,
    }, sort_keys=True), flush=True)

    for i, row in enumerate(selection.itertuples(index=False), start=1):
        sid = str(row.id)
        target = args.out_dir / hashlib.sha256(sid.encode()).hexdigest()[:24] / "vit4ts.npz"
        if target.exists():
            print(json.dumps({"completed": i, "id": sid, "status": "skipped_existing"}), flush=True)
            continue
        record = load_record(args.data_dir, sid)
        if str(record["id"].item()) != sid:
            raise RuntimeError(f"ID mismatch in input record: {sid}")
        x = np.asarray(record["x"], dtype=np.float64)
        n_views = max(0, (len(x) - W) // STEP + 1)
        if n_views != int(row.views):
            raise RuntimeError(f"view-count mismatch for {sid}: {n_views} != {row.views}")
        gpu_start = None
        status = "ok"
        error = None
        try:
            with tempfile.TemporaryDirectory(prefix="blindt-", dir=args.scratch_dir) as tmp:
                scratch = Path(tmp)
                z, images = shared.render_views(x, preprocess, draw_image, 2.0, scratch / "render")
                gpu_start = time.perf_counter()
                tokens, masks = shared.encode(
                    model, images, args.batch_size, token_dir=scratch / "tokens"
                )
                starts = np.arange(0, len(z) - W + 1, STEP, dtype=np.int64)
                m0 = shared.score_m0(mu, tokens, masks, Path(sid).name, args.batch_size)
                if n_views <= args.exact_max_windows:
                    refs = np.arange(n_views, dtype=np.int64)
                    memory_policy = "exact_all_refs"
                else:
                    refs = np.unique(np.linspace(
                        0, n_views - 1, min(args.sample_refs, n_views), dtype=np.int64
                    ))
                    memory_policy = f"uniform_{len(refs)}_refs"
                grids, vectors = shared.score_memory_arm(
                    tokens, masks, starts, len(x), 3, refs,
                    args.batch_size, 32, device="cuda",
                )

                arrays = {}
                view_scores = {
                    "ORIG": m0["score_views"]["ORIG"],
                    "FIXED": m0["score_views"]["FIXED"],
                    "PONLY": m0["score_views"]["PONLY"],
                    "AP_k3_ovl": vectors["LMP"],
                    "AP_k3_ovl_PONLY": vectors["PONLY"],
                }
                for arm, values in view_scores.items():
                    arrays[f"view_{arm}"] = np.asarray(values, dtype=np.float16)
                    arrays[f"score_{arm}"] = align_score(
                        mu, shared.stitch_vectors(values, starts, len(x)), len(x), n_views
                    ).astype(np.float32)
                for arm, by_layer in m0["grid"].items():
                    for layer, value in by_layer.items():
                        arrays[f"grid_{arm}_{layer}"] = value.astype(np.float16)
                for layer, value in grids.items():
                    arrays[f"grid_AP_k3_ovl_{layer}"] = value.cpu().numpy().astype(np.float16)
                meta = {
                    "id": sid, "dataset": str(row.dataset), "group_id": str(row.group_id),
                    "group_family": str(row.group_family), "raw_sha256": str(record["sha256"].item()),
                    "upstream_commit": upstream_head, "weights_sha256": weight_sha,
                    "code_sha256": code_sha, "package_versions": package_versions,
                    "window": W, "stride": STEP, "n_views": n_views,
                    "view_starts": starts.tolist(), "memory_policy": memory_policy,
                    "reference_ids": refs.tolist(), "OEWK_k": 3,
                    "overlap_exclusion": "abs(start_i-start_j) >= 240",
                    "forward_count": n_views, "arms": ["ORIG", "FIXED", "PONLY", "AP_k3_ovl"],
                    "normalization": "upstream full-series detrend+minmax; line render",
                    "tail": "historical E-EXPAND interpolation+slope extrapolation",
                }
                arrays["meta_json"] = np.asarray(json.dumps(meta, sort_keys=True))
                target.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(target, **arrays)
            torch.cuda.synchronize()
            gpu_seconds = time.perf_counter() - gpu_start
            output_sha = sha256_file(target)
        except Exception as exc:
            status = "failed"
            error = repr(exc)
            gpu_seconds = time.perf_counter() - gpu_start if gpu_start is not None else 0.0
            output_sha = ""
        ledger = {
            "agent": "S4_BLINDT", "utc": datetime.now(timezone.utc).isoformat(),
            "purpose": f"DEV-A ViT4TS M0/OEWK anchor: {sid}",
            "n_forward": n_views, "gpu_seconds": gpu_seconds,
            "device": torch.cuda.get_device_name(0), "code_sha256": code_sha,
            "inputs_sha256": str(record["sha256"].item()), "status": status,
            "output_sha256": output_sha, "error": error,
        }
        append_jsonl(args.remote_ledger, ledger)
        append_jsonl(args.pending_ledger, ledger)
        print(json.dumps({
            "completed": i, "total": len(selection), "id": sid, "status": status,
            "n_forward": n_views, "gpu_seconds": gpu_seconds,
            "output_sha256": output_sha, "error": error,
        }, sort_keys=True), flush=True)
        if status == "failed":
            raise RuntimeError(f"failed without retry: {error}")


if __name__ == "__main__":
    main()
