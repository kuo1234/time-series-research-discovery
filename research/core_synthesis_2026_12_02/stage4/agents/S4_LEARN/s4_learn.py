#!/usr/bin/env python3
"""S4_LEARN: label-free DEV-A view-invariant projection pilot and frozen DEV-B evaluation.

Run on the remote Stage 4 GPU host:
  python3 s4_learn.py encode-train
  python3 s4_learn.py evaluate

The training loader requests only the TSB-AD-U `Data` CSV column.  Evaluation
is a separate command and refuses to read DEV-B labels until the checkpoint
hash has been verified.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import detrend
from sklearn.metrics import average_precision_score

HOME = Path.home()
ROOT = HOME / "core2612/S4_LEARN"
ZIP_PATH = HOME / "vlm4ts_phase_r/e_expand/dl/TSB-AD-U.zip"
UPSTREAM_SRC = HOME / "core2612/S4_BENCH/code/upstream/src"
HARNESS = HOME / "core2612/S4_BENCH/code/harness"
WEIGHTS = HOME / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
DEV_MANIFEST = ROOT / "dev_split_v1.csv"
DEV_B_LIST = ROOT / "e13_list.csv"
CHECKPOINT = ROOT / "learned_linear.pt"
TOKEN_ROOT = ROOT / "tokens"
SCRATCH_ROOT = ROOT / "tmp"
SCORES_ROOT = ROOT / "scores"
REMOTE_LEDGER = HOME / "core2612/S4_LEDGER/stage4_ledger.jsonl"
PENDING_LEDGER = ROOT / "ledger_local_pending.jsonl"

WINDOW, STRIDE, SIDE, DIM = 240, 60, 15, 896
PROJ_DIM = 256
LAMBDA = 0.1
R_MAX, K = 400, 3
SEED = 202712060601
TEMPERATURE = 0.1
EPOCHS = 15
PAIRS_PER_EPOCH = 393_216
BATCH_PAIRS = 512
MAX_TRAIN_GPU_SECONDS = 9_000.0  # stop early with margin below the 3-hour task budget
EXPECTED_UPSTREAM = "0be0fc5"
EXPECTED_WEIGHTS_SHA = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_array(values: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    return hashlib.sha256(a.view(np.uint8)).hexdigest()


def sha256_json(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def package_versions() -> dict[str, str]:
    result = {}
    for package in ("torch", "open_clip_torch", "numpy", "scipy", "pandas", "scikit-learn", "matplotlib", "Pillow"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "not-installed"
    return result


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def check_gpu_gate(torch) -> dict:
    free = subprocess.check_output(["free", "-g"], text=True)
    available = None
    for line in free.splitlines():
        fields = line.split()
        if fields and fields[0] == "Mem:" and len(fields) >= 7:
            available = int(fields[6])
            break
    if available is None or available < 20:
        raise RuntimeError(f"GPU start blocked: free -g available={available}, required >=20 GiB")
    processes = subprocess.run(["ps", "-eo", "args"], text=True, capture_output=True, check=True).stdout
    vllm_lines = [line for line in processes.splitlines()
                  if "vllm serve" in line and "ps -eo" not in line]
    if vllm_lines:
        raise RuntimeError("GPU start blocked: vLLM is running; follow the legacy Stage 4 GPU rules")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    # 2026-12-06 evening rule: this agent holds shared gpu_slot5.lock.
    torch.cuda.set_per_process_memory_fraction(0.08)
    torch.manual_seed(SEED)
    np.random.seed(SEED % (2**32))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(6)
    return {
        "available_gib": available,
        "device": torch.cuda.get_device_name(0),
        "fraction": 0.08,
        "cuda_free_gib": round(torch.cuda.mem_get_info()[0] / (1 << 30), 3),
    }


def ledger(agent: str, purpose: str, n_forward: int, gpu_seconds: float,
           inputs_sha: str, outputs_sha: str, status: str, **extra) -> dict:
    row = {
        "agent": "S4_LEARN",
        "utc": datetime.now(timezone.utc).isoformat(),
        "purpose": purpose,
        "n_forward": int(n_forward),
        "gpu_seconds": round(float(gpu_seconds), 3),
        "device": agent,
        "code_sha256": sha256_file(Path(__file__).resolve()),
        "inputs_sha256": inputs_sha,
        "outputs_sha256": outputs_sha,
        "status": status,
        **extra,
    }
    append_jsonl(REMOTE_LEDGER, row)
    append_jsonl(PENDING_LEDGER, row)
    return row


def zip_members(zf: zipfile.ZipFile) -> dict[str, str]:
    return {Path(name).name: name for name in zf.namelist() if name.lower().endswith(".csv")}


def resolve_zip_member(members: dict[str, str], name: str) -> str:
    """Resolve a manifest id whether it is stored with or without `.csv`."""
    basename = Path(str(name)).name
    candidates = [basename]
    if Path(basename).suffix.lower() != ".csv":
        candidates.append(f"{basename}.csv")
    for candidate in candidates:
        if candidate in members:
            return members[candidate]
    raise KeyError(f"missing TSB-AD-U member {name}")


def read_values(zf: zipfile.ZipFile, members: dict[str, str], name: str) -> np.ndarray:
    """Label-free training read: pandas parses and returns only the `Data` column."""
    member = resolve_zip_member(members, name)
    frame = pd.read_csv(io.BytesIO(zf.read(member)), usecols=["Data"])
    return frame["Data"].to_numpy(dtype=np.float64)


def read_values_and_labels(zf: zipfile.ZipFile, members: dict[str, str], name: str) -> tuple[np.ndarray, np.ndarray]:
    member = resolve_zip_member(members, name)
    frame = pd.read_csv(io.BytesIO(zf.read(member)), usecols=["Data", "Label"])
    x = frame["Data"].to_numpy(dtype=np.float64)
    y = frame["Label"].to_numpy(dtype=np.int64)
    return x, y


def own(x: np.ndarray) -> np.ndarray:
    """Match the S4_MAIN lab's full-series detrend + min-max normalization."""
    x = np.asarray(x, dtype=np.float64)
    y = detrend(x)
    lo, hi = float(y.min()), float(y.max())
    if hi - lo <= 1e-9 * (float(np.abs(x).max()) + 1e-300):
        return np.zeros_like(y)
    return (y - lo) / (hi - lo)


def starts_of(length: int) -> np.ndarray:
    starts = list(range(0, max(int(length) - WINDOW, 0) + 1, STRIDE))
    if not starts:
        return np.empty(0, dtype=np.int64)
    if starts[-1] + WINDOW < length:
        starts.append(int(length) - WINDOW)
    return np.asarray(starts, dtype=np.int64)


def load_renderer_and_model(torch):
    if sha256_file(WEIGHTS) != EXPECTED_WEIGHTS_SHA:
        raise RuntimeError("ViT-B-16-plus-240 weight SHA-256 mismatch")
    sys.path.insert(0, str(HARNESS))
    import s4_vit4ts as vit
    import open_clip

    mu, ClipAD, preprocess, draw_image, head = vit.load_source(UPSTREAM_SRC, EXPECTED_UPSTREAM)
    original_factory = open_clip.create_model_and_transforms

    def pinned_factory(model_name, *args, **kwargs):
        if model_name == "ViT-B-16-plus-240" and kwargs.get("pretrained") == "laion400m_e31":
            kwargs["pretrained"] = str(WEIGHTS)
        return original_factory(model_name, *args, **kwargs)

    open_clip.create_model_and_transforms = pinned_factory
    model = ClipAD(model_name="ViT-B-16-plus-240", device=torch.device("cuda"), image_size=(240, 240))
    model.eval()
    return vit, model, preprocess, draw_image, head


def render_lab_views(x: np.ndarray, draw_image, scratch: Path) -> tuple[np.ndarray, np.ndarray]:
    """Upstream image renderer + E13/lab starts (including the final end-aligned view)."""
    z = own(x)
    starts = starts_of(len(z))
    scratch.mkdir(parents=True, exist_ok=True)
    shape = (len(starts), 3, WINDOW, WINDOW)
    if len(starts) > 512:
        views = np.lib.format.open_memmap(scratch / "render_float32.npy", mode="w+", dtype=np.float32, shape=shape)
    else:
        views = np.empty(shape, dtype=np.float32)
    plot_params = ("-", 1, "*", 0.1, "black", (0, 1))
    for i, s in enumerate(starts):
        image, _ = draw_image(
            series_id="s4_learn", save_path=".", time_series=z[s:s + WINDOW],
            # lab.draw(vals) plots each view with local x=0..239 (the global
            # offset has no temporal meaning to the renderer).
            time_points=np.arange(WINDOW, dtype=np.float64),
            override=True, save_image=False, image_size=(WINDOW, WINDOW), dpi=100,
            plot_params=plot_params, transform_type="line",
        )
        if image.shape != (3, WINDOW, WINDOW):
            raise RuntimeError(f"unexpected upstream renderer shape {image.shape}")
        views[i] = np.asarray(image, dtype=np.float32)
    if isinstance(views, np.memmap):
        views.flush()
    return starts, views


def remove_render_scratch(scratch: Path) -> None:
    render_file = scratch / "render_float32.npy"
    if render_file.exists():
        render_file.unlink()
    if scratch.exists():
        scratch.rmdir()


def encode_patch_tokens(model, views: np.ndarray, out_path: Path, torch,
                        batch_size: int = 32) -> float:
    """One frozen CLIP vision-tower forward per rendered view, storing raw layer-12 P tokens."""
    n = len(views)
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(n, SIDE * SIDE, DIM))
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            batch_np = np.ascontiguousarray(np.asarray(views[i:i + batch_size], dtype=np.float32))
            batch = torch.from_numpy(batch_np).to("cuda", dtype=torch.float32)
            encoded = model.model.encode_image(batch)
            if not isinstance(encoded, (tuple, list)) or len(encoded) < 2:
                raise RuntimeError("pinned open_clip did not return the layer-12 patch-token tuple")
            patch = encoded[1]
            if tuple(patch.shape[1:]) != (SIDE * SIDE, DIM):
                raise RuntimeError(f"unexpected patch token shape {tuple(patch.shape)}")
            out[i:i + len(batch)] = patch.detach().float().cpu().numpy().astype(np.float16)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    out.flush()
    del out
    return elapsed


def center_token_file(path: Path, block: int = 8) -> None:
    tokens = np.load(path, mmap_mode="r+")
    n = tokens.shape[0]
    sums = np.zeros((SIDE * SIDE, DIM), dtype=np.float64)
    for i in range(0, n, block):
        sums += np.asarray(tokens[i:i + block], dtype=np.float32).sum(axis=0, dtype=np.float64)
    mean = sums / max(n, 1)
    for i in range(0, n, block):
        j = min(n, i + block)
        tokens[i:j] = (np.asarray(tokens[i:j], dtype=np.float32) - mean[None]).astype(np.float16)
    tokens.flush()
    del tokens


def candidate_starts(starts: np.ndarray, j: int) -> np.ndarray:
    n = len(starts)
    if n <= j:
        return np.empty(0, dtype=np.int64)
    ids = np.arange(n - j, dtype=np.int64)
    return ids[(starts[ids + j] - starts[ids]) == STRIDE * j]


def encode_training_data(torch, gpu_info: dict) -> dict:
    ROOT.mkdir(parents=True, exist_ok=True)
    TOKEN_ROOT.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(DEV_MANIFEST)
    train = train[(train["dataset"] == "TSB-AD-U") & (train["split"] == "DEV-A")].copy()
    if train.empty:
        raise RuntimeError("DEV-A TSB-AD-U training manifest is empty")
    archive = zipfile.ZipFile(ZIP_PATH)
    members = zip_members(archive)
    eligible = []
    train_data_hashes = []
    for row in train.itertuples(index=False):
        x = read_values(archive, members, row.series_id)
        if len(x) > 40_000 or len(x) < WINDOW or not np.isfinite(x).all() or np.ptp(x) <= 0:
            continue
        starts = starts_of(len(x))
        if not any(len(candidate_starts(starts, j)) for j in (1, 2, 3)):
            continue
        x_sha = sha256_array(x)
        train_data_hashes.append((row.series_id, x_sha))
        eligible.append((row, x, starts, x_sha))
    planned = sum(len(starts) for _, _, starts, _ in eligible)
    if planned > 200_000:
        raise RuntimeError(f"encode budget exceeded: planned={planned} > 200000")
    inputs_sha = sha256_json(sorted(train_data_hashes))
    meta_path = ROOT / "train_tokens_manifest.jsonl"

    vit, model, _preprocess, draw_image, upstream_head = load_renderer_and_model(torch)
    encode_gpu_seconds = 0.0
    token_rows = []
    for idx, (row, x, starts, x_sha) in enumerate(eligible, start=1):
        token_path = TOKEN_ROOT / "train" / f"{Path(row.series_id).stem}.npy"
        token_path.parent.mkdir(parents=True, exist_ok=True)
        scratch = SCRATCH_ROOT / "train" / Path(row.series_id).stem
        starts_rendered, views = render_lab_views(x, draw_image, scratch)
        if not np.array_equal(starts, starts_rendered):
            raise RuntimeError(f"window start mismatch for {row.series_id}")
        encode_gpu_seconds += encode_patch_tokens(model, views, token_path, torch, batch_size=32)
        del views
        remove_render_scratch(scratch)
        center_token_file(token_path)
        token_sha = sha256_file(token_path)
        token_rows.append({
            "series_id": row.series_id, "group_id": row.group_id, "group_family": row.group_family,
            "T": len(x), "n_windows": len(starts), "data_sha256": x_sha,
            "centered_token_path": str(token_path), "centered_token_sha256": token_sha,
            "eligible_overlap_offsets": [j for j in (1, 2, 3) if len(candidate_starts(starts, j))],
        })
        if idx % 40 == 0 or idx == len(eligible):
            print(json.dumps({"stage": "encode_train", "done": idx, "total": len(eligible),
                              "forwards": sum(q["n_windows"] for q in token_rows)}, sort_keys=True), flush=True)
    del model
    torch.cuda.empty_cache()
    with meta_path.open("w", encoding="utf-8") as f:
        for item in token_rows:
            f.write(json.dumps(item, sort_keys=True) + "\n")
    output_sha = sha256_file(meta_path)
    ledger(gpu_info["device"], "DEV-A-label-free-token-encode-layer12-P", planned,
           encode_gpu_seconds, inputs_sha, output_sha, "ok",
           n_series=len(token_rows), sequence_windows=planned, layer=12, batch_size=32,
           render={"window": 240, "stride": 60, "marker": 0.1, "own": "full-sequence detrend + minmax"},
           upstream_commit=upstream_head)
    return {"token_rows": token_rows, "planned_forwards": planned, "inputs_sha": inputs_sha,
            "token_manifest_sha": output_sha, "encode_gpu_seconds": encode_gpu_seconds,
            "upstream_commit": upstream_head, "token_manifest": str(meta_path)}


def load_train_token_records() -> list[dict]:
    path = ROOT / "train_tokens_manifest.jsonl"
    if not path.exists():
        raise FileNotFoundError("missing DEV-A centered tokens; run encode-train first")
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in records:
        if sha256_file(Path(row["centered_token_path"])) != row["centered_token_sha256"]:
            raise RuntimeError(f"centered token hash mismatch: {row['series_id']}")
    return records


def train_projection(torch, gpu_info: dict, token_info: dict) -> dict:
    import torch.nn as nn
    import torch.nn.functional as F
    import gc

    rng = np.random.default_rng(SEED)
    records = load_train_token_records()
    n_train_sequences = len(records)
    n_train_windows = int(sum(int(r["n_windows"]) for r in records))
    pair_records = []
    for row in records:
        mmap = np.load(row["centered_token_path"], mmap_mode="r")
        starts = starts_of(int(row["T"]))
        pairs = {j: candidate_starts(starts, j) for j in (1, 2, 3)}
        active = [j for j, ids in pairs.items() if len(ids)]
        if active:
            pair_records.append({"row": row, "tokens": mmap, "pairs": pairs, "active": active})
    if not pair_records:
        raise RuntimeError("no DEV-A sequence has a valid overlapping-view positive pair")
    n_sequences_with_pairs = len(pair_records)

    def sample_pairs(batch_size: int) -> tuple[np.ndarray, np.ndarray]:
        left = np.empty((batch_size, DIM), dtype=np.float16)
        right = np.empty((batch_size, DIM), dtype=np.float16)
        seq_ids = rng.integers(0, len(pair_records), size=batch_size)
        for seq_id in np.unique(seq_ids):
            rows = np.flatnonzero(seq_ids == seq_id)
            rec = pair_records[int(seq_id)]
            j_choices = rec["active"]
            js = rng.choice(j_choices, size=len(rows))
            for j in j_choices:
                slots = rows[js == j]
                if not len(slots):
                    continue
                win_ids = rng.choice(rec["pairs"][j], size=len(slots), replace=True)
                patch_row = rng.integers(0, SIDE, size=len(slots))
                # c + 3.75*j must stay within the previous window's 15 columns.
                max_col = int(math.floor((SIDE - 1) - 3.75 * j))
                col = rng.integers(0, max_col + 1, size=len(slots))
                offset = col.astype(np.float64) + 3.75 * j
                lo = np.floor(offset).astype(np.int64)
                hi = np.minimum(lo + 1, SIDE - 1)
                frac = (offset - lo).astype(np.float32)
                token_indices = patch_row * SIDE + col
                lo_indices = patch_row * SIDE + lo
                hi_indices = patch_row * SIDE + hi
                tok = rec["tokens"]
                left[slots] = np.asarray(tok[win_ids + j, token_indices], dtype=np.float32).astype(np.float16)
                a = np.asarray(tok[win_ids, lo_indices], dtype=np.float32)
                b = np.asarray(tok[win_ids, hi_indices], dtype=np.float32)
                right[slots] = (a * (1.0 - frac[:, None]) + b * frac[:, None]).astype(np.float16)
        return left, right

    # Sample one fixed, uniformly sequence-balanced pair pool, then reshuffle it
    # each epoch. Keeping this cache fp16 bounds process RAM and avoids repeated
    # random page faults in the multi-GB token memmaps.
    pair_root = ROOT / "training_pairs"
    pair_root.mkdir(parents=True, exist_ok=True)
    left_path, right_path = pair_root / "left.npy", pair_root / "right.npy"
    left_cache = np.lib.format.open_memmap(
        left_path, mode="w+", dtype=np.float16, shape=(PAIRS_PER_EPOCH, DIM)
    )
    right_cache = np.lib.format.open_memmap(
        right_path, mode="w+", dtype=np.float16, shape=(PAIRS_PER_EPOCH, DIM)
    )
    for i in range(0, PAIRS_PER_EPOCH, 4096):
        j = min(PAIRS_PER_EPOCH, i + 4096)
        left_cache[i:j], right_cache[i:j] = sample_pairs(j - i)
    left_cache.flush()
    right_cache.flush()
    pair_cache_sha = sha256_json({
        "left": sha256_file(left_path), "right": sha256_file(right_path),
        "sample_pool_pairs": PAIRS_PER_EPOCH, "seed": SEED,
    })
    del left_cache, right_cache
    for rec in pair_records:
        mmap = rec["tokens"]
        try:
            mmap._mmap.close()
        except (AttributeError, BufferError):
            pass
    del pair_records, records
    gc.collect()
    left_cache = np.load(left_path, mmap_mode="r")
    right_cache = np.load(right_path, mmap_mode="r")

    projection = nn.Linear(DIM, PROJ_DIM, bias=False).to("cuda")
    nn.init.normal_(projection.weight, mean=0.0, std=1.0 / math.sqrt(DIM))
    optimizer = torch.optim.AdamW(projection.parameters(), lr=1e-3, weight_decay=1e-4)
    targets = torch.arange(BATCH_PAIRS, device="cuda", dtype=torch.long)

    epochs_log = []
    train_gpu_seconds = 0.0
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    train_wall_start = time.perf_counter()
    start_event.record()
    n_steps_epoch = PAIRS_PER_EPOCH // BATCH_PAIRS
    for epoch in range(1, EPOCHS + 1):
        projection.train()
        losses = []
        order = rng.permutation(PAIRS_PER_EPOCH)
        for step in range(n_steps_epoch):
            sample_ids = order[step * BATCH_PAIRS:(step + 1) * BATCH_PAIRS]
            xa_np = np.asarray(left_cache[sample_ids], dtype=np.float32)
            xb_np = np.asarray(right_cache[sample_ids], dtype=np.float32)
            xa = torch.from_numpy(xa_np).to("cuda", non_blocking=False)
            xb = torch.from_numpy(xb_np).to("cuda", non_blocking=False)
            za = F.normalize(projection(xa), dim=-1)
            zb = F.normalize(projection(xb), dim=-1)
            logits = (za @ zb.T) / TEMPERATURE
            loss = 0.5 * (F.cross_entropy(logits, targets) +
                          F.cross_entropy(logits.T, targets))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))
        torch.cuda.synchronize()
        epoch_wall = time.perf_counter() - train_wall_start
        end_event.record()
        torch.cuda.synchronize()
        train_gpu_seconds = start_event.elapsed_time(end_event) / 1000.0
        row = {
            "epoch": epoch, "mean_info_nce": float(np.mean(losses)),
            "pairs_seen": int(n_steps_epoch * BATCH_PAIRS), "steps": n_steps_epoch,
            "elapsed_cuda_seconds": round(train_gpu_seconds, 3),
            "elapsed_wall_seconds": round(epoch_wall, 3),
        }
        epochs_log.append(row)
        print(json.dumps({"stage": "train", **row}, sort_keys=True), flush=True)
        if train_gpu_seconds >= MAX_TRAIN_GPU_SECONDS:
            print("training budget reached; stopping at completed epoch", flush=True)
            break
    train_wall_seconds = time.perf_counter() - train_wall_start
    if train_gpu_seconds > 10_800:
        raise RuntimeError(f"training exceeded the 3-GPU-hour cap: {train_gpu_seconds:.1f}s")

    projection.eval()
    checkpoint_payload = {
        "state_dict": {key: value.detach().cpu() for key, value in projection.state_dict().items()},
        "metadata": {
            "agent": "S4_LEARN", "contract": "cross-series unlabeled self-supervision; DEV-A only",
            "architecture": "linear 896->256, bias=False", "loss": "symmetric in-batch InfoNCE",
            "temperature": TEMPERATURE, "optimizer": "AdamW(lr=1e-3, weight_decay=1e-4)",
            "seed": SEED, "epochs_completed": len(epochs_log), "pairs_per_epoch": PAIRS_PER_EPOCH,
            "batch_pairs": BATCH_PAIRS, "pairs_per_batch_sequence_sampling": "uniform over eligible sequences",
            "positive_offsets": [1, 2, 3], "window_stride": STRIDE, "patch_column_shift": 3.75,
            "position_centering": "per sequence, per one of 225 patch positions; before projection",
            "train_sequences": n_train_sequences,
            "train_sequences_with_pairs": n_sequences_with_pairs,
            "train_windows": n_train_windows,
            "train_token_manifest_sha256": token_info["token_manifest_sha"],
            "train_data_sha256": token_info["inputs_sha"],
            "sampled_pair_pool_sha256": pair_cache_sha,
            "lambda_for_eval_pw": LAMBDA, "torch_version": torch.__version__,
        },
    }
    torch.save(checkpoint_payload, CHECKPOINT)
    checkpoint_sha = sha256_file(CHECKPOINT)
    (ROOT / "learned_linear.sha256").write_text(f"{checkpoint_sha}  {CHECKPOINT.name}\n")
    (ROOT / "training_epochs.json").write_text(json.dumps(epochs_log, indent=2))
    summary = {
        "checkpoint": str(CHECKPOINT), "checkpoint_sha256": checkpoint_sha,
        "epochs_completed": len(epochs_log), "train_gpu_seconds": round(train_gpu_seconds, 3),
        "train_wall_seconds": round(train_wall_seconds, 3), "pairs_per_epoch": PAIRS_PER_EPOCH,
        "batch_pairs": BATCH_PAIRS, "train_sequences": n_train_sequences,
        "train_sequences_with_pairs": n_sequences_with_pairs,
        "train_windows": n_train_windows,
        "train_token_manifest_sha256": token_info["token_manifest_sha"],
        "train_data_sha256": token_info["inputs_sha"],
        "sampled_pair_pool_sha256": pair_cache_sha,
        "gpu": gpu_info, "seed": SEED, "versions": package_versions(),
    }
    (ROOT / "training_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    out_sha = sha256_json({"checkpoint": checkpoint_sha, "epochs": epochs_log})
    ledger(gpu_info["device"], "DEV-A-label-free-InfoNCE-projection-training", 0,
           train_gpu_seconds, token_info["token_manifest_sha"], out_sha, "ok",
           epochs=len(epochs_log), train_sequences=n_train_sequences, train_windows=summary["train_windows"],
           pairs_per_epoch=PAIRS_PER_EPOCH, train_wall_seconds=round(train_wall_seconds, 3), seed=SEED)
    return summary


def run_encode_train() -> None:
    import torch

    gpu_info = check_gpu_gate(torch)
    print(json.dumps({"stage": "gpu_gate", **gpu_info}, sort_keys=True), flush=True)
    try:
        token_info = encode_training_data(torch, gpu_info)
        summary = train_projection(torch, gpu_info, token_info)
        print(json.dumps({"stage": "complete", **summary}, sort_keys=True), flush=True)
    except Exception as exc:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        ledger(gpu_info["device"], "DEV-A-encode-train-failed", 0, 0.0,
               "", "", "failed", error=repr(exc))
        raise


def run_smoke() -> None:
    import torch

    gpu_info = check_gpu_gate(torch)
    train = pd.read_csv(DEV_MANIFEST)
    train = train[(train["dataset"] == "TSB-AD-U") & (train["split"] == "DEV-A")]
    archive = zipfile.ZipFile(ZIP_PATH)
    members = zip_members(archive)
    row = train.iloc[0]
    x = read_values(archive, members, row.series_id)
    z = own(x)
    # Reuse the exact pinned renderer and model construction used by full runs.
    _vit, model, _preprocess, draw_image, upstream_head = load_renderer_and_model(torch)
    image, _ = draw_image(
        series_id="s4_learn_smoke", save_path=".", time_series=z[:WINDOW],
        time_points=np.arange(WINDOW, dtype=np.float64), override=True, save_image=False,
        image_size=(WINDOW, WINDOW), dpi=100, plot_params=("-", 1, "*", 0.1, "black", (0, 1)),
        transform_type="line",
    )
    batch = torch.from_numpy(np.ascontiguousarray(image[None], dtype=np.float32)).to("cuda")
    input_sha = sha256_array(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            encoded = model.model.encode_image(batch)
        torch.cuda.synchronize()
        sec = time.perf_counter() - t0
        patch = encoded[1]
        if tuple(patch.shape) != (1, SIDE * SIDE, DIM):
            raise RuntimeError(f"smoke patch token shape mismatch: {tuple(patch.shape)}")
        output_sha = hashlib.sha256(patch.detach().float().cpu().numpy().tobytes()).hexdigest()
        ledger(gpu_info["device"], "label-free-renderer-layer12-token-smoke", 1, sec,
               input_sha, output_sha, "ok", token_shape=list(patch.shape), upstream_commit=upstream_head)
    except Exception as exc:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        ledger(gpu_info["device"], "label-free-renderer-layer12-token-smoke", 1,
               time.perf_counter() - t0, input_sha, "", "failed", error=repr(exc))
        raise
    del model, batch, encoded, patch
    torch.cuda.empty_cache()
    print(json.dumps({"stage": "smoke_complete", "n_forward": 1, "gpu_seconds": sec,
                      "device": gpu_info, "token_shape": [1, SIDE * SIDE, DIM],
                      "upstream_commit": upstream_head}, sort_keys=True), flush=True)


def pw(tokens: np.ndarray, lam: float = LAMBDA) -> np.ndarray:
    """S4_MAIN e8/e3 per-sequence position centering + trace-shrunk ZCA."""
    z = np.asarray(tokens, dtype=np.float64)
    n, npos, dim = z.shape
    centered = (z - z.mean(axis=0, keepdims=True)).reshape(-1, dim)
    mean = centered.mean(axis=0)
    xc = centered - mean
    cov = xc.T @ xc / len(xc)
    cov = (1.0 - lam) * cov + lam * np.trace(cov) / dim * np.eye(dim)
    eigval, eigvec = np.linalg.eigh(cov)
    eigval = np.maximum(eigval, max(1e-12, float(eigval.max()) * 1e-12))
    zca = (eigvec * eigval[None, :] ** -0.5) @ eigvec.T
    return ((xc @ zca).reshape(n, npos, dim)).astype(np.float32)


def knn_cross(tokens: np.ndarray, ref_ids: np.ndarray, exclusion: np.ndarray, torch,
              batch_query: int = 4) -> np.ndarray:
    """OEWK-P cross: min cosine distance per reference view, k=3, exclude overlap."""
    import torch.nn.functional as F

    query = F.normalize(torch.from_numpy(np.asarray(tokens, dtype=np.float32)).to("cuda"), dim=-1)
    ref = F.normalize(torch.from_numpy(np.asarray(tokens[ref_ids], dtype=np.float32)).to("cuda"), dim=-1)
    n, npos, dim = query.shape
    m = ref.shape[0]
    flat = ref.reshape(m * npos, dim)
    ex = torch.from_numpy(np.asarray(exclusion, dtype=bool)).to("cuda")
    chunks = []
    with torch.inference_mode():
        for start in range(0, n, batch_query):
            q = query[start:start + batch_query]
            sim = (q.reshape(-1, dim) @ flat.T).view(q.shape[0], npos, m, npos).amax(dim=3)
            dist = (0.5 * (1.0 - sim)).masked_fill(ex[start:start + batch_query, None, :], float("inf"))
            kk = min(K, m)
            chunks.append(torch.topk(dist, kk, dim=2, largest=False).values[..., -1].cpu())
            del sim, dist
    result = torch.cat(chunks).numpy()
    del query, ref, flat, ex
    torch.cuda.empty_cache()
    return result


def lab_readout(grid: np.ndarray, starts: np.ndarray, total: int, torch) -> np.ndarray:
    """Exact S4_MAIN lab/i96 coarse P-grid readout and overlap averaging."""
    import torch.nn.functional as F

    values = np.nan_to_num(np.asarray(grid, dtype=np.float64).reshape(-1, SIDE, SIDE),
                           nan=0.0, posinf=0.0, neginf=0.0)
    score = torch.from_numpy(values).double()
    rows = F.interpolate(score.unsqueeze(1), size=(WINDOW, SIDE), mode="bilinear",
                         align_corners=False).squeeze(1)
    src_centres = np.arange(SIDE, dtype=np.float64) * 16 + 7.5
    dst_centres = np.arange(WINDOW, dtype=np.float64)
    pos = np.clip(np.interp(dst_centres, src_centres, np.arange(SIDE)), 0, SIDE - 1)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, SIDE - 1)
    w = torch.as_tensor(pos - i0, dtype=rows.dtype, device=rows.device).view(1, 1, -1)
    full = rows[:, :, i0] * (1.0 - w) + rows[:, :, i1] * w
    vectors = torch.topk(full, 60, dim=1).values.mean(dim=1).cpu().numpy()
    output = np.zeros(total, dtype=np.float64)
    count = np.zeros(total, dtype=np.float64)
    for vec, start in zip(vectors, starts):
        output[start:start + WINDOW] += vec
        count[start:start + WINDOW] += 1
    count[count == 0] = 1
    return output / count


def lab_metrics(score: np.ndarray, labels: np.ndarray) -> dict[str, float | int]:
    labels = np.asarray(labels, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    if not np.isfinite(score).all() or labels.sum() == 0:
        return {"AUC_PR": float("nan"), "top1": 0, "VUS_PR": float("nan")}
    auc_pr = float(average_precision_score(labels, score))
    anomaly_idx = np.flatnonzero(labels > 0)
    a, b = int(anomaly_idx.min()), int(anomaly_idx.max())
    max_score_index = int(np.argmax(score))
    top1 = int(a - 100 <= max_score_index <= b + 100)
    scaled = (score - score.min()) / (score.max() - score.min() + 1e-12)
    from tsbad_basic_metrics_v1_5 import basic_metricor
    result = basic_metricor().RangeAUC_volume_opt(
        labels_original=labels, score=scaled, windowSize=100
    )
    return {"AUC_PR": auc_pr, "top1": top1, "VUS_PR": float(result[-1])}


def project_centered(tokens: np.ndarray, weight: np.ndarray, torch,
                     block: int = 16) -> np.ndarray:
    """Per-sequence per-position center first, then apply frozen 896->256 map."""
    centered = np.asarray(tokens, dtype=np.float32) - np.asarray(tokens, dtype=np.float32).mean(
        axis=0, keepdims=True
    )
    out = np.empty((len(tokens), SIDE * SIDE, PROJ_DIM), dtype=np.float32)
    weight_t = torch.from_numpy(np.asarray(weight, dtype=np.float32)).to("cuda")
    with torch.inference_mode():
        for i in range(0, len(tokens), block):
            x = torch.from_numpy(np.ascontiguousarray(centered[i:i + block])).to("cuda")
            out[i:i + block] = (x @ weight_t.T).cpu().numpy()
    del weight_t
    torch.cuda.empty_cache()
    return out


def evaluate() -> None:
    import torch

    gpu_info = check_gpu_gate(torch)
    # Freeze check occurs before opening the DEV-B archive or parsing any labels.
    checksum_path = ROOT / "learned_linear.sha256"
    if not CHECKPOINT.exists() or not checksum_path.exists():
        raise FileNotFoundError("trained checkpoint missing; run encode-train first")
    expected_ckpt_sha = checksum_path.read_text().split()[0]
    actual_ckpt_sha = sha256_file(CHECKPOINT)
    if actual_ckpt_sha != expected_ckpt_sha:
        raise RuntimeError("checkpoint changed after training/freeze")
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    meta = ckpt["metadata"]
    if meta["train_data_sha256"] != json.loads((ROOT / "training_summary.json").read_text())["train_data_sha256"]:
        raise RuntimeError("checkpoint training-data hash mismatch")
    weight = ckpt["state_dict"]["weight"].numpy()

    e13 = pd.read_csv(DEV_B_LIST)
    if len(e13) != 113 or set(e13["part"].unique()) != {"UCR", "nonUCR"}:
        raise RuntimeError(f"unexpected frozen E13 evaluation list shape {e13.shape}")
    archive = zipfile.ZipFile(ZIP_PATH)
    members = zip_members(archive)
    total_forward = sum(len(starts_of(int(t))) for t in e13["T"])
    train_forward = int(json.loads((ROOT / "training_summary.json").read_text())["train_windows"])
    if total_forward + train_forward > 200_000:
        raise RuntimeError(f"combined image forwards exceed 200000: {train_forward}+{total_forward}")

    sys.path.insert(0, str(HARNESS))
    vit = __import__("s4_vit4ts")
    _mu, model, _preprocess, draw_image, upstream_head = load_renderer_and_model(torch)
    rows = []
    gpu_score_seconds = 0.0
    gpu_encode_seconds = 0.0
    input_hash_rows = []
    SCORES_ROOT.mkdir(parents=True, exist_ok=True)
    for idx, row in enumerate(e13.itertuples(index=False), start=1):
        x, y = read_values_and_labels(archive, members, row.name)
        T = len(x)
        if T != int(row.T):
            raise RuntimeError(f"E13 T mismatch for {row.name}: {T} != {row.T}")
        starts, views = render_lab_views(x, draw_image, SCRATCH_ROOT / "eval" / Path(row.name).stem)
        tok_path = TOKEN_ROOT / "eval" / f"{Path(row.name).stem}.npy"
        tok_path.parent.mkdir(parents=True, exist_ok=True)
        gpu_encode_seconds += encode_patch_tokens(model, views, tok_path, torch, batch_size=32)
        del views
        remove_render_scratch(SCRATCH_ROOT / "eval" / Path(row.name).stem)
        tok = np.asarray(np.load(tok_path, mmap_mode="r"), dtype=np.float32)
        x_sha = sha256_array(x)
        input_hash_rows.append((row.name, x_sha))
        n = len(starts)
        ref_ids = np.arange(n, dtype=np.int64) if n <= R_MAX else np.unique(
            np.linspace(0, n - 1, R_MAX).round().astype(np.int64)
        )
        exclusion = np.abs(starts[:, None] - starts[ref_ids][None, :]) < WINDOW
        point_scores = {}
        arm_features = {
            "X12": tok,
            "PW12": pw(tok, LAMBDA),
            "L1": project_centered(tok, weight, torch),
        }
        arm_features["L2_PW"] = pw(arm_features["L1"], LAMBDA)
        # Time the actual GPU scoring/projection block with host synchronization.
        torch.cuda.synchronize()
        t_score = time.perf_counter()
        for arm, features in list(arm_features.items()):
            grid = knn_cross(features, ref_ids, exclusion, torch)
            point_scores[arm] = lab_readout(grid, starts, T, torch)
            del grid
            if arm in ("PW12", "L1"):
                del arm_features[arm]
        torch.cuda.synchronize()
        gpu_score_seconds += time.perf_counter() - t_score
        result = {
            "series": row.name, "group": row.group_id, "family": row.group_family,
            "part": row.part, "T": T, "n_windows": n, "n_refs": len(ref_ids),
        }
        for arm, point in point_scores.items():
            metrics = lab_metrics(point, y)
            for metric, value in metrics.items():
                result[f"{arm}|{metric}"] = value
        rows.append(result)
        score_file = SCORES_ROOT / f"{Path(row.name).stem}.npz"
        np.savez_compressed(score_file, starts=starts, **{f"score_{k}": v.astype(np.float32)
                                                          for k, v in point_scores.items()})
        print(json.dumps({"stage": "evaluate", "done": idx, "total": len(e13),
                          "series": row.name, "n_windows": n,
                          "L1_VUS_PR": result.get("L1|VUS_PR"),
                          "L2_PW_VUS_PR": result.get("L2_PW|VUS_PR")}, sort_keys=True), flush=True)
        del tok, arm_features, point_scores, x, y
        torch.cuda.empty_cache()
    del model
    frame = pd.DataFrame(rows)
    result_csv = ROOT / "e13_learn_remote.csv"
    frame.to_csv(result_csv, index=False)
    input_sha = sha256_json(sorted(input_hash_rows))
    result_sha = sha256_file(result_csv)
    score_manifest = []
    for path in sorted(SCORES_ROOT.glob("*.npz")):
        score_manifest.append((path.name, sha256_file(path)))
    score_sha = sha256_json(score_manifest)
    ledger(gpu_info["device"], "frozen-DEV-B-E13-X12-PW12-L1-L2-PW-evaluation",
           total_forward, gpu_encode_seconds + gpu_score_seconds, input_sha,
           sha256_json({"result": result_sha, "scores": score_sha}), "ok",
           n_series=len(rows), n_windows=total_forward, training_checkpoint_sha256=actual_ckpt_sha,
           reference_max=R_MAX, k=K, score_gpu_seconds=round(gpu_score_seconds, 3),
           encode_gpu_seconds=round(gpu_encode_seconds, 3), upstream_commit=upstream_head)
    print(json.dumps({
        "stage": "evaluation_complete", "rows": len(rows), "forward_count": total_forward,
        "train_forward_count": train_forward, "combined_forwards": train_forward + total_forward,
        "checkpoint_sha256": actual_ckpt_sha, "csv": str(result_csv), "csv_sha256": result_sha,
        "scores_sha256": score_sha, "gpu_info": gpu_info, "versions": package_versions(),
    }, sort_keys=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("smoke", "encode-train", "evaluate"))
    args = parser.parse_args()
    if args.command == "smoke":
        run_smoke()
    elif args.command == "encode-train":
        run_encode_train()
    else:
        evaluate()


if __name__ == "__main__":
    main()
