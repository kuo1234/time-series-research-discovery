#!/usr/bin/env python3
"""S4_BLINDV DEV-A anchor and representation/context pilot.

The anchor helpers are imported unchanged from the Stage 4 harness.  The only
new arms are: RGB level/slope/curvature rendering, recurrence-plot rendering,
and 3x3 patch-neighborhood (context) matching on the original line rendering.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd

W, STEP, SIDE = 240, 60, 15
SEED = 202712060001
WEIGHTS_SHA256 = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
FORWARD_CAP = 80_000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def record_path(data_dir: Path, series_id: str) -> Path:
    return data_dir / f"{hashlib.sha256(series_id.encode()).hexdigest()[:24]}.npz"


def package_versions() -> dict[str, str]:
    out = {}
    for name in ("torch", "open_clip_torch", "numpy", "scipy", "pandas",
                 "matplotlib", "Pillow", "stumpy", "TSB-AD"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not-installed"
    return out


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True, default=str) + "\n")


def free_available_gib() -> tuple[int, str]:
    """Return the `available` column from the shared policy's `free -g` gate."""
    completed = subprocess.run(
        ["free", "-g"], check=True, capture_output=True, text=True
    )
    mem_line = next(
        (line for line in completed.stdout.splitlines() if line.strip().startswith("Mem:")),
        None,
    )
    if mem_line is None:
        raise RuntimeError(f"could not parse `free -g` output: {completed.stdout!r}")
    fields = mem_line.split()
    try:
        available = int(fields[-1])
    except (IndexError, ValueError) as exc:
        raise RuntimeError(f"could not parse `free -g` available column: {mem_line!r}") from exc
    return available, completed.stdout


def cuda_memory_reference(torch) -> dict[str, object]:
    """Capture CUDA's view for diagnostics only; never use it as the launch gate."""
    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        return {
            "status": "ok",
            "free_bytes": int(free_bytes),
            "total_bytes": int(total_bytes),
        }
    except Exception as exc:
        return {"status": "query_error", "error": repr(exc)}


def own_forwards(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("agent") == "S4_BLINDV" and row.get("status") in ("ok", "failed"):
            total += int(row.get("n_forward", 0))
    return total


def robust_unit(y: np.ndarray, preprocess) -> np.ndarray:
    y = np.asarray(preprocess(np.asarray(y, dtype=np.float64)), dtype=np.float64)
    y = np.nan_to_num(y, nan=0.5, posinf=1.0, neginf=0.0)
    if not np.isfinite(y).all():
        raise ValueError("preprocessing produced non-finite values")
    lo, hi = float(y.min()), float(y.max())
    if hi - lo < 1e-12:
        return np.full_like(y, 0.5)
    return (y - lo) / (hi - lo)


def render_rgb_level_slope_curvature(
    x: np.ndarray, preprocess, draw_image, marker_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Three upstream-style line plots combined as RGB channels."""
    z_level = robust_unit(x, preprocess)
    d1 = np.diff(np.asarray(x, dtype=np.float64), prepend=float(x[0]))
    d2 = np.diff(d1, prepend=float(d1[0]))
    channels = [z_level, robust_unit(d1, preprocess), robust_unit(d2, preprocess)]
    starts = np.arange(0, len(x) - W + 1, STEP, dtype=np.int64)
    imgs = np.empty((len(starts), 3, W, W), dtype=np.float32)
    params = ("-", 1, "*", float(marker_size), "black", (0, 1))
    for i, start in enumerate(starts):
        planes = []
        for values in channels:
            image, _ = draw_image(
                series_id="s4_blindv_rgb", save_path=".",
                time_series=values[start:start + W],
                time_points=np.arange(start, start + W, dtype=np.float64),
                override=True, save_image=False, image_size=(W, W), dpi=100,
                plot_params=params, transform_type="line",
            )
            if image.shape != (3, W, W):
                raise RuntimeError(f"unexpected RGB component shape {image.shape}")
            planes.append(np.asarray(image[0], dtype=np.float32))
        imgs[i] = np.stack(planes, axis=0)
    return starts, imgs


def render_recurrence(
    x: np.ndarray, preprocess,
) -> tuple[np.ndarray, np.ndarray]:
    """Dense recurrence images; one fixed global scale per source series."""
    z = robust_unit(x, preprocess)
    starts = np.arange(0, len(z) - W + 1, STEP, dtype=np.int64)
    imgs = np.empty((len(starts), 3, W, W), dtype=np.float32)
    for i, start in enumerate(starts):
        window = z[start:start + W]
        delta = np.abs(window[:, None] - window[None, :])
        # Soft recurrence image: similar states are black, dissimilar states
        # white.  epsilon is fixed in [0,1] coordinates, without labels.
        recurrence = 1.0 - np.exp(-delta / 0.10)
        imgs[i] = np.repeat(recurrence[None, :, :], 3, axis=0).astype(np.float32)
    return starts, imgs


def reference_ids(n: int, exact_max: int = 768, sample_refs: int = 128) -> tuple[np.ndarray, str]:
    if n <= exact_max:
        return np.arange(n, dtype=np.int64), "exact_all_refs"
    refs = np.unique(np.linspace(0, n - 1, min(sample_refs, n), dtype=np.int64))
    return refs, f"uniform_{len(refs)}_refs"


def p_only_score(tokens, starts: np.ndarray, refs: np.ndarray, vt, torch, F,
                 query_batch: int = 4, ref_batch: int = 32, device: str = "cuda"):
    """Harness OEWK distance/readout for P tokens only."""
    distance = vt.disjoint_knn(tokens, starts, 3, refs, query_batch, ref_batch, device)
    n = len(starts)
    grid = distance.reshape(n, SIDE, SIDE)
    image = F.interpolate(grid.unsqueeze(1), size=(W, W), mode="bilinear").squeeze(1)
    view = vt.view_reduce(image, torch, F).cpu().numpy().astype(np.float32)
    return grid.cpu().numpy().astype(np.float16), view


def context_disjoint_knn(tokens, starts: np.ndarray, k: int, refs: np.ndarray,
                         query_batch: int, ref_batch: int, torch, F,
                         device: str = "cuda"):
    """OEWK with normalized 3x3 neighborhoods as the matching unit.

    For each query neighborhood, each reference view contributes the best
    spatially aligned 3x3 neighborhood cosine similarity.  The query anomaly
    distance is the kth nearest non-overlapping reference-view distance.
    """
    n, positions, dim = tokens.shape
    if positions != SIDE * SIDE:
        raise ValueError(f"expected {SIDE * SIDE} P tokens, got {positions}")

    def descriptors(block: np.ndarray):
        tensor = torch.from_numpy(np.asarray(block, dtype=np.float32)).to(device)
        tensor = F.normalize(tensor, dim=-1)
        tensor = tensor.reshape(len(block), SIDE, SIDE, dim).permute(0, 3, 1, 2)
        tensor = F.pad(tensor, (1, 1, 1, 1), mode="replicate")
        context = F.unfold(tensor, kernel_size=3).transpose(1, 2).contiguous()
        return F.normalize(context, dim=-1)

    starts_t = torch.as_tensor(starts, device=device, dtype=torch.long)
    ref_ids_t = torch.as_tensor(refs, device=device, dtype=torch.long)
    out = torch.zeros((n, positions), device=device, dtype=torch.float32)
    for qa in range(0, n, query_batch):
        qb = min(n, qa + query_batch)
        qdesc = descriptors(np.array(tokens[qa:qb], dtype=np.float32, copy=True))
        best_by_ref = []
        for ra in range(0, len(refs), ref_batch):
            ids = refs[ra:ra + ref_batch]
            rdesc = descriptors(np.array(tokens[ids], dtype=np.float32, copy=True))
            sim = (qdesc.reshape(-1, qdesc.shape[-1]) @
                   rdesc.reshape(-1, rdesc.shape[-1]).T)
            sim = sim.reshape(qb - qa, positions, len(ids), positions)
            best_by_ref.append(sim.amax(dim=-1))
        if not best_by_ref:
            continue
        sim = torch.cat(best_by_ref, dim=-1)
        dist = 0.5 * (1.0 - sim)
        overlap = (starts_t[qa:qb, None] - starts_t[ref_ids_t][None, :]).abs() < W
        dist = dist.masked_fill(overlap[:, None, :], float("inf"))
        valid = (~overlap).sum(dim=1)
        for qi in range(qb - qa):
            if int(valid[qi]) > 0:
                out[qa + qi] = torch.kthvalue(
                    dist[qi], min(k, int(valid[qi])), dim=-1
                ).values
    return out


def context_score(tokens, starts: np.ndarray, refs: np.ndarray, vt, torch, F,
                  query_batch: int = 4, ref_batch: int = 32, device: str = "cuda"):
    distance = context_disjoint_knn(
        tokens, starts, 3, refs, query_batch, ref_batch, torch, F, device
    )
    n = len(starts)
    grid = distance.reshape(n, SIDE, SIDE)
    image = F.interpolate(grid.unsqueeze(1), size=(W, W), mode="bilinear").squeeze(1)
    view = vt.view_reduce(image, torch, F).cpu().numpy().astype(np.float32)
    return grid.cpu().numpy().astype(np.float16), view


def recurrence_readout(grid: np.ndarray) -> np.ndarray:
    """A recurrence row/column marks its corresponding timestamp."""
    row = np.asarray(grid, dtype=np.float32).mean(axis=2)
    col = np.asarray(grid, dtype=np.float32).mean(axis=1)
    bins = 0.5 * (row + col)
    return np.repeat(bins, W // SIDE, axis=1)


def to_points(view: np.ndarray, starts: np.ndarray, T: int, n: int, vt, mu) -> np.ndarray:
    return vt.align_upstream(mu, vt.stitch_vectors(view, starts, T), T, n).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--upstream-src", type=Path, required=True)
    ap.add_argument("--remote-ledger", type=Path, required=True)
    ap.add_argument("--local-pending-ledger", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--query-batch", type=int, default=4)
    ap.add_argument("--ref-batch", type=int, default=32)
    ap.add_argument("--marker-size", type=float, default=2.0)
    args = ap.parse_args()
    if not (1 <= args.batch_size <= 128):
        raise ValueError("batch size must be in [1,128]")
    selection = pd.read_csv(args.selection)
    if (not selection.split.eq("DEV-A").all()
            or selection.group_id.duplicated().any()
            or selection.id.duplicated().any()):
        raise ValueError("selection must contain only unique DEV-A groups/series")
    planned_per_rep = int(((selection["T"] - W) // STEP + 1).clip(lower=0).sum())
    planned = planned_per_rep * 3
    prior = own_forwards(args.remote_ledger)
    if prior + planned > FORWARD_CAP:
        raise RuntimeError(f"planned forwards {prior}+{planned} exceed cap {FORWARD_CAP}")

    available_gib, free_output = free_available_gib()
    print(json.dumps({
        "resource_gate": "free -g available",
        "available_gib": available_gib,
        "free_g_output": free_output,
        "threshold_gib": 10,
    }), flush=True)
    if available_gib < 10:
        raise RuntimeError(f"`free -g` available is below 10 GiB ({available_gib} GiB); do not start")

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("S4_BLINDV requires CUDA for planned remote execution")
    # Required by the shared Stage 4 GPU policy, before model allocation.
    torch.cuda.set_per_process_memory_fraction(0.05)
    cuda_memory_info = cuda_memory_reference(torch)
    print(json.dumps({"cuda_mem_get_info_reference_only": cuda_memory_info},
                     sort_keys=True), flush=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED % (2**32))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_grad_enabled(False)

    import open_clip
    import sys
    sys.path.insert(0, str(args.upstream_src.resolve()))
    import models.model_utils as mu
    from models.clip_vision import CLIP_AD
    from preprocessing.preprocess import preprocess_time_series
    from preprocessing.draw_image import draw_image
    import s4_vit4ts as vt

    upstream_root = args.upstream_src.parent
    marker = upstream_root / "UPSTREAM_COMMIT"
    upstream_head = marker.read_text().strip() if marker.exists() else "unknown"
    if not upstream_head.startswith("0be0fc5"):
        raise RuntimeError(f"upstream source is not pinned 0be0fc5: {upstream_head}")
    weight_path = Path.home() / ".claude-science-scratch/weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"
    if not weight_path.exists() or sha256_file(weight_path) != WEIGHTS_SHA256:
        raise RuntimeError("pinned public CLIP checkpoint is missing or SHA-256 mismatched")
    create_model_and_transforms = open_clip.create_model_and_transforms

    def create_pinned(model_name, *pos, **kw):
        if model_name == "ViT-B-16-plus-240" and kw.get("pretrained") == "laion400m_e31":
            kw["pretrained"] = str(weight_path)
        return create_model_and_transforms(model_name, *pos, **kw)

    open_clip.create_model_and_transforms = create_pinned
    model = CLIP_AD(model_name="ViT-B-16-plus-240",
                    device=torch.device("cuda"), image_size=(240, 240))
    model.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    args.upstream_src = args.upstream_src.expanduser().resolve()
    code_sha = sha256_file(Path(__file__).resolve())
    harness_sha = sha256_file(Path(vt.__file__).resolve())
    nuisance_helper_sha = sha256_file(Path(vt.__file__).with_name("s4_nuisance.py"))
    upstream_source_sha = vt.source_sha(args.upstream_src)
    versions = package_versions()
    results = []
    device_name = torch.cuda.get_device_name(0)

    def synchronize_best_effort() -> None:
        # Preserve failure accounting if an asynchronous CUDA/OOM error has
        # poisoned the context; synchronization itself must not skip logging.
        try:
            torch.cuda.synchronize()
        except Exception:
            pass

    def log_ledger(purpose: str, sid: str, input_sha: str, n_forward: int,
                   seconds: float, status: str = "ok") -> None:
        row = {
            "agent": "S4_BLINDV", "utc": datetime.now(timezone.utc).isoformat(),
            "purpose": purpose, "n_forward": int(n_forward), "gpu_seconds": float(seconds),
            "device": device_name, "code_sha256": code_sha,
            "inputs_sha256": input_sha, "status": status,
        }
        append_jsonl(args.remote_ledger, row)
        append_jsonl(args.local_pending_ledger, row)

    for row in selection.itertuples(index=False):
        data_file = record_path(args.data_dir, str(row.id))
        with np.load(data_file, allow_pickle=False) as rec_z:
            rec = {key: rec_z[key] for key in rec_z.files}
        if str(rec["id"].item()) != row.id or str(rec["sha256"].item()) != row.sha256:
            raise RuntimeError(f"selected input hash/ID mismatch: {row.id}")
        x = np.asarray(rec["x"], dtype=np.float64)
        T = len(x)
        starts = np.arange(0, T - W + 1, STEP, dtype=np.int64)
        n = len(starts)
        if n == 0:
            raise ValueError(f"series shorter than the 240-point anchor window: {row.id}")
        refs, policy = reference_ids(n)
        record_result: dict[str, object] = {
            "id": row.id, "dataset": row.dataset, "group_id": row.group_id,
            "family": row.group_family, "T": T, "n_views": n,
            "reference_policy": policy, "reference_ids": refs.tolist(),
        }
        arrays: dict[str, np.ndarray] = {}
        representation_hashes = {}
        input_sha = str(rec["sha256"].item())

        with tempfile.TemporaryDirectory(prefix="blindv-", dir=args.scratch_dir) as tmp:
            scratch = Path(tmp)

            # Anchor: upstream line renderer, M0 ORIG/FIXED and OEWK k=3.
            z, images = vt.render_views(
                x, preprocess_time_series, draw_image, args.marker_size, scratch / "render_line"
            )
            representation_hashes["line"] = vt.array_sha256(images)
            token_dir = scratch / "tokens_line"
            t_encode = time.perf_counter()
            try:
                line_tokens, masks = vt.encode(model, images, args.batch_size, token_dir)
                torch.cuda.synchronize()
                log_ledger(f"stage4-blindv:line-encoder:{row.id}", row.id, input_sha,
                            n, time.perf_counter() - t_encode)
            except Exception:
                synchronize_best_effort()
                log_ledger(f"stage4-blindv:line-encoder:{row.id}", row.id, input_sha,
                           n, time.perf_counter() - t_encode, "failed")
                raise

            t_readout = time.perf_counter()
            line_m0 = vt.score_m0(mu, line_tokens, masks, Path(str(row.id)).name,
                                  args.batch_size)
            line_grid, line_views = vt.score_memory_arm(
                line_tokens, masks, starts, T, 3, refs, args.query_batch, args.ref_batch
            )
            torch.cuda.synchronize()
            log_ledger(f"stage4-blindv:line-anchor-readout:{row.id}", row.id, input_sha,
                       0, time.perf_counter() - t_readout)
            del images

            for arm in ("ORIG", "FIXED", "PONLY"):
                raw_view = line_m0["score_views"][arm]
                arrays[f"view_M0_{arm}"] = raw_view.astype(np.float16)
                arrays[f"score_M0_{arm}"] = to_points(raw_view, starts, T, n, vt, mu)
            arrays["view_OEWK_LMP"] = line_views["LMP"].astype(np.float16)
            arrays["view_OEWK_PONLY"] = line_views["PONLY"].astype(np.float16)
            arrays["score_OEWK_LMP"] = to_points(line_views["LMP"], starts, T, n, vt, mu)
            arrays["score_OEWK_PONLY"] = to_points(line_views["PONLY"], starts, T, n, vt, mu)
            for scale, grid in line_m0["grid"]["FIXED"].items():
                arrays[f"grid_M0_FIXED_{scale}"] = grid.astype(np.float16)
            for scale, grid in line_grid.items():
                arrays[f"grid_OEWK_{scale}"] = grid.cpu().numpy().astype(np.float16)
            arrays["grid_OEWK_PONLY"] = (
                line_grid["P"].cpu().numpy().astype(np.float16)
            )
            # New algorithm on identical line tokens: spatially coherent 3x3
            # context matching, with the same references, kth-view policy,
            # overlap exclusion, cosine geometry and line-image readout.
            t_ctx = time.perf_counter()
            try:
                ctx_grid, ctx_views = context_score(
                    line_tokens["P"], starts, refs, vt, torch, torch.nn.functional,
                    args.query_batch, args.ref_batch,
                )
                torch.cuda.synchronize()
                log_ledger(f"stage4-blindv:context-3x3:{row.id}", row.id, input_sha,
                           0, time.perf_counter() - t_ctx)
            except Exception:
                synchronize_best_effort()
                log_ledger(f"stage4-blindv:context-3x3:{row.id}", row.id, input_sha,
                           0, time.perf_counter() - t_ctx, "failed")
                raise
            arrays["grid_CTX3x3_PONLY"] = ctx_grid
            arrays["view_CTX3x3_PONLY"] = ctx_views.astype(np.float16)
            arrays["score_CTX3x3_PONLY"] = to_points(ctx_views, starts, T, n, vt, mu)
            del line_tokens, line_m0, line_grid

            # New renderer 1: three semantically separate but geometrically
            # aligned charts (level / first difference / second difference).
            rgb_starts, rgb_images = render_rgb_level_slope_curvature(
                x, preprocess_time_series, draw_image, args.marker_size
            )
            if not np.array_equal(rgb_starts, starts):
                raise RuntimeError("RGB view starts differ from anchor")
            representation_hashes["rgb_level_slope_curvature"] = vt.array_sha256(rgb_images)
            t_rgb_encode = time.perf_counter()
            try:
                rgb_tokens, _ = vt.encode(
                    model, rgb_images, args.batch_size, scratch / "tokens_rgb"
                )
                torch.cuda.synchronize()
                log_ledger(f"stage4-blindv:rgb-lsc-encoder:{row.id}", row.id, input_sha,
                           n, time.perf_counter() - t_rgb_encode)
            except Exception:
                synchronize_best_effort()
                log_ledger(f"stage4-blindv:rgb-lsc-encoder:{row.id}", row.id, input_sha,
                           n, time.perf_counter() - t_rgb_encode, "failed")
                raise
            t_rgb_readout = time.perf_counter()
            try:
                rgb_grid, rgb_views = p_only_score(
                    rgb_tokens["P"], starts, refs, vt, torch, torch.nn.functional,
                    args.query_batch, args.ref_batch,
                )
                torch.cuda.synchronize()
                log_ledger(f"stage4-blindv:rgb-lsc-readout:{row.id}", row.id, input_sha,
                           0, time.perf_counter() - t_rgb_readout)
            except Exception:
                synchronize_best_effort()
                log_ledger(f"stage4-blindv:rgb-lsc-readout:{row.id}", row.id, input_sha,
                           0, time.perf_counter() - t_rgb_readout, "failed")
                raise
            arrays["grid_RGB_LSC_PONLY"] = rgb_grid
            arrays["view_RGB_LSC_PONLY"] = rgb_views.astype(np.float16)
            arrays["score_RGB_LSC_PONLY"] = to_points(rgb_views, starts, T, n, vt, mu)
            del rgb_images, rgb_tokens

            # New renderer 2: dense recurrence matrix.  Row/column score is
            # mapped back to the timestamp represented by that recurrence axis.
            rp_starts, rp_images = render_recurrence(x, preprocess_time_series)
            if not np.array_equal(rp_starts, starts):
                raise RuntimeError("recurrence view starts differ from anchor")
            representation_hashes["recurrence_eps_0.10"] = vt.array_sha256(rp_images)
            t_rp_encode = time.perf_counter()
            try:
                rp_tokens, _ = vt.encode(
                    model, rp_images, args.batch_size, scratch / "tokens_rp"
                )
                torch.cuda.synchronize()
                log_ledger(f"stage4-blindv:recurrence-encoder:{row.id}", row.id, input_sha,
                           n, time.perf_counter() - t_rp_encode)
            except Exception:
                synchronize_best_effort()
                log_ledger(f"stage4-blindv:recurrence-encoder:{row.id}", row.id, input_sha,
                           n, time.perf_counter() - t_rp_encode, "failed")
                raise
            t_rp_readout = time.perf_counter()
            try:
                rp_dist, _ = p_only_score(
                    rp_tokens["P"], starts, refs, vt, torch, torch.nn.functional,
                    args.query_batch, args.ref_batch,
                )
                torch.cuda.synchronize()
                log_ledger(f"stage4-blindv:recurrence-readout:{row.id}", row.id, input_sha,
                           0, time.perf_counter() - t_rp_readout)
            except Exception:
                synchronize_best_effort()
                log_ledger(f"stage4-blindv:recurrence-readout:{row.id}", row.id, input_sha,
                           0, time.perf_counter() - t_rp_readout, "failed")
                raise
            rp_views = recurrence_readout(rp_dist)
            arrays["grid_RP_PONLY"] = rp_dist
            arrays["view_RP_rowcol_PONLY"] = rp_views.astype(np.float16)
            arrays["score_RP_rowcol_PONLY"] = to_points(rp_views, starts, T, n, vt, mu)
            del rp_images, rp_tokens
            torch.cuda.synchronize()

        if any(not np.isfinite(arrays[k]).all() for k in arrays if k.startswith("score_")):
            raise FloatingPointError(f"non-finite point scores for {row.id}")

        run_meta = {
            "id": row.id, "dataset": row.dataset, "family": row.group_family,
            "group_id": row.group_id, "raw_sha256": str(rec["sha256"].item()),
            "z_sha256": str(rec["z_sha256"].item()), "T": T, "train_end": int(row.train_end),
            "n_views": n, "view_starts": starts.tolist(), "reference_ids": refs.tolist(),
            "memory_policy": policy, "OEKW_k": 3, "overlap_exclusion": "abs(start_i-start_j)>=240",
            "representation_sha256": representation_hashes,
            "upstream_commit": upstream_head, "upstream_source_sha256": upstream_source_sha,
            "weights_sha256": WEIGHTS_SHA256,
            "code_sha256": code_sha, "harness_sha256": harness_sha,
            "harness_nuisance_helper_sha256": nuisance_helper_sha,
            "package_versions": versions, "device": device_name,
            "memory_fraction": 0.05, "seed": SEED,
            "host_available_gib_at_start": available_gib,
            "host_free_output_at_start": free_output,
            "cuda_mem_get_info_reference_only": cuda_memory_info,
            "arms": {
                "M0_ORIG": "upstream few_shot median memory + original harmonic aggregation",
                "M0_FIXED": "same with pinned FIXED harmonic aggregation",
                "OEWK_LMP": "harness k=3 cross-position min cosine, k-th non-overlap reference view",
                "OEWK_PONLY": "same OWEK on P tokens, same line-chart top-row readout",
                "CTX3x3_PONLY": "3x3 spatial-neighborhood matching; same OWEK refs/readout",
                "RGB_LSC_PONLY": "RGB aligned level/first-difference/second-difference charts; P-only OWEK",
                "RP_rowcol_PONLY": "soft recurrence image epsilon=.10; P-only OWEK; row+column readout",
            },
        }
        arrays["meta_json"] = np.asarray(json.dumps(run_meta, sort_keys=True))
        target = args.out_dir / hashlib.sha256(str(row.id).encode()).hexdigest()[:24] / "vit4ts.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **arrays)
        output_hash = sha256_file(target)
        result = {
            "id": row.id, "dataset": row.dataset, "family": row.group_family,
            "group_id": row.group_id, "T": T, "n_views": n,
            "status": "ok", "n_forward": 3 * n,
            "output_sha256": output_hash, "path": str(target),
        }
        results.append(result)
        print(json.dumps({"completed": len(results), "total": len(selection), **result}), flush=True)

    summary = {
        "agent": "S4_BLINDV", "n_series": len(results),
        "planned_forwards": planned, "results": results,
        "code_sha256": code_sha, "harness_sha256": harness_sha,
        "harness_nuisance_helper_sha256": nuisance_helper_sha,
        "weights_sha256": WEIGHTS_SHA256, "upstream_commit": upstream_head,
        "upstream_source_sha256": upstream_source_sha,
        "package_versions": versions, "seed": SEED,
        "host_available_gib_at_start": available_gib,
        "host_free_output_at_start": free_output,
        "cuda_mem_get_info_reference_only": cuda_memory_info,
        "selection_sha256": sha256_file(args.selection),
    }
    run_json = args.out_dir / "run_s4_blindv.json"
    run_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps({"summary": str(run_json), "sha256": sha256_file(run_json),
                      "planned_forwards": planned, "prior_forwards": prior}), flush=True)


if __name__ == "__main__":
    main()
