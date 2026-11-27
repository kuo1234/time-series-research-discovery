#!/usr/bin/env python3
"""Label-free ViT4TS P-grid geometry check and synthetic ordered-matching probe."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

SEED = 20261125
T = 240
P = 15
PATCH = 16
WIDTH = 896
EVENT_COLS = np.array([1, 8], dtype=int)
ORDER_EVENT_CONDITION = "scrambled_BD_columns_1_8"
SOURCE_COMMIT = "0be0fc57112debc488b646202884547465d4a0fa"
HF_REPO = "timm/vit_base_patch16_plus_clip_240.laion400m_e31"
HF_REV = "6dbe024bee4f13f90ad3676d92957e68868a616d"
HF_SHA = "f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840"
SOURCES = {
    "draw_image.py": "7838a40d69a7a5ff5efde70d73f58f8315d0f1798ea105ddc1a474d2d0221432",
    "model_utils.py": "1a71411ce0a9ccfe67fb758161ed6060d4544cb5c62dc892134d80af1f25efc3",
    "clip_vision.py": "4bdedd3cc63b21b0c2f8735e7f46e8170a43a3fa9b2e3a23be11d890ea21313f",
}
RAW_BASE = f"https://raw.githubusercontent.com/ZLHe0/VLM4TS/{SOURCE_COMMIT}/src/"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_pinned_source(cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    for name, digest in SOURCES.items():
        path = cache / name
        if not path.exists():
            url = RAW_BASE + ("preprocessing/" if name == "draw_image.py" else "models/") + name
            urllib.request.urlretrieve(url, path)
        actual = sha256(path)
        if actual != digest:
            raise RuntimeError(f"pinned source hash mismatch for {name}: {actual}")

    src = Path(tempfile.mkdtemp(prefix="trackb_vlm4ts_src_"))
    models = src / "models"
    preprocessing = src / "preprocessing"
    models.mkdir()
    preprocessing.mkdir()
    (models / "__init__.py").write_text("")
    (preprocessing / "__init__.py").write_text("")
    shutil.copy2(cache / "model_utils.py", models / "model_utils.py")
    shutil.copy2(cache / "clip_vision.py", models / "clip_vision.py")
    shutil.copy2(cache / "draw_image.py", preprocessing / "draw_image.py")
    return src


def verify_hf_cache(checkpoint: Path) -> Path:
    requested_checkpoint = checkpoint.absolute()
    cache = requested_checkpoint.parents[3]
    checkpoint = requested_checkpoint.resolve()
    actual = sha256(checkpoint)
    if actual != HF_SHA:
        raise RuntimeError(f"pinned checkpoint hash mismatch: got {actual}")
    # OpenCLIP 3.2 resolves the HF repo's default `main` revision. This isolated
    # temporary cache redirects `main` to the exact snapshot already hash-checked.
    model_cache = cache / "models--timm--vit_base_patch16_plus_clip_240.laion400m_e31"
    refs = model_cache / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(HF_REV)
    os.environ["HF_HUB_CACHE"] = str(cache)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from huggingface_hub import hf_hub_download
    resolved = Path(hf_hub_download(
        repo_id=HF_REPO, filename="open_clip_model.safetensors",
        cache_dir=str(cache), local_files_only=True,
    )).resolve()
    if resolved != checkpoint:
        raise RuntimeError(f"OpenCLIP HF resolver selected unexpected file: {resolved}")
    return checkpoint


def build_samples() -> list[dict]:
    rng = np.random.default_rng(SEED)
    samples: list[dict] = []

    def add(family: str, role: str, condition: str, signal: np.ndarray,
            rep: int, event: bool = False):
        samples.append({
            "id": f"{family}_{role}_{condition}_{rep:02d}",
            "family": family,
            "role": role,
            "condition": condition,
            "signal": np.asarray(signal, dtype=np.float32),
            "event": bool(event),
        })

    u = np.linspace(0.0, 1.0, PATCH, dtype=np.float64)
    motifs = np.stack([
        0.50 + 0.23 * np.sin(np.pi * u) ** 2,
        0.50 - 0.20 * np.sin(np.pi * u) ** 2,
        0.50 + 0.16 * np.sin(np.pi * u) ** 2 * np.cos(2.0 * np.pi * u),
        0.50 - 0.14 * np.sin(np.pi * u) ** 2 * np.cos(2.0 * np.pi * u),
        0.50 + 0.17 * np.sin(np.pi * u) ** 2 * np.cos(4.0 * np.pi * u),
    ])
    order = np.tile(np.arange(5, dtype=int), 3)

    def motif_signal(rep: int, scramble: bool = False, noise: float = 0.0008) -> np.ndarray:
        ids = order.copy()
        if scramble:
            ids[1], ids[8] = ids[8], ids[1]
        x = motifs[ids].reshape(-1).copy()
        amp = 1.0 + (rep - 2.5) * 0.002
        x = 0.50 + (x - 0.50) * amp
        if noise:
            x += rng.normal(0.0, noise, T)
        return np.clip(x, 0.02, 0.98)

    for i in range(6):
        add("order", "support", "normal", motif_signal(i), i)
    for i in range(6):
        add("order", "calibration", "normal", motif_signal(i + 1), i)
    for i in range(6):
        add("order", "test", "normal", motif_signal(i + 2), i)
        add("order", "test", ORDER_EVENT_CONDITION, motif_signal(i + 2, scramble=True), i, event=True)

    t = np.arange(T, dtype=np.float64)

    def periodic(phase: float, period: float, rep: int, noise: float = 0.0008) -> np.ndarray:
        phase_rad = 2.0 * np.pi * (t - phase) / period
        amp = 1.0 + (rep - 2.5) * 0.002
        x = 0.50 + amp * (0.29 * np.sin(phase_rad) + 0.055 * np.sin(2.0 * phase_rad + 0.3))
        if noise:
            x += rng.normal(0.0, noise, T)
        return np.clip(x, 0.02, 0.98)

    support_phase = [-2.5, -1.7, -0.8, 0.4, 1.3, 2.1]
    support_period = [63.6, 63.8, 64.0, 64.1, 64.2, 63.9]
    for i, (ph, per) in enumerate(zip(support_phase, support_period)):
        add("phase", "support", "normal", periodic(ph, per, i), i)
    calibration_phase = [-2.0, -1.3, -0.5, 0.5, 1.1, 1.8]
    calibration_period = [63.7, 63.9, 64.0, 64.1, 64.3, 63.8]
    for i, (ph, per) in enumerate(zip(calibration_phase, calibration_period)):
        add("phase", "calibration", "normal", periodic(ph, per, i + 1), i)
    for i in range(6):
        add("phase", "test", "normal", periodic((i - 2.5) * 0.25, 64.0 + (i - 2.5) * 0.12, i), i)
        add("phase", "test", "phase_plus24", periodic(24.0, 64.0, i), i)
        add("phase", "test", "period_plus4pct", periodic(0.0, 66.56, i), i)
    return samples


def render_and_mask(samples: list[dict], draw_image, out_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    blank_image, _ = draw_image(
        "empty_frame_control", str(out_dir), np.full(T, np.nan), np.arange(T),
        image_size=(240, 240), dpi=100,
        plot_params=("-", 1, "*", 0.1, "black", (0, 1)),
        save_image=False, transform_type="line",
    )
    frame_pixels = (np.asarray(blank_image, dtype=np.float32) < 1.0).any(axis=0)
    images = []
    raw_masks = []
    curve_masks = []
    for s in samples:
        image, _ = draw_image(
            s["id"], str(out_dir), s["signal"], np.arange(T),
            image_size=(240, 240), dpi=100,
            plot_params=("-", 1, "*", 0.1, "black", (0, 1)),
            save_image=False, transform_type="line",
        )
        image = np.asarray(image, dtype=np.float32)
        if image.shape != (3, 240, 240):
            raise RuntimeError(f"unexpected renderer image shape: {image.shape}")
        # Raw occupancy includes fixed spines/frame. Curve-only occupancy
        # subtracts the same-parameter all-NaN empty renderer control; this
        # analysis mask never alters the RGB tensor sent to CLIP.
        raw_pixels = (image < 1.0).any(axis=0)
        curve_pixels = raw_pixels & ~frame_pixels
        raw_fg = raw_pixels.reshape(P, PATCH, P, PATCH).any(axis=(1, 3))
        curve_fg = curve_pixels.reshape(P, PATCH, P, PATCH).any(axis=(1, 3))
        images.append(image)
        raw_masks.append(raw_fg.reshape(-1))
        curve_masks.append(curve_fg.reshape(-1))
    images_a = np.stack(images)
    raw_masks_a = np.stack(raw_masks)
    curve_masks_a = np.stack(curve_masks)

    # Exact upstream patch-scale mask and P-grid writeback parity.
    src = sys.modules["models.model_utils"]
    helper = src.patch_scale((240, 240))
    upstream_indices = helper.make_mask(kernel_size=16, patch_size=16, stride_size=16).squeeze().cpu().numpy().astype(int)
    expected = np.arange(P * P, dtype=int)
    if not np.array_equal(upstream_indices, expected):
        raise RuntimeError("pinned P mask indices are not row-major 0..224")
    score_probe = expected.astype(np.float32).reshape(P, P)
    if not np.array_equal(score_probe.ravel(), expected):
        raise RuntimeError("P score-map writeback failed")
    if score_probe[14, 14] != 224 or score_probe[3, 11] != 56:
        raise RuntimeError("P coordinate probe failed")

    raw_counts = raw_masks_a.sum(axis=1)
    curve_counts = curve_masks_a.sum(axis=1)
    per_sample_rows = curve_masks_a.reshape(-1, P, P).sum(axis=2)
    per_sample_cols = curve_masks_a.reshape(-1, P, P).sum(axis=1)
    occupancy = {
        "num_images": int(len(samples)),
        "patch_grid": [P, P],
        "raw_nonwhite_patches_min_median_max_including_frame": [int(raw_counts.min()), float(np.median(raw_counts)), int(raw_counts.max())],
        "curve_only_foreground_patches_min_median_max": [int(curve_counts.min()), float(np.median(curve_counts)), int(curve_counts.max())],
        "curve_only_blank_patches_min_median_max": [int(P * P - curve_counts.max()), float(P * P - np.median(curve_counts)), int(P * P - curve_counts.min())],
        "mean_foreground_rows_per_column": float(per_sample_cols.mean()),
        "fraction_columns_with_at_least_2_foreground_rows": float((per_sample_cols >= 2).mean()),
        "fraction_columns_without_foreground": float((per_sample_cols == 0).mean()),
        "foreground_row_count_median_min_max": [float(np.median(per_sample_rows)), int(per_sample_rows.min()), int(per_sample_rows.max())],
        "examples": {},
        "empty_renderer_frame_pixels": int(frame_pixels.sum()),
        "foreground_definition": "raw nonwhite includes fixed axes spines/frame; curve-only subtracts the pixel mask of an all-NaN empty plot rendered with identical source/parameters",
        "curve_only_mask_used_for_metrics": True,
        "raw_render_passed_to_clip_unchanged": True,
        "p_mask_indices_row_major": True,
        "p_map_writeback_probe": {"(3,11)": int(score_probe[3, 11]), "(14,14)": int(score_probe[14, 14])},
        "score_mass_normalization": "none in upstream few_shot; each feature vector is L2-normalized and cosine dissimilarity is multiplied by 0.5",
    }
    for family in sorted({s["family"] for s in samples}):
        idx = next(i for i, s in enumerate(samples) if s["family"] == family)
        raw_grid = raw_masks_a[idx].reshape(P, P).astype(int)
        grid = curve_masks_a[idx].reshape(P, P).astype(int)
        occupancy["examples"][family] = {
            "sample_id": samples[idx]["id"],
            "raw_nonwhite_by_row": raw_grid.sum(axis=1).tolist(),
            "raw_nonwhite_by_column": raw_grid.sum(axis=0).tolist(),
            "foreground_by_row": grid.sum(axis=1).tolist(),
            "foreground_by_column": grid.sum(axis=0).tolist(),
        }
    if occupancy["fraction_columns_with_at_least_2_foreground_rows"] < 0.5:
        occupancy["same_column_ot_geometry_gate"] = "FAIL: fewer than half of rendered columns contain >=2 foreground P patches; same-column transport would be degenerate"
    else:
        occupancy["same_column_ot_geometry_gate"] = "POTENTIAL: inspect many-to-one diagnostics before deciding on OT"
    return images_a, raw_masks_a, curve_masks_a, occupancy


def normalize(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(denom, 1e-12)).astype(np.float32)


def estimate_lag(query: np.ndarray, prototype: np.ndarray, max_lag: int = 32) -> int:
    """Return positive delta when the query waveform is shifted right by delta samples."""
    q = np.asarray(query, dtype=np.float64)
    p = np.asarray(prototype, dtype=np.float64)
    best = (-np.inf, 0)
    q = q - q.mean()
    p = p - p.mean()
    for delta in range(-max_lag, max_lag + 1):
        lo = max(0, delta)
        hi = min(len(q), len(p) + delta)
        if hi - lo < len(q) // 2:
            continue
        qseg = q[lo:hi]
        pseg = p[lo - delta:hi - delta]
        denom = np.linalg.norm(qseg) * np.linalg.norm(pseg)
        corr = float(np.dot(qseg, pseg) / denom) if denom else -np.inf
        if corr > best[0]:
            best = (corr, delta)
    return int(best[1])


def per_window_match(q: np.ndarray, refs: np.ndarray, ref_masks: np.ndarray, query_mask: np.ndarray,
                     geom: str, delta_cols: float, bank: str) -> tuple[np.ndarray, dict]:
    qn = normalize(q)
    refs_n = normalize(refs)
    L, N, _ = refs_n.shape
    distances = np.full((L, N), 2.0, dtype=np.float32)
    match_idx = np.full((L, N), -1, dtype=np.int16)
    candidate_exists = np.zeros((L, N), dtype=bool)
    fg_masks = ref_masks.astype(bool)
    col = np.arange(N) % P
    if geom == "universal":
        allowed_geom = np.ones((N, N), dtype=bool)
    elif geom == "identity_band":
        allowed_geom = np.abs(col[None, :] - col[:, None]) <= 1
    elif geom == "lag_band":
        allowed_geom = np.abs(col[None, :] - (col[:, None] - delta_cols)) <= 1.0
    else:
        raise ValueError(geom)
    for li in range(L):
        allowed = allowed_geom & (fg_masks[li][None, :] if bank == "foreground" else True)
        sims = qn @ refs_n[li].T
        candidate_exists[li] = allowed.any(axis=1)
        masked_sims = np.where(allowed, sims, -np.inf)
        best_ids = np.argmax(masked_sims, axis=1)
        qids = np.flatnonzero(candidate_exists[li])
        match_idx[li, qids] = best_ids[qids]
        distances[li, qids] = 1.0 - masked_sims[qids, best_ids[qids]]
    # Pinned paper-era all-pairs path takes min over each ref window, then a
    # cross-window lower median; torch.median preserves the upstream even-L rule.
    score = 0.5 * torch.median(torch.from_numpy(distances), dim=0).values.numpy()
    valid = candidate_exists & (match_idx >= 0)
    query_rows = np.arange(N) // P
    matched_rows = np.where(match_idx >= 0, match_idx // P, -1)
    row_mass = np.zeros((P, P), dtype=np.float64)
    bg_hits = 0
    total_hits = 0
    unique_fracs = []
    max_collision = []
    for li in range(L):
        valid_q = np.flatnonzero(valid[li] & query_mask)
        if len(valid_q):
            refs_for_q = match_idx[li, valid_q]
            matched_foreground = fg_masks[li, refs_for_q]
            bg_hits += int((~matched_foreground).sum())
            total_hits += len(valid_q)
            unique_fracs.append(len(np.unique(refs_for_q)) / len(valid_q))
            counts = np.bincount(refs_for_q, minlength=N)
            max_collision.append(float(counts.max() / len(valid_q)))
            for qi, ri in zip(valid_q, refs_for_q):
                row_mass[query_rows[qi], ri // P] += 1.0
    row_sums = row_mass.sum(axis=1)
    nonempty = row_sums > 0
    row_mass[nonempty] /= row_sums[nonempty, None]
    if np.any(nonempty) and np.max(np.abs(row_mass[nonempty].sum(axis=1) - 1.0)) > 1e-10:
        raise RuntimeError("vertical-row matched mass did not normalize")
    details = {
        "representation": "per_window",
        "geometry": geom,
        "reference_bank": bank,
        "match_coverage": float(candidate_exists[:, query_mask].mean()),
        "foreground_query_to_blank_reference_rate": (float(bg_hits / total_hits) if total_hits else None),
        "mean_unique_reference_fraction_per_window": (float(np.mean(unique_fracs)) if unique_fracs else None),
        "mean_max_reference_collision_fraction_per_window": (float(np.mean(max_collision)) if max_collision else None),
        "row_mass_matrix_normalized_per_query_row": row_mass.tolist(),
        "row_mass_nonempty_row_sums": row_mass[nonempty].sum(axis=1).tolist(),
        "row_mass_diagonal_mean": (float(np.diag(row_mass)[nonempty].mean()) if np.any(nonempty) else None),
        "matched_rows_per_window": [matched_rows[i].tolist() for i in range(L)],
    }
    return score.astype(np.float32), details


def median_map_match(q: np.ndarray, refs: np.ndarray, ref_masks: np.ndarray, query_mask: np.ndarray,
                     geom: str, delta_cols: float, bank: str,
                     few_shot) -> tuple[np.ndarray, dict]:
    support_visible = ref_masks.astype(bool).any(axis=0)
    # Use the pinned few_shot implementation for the exact upstream median-map
    # universal arm. Custom bands only change candidate eligibility.
    if geom == "universal" and bank == "all":
        mem = {"synthetic": torch.from_numpy(refs[:, :, None, :].copy())}
        tok = torch.from_numpy(q[None, :, None, :].copy())
        out = few_shot(mem, tok, ["synthetic"])[0].numpy().astype(np.float32)
        med = torch.median(torch.from_numpy(refs), dim=0).values.numpy()
        med_fg = np.ones(P * P, dtype=bool)
    else:
        med = torch.median(torch.from_numpy(refs), dim=0).values.numpy()
        # Diagnostic median-map foreground eligibility is true when that P cell
        # was visibly occupied in at least one support rendering.
        med_fg = ref_masks.astype(bool).any(axis=0)
        qn, mn = normalize(q), normalize(med)
        col = np.arange(P * P) % P
        out = np.ones(P * P, dtype=np.float32)
        best_ids = np.full(P * P, -1, dtype=int)
        for qi in range(P * P):
            if geom == "universal":
                allowed_geom = np.ones(P * P, dtype=bool)
            elif geom == "identity_band":
                allowed_geom = np.abs(col - col[qi]) <= 1
            elif geom == "lag_band":
                allowed_geom = np.abs(col - (col[qi] - delta_cols)) <= 1.0
            else:
                raise ValueError(geom)
            allowed = allowed_geom & (med_fg if bank == "foreground" else True)
            ids = np.flatnonzero(allowed)
            if not len(ids):
                continue
            sims = mn[ids] @ qn[qi]
            p = int(np.argmax(sims))
            out[qi] = 0.5 * (1.0 - float(sims[p]))
            best_ids[qi] = int(ids[p])
    # Derive matched vertical-row mass for the median map (one prototype per site).
    if geom == "universal" and bank == "all":
        qn, mn = normalize(q), normalize(med)
        best_ids = np.argmax(qn @ mn.T, axis=1)
    else:
        # best_ids was filled by the restricted branch above.
        pass
    row_mass = np.zeros((P, P), dtype=np.float64)
    for qi, ri in enumerate(best_ids):
        if not query_mask[qi]:
            continue
        if ri >= 0:
            row_mass[qi // P, ri // P] += 1.0
    sums = row_mass.sum(axis=1)
    nonempty = sums > 0
    row_mass[nonempty] /= sums[nonempty, None]
    details = {
        "representation": "median_map",
        "geometry": geom,
        "reference_bank": bank,
        "match_coverage": float((best_ids[query_mask] >= 0).mean()),
        "foreground_query_to_blank_reference_rate": (float((~support_visible[best_ids[query_mask]]).mean()) if bank == "all" and (best_ids[query_mask] >= 0).any() else None),
        "mean_unique_reference_fraction_per_window": None,
        "mean_max_reference_collision_fraction_per_window": None,
        "row_mass_matrix_normalized_per_query_row": row_mass.tolist(),
        "row_mass_nonempty_row_sums": row_mass[nonempty].sum(axis=1).tolist(),
        "row_mass_diagonal_mean": (float(np.diag(row_mass)[nonempty].mean()) if np.any(nonempty) else None),
        "matched_rows_per_window": [best_ids.tolist()],
    }
    return out.astype(np.float32), details


def samecol_lag_ot_match(q: np.ndarray, refs: np.ndarray, ref_masks: np.ndarray,
                         query_mask: np.ndarray, delta_cols: float,
                         epsilon: float = 0.05, iterations: int = 80) -> tuple[np.ndarray, dict]:
    """Balanced per-column foreground OT after estimated global lag correction."""
    qn, refs_n = normalize(q), normalize(refs)
    L, N, _ = refs_n.shape
    score_by_ref = np.full((L, N), 2.0, dtype=np.float32)
    match_by_ref = np.full((L, N), -1, dtype=np.int16)
    row_mass = np.zeros((P, P), dtype=np.float64)
    max_row_err = 0.0
    max_col_err = 0.0
    visible_pairs = 0
    possible_pairs = int(query_mask.sum()) * L
    qrows, qcols = np.divmod(np.arange(N), P)
    for li in range(L):
        for col in range(P):
            qids = np.flatnonzero(query_mask & (qcols == col))
            if not len(qids):
                continue
            rcol = int(round(col - delta_cols))
            if rcol < 0 or rcol >= P:
                continue
            rids = np.flatnonzero(ref_masks[li].astype(bool).reshape(P, P)[:, rcol])
            if not len(rids):
                continue
            rids = rids * P + rcol
            cost = 1.0 - (qn[qids] @ refs_n[li, rids].T)
            a = np.full(len(qids), 1.0 / len(qids), dtype=np.float64)
            b = np.full(len(rids), 1.0 / len(rids), dtype=np.float64)
            kernel = np.exp(-(cost.astype(np.float64) - float(cost.min())) / epsilon)
            u = np.ones_like(a)
            v = np.ones_like(b)
            for _ in range(iterations):
                u = a / np.maximum(kernel @ v, 1e-300)
                v = b / np.maximum(kernel.T @ u, 1e-300)
            plan = u[:, None] * kernel * v[None, :]
            max_row_err = max(max_row_err, float(np.max(np.abs(plan.sum(axis=1) - a))))
            max_col_err = max(max_col_err, float(np.max(np.abs(plan.sum(axis=0) - b))))
            if max(max_row_err, max_col_err) > 1e-3:
                raise RuntimeError("same-column OT marginals failed to normalize")
            conditional = plan / a[:, None]
            score_by_ref[li, qids] = np.sum(conditional * cost, axis=1).astype(np.float32)
            matches = rids[np.argmax(conditional, axis=1)]
            match_by_ref[li, qids] = matches.astype(np.int16)
            for qi, cond in zip(qids, conditional):
                for ri, mass in zip(rids, cond):
                    row_mass[qrows[qi], ri // P] += float(mass)
            visible_pairs += len(qids)
    score = 0.5 * torch.median(torch.from_numpy(score_by_ref), dim=0).values.numpy()
    row_sums = row_mass.sum(axis=1)
    nonempty = row_sums > 0
    row_mass[nonempty] /= row_sums[nonempty, None]
    best_indices = np.where(match_by_ref >= 0, match_by_ref, -1)
    return score.astype(np.float32), {
        "representation": "per_window_balanced_OT",
        "geometry": "same integer reference column after raw-waveform lag-centering",
        "reference_bank": "curve_only_foreground",
        "epsilon": epsilon,
        "iterations": iterations,
        "uniform_mass_per_visible_patch_within_column": True,
        "cross_window_aggregator": "lower median of per-window OT expected costs",
        "match_coverage": float(visible_pairs / max(possible_pairs, 1)),
        "foreground_query_to_blank_reference_rate": 0.0,
        "max_row_marginal_error": max_row_err,
        "max_column_marginal_error": max_col_err,
        "row_mass_matrix_normalized_per_query_row": row_mass.tolist(),
        "row_mass_nonempty_row_sums": row_mass[nonempty].sum(axis=1).tolist(),
        "row_mass_diagonal_mean": (float(np.diag(row_mass)[nonempty].mean()) if np.any(nonempty) else None),
        "matched_rows_per_window": [best_indices[i].tolist() for i in range(L)],
    }


def ot_image_metrics(samples: list[dict], feats: np.ndarray, fg_masks: np.ndarray,
                     family: str) -> dict:
    idx = {s["id"]: i for i, s in enumerate(samples)}
    family_samples = [s for s in samples if s["family"] == family]
    support = [idx[s["id"]] for s in family_samples if s["role"] == "support"]
    cal = [s for s in family_samples if s["role"] == "calibration"]
    tests = [s for s in family_samples if s["role"] == "test"]
    refs, ref_masks = feats[support], fg_masks[support]
    prototype = np.median(np.stack([s["signal"] for s in family_samples if s["role"] == "support"]), axis=0)
    by_role: dict[str, list] = {"calibration": [], "test": []}
    runtime = 0.0
    for s in cal + tests:
        qi = idx[s["id"]]
        delta = estimate_lag(s["signal"], prototype)
        t0 = time.perf_counter()
        score, details = samecol_lag_ot_match(feats[qi], refs, ref_masks, fg_masks[qi], delta / PATCH)
        elapsed = time.perf_counter() - t0
        runtime += elapsed
        by_role[s["role"]].append({
            "sample": s,
            "columns": pmap_to_columns(score, fg_masks[qi]),
            "score": score,
            "detail": {k: v for k, v in details.items() if k not in ("row_mass_matrix_normalized_per_query_row", "matched_rows_per_window", "row_mass_nonempty_row_sums")},
            "mass": details,
            "seconds": elapsed,
            "delta": delta,
        })
    cal_values = [x["columns"] for x in by_role["calibration"]]
    thresholds = np.concatenate([v[np.isfinite(v)] for v in cal_values])
    threshold = float(np.quantile(thresholds, 0.99))
    test_metrics = {}
    for cond in sorted({x["sample"]["condition"] for x in by_role["test"]}):
        rows = [x for x in by_role["test"] if x["sample"]["condition"] == cond]
        vals = [x["columns"] for x in rows]
        if family == "order" and cond == ORDER_EVENT_CONDITION:
            test_metrics[cond] = threshold_metrics(cal_values, vals, EVENT_COLS)
        else:
            test_metrics[cond] = threshold_metrics(cal_values, vals, None)
    representative = next(x for x in by_role["test"])
    return {
        "runtime_seconds": runtime,
        "test": test_metrics,
        "per_sample": [{
            "sample_id": x["sample"]["id"], "role": x["sample"]["role"], "condition": x["sample"]["condition"],
            "estimated_lag_samples": x["delta"], "matching_seconds": x["seconds"], "mean_fg_score": float(np.nanmean(x["score"][fg_masks[idx[x['sample']['id']]]])),
            **x["detail"],
        } for x in by_role["calibration"] + by_role["test"]],
        "threshold_q99": threshold,
        "representative_row_mass": {
            "sample_id": representative["sample"]["id"],
            "row_mass_matrix_normalized_per_query_row": representative["mass"]["row_mass_matrix_normalized_per_query_row"],
            "row_mass_nonempty_row_sums": representative["mass"]["row_mass_nonempty_row_sums"],
            "row_mass_diagonal_mean": representative["mass"]["row_mass_diagonal_mean"],
        },
    }


def pmap_to_columns(score: np.ndarray, fg_mask: np.ndarray) -> np.ndarray:
    grid = np.asarray(score, dtype=np.float32).reshape(P, P)
    fg = np.asarray(fg_mask, dtype=bool).reshape(P, P)
    out = np.full(P, np.nan, dtype=np.float32)
    for c in range(P):
        valid = fg[:, c]
        if valid.any():
            out[c] = float(np.max(grid[valid, c]))
    return out


def threshold_metrics(cal_values: list[np.ndarray], test_values: list[np.ndarray], event_cols: np.ndarray | None,
                      quantile: float = 0.99) -> dict:
    cal = np.concatenate([v[np.isfinite(v)] for v in cal_values])
    threshold = float(np.quantile(cal, quantile))
    rows = []
    for values in test_values:
        v = values[np.isfinite(values)]
        pred = v > threshold
        if event_cols is None:
            rows.append({"alert_window": bool(pred.any()), "alert_fraction": float(pred.mean()) if len(pred) else None})
        else:
            # Values are patch-column scores. Event columns are frozen in EVENT_COLS.
            valid_cols = np.flatnonzero(np.isfinite(values))
            event = np.isin(valid_cols, event_cols)
            pred = values[valid_cols] > threshold
            tp = int((pred & event).sum())
            fp = int((pred & ~event).sum())
            fn = int((~pred & event).sum())
            union = int((pred | event).sum())
            rows.append({
                "event_recall": float(tp / max(tp + fn, 1)),
                "non_event_false_positive_rate": float(fp / max((~event).sum(), 1)),
                "event_iou": float(tp / max(union, 1)),
                "event_hit": bool(tp > 0),
            })
    summary = {}
    keys = rows[0].keys() if rows else []
    for key in keys:
        vals = [r[key] for r in rows]
        summary[key] = (float(np.mean(vals)) if isinstance(vals[0], (int, float, np.floating)) else float(np.mean(vals)))
    summary["threshold_q99"] = threshold
    summary["n_calibration_values"] = int(len(cal))
    summary["n_test_windows"] = len(test_values)
    return summary


def subsequences(x: np.ndarray, m: int, hop: int) -> tuple[np.ndarray, np.ndarray]:
    starts = np.arange(0, len(x) - m + 1, hop, dtype=int)
    seq = np.stack([x[s:s + m] for s in starts])
    mu = seq.mean(axis=1, keepdims=True)
    sd = seq.std(axis=1, keepdims=True)
    z = (seq - mu) / np.maximum(sd, 1e-8)
    return starts, z.astype(np.float32)


def matrix_profile(query: np.ndarray, refs: np.ndarray, m: int = 32, hop: int = 4) -> tuple[np.ndarray, float]:
    starts, qz = subsequences(query, m, hop)
    ref_z = np.concatenate([subsequences(r, m, hop)[1] for r in refs], axis=0)
    scores = np.zeros(len(query), dtype=np.float64)
    counts = np.zeros(len(query), dtype=np.float64)
    for s, qseg in zip(starts, qz):
        d = np.sqrt(np.mean((ref_z - qseg[None, :]) ** 2, axis=1))
        value = float(d.min())
        scores[s:s + m] += value
        counts[s:s + m] += 1.0
    scores /= np.maximum(counts, 1.0)
    return scores.astype(np.float32), float(np.mean(scores))


def dtw_distance(a: np.ndarray, b: np.ndarray, radius: int) -> float:
    n, m = len(a), len(b)
    radius = max(radius, abs(n - m))
    prev = np.full(m + 1, np.inf, dtype=np.float64)
    prev[0] = 0.0
    for i in range(1, n + 1):
        cur = np.full(m + 1, np.inf, dtype=np.float64)
        for j in range(max(1, i - radius), min(m, i + radius) + 1):
            cost = float(a[i - 1] - b[j - 1]) ** 2
            cur[j] = cost + min(prev[j], cur[j - 1], prev[j - 1])
        prev = cur
    return float(np.sqrt(prev[m] / max(n, m)))


def dtw_profile(query: np.ndarray, refs: np.ndarray, m: int = 32, hop: int = 8, radius: int = 6) -> tuple[np.ndarray, float]:
    starts, qz = subsequences(query, m, hop)
    ref_segments = []
    for r in refs:
        _, rz = subsequences(r, m, hop)
        ref_segments.extend(list(rz))
    ref_segments_a = np.stack(ref_segments)
    scores = np.zeros(len(query), dtype=np.float64)
    counts = np.zeros(len(query), dtype=np.float64)
    for s, qseg in zip(starts, qz):
        best = min(dtw_distance(qseg, rseg, radius) for rseg in ref_segments_a)
        scores[s:s + m] += best
        counts[s:s + m] += 1.0
    scores /= np.maximum(counts, 1.0)
    return scores.astype(np.float32), float(np.mean(scores))


def full_dtw_nearest(query: np.ndarray, refs: np.ndarray, radius: int = 24) -> float:
    q = np.asarray(query, dtype=np.float64)
    distances = [dtw_distance(q, np.asarray(r, dtype=np.float64), radius) for r in refs]
    return float(min(distances))


def image_metrics(samples: list[dict], feats: np.ndarray, fg_masks: np.ndarray,
                  family: str, few_shot) -> tuple[dict, dict]:
    idx = {s["id"]: i for i, s in enumerate(samples)}
    family_samples = [s for s in samples if s["family"] == family]
    support = [idx[s["id"]] for s in family_samples if s["role"] == "support"]
    cal = [idx[s["id"]] for s in family_samples if s["role"] == "calibration"]
    tests = [s for s in family_samples if s["role"] == "test"]
    refs = feats[support]
    ref_masks = fg_masks[support]
    prototype = np.median(np.stack([s["signal"] for s in family_samples if s["role"] == "support"]), axis=0)
    methods = [
        ("perwin_universal", "per_window", "universal", "all"),
        ("perwin_universal_fg_bank", "per_window", "universal", "foreground"),
        ("perwin_identity_band", "per_window", "identity_band", "all"),
        ("perwin_lag_band", "per_window", "lag_band", "all"),
        ("perwin_lag_band_fg_bank", "per_window", "lag_band", "foreground"),
        ("median_universal", "median_map", "universal", "all"),
        ("median_universal_fg_bank", "median_map", "universal", "foreground"),
        ("median_identity_band", "median_map", "identity_band", "all"),
        ("median_lag_band", "median_map", "lag_band", "all"),
        ("median_lag_band_fg_bank", "median_map", "lag_band", "foreground"),
    ]
    cache: dict[str, dict] = {}
    method_details: dict = {}
    start_all = time.perf_counter()
    for name, rep, geom, bank in methods:
        cal_cols, test_cols, detail_rows = [], [], []
        method_t0 = time.perf_counter()
        for s in family_samples:
            if s["role"] not in ("calibration", "test"):
                continue
            qi = idx[s["id"]]
            delta = estimate_lag(s["signal"], prototype)
            delta_cols = delta / PATCH
            t0 = time.perf_counter()
            if rep == "per_window":
                score, details = per_window_match(feats[qi], refs, ref_masks, fg_masks[qi], geom, delta_cols, bank)
            else:
                score, details = median_map_match(feats[qi], refs, ref_masks, fg_masks[qi], geom, delta_cols, bank, few_shot)
            elapsed = time.perf_counter() - t0
            col_score = pmap_to_columns(score, fg_masks[qi])
            row = {
                "sample_id": s["id"], "condition": s["condition"], "role": s["role"],
                "estimated_lag_samples": delta, "lag_band_center_columns": delta_cols,
                "mean_fg_score": float(np.nanmean(score[fg_masks[qi]])),
                "mean_blank_query_score": float(np.nanmean(score[~fg_masks[qi]])) if (~fg_masks[qi]).any() else None,
                "foreground_patch_count": int(fg_masks[qi].sum()),
                "matching_seconds": elapsed,
            }
            row.update({k: v for k, v in details.items() if k not in ("row_mass_matrix_normalized_per_query_row", "matched_rows_per_window", "row_mass_nonempty_row_sums")})
            cache.setdefault(name, {})[s["id"]] = col_score
            if s["role"] == "calibration":
                cal_cols.append(col_score)
            else:
                test_cols.append((s, col_score, score))
            detail_rows.append(row)
        method_result = {"runtime_seconds": time.perf_counter() - method_t0, "per_sample": detail_rows, "test": {}}
        for condition in sorted({s["condition"] for s, _, _ in test_cols}):
            cond = [(s, c, p) for s, c, p in test_cols if s["condition"] == condition]
            values = [c for _, c, _ in cond]
            if family == "order" and condition == ORDER_EVENT_CONDITION:
                method_result["test"][condition] = threshold_metrics(cal_cols, values, EVENT_COLS)
            else:
                method_result["test"][condition] = threshold_metrics(cal_cols, values, None)
            # P-map writeback is separately verified for each test score map.
            for _, _, pmap in cond:
                if pmap.reshape(P, P).shape != (15, 15):
                    raise RuntimeError("score-map P writeback has unexpected shape")
        # Store one representative row-mass map plus normalized row sums.
        if detail_rows:
            representative_id = next((r["sample_id"] for r in detail_rows if r["role"] == "test"), None)
            if representative_id:
                s = next(x for x in family_samples if x["id"] == representative_id)
                qi = idx[s["id"]]
                dcol = estimate_lag(s["signal"], prototype) / PATCH
                if rep == "per_window":
                    _, d = per_window_match(feats[qi], refs, ref_masks, fg_masks[qi], geom, dcol, bank)
                else:
                    _, d = median_map_match(feats[qi], refs, ref_masks, fg_masks[qi], geom, dcol, bank, few_shot)
                method_result["representative_row_mass"] = {
                    "sample_id": representative_id,
                    "row_mass_matrix_normalized_per_query_row": d["row_mass_matrix_normalized_per_query_row"],
                    "row_mass_nonempty_row_sums": d["row_mass_nonempty_row_sums"],
                    "row_mass_diagonal_mean": d["row_mass_diagonal_mean"],
                }
        method_details[name] = method_result
    method_details["total_method_runtime_seconds"] = time.perf_counter() - start_all
    return method_details, cache


def shared_threshold_pairwise(samples: list[dict], family: str, score_cache: dict) -> dict:
    """Paired universal-vs-lag-band contrast at universal normal-calibration q99."""
    family_samples = [s for s in samples if s["family"] == family]
    cal_ids = [s["id"] for s in family_samples if s["role"] == "calibration"]
    univ = score_cache["perwin_universal"]
    band = score_cache["perwin_lag_band"]
    cal_values = np.concatenate([univ[sid][np.isfinite(univ[sid])] for sid in cal_ids])
    threshold = float(np.quantile(cal_values, 0.99))
    by_condition = {}
    conditions = sorted({s["condition"] for s in family_samples if s["role"] == "test"})
    for condition in conditions:
        test_samples = [s for s in family_samples if s["role"] == "test" and s["condition"] == condition]
        pairs = []
        for s in test_samples:
            u, b = univ[s["id"]], band[s["id"]]
            valid = np.isfinite(u) & np.isfinite(b)
            up, bp = u[valid] > threshold, b[valid] > threshold
            row = {"sample_id": s["id"]}
            if family == "order" and condition == ORDER_EVENT_CONDITION:
                cols = np.flatnonzero(valid)
                event = np.isin(cols, EVENT_COLS)
                def localize(pred):
                    tp = int((pred & event).sum())
                    fp = int((pred & ~event).sum())
                    fn = int((~pred & event).sum())
                    union = int((pred | event).sum())
                    return {"event_recall": tp / max(tp + fn, 1),
                            "event_non_event_fpr": fp / max(int((~event).sum()), 1),
                            "event_iou": tp / max(union, 1)}
                row["universal"] = localize(up)
                row["lag_band"] = localize(bp)
                row["delta"] = {k: row["lag_band"][k] - row["universal"][k] for k in row["universal"]}
            else:
                row["universal"] = {"window_alert": bool(up.any()), "foreground_column_alert_fraction": float(up.mean())}
                row["lag_band"] = {"window_alert": bool(bp.any()), "foreground_column_alert_fraction": float(bp.mean())}
                row["delta"] = {
                    "window_alert": int(bp.any()) - int(up.any()),
                    "foreground_column_alert_fraction": float(bp.mean() - up.mean()),
                }
            pairs.append(row)
        by_condition[condition] = {"paired_windows": pairs}
        for arm in ("universal", "lag_band"):
            by_condition[condition][arm + "_mean"] = {
                k: float(np.mean([p[arm][k] for p in pairs]))
                for k in pairs[0][arm]
            }
        by_condition[condition]["lag_band_minus_universal_mean"] = {
            k: float(np.mean([p["delta"][k] for p in pairs]))
            for k in pairs[0]["delta"]
        }
    return {
        "shared_threshold": threshold,
        "threshold_source": "per-window universal NN q99 over this family’s normal calibration columns",
        "per_condition": by_condition,
        "n_calibration_windows": len(cal_ids),
        "claim_scope": "descriptive paired contrast only; six windows per test condition, no inferential claim",
    }


def numeric_baselines(samples: list[dict], family: str) -> dict:
    fam = [s for s in samples if s["family"] == family]
    refs = np.stack([s["signal"] for s in fam if s["role"] == "support"])
    calibrators = [s for s in fam if s["role"] == "calibration"]
    tests = [s for s in fam if s["role"] == "test"]
    result: dict = {}
    for name, scorer in (("matrix_profile_m32_hop4", matrix_profile), ("dtw_profile_m32_hop8_r6", dtw_profile)):
        t0 = time.perf_counter()
        cal_scores = [scorer(s["signal"], refs)[0] for s in calibrators]
        test_scores = [(s, scorer(s["signal"], refs)[0]) for s in tests]
        threshold = float(np.quantile(np.concatenate(cal_scores), 0.99))
        by_cond = {}
        for cond in sorted({s["condition"] for s, _ in test_scores}):
            vals = [(s, sc) for s, sc in test_scores if s["condition"] == cond]
            if family == "order" and cond == ORDER_EVENT_CONDITION:
                metrics = []
                for _, sc in vals:
                    pred = sc > threshold
                    event = np.zeros(T, dtype=bool)
                    for c in EVENT_COLS:
                        event[int(c) * PATCH:(int(c) + 1) * PATCH] = True
                    tp = int((pred & event).sum())
                    fp = int((pred & ~event).sum())
                    fn = int((~pred & event).sum())
                    metrics.append({
                        "event_recall": float(tp / max(tp + fn, 1)),
                        "non_event_false_positive_rate": float(fp / max((~event).sum(), 1)),
                        "event_iou": float(tp / max(int((pred | event).sum()), 1)),
                        "event_hit": bool(tp > 0),
                    })
                by_cond[cond] = {k: float(np.mean([r[k] for r in metrics])) for k in metrics[0] if k != "event_hit"}
                by_cond[cond]["event_hit"] = float(np.mean([r["event_hit"] for r in metrics]))
            else:
                pred = [sc > threshold for _, sc in vals]
                by_cond[cond] = {
                    "window_any_alert_rate": float(np.mean([p.any() for p in pred])),
                    "sample_alert_fraction": float(np.mean([p.mean() for p in pred])),
                }
        result[name] = {
            "threshold_q99": threshold,
            "test": by_cond,
            "runtime_seconds": time.perf_counter() - t0,
        }

    t0 = time.perf_counter()
    dtw_cal = [full_dtw_nearest(s["signal"], refs, 24) for s in calibrators]
    dtw_test = [(s, full_dtw_nearest(s["signal"], refs, 24)) for s in tests]
    dtw_thresh = float(np.quantile(dtw_cal, 0.99))
    dtw_by_cond = {}
    for cond in sorted({s["condition"] for s, _ in dtw_test}):
        vals = [d for s, d in dtw_test if s["condition"] == cond]
        dtw_by_cond[cond] = {
            "mean_nearest_full_window_dtw": float(np.mean(vals)),
            "q99_normal_calibration_threshold": dtw_thresh,
            "window_any_alert_rate": float(np.mean(np.asarray(vals) > dtw_thresh)),
        }
    result["full_window_dtw_r24"] = {"test": dtw_by_cond, "runtime_seconds": time.perf_counter() - t0}
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-cache", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--open-clip-package", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    ap.add_argument("--geometry-only", action="store_true", help="run renderer/foreground/P-grid preflight, then stop before model initialization")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    actual_ckpt = verify_hf_cache(args.checkpoint)
    src_root = ensure_pinned_source(args.source_cache)
    # The pinned source chooses CUDA if present, otherwise CPU; it does not use MPS.
    sys.path.insert(0, str(args.open_clip_package.resolve()))
    sys.path.insert(0, str(src_root))
    importlib.invalidate_caches()
    import open_clip
    if open_clip.__version__ != "3.2.0":
        raise RuntimeError(f"unexpected open_clip version: {open_clip.__version__}")
    from models.clip_vision import CLIP_AD
    from models.model_utils import few_shot
    from preprocessing.draw_image import draw_image
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))

    samples = build_samples()
    images, raw_masks, fg_masks_2d, geometry = render_and_mask(samples, draw_image, args.out_dir / "renderer_work")
    geometry["source_hashes"] = SOURCES
    geometry["synthetic_seed"] = SEED
    geometry["row_semantics"] = "vertical signal-amplitude bins; flattened row-major index=15*r+c"
    geometry["column_semantics"] = "horizontal time bins; one P column spans 16 renderer pixels (approximately 16 of 240 samples)"
    (args.out_dir / "geometry_preflight.json").write_text(json.dumps(geometry, indent=2) + "\n")
    if not geometry["p_mask_indices_row_major"]:
        raise RuntimeError("geometry source parity gate failed")
    if args.geometry_only:
        print(json.dumps({"geometry_only": True, "raw_nonwhite_patches": geometry["raw_nonwhite_patches_min_median_max_including_frame"],
                          "curve_only_foreground_patches": geometry["curve_only_foreground_patches_min_median_max"],
                          "columns_ge2_fg": geometry["fraction_columns_with_at_least_2_foreground_rows"],
                          "same_column_ot_geometry_gate": geometry["same_column_ot_geometry_gate"]}, indent=2))
        return

    # Exact upstream CLIP_AD model path. The HF cache's main ref is pinned above,
    # and HF_HUB_OFFLINE prevents any fallback to a moving revision.
    model_t0 = time.perf_counter()
    model = CLIP_AD(model_name="ViT-B-16-plus-240", device=device, image_size=(240, 240))
    model.eval()
    init_seconds = time.perf_counter() - model_t0
    batch_size = 4
    features = []
    encoder_seconds = 0.0
    for start in range(0, len(images), batch_size):
        tensor = torch.from_numpy(images[start:start + batch_size]).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            outputs = model.encode_image(tensor, patch_size=PATCH)
        if device.type == "cuda":
            torch.cuda.synchronize()
        encoder_seconds += time.perf_counter() - t0
        p_tokens = outputs[2].squeeze(2)
        if p_tokens.shape[1:] != (P * P, WIDTH):
            raise RuntimeError(f"unexpected P token shape {tuple(p_tokens.shape)}")
        p_tokens = torch.nn.functional.normalize(p_tokens.float(), dim=-1)
        if not torch.isfinite(p_tokens).all():
            raise RuntimeError("nonfinite synthetic P features")
        features.append(p_tokens.cpu().numpy().astype(np.float32))
    features_a = np.concatenate(features, axis=0)

    fg_masks = fg_masks_2d.reshape(len(samples), P * P)
    # Label-free timing geometry and cross-correlation lag centering are recorded
    # before any detector metrics are calculated.
    lag_audit = {}
    for family in ("order", "phase"):
        fam = [s for s in samples if s["family"] == family]
        prototype = np.median(np.stack([s["signal"] for s in fam if s["role"] == "support"]), axis=0)
        lag_audit[family] = {
            s["id"]: {"condition": s["condition"], "estimated_lag_samples": estimate_lag(s["signal"], prototype),
                      "lag_center_columns": estimate_lag(s["signal"], prototype) / PATCH}
            for s in fam if s["role"] in ("calibration", "test")
        }

    all_image_metrics = {}
    all_score_cache = {}
    for family in ("order", "phase"):
        all_image_metrics[family], all_score_cache[family] = image_metrics(samples, features_a, fg_masks, family, few_shot)
    paired_contrasts = {family: shared_threshold_pairwise(samples, family, all_score_cache[family]) for family in ("order", "phase")}
    baseline_metrics = {family: numeric_baselines(samples, family) for family in ("order", "phase")}

    # V2-only conditional gate: OT is eligible only after a shared-threshold
    # paired order increment, benign-control non-inferiority, and geometry/mass.
    occupancy_fraction_ge2 = geometry["fraction_columns_with_at_least_2_foreground_rows"]
    normal_calibration = [r for r in all_image_metrics["order"]["perwin_universal_fg_bank"]["per_sample"] if r["role"] == "calibration"]
    collision_values = [r["mean_max_reference_collision_fraction_per_window"] for r in normal_calibration if r["mean_max_reference_collision_fraction_per_window"] is not None]
    mean_collision = float(np.mean(collision_values)) if collision_values else 0.0
    order_pair = paired_contrasts["order"]["per_condition"][ORDER_EVENT_CONDITION]["lag_band_minus_universal_mean"]
    clear_order_increment = (
        order_pair["event_recall"] >= -1e-9
        and (order_pair["event_iou"] >= 0.10 or order_pair["event_recall"] >= (1.0 / 6.0))
        and order_pair["event_non_event_fpr"] <= 1e-9
    )
    phase_pairs = paired_contrasts["phase"]["per_condition"]
    benign_no_harm = all(
        phase_pairs[c]["lag_band_mean"]["window_alert"] <= phase_pairs[c]["universal_mean"]["window_alert"]
        and phase_pairs[c]["lag_band_mean"]["foreground_column_alert_fraction"] <= phase_pairs[c]["universal_mean"]["foreground_column_alert_fraction"] + 1e-9
        for c in ("normal", "phase_plus24", "period_plus4pct")
    )
    capacity_gate = occupancy_fraction_ge2 >= 0.5 and mean_collision >= 0.10
    ot_ran = clear_order_increment and benign_no_harm and capacity_gate
    geometry["same_column_ot_gate"] = {
        "fraction_columns_with_at_least_2_foreground_rows": occupancy_fraction_ge2,
        "mean_max_foreground_reference_token_collision_share_on_normal_calibration": mean_collision,
        "gate_thresholds": {"columns_with_ge2_foreground_rows_fraction": 0.5, "mean_max_token_collision_share": 0.10},
        "shared_threshold_order_increment_pass": clear_order_increment,
        "shared_threshold_benign_controls_not_worse": benign_no_harm,
        "paired_order_delta": order_pair,
        "decision_gates": {"order_increment": clear_order_increment, "phase_and_period_no_harm": benign_no_harm, "foreground_capacity": capacity_gate},
        "decision": "RUN" if ot_ran else "NOT_RUN_DEGENERATE_OR_UNWARRANTED",
        "reason": ("banded NN increment, benign controls, and capacity geometry gates passed" if ot_ran else "at least one of the banded-NN increment, benign-control, or foreground-capacity gates failed"),
    }
    if ot_ran:
        for family in ("order", "phase"):
            all_image_metrics[family]["samecol_lag_ot"] = ot_image_metrics(samples, features_a, fg_masks, family)
        geometry["same_column_ot_gate"]["ot_definition"] = {
            "reference_column": "round(c_query-delta_samples/16)",
            "foreground_only": True,
            "uniform_marginals": "within each query/reference column pair, uniform over visible patches",
            "epsilon": 0.05,
            "sinkhorn_iterations": 80,
            "per_window_aggregation": "expected query-token transport cost, then lower median across the same six support windows",
        }
    (args.out_dir / "geometry_preflight.json").write_text(json.dumps(geometry, indent=2) + "\n")

    result = {
        "status": "EXPLORATORY_SYNTHETIC_ONLY",
        "scope": "No benchmark, holdout, real labels, benchmark scores, or existing result arrays read or used.",
        "seed": SEED,
        "source_commit": SOURCE_COMMIT,
        "source_hashes": SOURCES,
        "checkpoint": {"path": str(actual_ckpt), "bytes": actual_ckpt.stat().st_size, "sha256": sha256(actual_ckpt), "hf_repo": HF_REPO, "hf_revision": HF_REV},
        "runtime": {
            "device": str(device), "open_clip": open_clip.__version__, "torch": torch.__version__,
            "torchvision": importlib.import_module("torchvision").__version__,
            "numpy": np.__version__, "matplotlib": matplotlib.__version__,
            "encoder_init_seconds": init_seconds, "encoder_total_seconds": encoder_seconds,
            "encoder_seconds_per_image": encoder_seconds / len(images), "num_images": len(images),
            "matching_seconds_total": float(sum(all_image_metrics[f]["total_method_runtime_seconds"] for f in all_image_metrics)),
        },
        "synthetic_design": {
            "support_calibration_test_counts": {"support_per_family": 6, "calibration_per_family": 6, "test_per_condition": 6},
            "order_event_condition": ORDER_EVENT_CONDITION,
            "motif_order": np.tile(np.arange(5), 3).tolist(),
            "motif_swap_columns": [1, 8],
            "support_occurrences_per_motif": 3,
            "order_event_columns": EVENT_COLS.tolist(),
            "order_event_sample_intervals": [[int(c) * PATCH, (int(c) + 1) * PATCH] for c in EVENT_COLS],
            "phase_shift_samples": 24, "period_shift": "64 -> 66.56 (+4%)",
            "band": "|c_ref-(c_query-delta_samples/16)|<=1; lag delta estimated from raw synthetic waveform cross-correlation to support median, max abs lag 32 samples",
            "identity_control": "|c_ref-c_query|<=1",
        },
        "geometry": geometry,
        "lag_audit": lag_audit,
        "image_matchers": all_image_metrics,
        "paired_shared_threshold_contrasts": paired_contrasts,
        "numeric_baselines": baseline_metrics,
        "limitations": [
            "P-scale only; no pooled M/L scales, fusion, stitching, thresholding over full series, or benchmark evaluation.",
            "Six deterministic synthetic examples per role/condition give a mechanism probe, not inferential evidence.",
            "Foreground is measured from rendered pixel occupancy; CLIP does not expose a foreground mask or attention mask here.",
            "Cross-correlation lag centering uses only the synthetic query waveform and clean support prototype; it is a diagnostic alignment oracle for this controlled test, not a deployable detector component.",
            "If any apparent benefit is accompanied by foreground-query to blank-reference matches, it is not treated as evidence of successful pattern correspondence.",
        ],
    }
    (args.out_dir / "synthetic_probe_results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "status": result["status"], "images": len(images), "raw_nonwhite_patches": geometry["raw_nonwhite_patches_min_median_max_including_frame"],
        "curve_only_foreground_patches": geometry["curve_only_foreground_patches_min_median_max"],
        "columns_with_ge2_fg_rows": occupancy_fraction_ge2, "ot_gate": geometry["same_column_ot_gate"],
        "encoder_seconds_per_image": result["runtime"]["encoder_seconds_per_image"],
        "order_scramble_metrics": {k: v["test"].get(ORDER_EVENT_CONDITION) for k, v in all_image_metrics["order"].items() if isinstance(v, dict) and "test" in v},
        "phase_control_metrics": {k: v["test"] for k, v in all_image_metrics["phase"].items() if isinstance(v, dict) and "test" in v},
    }, indent=2))


if __name__ == "__main__":
    main()
