"""Frozen VLM4TS encoder and production image renderer for G2.

Inputs are already reference-scaled to [0, 1]. This module deliberately keeps
rendering, masked-view construction, model extraction, and fixture evidence in
one place so callers cannot silently use different transforms between arms.
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


WINDOW = 240
PATCH = 16
NCOL = 15
NROW = 15
INK_EPS = 1e-12


def _sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _unit_ln(x: torch.Tensor) -> torch.Tensor:
    # Affine-free layer norm, epsilon fixed by the frozen G2 amendment.
    return F.layer_norm(x, (x.shape[-1],), weight=None, bias=None, eps=1e-5)


def _ink_weights(image: np.ndarray) -> np.ndarray:
    """Count RGB pixels with any channel byte below white in each 16x16 patch."""
    u8 = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    nonwhite = np.any(u8 < 255, axis=0)
    counts = nonwhite.reshape(NROW, PATCH, NCOL, PATCH).sum(axis=(1, 3))
    # Normalize independently in each image column. Blank columns receive
    # uniform 1/15 row weights. Shape is [row,column].
    sums = counts.sum(axis=0, keepdims=True)
    out = np.divide(counts, np.maximum(sums, 1), dtype=np.float32)
    blank = sums[0] == 0
    out[:, blank] = 1.0 / NROW
    return out.astype(np.float32)


def _pool_by_column(tokens: torch.Tensor, weights: np.ndarray) -> torch.Tensor:
    """Pool [225,D] tokens into 15 column vectors using ink-count weights."""
    # token ordering is row-major: row * 15 + column
    grid = tokens.reshape(NROW, NCOL, -1)
    wg = torch.as_tensor(weights, device=tokens.device, dtype=tokens.dtype)
    sums = (grid * wg[:, :, None]).sum(dim=0)
    den = wg.sum(dim=0)
    pooled = sums / den.clamp_min(INK_EPS)[:, None]
    blank = den <= 0
    if bool(blank.any()):
        pooled[blank] = grid[:, blank].mean(dim=0)
    return F.normalize(pooled, dim=-1)


class Encoder:
    """Production renderer plus frozen ViT-B-16-plus-240 GPU feature extractor.

    Args:
        device: Inference device; defaults to CUDA and fails closed if absent.
        batch_size: Number of unique rendered images per transformer forward.
        model: Optional already-created CLIP_AD wrapper, useful for harnesses.
        source_root: Upstream VLM4TS source root. The remote default is
            ``~/vlm4ts_phase_r/VLM4TS/src``.
    """

    def __init__(self, device: str | torch.device = "cuda", batch_size: int = 16,
                 model: Any = None, source_root: str | os.PathLike | None = None):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("G2 encoder requires the authorized CUDA device")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = int(batch_size)
        root = pathlib.Path(source_root or "~/vlm4ts_phase_r/VLM4TS/src").expanduser()
        if model is None:
            if not root.exists():
                raise FileNotFoundError(f"VLM4TS source tree not found: {root}")
            sys.path.insert(0, str(root))
            from models.clip_vision import CLIP_AD
            model = CLIP_AD(model_name="ViT-B-16-plus-240", device=self.device)
        self.wrapper = model
        self.wrapper.to(self.device).eval()
        self.model = getattr(model, "model", model)
        self._last_stats: dict[str, Any] = {}

    @staticmethod
    def render(window: np.ndarray, series_id: str = "g2", save_path: str = ".") -> np.ndarray:
        """Render a single scaled 240-sample window with pinned production args."""
        from preprocessing.draw_image import draw_image
        x = np.asarray(window, dtype=np.float64)
        if x.shape != (WINDOW,) or not np.isfinite(x).all():
            raise ValueError("window must be finite with shape [240]")
        img, _ = draw_image(
            series_id, str(save_path), x, np.arange(WINDOW),
            anomaly_intervals=None, override=True, save_image=False,
            image_size=(240, 240), dpi=100,
            plot_params=("-", 1, "*", 0.1, "black", (0, 1)),
            transform_type="line",
        )
        if img.shape != (3, 240, 240):
            raise RuntimeError(f"production renderer returned unexpected image shape {img.shape}")
        return np.ascontiguousarray(img, dtype=np.float32)

    @staticmethod
    def masked_windows(window: np.ndarray, median_fill: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Build 15 median-filled and shoulder-interpolated masked windows."""
        x = np.asarray(window, dtype=np.float64)
        if x.shape != (WINDOW,) or not np.isfinite(x).all():
            raise ValueError("window must be finite with shape [240]")
        if not np.isfinite(median_fill):
            raise ValueError("median_fill must be finite")
        med, linear = [], []
        for c in range(NCOL):
            lo, hi = max(0, PATCH * c - PATCH), min(WINDOW, PATCH * (c + 1) + PATCH)
            a, b = x.copy(), x.copy()
            a[lo:hi] = median_fill
            if lo == 0:
                left = None
            else:
                left = x[lo - 1]
            if hi == WINDOW:
                right = None
            else:
                right = x[hi]
            if left is None and right is None:
                fill = np.full(hi - lo, median_fill)
            elif left is None:
                fill = np.full(hi - lo, right)
            elif right is None:
                fill = np.full(hi - lo, left)
            else:
                fill = np.linspace(left, right, hi - lo + 2, dtype=np.float64)[1:-1]
            b[lo:hi] = fill
            med.append(a)
            linear.append(b)
        return med, linear

    def _extract_batch(self, images: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.from_numpy(np.ascontiguousarray(images)).to(self.device, non_blocking=True)
        captured: list[torch.Tensor] = []
        block = self.model.visual.transformer.resblocks[2]
        hook = block.register_forward_hook(lambda _m, _i, out: captured.append(out[0] if isinstance(out, tuple) else out))
        try:
            with torch.inference_mode():
                _, final = self.model.encode_image(x)
        finally:
            hook.remove()
        if not captured:
            raise RuntimeError("B3 hook did not capture transformer block output")
        # B3 is the third residual block, excluding the class token.
        b3 = _unit_ln(captured[0][:, 1:, :])
        final = final
        # B0 is CLIP's convolutional patch embedding before positional/class
        # embeddings, pre-transformer normalization, and all attention blocks.
        b0 = self.model.visual.conv1(x).flatten(2).transpose(1, 2)
        b0 = _unit_ln(b0)
        return b0, b3, final, x

    def encode(self, windows: np.ndarray, median_fill: float) -> dict[str, Any]:
        """Encode scaled windows; return pooled morphologies and context arms.

        Main keys ``b0``, ``b3``, ``final`` have shape [n,15,896]. Context keys
        ``ctx``, ``linear_ctx``, and ``unmasked_ctx`` have shape [n,15,1792].
        ``patch_b3`` and ``patch_final`` retain unpooled [n,225,896] features;
        ``ink_weights`` is [n,15,15] normalized over rows, in [row,column] order.
        """
        arr = np.asarray(windows, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != WINDOW or not np.isfinite(arr).all():
            raise ValueError("windows must be finite scaled samples with shape [n,240]")
        n = arr.shape[0]
        if n == 0:
            raise ValueError("at least one window is required")
        t_start = time.perf_counter()
        render_start = time.perf_counter()
        # Map exact pixel bytes to a single inference item; repeated masked
        # rasters are safely deduplicated without changing image results.
        unique: list[np.ndarray] = []
        keys: dict[bytes, int] = {}
        item_ids = np.empty((n, 1 + 2 * NCOL), dtype=np.int64)
        for i, w in enumerate(arr):
            candidates = [w]
            med, lin = self.masked_windows(w, float(median_fill))
            candidates.extend(med)
            candidates.extend(lin)
            for j, candidate in enumerate(candidates):
                im = self.render(candidate)
                key = np.ascontiguousarray(im).tobytes()
                idx = keys.get(key)
                if idx is None:
                    idx = len(unique)
                    keys[key] = idx
                    unique.append(im)
                item_ids[i, j] = idx
        render_s = time.perf_counter() - render_start
        images = np.stack(unique)
        out_b0: list[torch.Tensor] = []
        out_b3: list[torch.Tensor] = []
        out_final: list[torch.Tensor] = []
        fwd_calls = 0
        gpu_start = time.perf_counter()
        peak_before = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        with torch.inference_mode():
            for i in range(0, len(images), self.batch_size):
                b0, b3, final, _ = self._extract_batch(images[i:i + self.batch_size])
                # Keep the full 31-view bank on host memory. This caps GPU
                # residency at one forward batch even for long series.
                out_b0.append(b0.detach().cpu())
                out_b3.append(b3.detach().cpu())
                out_final.append(final.detach().cpu())
                fwd_calls += 1
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        gpu_s = time.perf_counter() - gpu_start
        b0_all = torch.cat(out_b0)
        b3_all = torch.cat(out_b3)
        final_all = torch.cat(out_final)
        # Convert only gathered feature vectors to the caller's CPU result.
        pooled_b0, pooled_b3, pooled_final, ink_all = [], [], [], []
        for i in range(n):
            ids = item_ids[i]
            original = int(ids[0])
            image = unique[original]
            ink = _ink_weights(image)
            ink_all.append(ink)
            pooled_b0.append(_pool_by_column(b0_all[original], ink))
            pooled_b3.append(_pool_by_column(b3_all[original], ink))
            pooled_final.append(_pool_by_column(final_all[original], ink))
        # Each context side averages all 15 rows and columns strictly on that
        # side of target column c; then each side vector is independently L2
        # normalized before concatenation.
        def context(ids_row: np.ndarray, c: int, fill_id: int) -> torch.Tensor:
            z = final_all[int(ids_row[fill_id])].reshape(NROW, NCOL, -1)
            left_end = max(0, c - 1)
            right_start = min(NCOL, c + 2)
            left = z[:, :left_end].reshape(-1, z.shape[-1]).mean(0) if left_end else torch.zeros(z.shape[-1], device=z.device)
            right = z[:, right_start:].reshape(-1, z.shape[-1]).mean(0) if right_start < NCOL else torch.zeros(z.shape[-1], device=z.device)
            return torch.cat([F.normalize(left, dim=0), F.normalize(right, dim=0)])
        ctx, linear_ctx, unmasked_ctx = [], [], []
        for i in range(n):
            row = item_ids[i]
            cctx, clin, cun = [], [], []
            for c in range(NCOL):
                cctx.append(context(row, c, 1 + c))
                clin.append(context(row, c, 1 + NCOL + c))
                cun.append(context(row, c, 0))
            ctx.append(torch.stack(cctx))
            linear_ctx.append(torch.stack(clin))
            unmasked_ctx.append(torch.stack(cun))
        result = {
            "b0": torch.stack(pooled_b0).cpu().numpy().astype(np.float32),
            "b3": torch.stack(pooled_b3).cpu().numpy().astype(np.float32),
            "final": torch.stack(pooled_final).cpu().numpy().astype(np.float32),
            "ctx": torch.stack(ctx).cpu().numpy().astype(np.float32),
            "linear_ctx": torch.stack(linear_ctx).cpu().numpy().astype(np.float32),
            "unmasked_ctx": torch.stack(unmasked_ctx).cpu().numpy().astype(np.float32),
            "patch_b3": b3_all[item_ids[:, 0]].cpu().numpy().astype(np.float32),
            "patch_final": final_all[item_ids[:, 0]].cpu().numpy().astype(np.float32),
            "ink_weights": np.stack(ink_all).astype(np.float32),
        }
        output_bytes = sum(v.nbytes for v in result.values())
        peak = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0
        self._last_stats = {
            "render_seconds": float(render_s), "gpu_seconds": float(gpu_s),
            "total_seconds": float(time.perf_counter() - t_start),
            "unique_rendered_images": int(len(images)), "deduplicated_images": int(n * (1 + 2 * NCOL) - len(images)),
            "forward_calls": int(fwd_calls), "forwarded_images": int(len(images)),
            "batch_size": self.batch_size, "input_tensor_bytes": int(images.nbytes),
            "returned_feature_bytes": int(output_bytes),
            "gpu_peak_allocated_bytes": int(max(peak, peak_before)),
        }
        return result

    @property
    def stats(self) -> dict[str, Any]:
        """Timing, inference, and memory accounting for the most recent encode."""
        return dict(self._last_stats)

    def fixture_evidence(self, median_fill: float = 0.5, seed: int = 7100) -> dict[str, Any]:
        """Return pixel parity and B0/B3 drift evidence for a deterministic fixture."""
        rng = np.random.default_rng(seed)
        base = np.full(WINDOW, 0.5, dtype=np.float64)
        t = np.arange(16)
        motif = 0.5 + 0.18 * np.sin(2 * np.pi * t / 16)
        base[112:128] = motif
        flank_a, flank_b = base.copy(), base.copy()
        flank_a[:80] = np.linspace(0.15, 0.35, 80)
        flank_a[160:] = np.linspace(0.65, 0.85, 80)
        flank_b[:80] = np.linspace(0.85, 0.65, 80)
        flank_b[160:] = np.linspace(0.35, 0.15, 80)
        hidden_a, hidden_b = base.copy(), base.copy()
        hidden_a[112:128] = 0.25 + 0.2 * np.sin(2 * np.pi * t / 16)
        hidden_b[112:128] = 0.75 - 0.2 * np.sin(2 * np.pi * t / 16)
        allw = [flank_a, flank_b, hidden_a, hidden_b]
        med_rasters = []
        hashes = []
        for w in allw:
            masked, _ = self.masked_windows(w, median_fill)
            # center column 7 masks indices 96..144, including the complete
            # motif and guards, under the frozen fixed-scaling rule.
            image = self.render(masked[7])
            med_rasters.append(image)
            hashes.append(_sha256(image[:, :, PATCH * 7:PATCH * 8]))
        # Equal motif plus distant flank changes, and changed hidden centers
        # with fixed surviving flanks, both require byte-identical target rasters.
        local_equal = bool(np.array_equal(med_rasters[0][:, :, PATCH * 7:PATCH * 8],
                                          med_rasters[1][:, :, PATCH * 7:PATCH * 8]))
        hidden_equal = bool(np.array_equal(med_rasters[2], med_rasters[3]))
        images = np.stack(med_rasters)
        b0, b3, _, _ = self._extract_batch(images)
        # Compare patch-token cosine drift after affine-free LN, with B0 and B3
        # evaluated at the center patch column for each raster pair.
        def drift(z: torch.Tensor) -> float:
            a, b = z[0].reshape(15, 15, -1)[:, 7].mean(0), z[1].reshape(15, 15, -1)[:, 7].mean(0)
            return float((1 - F.cosine_similarity(a[None], b[None])).item())
        return {
            "seed": int(seed), "target_column": 7,
            "matched_motif_distant_flanks_pixel_equal": local_equal,
            "matched_motif_pixel_sha256": hashes[:2],
            "different_hidden_centers_fixed_flanks_pixel_equal": hidden_equal,
            "hidden_center_pixel_sha256": hashes[2:],
            "b0_center_feature_cosine_drift": drift(b0),
            "b3_center_feature_cosine_drift": drift(b3),
            "fixture_forward_calls": 1, "fixture_images": 4,
        }
