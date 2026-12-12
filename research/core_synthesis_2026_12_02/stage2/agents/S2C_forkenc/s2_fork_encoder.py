"""Forward-fork ViT encoder and temporal/pixel/patch intervention helpers.

The no-intervention path delegates to i96_core.Encoder unchanged.  Masks use
zero-based patch-token IDs (CLS is separate), and True means attention blocked.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

import i96_core as core


@dataclass(frozen=True)
class Footprint:
    pixel_columns: np.ndarray
    patch_columns: np.ndarray
    token_indices: np.ndarray


@dataclass(frozen=True)
class Intervention:
    """Attention intervention configuration.

    ``identity`` (also ``patch_identity``) blocks patch-to-patch cross-token
    attention while leaving CLS edges open by default. Set ``include_cls=True``
    to isolate every token, including CLS, to its own diagonal edge.
    """

    mode: str
    layers: tuple[int, ...] = tuple(range(1, 13))
    key_tokens: Sequence[Iterable[int]] | None = None
    cls_mode: str = "none"
    symmetric: bool = False
    include_cls: bool = False
    window: int = 1

    def for_batch(self, start: int, stop: int) -> "Intervention":
        keys = None if self.key_tokens is None else self.key_tokens[start:stop]
        return Intervention(
            mode=self.mode,
            layers=self.layers,
            key_tokens=keys,
            cls_mode=self.cls_mode,
            symmetric=self.symmetric,
            include_cls=self.include_cls,
            window=self.window,
        )


@dataclass(frozen=True)
class RepairResult:
    series: np.ndarray
    images_by_view: dict[int, np.ndarray]

    @property
    def view_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self.images_by_view))


def build_forbidden_mask(
    intervention: Intervention,
    batch_size: int,
    n_rows: int = 15,
    n_cols: int = 15,
) -> np.ndarray:
    """Build [B, 1+R*C, 1+R*C] bool mask; True forbids query->key attention."""
    if batch_size < 1 or n_rows < 1 or n_cols < 1:
        raise ValueError("batch_size, n_rows, and n_cols must be positive")
    n_patch = n_rows * n_cols
    n_tokens = n_patch + 1
    blocked = np.zeros((batch_size, n_tokens, n_tokens), dtype=bool)

    if intervention.mode == "allow_all":
        return blocked

    if intervention.mode == "key_block":
        if intervention.cls_mode not in {
            "none",
            "cls_blocked_from_in",
            "out_blocked_from_cls",
            "both",
        }:
            raise ValueError(f"invalid cls_mode: {intervention.cls_mode}")
        if intervention.key_tokens is None or len(intervention.key_tokens) != batch_size:
            raise ValueError("key_block requires one key_tokens set per image")
        for b, keys in enumerate(intervention.key_tokens):
            inside = np.zeros(n_patch, dtype=bool)
            key_ids = np.asarray(sorted(set(int(k) for k in keys)), dtype=int)
            if np.any((key_ids < 0) | (key_ids >= n_patch)):
                raise ValueError(f"patch key index outside [0,{n_patch})")
            inside[key_ids] = True
            outside = ~inside
            # Outside patch queries cannot use evidence from the inside set.
            blocked[b, 1 + np.flatnonzero(outside)[:, None], 1 + np.flatnonzero(inside)] = True
            if intervention.symmetric:
                blocked[b, 1 + np.flatnonzero(inside)[:, None], 1 + np.flatnonzero(outside)] = True
            if intervention.cls_mode in ("cls_blocked_from_in", "both"):
                blocked[b, 0, 1 + np.flatnonzero(inside)] = True
            if intervention.cls_mode in ("out_blocked_from_cls", "both"):
                blocked[b, 1 + np.flatnonzero(outside), 0] = True

    elif intervention.mode in {"identity", "patch_identity"}:
        if intervention.include_cls:
            blocked[:] = ~np.eye(n_tokens, dtype=bool)[None, :, :]
        else:
            # Patch-to-patch identity; CLS and patch->CLS edges remain open.
            blocked[:, 1:, 1:] = ~np.eye(n_patch, dtype=bool)[None, :, :]

    elif intervention.mode == "local_window":
        if intervention.window < 0:
            raise ValueError("window must be non-negative")
        # Patch columns are row-major. All rows at columns within +/- window
        # remain available; columns outside that interval are blocked.
        for q_row in range(n_rows):
            for q_col in range(n_cols):
                q = 1 + q_row * n_cols + q_col
                lo = max(0, q_col - intervention.window)
                hi = min(n_cols, q_col + intervention.window + 1)
                blocked[:, q, 1:] = True
                for k_row in range(n_rows):
                    allowed = np.arange(1 + k_row * n_cols + lo, 1 + k_row * n_cols + hi)
                    blocked[:, q, allowed] = False
                if intervention.include_cls:
                    blocked[:, q, 0] = False
                else:
                    blocked[:, q, 0] = True
        if intervention.include_cls:
            # CLS remains a global token when explicitly included.
            blocked[:, 0, :] = False
        else:
            # Keep the CLS query numerically defined but isolated.
            blocked[:, 0, :] = True
            blocked[:, 0, 0] = False
    else:
        raise ValueError(f"unknown intervention mode: {intervention.mode}")

    # Every query must retain at least its own key (prevents all -inf softmax).
    diagonal = np.arange(n_tokens)
    blocked[:, diagonal, diagonal] = False
    return blocked


def footprint(
    time_mask: np.ndarray,
    view_start: int,
    spill_px: int = 1,
    rule: str = "any",
    rows: int = 15,
    patch_px: int = 16,
) -> Footprint:
    """Map a global time mask to pixel columns, patch columns, and row-major tokens.

    A plotted line joins adjacent samples, so a boundary segment can touch pixels
    just outside the masked sample columns. `spill_px=1` conservatively includes
    those columns; larger values allow a wider antialias/marker margin.
    """
    mask = np.asarray(time_mask, dtype=bool)
    if mask.ndim != 1:
        raise ValueError("time_mask must be one-dimensional")
    if view_start < 0 or view_start + patch_px * 15 > len(mask):
        raise ValueError("view interval is outside time_mask")
    if spill_px < 0:
        raise ValueError("spill_px must be non-negative")
    if rule not in {"any", "majority"}:
        raise ValueError("rule must be 'any' or 'majority'")
    width = patch_px * 15
    local = mask[view_start : view_start + width]
    marked = np.zeros(width, dtype=bool)
    for p in np.flatnonzero(local):
        marked[max(0, p - spill_px) : min(width, p + spill_px + 1)] = True
    pixel_columns = np.flatnonzero(marked)
    counts = marked.reshape(15, patch_px).sum(axis=1)
    if rule == "any":
        patch_columns = np.flatnonzero(counts > 0)
    else:
        patch_columns = np.flatnonzero(counts > patch_px / 2)
    token_indices = np.asarray(
        [r * 15 + c for r in range(rows) for c in patch_columns], dtype=np.int64
    )
    return Footprint(
        pixel_columns=pixel_columns.astype(np.int64),
        patch_columns=patch_columns.astype(np.int64),
        token_indices=token_indices,
    )


def raster_diff_footprint(
    original_image: np.ndarray,
    repaired_image: np.ndarray,
    *,
    patch_expand: int = 0,
    rows: int = 15,
    patch_px: int = 16,
) -> Footprint:
    """Exact renderer-change footprint mapped to patch columns.

    This is label-free: compare two rendered views made with the same renderer
    and Own fit, mark every pixel column containing any changed pixel, then map
    with `pixel_column // patch_px`. `patch_expand` optionally widens the patch
    columns after that exact mapping. Unlike `footprint`, no assumed spill radius
    is used.
    """
    original = np.asarray(original_image)
    repaired = np.asarray(repaired_image)
    if original.shape != repaired.shape or original.ndim not in (2, 3):
        raise ValueError("rendered views must have equal [H,W] or [H,W,C] shapes")
    height, width = original.shape[:2]
    if height != 240 or width != 240 or width % patch_px:
        raise ValueError("expected 240x240 images and a patch width dividing 240")
    if rows < 1 or patch_expand < 0:
        raise ValueError("rows must be positive and patch_expand non-negative")
    diff = original != repaired
    pixel_axis = 0 if diff.ndim == 2 else (0, 2)
    changed_pixels = np.flatnonzero(np.any(diff, axis=pixel_axis))
    base_cols = np.unique(changed_pixels // patch_px)
    if patch_expand:
        expanded = np.zeros(width // patch_px, dtype=bool)
        for col in base_cols:
            expanded[max(0, col - patch_expand):min(len(expanded), col + patch_expand + 1)] = True
        patch_columns = np.flatnonzero(expanded)
    else:
        patch_columns = base_cols.astype(np.int64)
    tokens = np.asarray(
        [r * (width // patch_px) + c for r in range(rows) for c in patch_columns],
        dtype=np.int64,
    )
    return Footprint(
        pixel_columns=changed_pixels.astype(np.int64),
        patch_columns=patch_columns.astype(np.int64),
        token_indices=tokens,
    )


def view_overlaps_mask(time_mask: np.ndarray, view_start: int, win: int = 240) -> bool:
    mask = np.asarray(time_mask, dtype=bool)
    if mask.ndim != 1 or view_start < 0 or win < 1 or view_start + win > len(mask):
        raise ValueError("invalid mask/view geometry")
    return bool(mask[view_start : view_start + win].any())


def _contiguous_spans(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.r_[False, mask, False].astype(np.int8)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def _block_bootstrap_residuals(
    series: np.ndarray,
    mask: np.ndarray,
    start: int,
    end: int,
    size: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    radius = max(32, 4 * block_size)
    lo, hi = max(0, start - radius), min(len(series), end + radius)
    ix = np.arange(lo, hi)
    keep = ~mask[ix]
    ix = ix[keep]
    if len(ix) < 2:
        return np.zeros(size, dtype=np.float64)
    slope, intercept = np.polyfit(ix.astype(float), series[ix], deg=1)
    residual = series[ix] - (slope * ix + intercept)
    residual = residual - residual.mean()
    if len(residual) == 0 or np.max(np.abs(residual)) == 0:
        return np.zeros(size, dtype=np.float64)

    pieces: list[np.ndarray] = []
    remaining = size
    bsz = max(1, int(block_size))
    while remaining:
        take = min(bsz, remaining)
        if len(residual) >= bsz:
            offset = int(rng.integers(0, len(residual) - bsz + 1))
            block = residual[offset : offset + take]
        else:
            offset = int(rng.integers(0, len(residual)))
            block = residual[(offset + np.arange(take)) % len(residual)]
        pieces.append(block)
        remaining -= take
    return np.concatenate(pieces)


def repair_render(
    x: np.ndarray,
    own_fit: dict,
    time_mask: np.ndarray,
    mode: str = "linear_interp",
    *,
    seed: int = 20261203,
    block_size: int = 8,
    own=None,
    starts: Sequence[int] | None = None,
    win: int = 240,
    spill_px: int = 1,
) -> RepairResult:
    """Replace masked raw points and render only views overlapping the mask.

    `own_fit` must be fitted on the original condition c and is held fixed.
    `linear_interp_noise` adds centered neighboring residual blocks sampled by a
    deterministic block bootstrap; it never refits the renderer normalization.
    `spill_px` pads the redraw-selection mask by that many adjacent sample
    indices. It is a sample-domain margin, not a guaranteed renderer-pixel
    radius; it may select an extra view whose own raw slice is unchanged. Such
    a view's rendered pixels are unchanged. It never alters repaired values.
    """
    series = np.asarray(x, dtype=np.float64).copy()
    mask = np.asarray(time_mask, dtype=bool)
    if series.ndim != 1 or mask.shape != series.shape:
        raise ValueError("x and time_mask must be one-dimensional and equal length")
    if mode not in {"linear_interp", "linear_interp_noise"}:
        raise ValueError("mode must be 'linear_interp' or 'linear_interp_noise'")
    if spill_px < 0:
        raise ValueError("spill_px must be non-negative")
    if mask.all():
        raise ValueError("cannot interpolate when every time point is masked")
    valid = np.flatnonzero(~mask)
    masked = np.flatnonzero(mask)
    if len(masked):
        series[masked] = np.interp(masked, valid, series[valid])

    if mode == "linear_interp_noise":
        rng = np.random.default_rng(seed)
        for start, end in _contiguous_spans(mask):
            noise = _block_bootstrap_residuals(
                np.asarray(x, dtype=np.float64), mask, start, end,
                end - start, block_size, rng,
            )
            series[start:end] += noise

    own = own or core.pl.Own()
    z = own.apply(series, own_fit)
    view_starts = tuple(core.STARTS60 if starts is None else starts)
    redraw_mask = mask.copy()
    if spill_px:
        for start, end in _contiguous_spans(mask):
            redraw_mask[max(0, start - spill_px):min(len(mask), end + spill_px)] = True
    images: dict[int, np.ndarray] = {}
    for view_index, view_start in enumerate(view_starts):
        if view_overlaps_mask(redraw_mask, int(view_start), win=win):
            lo, hi = int(view_start), int(view_start) + win
            images[view_index] = core.pl.draw(z[lo:hi], lo)
    return RepairResult(series=series, images_by_view=images)


class ForkEncoder(core.Encoder):
    """i96_core.Encoder-compatible frozen ViT with optional attention masks."""

    def _forward(self, x, stride_w, layers, intervention: Intervention | None = None):
        if intervention is None:
            return super()._forward(x, stride_w, layers)

        torch, v = self.torch, self.visual
        F = torch.nn.functional
        x = F.conv2d(x, v.conv1.weight, v.conv1.bias, stride=(16, stride_w))
        cols = x.shape[-1]
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.to(x.dtype).reshape(1, 1, -1).expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], 1) + self._posemb(cols).to(x.dtype)
        x = v.ln_pre(x)
        out = {}
        tr = v.transformer
        batch_first = getattr(tr, "batch_first", True)
        if not batch_first:
            x = x.transpose(0, 1)

        for layer, block in enumerate(tr.resblocks, start=1):
            if layer in intervention.layers:
                blocked = build_forbidden_mask(
                    intervention,
                    batch_size=x.shape[0] if batch_first else x.shape[1],
                    n_rows=15,
                    n_cols=cols,
                )
                blocked_t = torch.as_tensor(blocked, dtype=torch.bool, device=x.device)
                heads = block.attn.num_heads
                # open_clip's ResidualAttentionBlock passes this through to
                # nn.MultiheadAttention, whose 3-D mask is [B*heads,N,N].
                attn_mask = (
                    blocked_t[:, None]
                    .expand(-1, heads, -1, -1)
                    .reshape(-1, blocked_t.shape[-2], blocked_t.shape[-1])
                )
                attn_mask = torch.zeros(attn_mask.shape, dtype=x.dtype, device=x.device).masked_fill_(
                    attn_mask, float("-inf")
                )
                x = block(x, attn_mask=attn_mask)
            else:
                x = block(x)
            if layer in layers:
                y = x if batch_first else x.transpose(0, 1)
                out[layer] = v.ln_post(y)[:, 1:].reshape(y.shape[0], 15, cols, -1)
        return out

    def tokens(
        self,
        imgs,
        stride_w: int = 16,
        layers: Sequence[int] = (12,),
        intervention: Intervention | None = None,
    ):
        if intervention is None:
            return super().tokens(imgs, stride_w=stride_w, layers=layers)
        torch = self.torch
        imgs = np.ascontiguousarray(np.asarray(imgs))
        result = {layer: [] for layer in layers}
        start_time = __import__("time").time()
        with torch.inference_mode():
            for start in range(0, len(imgs), self.bs):
                stop = min(start + self.bs, len(imgs))
                x = (
                    torch.from_numpy(imgs[start:stop])
                    .to(self.device)
                    .float()
                    .div_(255.0)
                    .unsqueeze(1)
                    .expand(-1, 3, -1, -1)
                )
                batch_intervention = intervention.for_batch(start, stop)
                out = self._forward(x, stride_w, set(layers), batch_intervention)
                for layer in layers:
                    result[layer].append(out[layer].float())
        self.n_images += len(imgs)
        self.t_encode += __import__("time").time() - start_time
        return {layer: torch.cat(chunks) for layer, chunks in result.items()}
