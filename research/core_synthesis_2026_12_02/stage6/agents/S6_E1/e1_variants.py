"""Stage 6 E1 (S6-A6 item 3): last-layer variants of the frozen CLIP ViT and
Stage-2-style key-block masks.  New file; S6_W0 is imported, never edited.

Last-block variants (x = block input, a = attention sub-layer output incl. out_proj)
------------------------------------------------------------------------------
=====  =====================================================  ======================
name   output of block 12                                      attention affinity
=====  =====================================================  ======================
a      x1 + FFN(LN2(x1)),  x1 = x + a   (standard CLIP)        softmax(q k^T / sqrt d)
b      a + FFN(LN2(a))     (block-input residual removed,      q-k
                           FFN and its own skip kept)
c      x + a               (FFN branch removed, residual kept) q-k
d      a                   (= current S6_W0 CLEAR-k3)          q-k
e      a_qq                (faithful ClearCLIP, see below)     softmax(q q^T / sqrt d)
f      x1' + FFN(LN2(x1')), x1' = x + a_qq   (S6-A8 item 5:     q-q
       residual and FFN kept, only the affinity changes)
e_proj e followed by the visual ``proj`` (640-d)  (sensitivity) q-q
=====  =====================================================  ======================

Factor layout of (a,b,c,d): residual {kept,removed} x FFN {kept,removed};
(e) differs from (d) only in the attention affinity.

Faithfulness to ClearCLIP (Lan et al., ECCV 2024; official code
github.com/mc-lan/ClearCLIP, ``open_clip/transformer.py::VisionTransformer.custom_attn``
and ``forward(model_type='ClearCLIP', ignore_residual=True, last_n_layers=1)``):
see S6_E1_REPORT.md for the item-by-item table.  In short: (1) only the last block
is modified; (2) its attention is q-q with scale head_dim**-0.5 over all 226 tokens
(CLS included), v and out_proj are the pretrained ones; (3) block-input residual
removed; (4) FFN removed; (5) the output goes through ln_post (and, in the official
code, the visual ``proj``).  S6 reads ln_post tokens *without* ``proj`` for every
variant (the ViT4TS contract), so (e) omits ``proj`` and ``e_proj`` adds it.
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

W0_DIR = Path(__file__).resolve().parents[1] / "S6_W0"
if str(W0_DIR) not in sys.path:
    sys.path.insert(0, str(W0_DIR))

N_ROWS = 15
N_COLS = 15
N_PATCH = N_ROWS * N_COLS
TARGET_COLUMNS = (6, 7, 8)  # P-only readout support for the W1a/W1b' zones

# name -> (block-input residual kept, FFN kept, affinity)
VARIANTS: dict[str, tuple[bool, bool, str]] = {
    "a": (True, True, "qk"),
    "b": (False, True, "qk"),
    "c": (True, False, "qk"),
    "d": (False, False, "qk"),
    "e": (False, False, "qq"),
    "f": (True, True, "qq"),
}
# S6-A6 (a)-(e) plus S6-A8 item 5: (f) = keep residual and FFN, only q-k -> q-q.
SPEC_VARIANTS = ("a", "b", "c", "d", "e", "f")
SENSITIVITY_VARIANTS = ("e_proj",)  # pipeline-contract sensitivity only (S6-A8 item 5)
ALL_OUTPUT_VARIANTS = SPEC_VARIANTS + SENSITIVITY_VARIANTS


# =========================================================================== batch-size lock
CANONICAL_BATCH_SIZE = 8  # S6-A8 item 6 (== W1's ``encoder.bs = 8``)
_BATCH_LOCK: dict = {"size": None}


def lock_batch_size(size: int) -> None:
    """From now on every E1 encode call must use exactly this batch size."""
    _BATCH_LOCK["size"] = int(size)


def release_batch_size_lock() -> None:
    _BATCH_LOCK["size"] = None


def assert_batch_size(size: int, where: str = "") -> None:
    """S6-A8 item 6: one comparison must not mix batch sizes (CUDA kernels change the
    last digits with the batch size, see probe_batch_numerics.py)."""
    locked = _BATCH_LOCK["size"]
    if locked is not None and int(size) != locked:
        raise RuntimeError(
            f"batch size {int(size)} differs from the locked comparison batch size "
            f"{locked}{' (' + where + ')' if where else ''}"
        )


# =========================================================================== key-block masks (numpy only)
def raster_diff_columns(
    original_image: np.ndarray, repaired_image: np.ndarray, *, patch_px: int = 16
) -> np.ndarray:
    """Patch columns containing any changed pixel (== Stage 2
    ``raster_diff_footprint(patch_expand=0).patch_columns``; equality is tested)."""
    left, right = np.asarray(original_image), np.asarray(repaired_image)
    if left.shape != right.shape or left.shape != (240, 240):
        raise ValueError("rendered views must both be 240x240")
    changed = np.flatnonzero(np.any(left != right, axis=0))
    return np.unique(changed // patch_px).astype(np.int64)


def tokens_of_columns(columns: Iterable[int]) -> list[int]:
    """Row-major patch-token ids (CLS excluded) for whole patch columns."""
    return [r * N_COLS + int(c) for r in range(N_ROWS) for c in sorted(set(map(int, columns)))]


def mirror_control_columns(
    spike_columns: Iterable[int],
    *,
    center: int = 7,
    target_columns: Sequence[int] = TARGET_COLUMNS,
) -> np.ndarray:
    """Matched unrelated key columns: the spike footprint mirrored about the target
    centre column.  Same number of columns (hence of tokens), same distance profile
    to the scored columns, disjoint from the spike and from the scored columns.
    Raises if the mirrored set is not valid (caller counts the group as invalid)."""
    spike = sorted(set(int(c) for c in spike_columns))
    if not spike:
        raise ValueError("empty spike footprint")
    mirrored = sorted(2 * center - c for c in spike)
    if min(mirrored) < 0 or max(mirrored) >= N_COLS:
        raise ValueError(f"mirrored control columns {mirrored} leave the grid")
    if set(mirrored) & set(spike) or set(mirrored) & set(target_columns):
        raise ValueError(f"mirrored control columns {mirrored} overlap spike/target")
    if len(mirrored) != len(spike):
        raise AssertionError("control must have as many columns as the spike")
    return np.asarray(mirrored, dtype=np.int64)


KB_CONTROL_SEED = 20261216  # S6-A8 item 2
KB_CONTROL_SETS = 8


def random_control_column_sets(
    spike_columns: Iterable[int],
    *,
    group_id: str,
    n_sets: int = KB_CONTROL_SETS,
    seed: int = KB_CONTROL_SEED,
    target_columns: Sequence[int] = TARGET_COLUMNS,
) -> list[np.ndarray]:
    """K matched random control column sets (S6-A8 item 2).

    Each set has exactly as many columns as the spike footprint and is disjoint from
    the spike columns and the scored columns (6-8).  Sets are distinct, drawn by a
    generator seeded from (seed, group_id, spike columns), so the draw is reproducible
    and identical for any two targets sharing a footprint.  Raises ValueError when the
    pool cannot supply ``n_sets`` distinct sets (caller counts the group as invalid).
    """
    spike = sorted(set(int(c) for c in spike_columns))
    if not spike:
        raise ValueError("empty spike footprint")
    pool = [c for c in range(N_COLS) if c not in spike and c not in set(target_columns)]
    if len(pool) < len(spike) or math.comb(len(pool), len(spike)) < n_sets:
        raise ValueError(
            f"cannot form {n_sets} distinct control sets of {len(spike)} columns from {pool}"
        )
    digest = hashlib.sha256(f"{group_id}|{spike}".encode()).digest()
    rng = np.random.default_rng([int(seed), int.from_bytes(digest[:8], "big")])
    sets: list[tuple[int, ...]] = []
    while len(sets) < n_sets:
        chosen = tuple(sorted(int(c) for c in rng.choice(pool, size=len(spike), replace=False)))
        if chosen not in sets:
            sets.append(chosen)
    return [np.asarray(c, dtype=np.int64) for c in sets]


# name -> (scope, cls_mode); cls modes are Stage 2's ``Intervention.cls_mode`` values
KB_CONDITIONS: dict[str, tuple[str, str]] = {
    "KB_S2_ALL": ("all_outside", "both"),  # == Stage 2 KB_ALL
    "KB_S2_CLSOPEN": ("all_outside", "none"),  # == Stage 2 KB_CLSOPEN
    # S6-A8 item 3 (cross-review fix): ONLY the scored-column patch queries are blocked from
    # the keys; the CLS query row and every other patch query stay fully open, so indirect
    # paths (keys -> CLS -> scored columns, keys -> other patches -> scored columns) remain.
    "KB_TARGET": ("target_only", "none"),
    # The first-run variant (commit 3c98801 main run): additionally blocks CLS -> keys.
    # Reported separately as "with CLS blocking"; not the primary reading.
    "KB_TARGET_CLSBLOCK": ("target_only", "cls_blocked_from_in"),
}


def build_blocked(
    key_tokens: Sequence[Iterable[int]],
    *,
    scope: str,
    cls_mode: str,
    target_columns: Sequence[int] = TARGET_COLUMNS,
) -> np.ndarray:
    """bool [B,226,226]; True forbids query(row) -> key(col).

    scope ``all_outside`` is Stage 2's ``build_forbidden_mask(mode='key_block')``
    verbatim: every patch query outside the key set is blocked from every key
    (plus the CLS rules in ``cls_mode``).  Scope ``target_only`` blocks only the
    queries in ``target_columns`` (all rows) from the key set.  The diagonal is
    always open (no all -inf softmax rows)."""
    if scope not in ("all_outside", "target_only"):
        raise ValueError(f"unknown scope {scope!r}")
    if cls_mode not in ("none", "cls_blocked_from_in", "out_blocked_from_cls", "both"):
        raise ValueError(f"invalid cls_mode {cls_mode!r}")
    batch = len(key_tokens)
    n_tokens = N_PATCH + 1
    blocked = np.zeros((batch, n_tokens, n_tokens), dtype=bool)
    target_queries = np.asarray(
        [r * N_COLS + int(c) for r in range(N_ROWS) for c in target_columns], dtype=int
    )
    for b, keys in enumerate(key_tokens):
        key_ids = np.asarray(sorted(set(int(k) for k in keys)), dtype=int)
        if np.any((key_ids < 0) | (key_ids >= N_PATCH)):
            raise ValueError(f"patch key index outside [0,{N_PATCH})")
        inside = np.zeros(N_PATCH, dtype=bool)
        inside[key_ids] = True
        outside = ~inside
        if scope == "all_outside":
            queries = np.flatnonzero(outside)
        else:
            if inside[target_queries].any():
                raise ValueError("target_only scope: key set overlaps scored columns")
            queries = target_queries
        blocked[b, 1 + queries[:, None], 1 + np.flatnonzero(inside)] = True
        if cls_mode in ("cls_blocked_from_in", "both"):
            blocked[b, 0, 1 + np.flatnonzero(inside)] = True
        if cls_mode in ("out_blocked_from_cls", "both"):
            blocked[b, 1 + np.flatnonzero(outside), 0] = True
    diagonal = np.arange(n_tokens)
    blocked[:, diagonal, diagonal] = False
    return blocked


def mask_for_key_columns(
    key_columns_per_image: Sequence[Iterable[int]], condition: str
) -> np.ndarray:
    """bool [B,226,226] for one condition with the given key *columns* per image."""
    scope, cls_mode = KB_CONDITIONS[condition]
    return build_blocked(
        [tokens_of_columns(columns) for columns in key_columns_per_image],
        scope=scope,
        cls_mode=cls_mode,
    )


def key_block_condition_masks(
    spike_columns_per_image: Sequence[Iterable[int]], condition: str, *, control: bool
) -> tuple[np.ndarray, list[list[int]]]:
    """Masks for one E1 condition: keys = spike footprint tokens, or (control=True)
    the mirrored matched-count unrelated tokens.  Returns (blocked, key_token_lists)."""
    scope, cls_mode = KB_CONDITIONS[condition]
    keys = []
    for columns in spike_columns_per_image:
        use = mirror_control_columns(columns) if control else sorted(set(map(int, columns)))
        keys.append(tokens_of_columns(use))
    return build_blocked(keys, scope=scope, cls_mode=cls_mode), keys


# =========================================================================== torch forward
def _require_standard_block(block, transformer) -> None:
    import torch

    if not bool(getattr(transformer, "batch_first", True)):
        raise NotImplementedError("E1 variants assume a batch-first transformer")
    attn = block.attn
    if not bool(getattr(attn, "batch_first", False)):
        raise NotImplementedError("E1 variants assume batch-first nn.MultiheadAttention")
    for name in ("ls_1", "ls_2"):
        layer = getattr(block, name, None)
        if layer is not None and not isinstance(layer, torch.nn.Identity):
            raise NotImplementedError(f"{name} is not Identity; E1 does not model LayerScale")


def additive_attn_mask(blocked: np.ndarray, heads: int, *, dtype, device):
    """Stage 2's 3-D float mask [B*heads, N, N] (-inf where blocked)."""
    import torch

    blocked_t = torch.as_tensor(blocked, dtype=torch.bool, device=device)
    expanded = (
        blocked_t[:, None]
        .expand(-1, heads, -1, -1)
        .reshape(-1, blocked_t.shape[-2], blocked_t.shape[-1])
    )
    return torch.zeros(expanded.shape, dtype=dtype, device=device).masked_fill_(
        expanded, float("-inf")
    )


def attention_output(block, x, *, affinity: str, attn_mask=None):
    """Self-attention sub-layer output (incl. out_proj) of one pre-LN block.

    ``qk``: delegates to ``nn.MultiheadAttention`` exactly like S6_W0
    ``clearclip_attention_only`` (bitwise-identical when ``attn_mask`` is None).
    ``qq``: ClearCLIP self-self attention softmax(q q^T * head_dim**-0.5) @ v, then
    the pretrained out_proj; ``attn_mask`` (additive, [B*heads,N,N]) is added to
    the logits before the softmax.
    """
    import torch
    import torch.nn.functional as F

    attn = block.attn
    normalized = block.ln_1(x)
    if affinity == "qk":
        result = attn(normalized, normalized, normalized, need_weights=False, attn_mask=attn_mask)
        out = result[0] if isinstance(result, tuple) else result
        if out.shape != x.shape:
            raise AssertionError("attention output changed the tensor shape")
        return out
    if affinity != "qq":
        raise ValueError(f"unknown affinity {affinity!r}")
    batch, length, width = normalized.shape
    heads = attn.num_heads
    head_dim = width // heads
    q, k, v = F.linear(normalized, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1)
    del k  # q-q affinity: the key projection is unused
    q = q.contiguous().view(batch, length, heads, head_dim).transpose(1, 2)
    v = v.contiguous().view(batch, length, heads, head_dim).transpose(1, 2)
    logits = torch.matmul(q, q.transpose(-1, -2)) * (head_dim ** -0.5)
    if attn_mask is not None:
        logits = logits + attn_mask.view(batch, heads, length, length)
    weights = F.softmax(logits, dim=-1)
    out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(batch, length, width)
    return attn.out_proj(out)


def last_block_output(block, x, variant: str, *, attn_mask=None):
    if variant not in VARIANTS:
        raise ValueError(f"unknown last-block variant {variant!r}")
    residual, ffn, affinity = VARIANTS[variant]
    if variant == "a":
        return block(x) if attn_mask is None else block(x, attn_mask=attn_mask)
    a = attention_output(block, x, affinity=affinity, attn_mask=attn_mask)
    if residual and ffn:  # variant f
        x1 = x + a
        return x1 + block.mlp(block.ln_2(x1))
    if ffn:  # b: block-input skip removed, FFN (with its own skip) kept
        return a + block.mlp(block.ln_2(a))
    if residual:  # c: FFN branch removed
        return x + a
    return a  # d, e


def _embed(visual, images: np.ndarray, device: str):
    import torch
    import torch.nn.functional as F

    x = (
        torch.from_numpy(np.ascontiguousarray(images))
        .to(device)
        .float()
        .div_(255.0)
        .unsqueeze(1)
        .expand(-1, 3, -1, -1)
    )
    x = F.conv2d(x, visual.conv1.weight, visual.conv1.bias, stride=(16, 16))
    if x.shape[-2:] != (N_ROWS, N_COLS):
        raise AssertionError(f"expected 15x15 patches, got {tuple(x.shape[-2:])}")
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    cls = visual.class_embedding.to(x.dtype).reshape(1, 1, -1).expand(x.shape[0], -1, -1)
    x = torch.cat([cls, x], dim=1) + visual.positional_embedding.to(x.dtype)
    return visual.ln_pre(x)


def _finish(visual, x, variant: str):
    out = visual.ln_post(x)[:, 1:]
    if variant == "e_proj":
        out = out @ visual.proj
    return out.reshape(len(x), N_ROWS, N_COLS, -1)


def encode_variants(
    visual,
    images: np.ndarray,
    variants: Sequence[str] = SPEC_VARIANTS,
    *,
    device: str,
    batch_size: int = 8,
    blocked: np.ndarray | None = None,
):
    """Final patch tokens for several last-block variants from ONE shared 11-block pass.

    Returns ``{variant: float32 CPU tensor [N,15,15,D]}`` (D=896; 640 for ``e_proj``).
    Blocks 1-11 are identical for every variant, so they run once per batch; only
    the last block branches.  Every batch has exactly ``batch_size`` images (the final
    one is padded with copies and the padding is dropped), so an image's tokens do not
    depend on N or on its batch mates; they do depend on ``batch_size`` itself.
    ``blocked`` (bool [N,226,226], from ``build_blocked``) is applied as a Stage-2-style additive attention mask in
    every block (all 12 layers), including the last one.
    """
    import torch

    imgs = np.ascontiguousarray(np.asarray(images))
    if imgs.ndim != 3 or imgs.shape[1:] != (240, 240) or not len(imgs):
        raise ValueError("E1 expects a non-empty [N,240,240] grayscale uint8 batch")
    if isinstance(batch_size, bool) or int(batch_size) != batch_size or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    assert_batch_size(batch_size, "encode_variants")
    if blocked is not None and blocked.shape != (len(imgs), N_PATCH + 1, N_PATCH + 1):
        raise ValueError("blocked must have shape [N,226,226]")
    wanted = list(variants)
    for name in wanted:
        if name not in VARIANTS and name not in SENSITIVITY_VARIANTS:
            raise ValueError(f"unknown variant {name!r}")
    blocks = visual.transformer.resblocks
    if not len(blocks):
        raise ValueError("CLIP visual transformer has no residual blocks")
    for block in blocks:
        _require_standard_block(block, visual.transformer)
    heads = blocks[0].attn.num_heads
    parts: dict[str, list] = {name: [] for name in wanted}
    batch_size = int(batch_size)
    with torch.inference_mode():
        for begin in range(0, len(imgs), batch_size):
            end = min(begin + batch_size, len(imgs))
            chunk = imgs[begin:end]
            chunk_blocked = None if blocked is None else blocked[begin:end]
            real = len(chunk)
            if real < batch_size:
                # Fixed-shape batches: CUDA kernels (and therefore the last digits of the
                # tokens, up to ~1e-3 on A6000, see probe_batch_numerics.py) depend on the
                # batch size but not on the batch mates.  Padding the last batch with copies
                # of its final image makes every image's tokens independent of how many
                # images were encoded together.
                pad = batch_size - real
                chunk = np.concatenate([chunk, np.repeat(chunk[-1:], pad, axis=0)], axis=0)
                if chunk_blocked is not None:
                    chunk_blocked = np.concatenate(
                        [chunk_blocked, np.repeat(chunk_blocked[-1:], pad, axis=0)], axis=0
                    )
            x = _embed(visual, chunk, device)
            mask = (
                None
                if chunk_blocked is None
                else additive_attn_mask(chunk_blocked, heads, dtype=x.dtype, device=x.device)
            )
            for block in blocks[:-1]:
                x = block(x) if mask is None else block(x, attn_mask=mask)
            for name in wanted:
                base = "e" if name == "e_proj" else name
                y = last_block_output(blocks[-1], x, base, attn_mask=mask)
                parts[name].append(_finish(visual, y, name).detach().to("cpu")[:real])
    return {name: (p[0] if len(p) == 1 else torch.cat(p, dim=0)) for name, p in parts.items()}


__all__ = [
    "ALL_OUTPUT_VARIANTS",
    "KB_CONDITIONS",
    "SENSITIVITY_VARIANTS",
    "SPEC_VARIANTS",
    "TARGET_COLUMNS",
    "VARIANTS",
    "CANONICAL_BATCH_SIZE",
    "KB_CONTROL_SEED",
    "KB_CONTROL_SETS",
    "assert_batch_size",
    "lock_batch_size",
    "mask_for_key_columns",
    "random_control_column_sets",
    "release_batch_size_lock",
    "additive_attn_mask",
    "attention_output",
    "build_blocked",
    "encode_variants",
    "key_block_condition_masks",
    "last_block_output",
    "mirror_control_columns",
    "raster_diff_columns",
    "tokens_of_columns",
]
