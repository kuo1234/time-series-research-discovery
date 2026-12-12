"""Backbones for the S6-A7 key-block diagnostic: CLIP, random ViT, DINOv1.

Loading and preprocessing are *imported* from S6_W0 (read-only) so the weights and
inputs are exactly those of the existing cross-backbone probes:

* random ViT: ``profile_backbones._clip_random_visual(seed, device)`` - open_clip
  ViT-B-16-plus-240 with ``pretrained=None`` after ``torch.manual_seed(seed)``;
  tokens = ln_post patch tokens of the last block (``_clip_tokens`` contract: gray/255,
  replicated to 3 channels, no CLIP mean/std).
* DINOv1: ``profile_backbones._dino_hub_model('facebookresearch/dino:main','dino_vitb16')``
  with ``_dino_input(size=240)`` (ImageNet mean/std) and
  ``model.get_intermediate_layers(x, n=1)[0][:, 1:]`` (final-norm patch tokens).

Every backbone exposes ``encode(images, batch_size=8, blocked=None) -> float32 [N,225,D]``.
``blocked`` ([N,226,226] bool, CLS = token 0) is a Stage-2-style key-block mask applied
as an additive -inf bias on the attention logits of **every** block.  Batches have
a fixed size (last one padded with copies, padding dropped), see ``encode_variants``.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator

import numpy as np

W0_DIR = Path(__file__).resolve().parents[1] / "S6_W0"
if str(W0_DIR) not in sys.path:
    sys.path.insert(0, str(W0_DIR))
E1_DIR = Path(__file__).resolve().parent
if str(E1_DIR) not in sys.path:
    sys.path.insert(0, str(E1_DIR))

from e1_variants import (  # noqa: E402
    N_PATCH,
    additive_attn_mask,
    assert_batch_size,
    encode_variants,
)

RANDOM_VIT_SEED = 20261213


def fixed_batches(
    images: np.ndarray, blocked: np.ndarray | None, batch_size: int
) -> Iterator[tuple[np.ndarray, np.ndarray | None, int]]:
    """Yield ``(chunk, chunk_blocked, real_count)`` with every chunk of ``batch_size`` rows."""
    if isinstance(batch_size, bool) or int(batch_size) != batch_size or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    assert_batch_size(batch_size, "fixed_batches")
    imgs = np.ascontiguousarray(np.asarray(images))
    if blocked is not None and blocked.shape != (len(imgs), N_PATCH + 1, N_PATCH + 1):
        raise ValueError("blocked must have shape [N,226,226]")
    for begin in range(0, len(imgs), int(batch_size)):
        end = min(begin + int(batch_size), len(imgs))
        chunk = imgs[begin:end]
        mask = None if blocked is None else blocked[begin:end]
        real = len(chunk)
        if real < batch_size:
            pad = int(batch_size) - real
            chunk = np.concatenate([chunk, np.repeat(chunk[-1:], pad, axis=0)], axis=0)
            if mask is not None:
                mask = np.concatenate([mask, np.repeat(mask[-1:], pad, axis=0)], axis=0)
        yield chunk, mask, real


class ClipBackbone:
    """Standard frozen CLIP (variant a of E1)."""

    family = "clip"

    def __init__(self, visual, device: str, name: str = "clip"):
        self.visual, self.device, self.name = visual, device, name

    def encode(self, images, *, batch_size: int = 8, blocked=None) -> np.ndarray:
        tokens = encode_variants(
            self.visual, images, ["a"], device=self.device, batch_size=batch_size, blocked=blocked
        )["a"]
        return tokens.float().numpy().reshape(len(images), 225, -1)


class RandomViTBackbone(ClipBackbone):
    """Random-weight ViT-B-16-plus-240, weights from ``torch.manual_seed(seed)``."""

    family = "random_vit"

    def __init__(self, seed: int, device: str):
        from profile_backbones import _clip_random_visual

        self.seed = int(seed)
        self.model, visual = _clip_random_visual(self.seed, device)
        super().__init__(visual, device, name=f"random_vit_seed{self.seed}")


def dino_masked_attention(attn_module, x, attn_mask=None):
    """facebookresearch/dino ``Attention.forward`` with an optional additive logit mask.

    ``attn_mask``: [B*heads, N, N] additive (-inf = blocked), same layout as the CLIP
    helper.  Returns ``(output, attention_weights [B,H,N,N])``.  With ``attn_mask=None``
    this is operation-for-operation the original forward.
    """
    batch, length, channels = x.shape
    heads = attn_module.num_heads
    qkv = (
        attn_module.qkv(x)
        .reshape(batch, length, 3, heads, channels // heads)
        .permute(2, 0, 3, 1, 4)
    )
    q, k, v = qkv[0], qkv[1], qkv[2]
    logits = (q @ k.transpose(-2, -1)) * attn_module.scale
    if attn_mask is not None:
        logits = logits + attn_mask.view(batch, heads, length, length)
    weights = logits.softmax(dim=-1)
    weights = attn_module.attn_drop(weights)
    out = (weights @ v).transpose(1, 2).reshape(batch, length, channels)
    out = attn_module.proj(out)
    out = attn_module.proj_drop(out)
    return out, weights


def dino_block(block, x, attn_mask=None):
    """DINO ``Block.forward``; unmasked calls the library block itself (bitwise standard)."""
    if attn_mask is None:
        return block(x)
    y, _ = dino_masked_attention(block.attn, block.norm1(x), attn_mask)
    x = x + block.drop_path(y)
    return x + block.drop_path(block.mlp(block.norm2(x)))


class DinoV1Backbone:
    """DINO ViT-B/16 at 240x240 (15x15 patches), final-norm patch tokens."""

    family = "dino_v1"
    name = "dino_v1"

    def __init__(self, device: str):
        from profile_backbones import _dino_hub_model

        self.device = device
        self.model = _dino_hub_model("facebookresearch/dino:main", "dino_vitb16", device)

    def encode(self, images, *, batch_size: int = 8, blocked=None) -> np.ndarray:
        import torch
        from profile_backbones import _dino_input

        model = self.model
        heads = model.blocks[0].attn.num_heads
        parts = []
        with torch.inference_mode():
            for chunk, mask, real in fixed_batches(images, blocked, batch_size):
                inputs = _dino_input(chunk, size=240).to(self.device)
                x = model.prepare_tokens(inputs)
                attn_mask = (
                    None
                    if mask is None
                    else additive_attn_mask(mask, heads, dtype=x.dtype, device=x.device)
                )
                for block in model.blocks:
                    x = dino_block(block, x, attn_mask)
                x = model.norm(x)[:, 1:]
                if x.shape[1] != 225:
                    raise RuntimeError(f"DINO returned {x.shape[1]} patch tokens")
                parts.append(x.detach().float().cpu().numpy()[:real])
        return np.concatenate(parts, axis=0)


__all__ = [
    "RANDOM_VIT_SEED",
    "ClipBackbone",
    "DinoV1Backbone",
    "RandomViTBackbone",
    "dino_block",
    "dino_masked_attention",
    "fixed_batches",
]
