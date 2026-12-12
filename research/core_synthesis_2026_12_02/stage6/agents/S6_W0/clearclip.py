"""CLEAR-k3 forward helper for the Stage 6 ViT4TS CLIP visual backbone."""
from __future__ import annotations

import numpy as np


def clearclip_attention_only(block, x):
    """Run pre-LN self-attention output only: no residual and no FFN.

    ``x`` uses the transformer block's sequence layout.  This is the specified
    W0 ClearCLIP-style ablation (last block only); all earlier blocks remain
    untouched.  The attention output includes the block's output projection.
    """
    if not hasattr(block, "attn") or not hasattr(block, "ln_1"):
        raise TypeError("last transformer block must expose attn and ln_1")
    attn = block.attn
    normalized = block.ln_1(x)
    batch_first = bool(getattr(attn, "batch_first", False))
    if batch_first:
        attn_input = normalized
    else:
        attn_input = normalized.transpose(0, 1)
    result = attn(attn_input, attn_input, attn_input, need_weights=False)
    attention_output = result[0] if isinstance(result, tuple) else result
    if not batch_first:
        attention_output = attention_output.transpose(0, 1)
    if attention_output.shape != x.shape:
        raise AssertionError("attention-only block changed transformer tensor shape")
    return attention_output


def clearclip_visual_tokens(
    visual,
    images: np.ndarray,
    *,
    device: str,
    clear_last: bool = True,
    batch_size: int = 32,
):
    """Return final patch tokens, running no more than ``batch_size`` images on
    the accelerator at once.

    Input images are the ViT4TS grayscale uint8 renderings.  The contract is
    replicated RGB in [0,1], no CLIP mean/std normalization, and a 240x240
    15x15 patch grid. Outputs are accumulated on CPU to avoid retaining every
    batch's activations and output tokens in accelerator memory.
    """
    imgs = _validate_clearclip_images(images)
    if isinstance(batch_size, bool) or int(batch_size) != batch_size or batch_size < 1:
        raise ValueError("CLEAR-k3 batch_size must be a positive integer")
    import torch

    parts = []
    for start in range(0, len(imgs), int(batch_size)):
        end = min(start + int(batch_size), len(imgs))
        output = _clearclip_visual_tokens_single_batch(
            visual,
            imgs[start:end],
            device=device,
            clear_last=clear_last,
        )
        parts.append(output.detach().to(device="cpu"))
        del output
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def _validate_clearclip_images(images: np.ndarray) -> np.ndarray:
    imgs = np.ascontiguousarray(np.asarray(images))
    if imgs.ndim != 3 or imgs.shape[1:] != (240, 240):
        raise ValueError("CLEAR-k3 expects [N,240,240] grayscale images")
    if not len(imgs):
        raise ValueError("CLEAR-k3 needs at least one image")
    return imgs


def _clearclip_visual_tokens_single_batch(
    visual,
    images: np.ndarray,
    *,
    device: str,
    clear_last: bool = True,
):
    """Original single-batch CLEAR forward; retained for parity verification."""
    import torch
    import torch.nn.functional as F

    imgs = _validate_clearclip_images(images)
    blocks = visual.transformer.resblocks
    if not len(blocks):
        raise ValueError("CLIP visual transformer has no residual blocks")
    x = (
        torch.from_numpy(imgs)
        .to(device)
        .float()
        .div_(255.0)
        .unsqueeze(1)
        .expand(-1, 3, -1, -1)
    )
    # Mirror Stage 4's frozen CLIP fork exactly: patch projection, CLS token,
    # learned positional embedding, pre-LN, then all blocks in order.
    x = F.conv2d(x, visual.conv1.weight, visual.conv1.bias, stride=(16, 16))
    if x.shape[-2:] != (15, 15):
        raise AssertionError(f"CLEAR-k3 expected 15x15 patches, got {x.shape[-2:]}")
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    cls = visual.class_embedding.to(x.dtype).reshape(1, 1, -1).expand(x.shape[0], -1, -1)
    x = torch.cat([cls, x], dim=1) + visual.positional_embedding.to(x.dtype)
    x = visual.ln_pre(x)
    transformer = visual.transformer
    batch_first = bool(getattr(transformer, "batch_first", True))
    if not batch_first:
        x = x.transpose(0, 1)
    for block in blocks[:-1]:
        x = block(x)
    if clear_last:
        x = clearclip_attention_only(blocks[-1], x)
    else:
        x = blocks[-1](x)
    if not batch_first:
        x = x.transpose(0, 1)
    x = visual.ln_post(x)[:, 1:]
    return x.reshape(len(imgs), 15, 15, -1)


__all__ = ["clearclip_attention_only", "clearclip_visual_tokens"]
