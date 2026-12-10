"""Reference implementations used only by tests / the ClearCLIP audit.

``official_custom_attn`` is a verbatim copy (formatting only) of
``VisionTransformer.custom_attn`` from the official ClearCLIP repository
(github.com/mc-lan/ClearCLIP, ``open_clip/transformer.py``, fetched 2026-12-10):
tensors are in the open_clip sequence-first layout [L, B, D].  It is NOT used by
the S6 pipeline; it only serves as the external ground truth for variant (e).
"""
from __future__ import annotations

import numpy as np


def official_custom_attn(attn_layer, x, model_type="ClearCLIP"):
    """Verbatim ClearCLIP ``custom_attn``; ``x`` is LND (already LN-normalized)."""
    import torch
    import torch.nn.functional as F

    num_heads = attn_layer.num_heads
    _, bsz, embed_dim = x.size()
    head_dim = embed_dim // num_heads
    scale = head_dim ** -0.5

    q, k, v = F.linear(x, attn_layer.in_proj_weight, attn_layer.in_proj_bias).chunk(3, dim=-1)
    q = q.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
    k = k.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)
    v = v.contiguous().view(-1, bsz * num_heads, head_dim).transpose(0, 1)

    if model_type == "vanilla":
        qk_attn = torch.bmm(q, k.transpose(1, 2)) * scale
        attn_weights = F.softmax(qk_attn, dim=-1)
    elif model_type == "ClearCLIP":
        qq_attn = torch.bmm(q, q.transpose(1, 2)) * scale
        attn_weights = F.softmax(qq_attn, dim=-1)
    else:
        raise ValueError(model_type)

    attn_output = torch.bmm(attn_weights, v)
    attn_output = attn_output.transpose(0, 1).contiguous().view(-1, bsz, embed_dim)
    attn_output = attn_layer.out_proj(attn_output)
    return attn_output


def official_clearclip_tokens(visual, images: np.ndarray, *, device: str, with_proj: bool, batch_size: int = 8):
    """Official ClearCLIP forward (ignore_residual=True, last_n_layers=1) on the S6
    frozen CLIP, in the official sequence-first layout, for [N,240,240] uint8 images.

    Mirrors ``VisionTransformer.forward``: blocks[:-1] normally, last block replaced
    by ``custom_attn(blk.attn, blk.ln_1(x))`` only (no residual, no FFN), then
    ``ln_post`` (and ``@ proj`` when ``with_proj``).  Patch tokens only (CLS dropped).
    """
    import torch
    import torch.nn.functional as F

    out = []
    with torch.inference_mode():
        for begin in range(0, len(images), batch_size):
            batch = images[begin : begin + batch_size]
            x = (
                torch.from_numpy(np.ascontiguousarray(batch))
                .to(device)
                .float()
                .div_(255.0)
                .unsqueeze(1)
                .expand(-1, 3, -1, -1)
            )
            x = F.conv2d(x, visual.conv1.weight, visual.conv1.bias, stride=(16, 16))
            x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            cls = visual.class_embedding.to(x.dtype).reshape(1, 1, -1).expand(x.shape[0], -1, -1)
            x = torch.cat([cls, x], dim=1) + visual.positional_embedding.to(x.dtype)
            x = visual.ln_pre(x)
            x = x.permute(1, 0, 2)  # NLD -> LND, as in the official forward
            blocks = visual.transformer.resblocks
            for blk in blocks[:-1]:
                x = blk(x.permute(1, 0, 2)).permute(1, 0, 2)  # S6 open_clip blocks are batch-first
            last = blocks[-1]
            attn_in = last.ln_1(x.permute(1, 0, 2)).permute(1, 0, 2)
            output = official_custom_attn(last.attn, attn_in, model_type="ClearCLIP")
            y = output.permute(1, 0, 2)  # LND -> NLD
            y = visual.ln_post(y)[:, 1:]
            if with_proj:
                y = y @ visual.proj
            out.append(y.reshape(len(batch), 15, 15, -1).detach().cpu())
    return torch.cat(out, dim=0)
