"""Training-free column novelty for row-major, CLS-free 15 x 15 ViT grids."""

import torch
import torch.nn.functional as F


def _attention(x, target, visible):
    # x: [batch, row, column, channel]. Remove the common feature of each
    # row using visible columns only, then cache every within-row cosine.
    b, rows, width, _ = x.shape
    ref = x.masked_fill(~visible[:, None, :, None], 0.0)
    center = ref.sum(2, keepdim=True) / visible.sum(1)[:, None, None, None]
    z = F.normalize(ref - center, dim=-1, eps=1e-6)
    cos = z @ z.transpose(-1, -2)

    # Compare equal signed offsets. Both addresses must be in bounds and
    # outside the target guard band, even on the donor side of the match.
    step = torch.arange(2, 5, device=x.device)
    offsets = torch.cat((-step, step))
    query = target[:, None, None] + offsets                         # B,1,6
    key = torch.arange(width, device=x.device)[:, None] + offsets  # 15,6
    valid = (query >= 0) & (query < width) & (key >= 0) & (key < width)
    valid = valid & ((key - target[:, None, None]).abs() > 1)
    count = valid.sum(-1)
    eligible = visible & (count >= 2)

    # Clamping protects gather only; invalid pairs contribute no evidence.
    pair = (query * width + key).clamp(0, width * width - 1)
    index = pair.flatten(1)[:, None, :].expand(-1, rows, -1)
    match = cos.flatten(2).gather(2, index).reshape(b, rows, width, 6)
    sim = (match * valid[:, None]).sum(-1) / count[:, None].clamp_min(1)

    # CTX preserves the full vertical pattern. ALT allows different donors
    # for separate rows. NULL uses exactly the same support, without logits.
    mask = ~eligible[:, None, :]
    shared = (10.0 * sim.mean(1, keepdim=True)).masked_fill(mask, -torch.inf)
    local = (10.0 * sim).masked_fill(mask, -torch.inf)
    uniform = eligible.float() / eligible.sum(1, keepdim=True)
    return torch.stack((shared.softmax(-1).expand_as(sim), local.softmax(-1),
                        uniform[:, None, :].expand_as(sim)), dim=2)


@torch.no_grad()
def scores(tokens: torch.Tensor, columns: torch.Tensor) -> dict[str, torch.Tensor]:
    """Return CTX, ALT, NULL novelty [B] float32 on the input device.

    Expects float32 tokens [B,225,896] and same-device long columns [B]
    in 0..14. Only the final residual reads the held-out target column.
    """
    b = tokens.shape[0]
    with torch.autocast(device_type=tokens.device.type, enabled=False):
        x = tokens.reshape(b, 15, 15, 896)
        # Bound squared norms even for corrupted or extreme float32 inputs.
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).clamp_(-1e12, 1e12)
        visible = (torch.arange(15, device=x.device) - columns[:, None]).abs() > 1
        weights = _attention(x, columns, visible)
        index = columns[:, None, None, None].expand(-1, 15, 1, 896)
        observed = x.gather(2, index)
        # Averaging differences gives exact zero on a constant image.
        residual = weights @ (observed - x)  # B, row, method, channel
        rms = residual.square().mean(-1).sqrt()
        novelty = rms.topk(3, dim=1).values.mean(1)
        return {name: novelty[:, i] for i, name in enumerate(('CTX', 'ALT', 'NULL'))}
