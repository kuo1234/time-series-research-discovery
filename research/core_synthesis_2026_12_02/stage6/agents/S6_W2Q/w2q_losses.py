"""Fixed W2-Q soft-BCE and paired logit objectives."""
from __future__ import annotations

import torch
import torch.nn.functional as F

POINTS_PER_COL = 16
N_COLS = 15
CONTEXT_ZONE = (104, 136)
CONTEXT_MARGIN_LOGIT = 1.0
LOSS_WEIGHTS = {
    "L_AD": 1.0,
    "L_nuisance": 1.0,
    "L_context": 1.0,
    "L_preserve": 1.0,
}


def column_logits(point_logits: torch.Tensor) -> torch.Tensor:
    if point_logits.ndim != 2 or point_logits.shape[1] != 240:
        raise ValueError("point logits must have shape [B,240]")
    return point_logits.reshape(-1, N_COLS, POINTS_PER_COL).mean(dim=-1)


def p5_soft_bce(
    point_logits: torch.Tensor,
    point_targets: torch.Tensor,
    *,
    pos_weight: float,
) -> torch.Tensor:
    """P5 column soft-BCE; targets are the mean of each 16 point labels."""
    if point_targets.shape != point_logits.shape:
        raise ValueError("point targets and logits must have matching [B,240] shapes")
    if not torch.isfinite(point_targets).all() or torch.any(
        (point_targets < 0) | (point_targets > 1)
    ):
        raise ValueError("point targets must be finite values in [0,1]")
    col_target = point_targets.reshape(-1, N_COLS, POINTS_PER_COL).mean(dim=-1)
    return F.binary_cross_entropy_with_logits(
        column_logits(point_logits),
        col_target,
        pos_weight=torch.as_tensor(
            float(pos_weight), dtype=point_logits.dtype, device=point_logits.device
        ),
        reduction="none",
    ).mean(dim=1)


def masked_nonincrease_hinge(
    clean_logits: torch.Tensor,
    changed_logits: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean relu(changed-clean) over valid points, then equal-weight pairs."""
    if clean_logits.shape != changed_logits.shape or clean_logits.ndim != 2:
        raise ValueError("paired logits must have matching [pairs,points] shapes")
    if valid_mask.shape != clean_logits.shape:
        raise ValueError("valid mask must match paired logits")
    mask = valid_mask.to(dtype=torch.bool, device=clean_logits.device)
    if not mask.any(dim=1).all():
        raise ValueError("every nuisance pair must have at least one valid point")
    per_pair = (F.relu(changed_logits - clean_logits) * mask).sum(dim=1)
    per_pair = per_pair / mask.sum(dim=1)
    return per_pair.mean()


def context_margin_hinge(
    four_cell_logits: torch.Tensor,
    *,
    zone: tuple[int, int] = CONTEXT_ZONE,
    margin: float = CONTEXT_MARGIN_LOGIT,
) -> torch.Tensor:
    """W1b' balanced context contrast with the registered positive direction."""
    if four_cell_logits.ndim != 3 or four_cell_logits.shape[1:] != (4, 240):
        raise ValueError("four-cell logits must have shape [pairs,4,240]")
    begin, end = zone
    if not 0 <= begin < end <= 240 or margin <= 0:
        raise ValueError("invalid context zone or margin")
    local = four_cell_logits[..., begin:end].mean(dim=-1)
    u0c0, u0c1, u1c0, u1c1 = local.unbind(dim=1)
    incompatible = (u0c1 + u1c0) / 2.0
    compatible = (u0c0 + u1c1) / 2.0
    return F.relu(float(margin) - (incompatible - compatible)).mean()


def benign_context_nonincrease_hinge(
    clean_logits: torch.Tensor,
    benign_logits: torch.Tensor,
    *,
    zone: tuple[int, int] = CONTEXT_ZONE,
) -> torch.Tensor:
    """Q3 control: a benign context transplant must not raise the central logit."""
    if clean_logits.shape != benign_logits.shape or clean_logits.ndim != 2:
        raise ValueError("benign context logits must have matching [pairs,points] shapes")
    begin, end = zone
    if not 0 <= begin < end <= clean_logits.shape[1]:
        raise ValueError("invalid benign-context scoring zone")
    clean = clean_logits[:, begin:end].mean(dim=1)
    benign = benign_logits[:, begin:end].mean(dim=1)
    return F.relu(benign - clean).mean()


def preserve_event_hinge(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    event_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean relu(Q1-stopgrad minus student) over positive point labels."""
    if (
        student_logits.shape != teacher_logits.shape
        or event_mask.shape != student_logits.shape
        or student_logits.ndim != 2
    ):
        raise ValueError("preserve tensors must have matching [B,240] shapes")
    mask = event_mask.to(dtype=torch.bool, device=student_logits.device)
    if not mask.any():
        return student_logits.new_zeros(())
    difference = F.relu(teacher_logits.detach() - student_logits)
    counts = mask.sum(dim=1)
    active = counts > 0
    per_row = (difference * mask).sum(dim=1) / counts.clamp_min(1)
    return per_row[active].mean()


__all__ = [
    "CONTEXT_MARGIN_LOGIT",
    "CONTEXT_ZONE",
    "LOSS_WEIGHTS",
    "benign_context_nonincrease_hinge",
    "column_logits",
    "context_margin_hinge",
    "masked_nonincrease_hinge",
    "p5_soft_bce",
    "preserve_event_hinge",
]
