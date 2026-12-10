"""W2-R-equivalent optimizer entry point for the added alignment arms."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable, Iterable, Mapping

import torch

HERE = Path(__file__).resolve().parent
W2R_DIR = HERE.parent / "S6_W2R"
if str(W2R_DIR) not in sys.path:
    sys.path.insert(0, str(W2R_DIR))

from w2r_training import (  # noqa: E402
    BATCH_SIZE,
    EPOCHS,
    GRADIENT_CLIP_NORM,
    LEARNING_RATE,
    POS_WEIGHT_CAP,
    SEEDS,
    WEIGHT_DECAY,
    _fit_pass,
)

try:
    from .align_model import ALIGNMENT_ARMS, create_alignment_model  # noqa: E402
except ImportError:  # direct script/test invocation from this directory
    from align_model import ALIGNMENT_ARMS, create_alignment_model  # noqa: E402


def train_alignment_arm(
    arm: str,
    seed: int,
    batches_for_epoch: Callable[[int], Iterable[Mapping]],
    *,
    pos_weight: float,
    device: str = "cpu",
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
) -> tuple[torch.nn.Module, dict]:
    """Train one pilot arm with W2-R optimizer and retry contracts.

    This is an implementation entry point only. It does not load labels,
    select references, run inference, or calculate metrics.
    """
    if arm not in ALIGNMENT_ARMS or int(seed) not in SEEDS:
        raise ValueError("unregistered S6_ALIGN arm or seed")
    if epochs != EPOCHS or batch_size != BATCH_SIZE:
        raise ValueError("S6_ALIGN inherits W2-R's 10 epochs and batch size 256")
    if not torch.isfinite(torch.tensor(float(pos_weight))) or pos_weight <= 0:
        raise ValueError("pos_weight must be positive and finite")
    target = torch.device(device)
    torch.manual_seed(int(seed))
    model = create_alignment_model(arm).to(target)
    initial_state = {
        key: value.detach().clone() for key, value in model.state_dict().items()
    }
    started = time.perf_counter()
    try:
        losses, _ = _fit_pass(
            model,
            batches_for_epoch,
            device=target,
            pos_weight=min(float(pos_weight), POS_WEIGHT_CAP),
            epochs=epochs,
            batch_size=batch_size,
            gradient_clip=False,
        )
        clipped_retry = False
    except FloatingPointError:
        torch.manual_seed(int(seed))
        model = create_alignment_model(arm).to(target)
        model.load_state_dict(initial_state)
        losses, _ = _fit_pass(
            model,
            batches_for_epoch,
            device=target,
            pos_weight=min(float(pos_weight), POS_WEIGHT_CAP),
            epochs=epochs,
            batch_size=batch_size,
            gradient_clip=True,
        )
        clipped_retry = True
    elapsed = time.perf_counter() - started
    return model, {
        "status": "PASS_TRAINED",
        "arm": arm,
        "seed": int(seed),
        "epochs": epochs,
        "batch_size": batch_size,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip_retry": clipped_retry,
        "gradient_clip_norm_on_retry": (
            GRADIENT_CLIP_NORM if clipped_retry else None
        ),
        "epoch_losses": [float(value) for value in losses],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "fit_wall_seconds": float(elapsed),
        "receipt_note": "fit time excludes metrics and evaluation",
    }


__all__ = ["train_alignment_arm"]
