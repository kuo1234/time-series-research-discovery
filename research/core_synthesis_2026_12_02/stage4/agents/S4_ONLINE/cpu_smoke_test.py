#!/usr/bin/env python3
"""CPU-only smoke checks for S4_ONLINE scoring (does not encode or use labels)."""
from __future__ import annotations

import numpy as np
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "dependencies"))
import online_runner as runner


def main() -> None:
    torch.set_num_threads(4)
    runner.DEVICE = "cpu"
    rng = np.random.default_rng(202712070103)
    tokens = rng.normal(size=(12, 225, 8)).astype(np.float32)
    starts = np.arange(12, dtype=np.int64) * 60

    online, train_ids, score_start = runner.online_score(
        tokens, starts, train_end=600, length=900, torch=torch
    )
    offline = runner.offline_score(tokens, starts, length=900, torch=torch)
    assert train_ids == list(range(7))
    assert score_start == 7
    assert set(online) == {
        "ON_K0", "ON_K1", "ON_M1", "ON_M23", "ON_FULL",
        "ON_K1_raw", "ON_FULL_raw",
    }
    assert set(offline) == {"OFF_X_k3", "OFF_PCW_k3", "OFF_PCW_x30"}
    for result in (*online.values(), *offline.values()):
        assert result["score"].shape == (900,)
        assert np.isfinite(result["score"]).all()
    assert runner.readout_lab(np.ones(225), torch=torch).shape == (240,)
    print("S4_ONLINE CPU smoke: online/offline arms, stitch, and lab readout passed")


if __name__ == "__main__":
    main()
