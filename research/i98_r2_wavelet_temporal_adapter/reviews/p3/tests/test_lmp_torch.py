"""Parity of lmp_torch with the sealed upstream OEWK readout (run on kuo; PYTHONPATH = P1 pilot code + p2/code + p3/code)."""
import json
from pathlib import Path

import numpy as np
import torch

import lmp_torch as LT
import score_pilot as sp
from i96_core import pl

HOME = Path.home()


def _tokens(n=3):
    plan = json.loads((sp.P1 / "plan.json").read_text())["cases"]
    return [torch.from_numpy(np.load(sp.P1 / "tokens" / f"{c['index']:03d}.npz")["global"]).float().reshape(21, 225, 896)
            for c in plan[:: max(1, len(plan) // n)][:n]]


def test_forward_parity_cpu_and_gpu():
    light = pl.ViT4TSScorer(sp.UPSTREAM, sp.WEIGHTS, device="cpu", nthreads=8)
    for x in _tokens(3):
        ref = light.arms(x, None, which=("OEWK",))["OEWK"]
        cpu = LT.readout(x).numpy()
        assert np.abs(cpu - ref).max() < 1e-6, np.abs(cpu - ref).max()
        if torch.cuda.is_available():
            gpu = LT.readout(x.cuda()).cpu().numpy()
            assert np.abs(gpu - ref).max() < 1e-4, np.abs(gpu - ref).max()


def test_gradients_finite():
    x = _tokens(1)[0].clone().requires_grad_(True)
    s = LT.readout(x)
    s[600:620].mean().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_weighted_path_matches_exact_path():
    # top-k column pooling is not additive across scales, but it is positively homogeneous: weights (.5,.5,.5) == 1.5 x LMP
    x = _tokens(1)[0]
    m = LT.scale_maps(x)
    assert torch.allclose(LT.readout(x, (0.5, 0.5, 0.5), maps=m), 1.5 * LT.readout(x, maps=m), atol=1e-10)
