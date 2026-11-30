import pytest
import torch

from e1_jbu_fix import jbu_stable, jbu_weights_stable
from stageD_jbu import jbu


@pytest.mark.parametrize("delta", [0.45, 1.0])
def test_clamp_and_underflow(delta):
    weights_as_tokens = torch.eye(15).expand(1, 15, 15, 15)
    guide = torch.full((1, 60), delta)
    coarse = torch.zeros(1, 15)
    original = jbu(weights_as_tokens, guide, coarse, 0.05)
    stable = jbu_stable(weights_as_tokens, guide, coarse, 0.05)
    if delta == 1.0:
        assert (original == 0).all()
    else:
        assert ((0 < original.sum(-1)) & (original.sum(-1) < 1)).all()
    assert torch.isfinite(stable).all()
    torch.testing.assert_close(stable.sum(-1), torch.ones(1, 15, 60))


def test_regular_weights_and_projection():
    rng = torch.Generator().manual_seed(96)
    patches = torch.rand(2, 15, 15, 8, generator=rng)
    guide = torch.rand(2, 15, 60, generator=rng)
    coarse = torch.rand(2, 15, 15, generator=rng)
    stable = jbu_stable(patches, guide, coarse, 0.25)
    torch.testing.assert_close(stable, jbu(patches, guide, coarse, 0.25), atol=1e-6, rtol=0)
    torch.testing.assert_close(jbu_weights_stable(guide, coarse, 0.25).sum(-1), torch.ones(2, 15, 60))
