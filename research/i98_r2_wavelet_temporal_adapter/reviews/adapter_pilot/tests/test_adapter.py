import numpy as np
import pytest

torch = pytest.importorskip("torch")
ad = pytest.importorskip("adapter")
core = ad.core


def _tokens(seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(1, 15, 15, 896, generator=g)
    return (base + 0.5 * torch.randn(21, 15, 15, 896, generator=g)).float()


def test_p_scores_equal_score_grid():
    t = _tokens()
    ref = core.score_grid(t, core.coarse_centres(), core.STARTS60)
    got = ad.p_scores(t.reshape(21, 225, 896)).numpy()
    assert np.max(np.abs(ref - got)) < 1e-9


def test_gradient_flows_and_is_finite():
    t = _tokens(1).reshape(21, 225, 896).requires_grad_(True)
    s = ad.p_scores(t)
    s.sum().backward()
    assert torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0


def test_zero_init_is_identity_and_gives_base_p():
    t = _tokens(2).reshape(21, 225, 896)
    m = ad.Adapter(din=64)
    g = ad.tok_guide(torch.randn(21, 15, 64))
    out = m(t, g)
    assert torch.equal(out, t)
    assert np.max(np.abs(ad.p_scores(out).detach().numpy() - core.score_grid(t.reshape(21, 15, 15, 896), core.coarse_centres(), core.STARTS60))) < 1e-9


def test_param_budget_all_arms():
    for din in (32, 64):
        for use_tok in (True, False):
            m = ad.Adapter(din=din, use_tok=use_tok)
            assert m.n_params() <= 1_000_000
    assert 240_000 < ad.Adapter(din=64).n_params() < 270_000


def test_numeric_only_ignores_token():
    m = ad.Adapter(din=64, use_tok=False, zero_init=False)
    g = ad.tok_guide(torch.randn(21, 15, 64))
    x1, x2 = torch.randn(21, 225, 896), torch.randn(21, 225, 896)
    assert torch.allclose(m.delta(x1, g), m.delta(x2, g))


def test_guide_is_column_aligned():
    G = torch.arange(21 * 15 * 4, dtype=torch.float32).reshape(21, 15, 4)
    t = ad.tok_guide(G)
    assert t.shape == (21, 225, 4)
    assert torch.equal(t[3, 2 * 15 + 7], G[3, 7])            # token (row 2, col 7) gets the guide of column 7


def test_rank_loss_prefers_correct_order():
    s_good = torch.cat([torch.zeros(50), torch.ones(10) * 3]).double()
    y = torch.cat([torch.zeros(50), torch.ones(10)]).bool()
    halo = y.clone()
    s_bad = s_good.flip(0)
    assert ad.rank_loss(s_good, y, halo) < ad.rank_loss(s_bad, y, halo)
