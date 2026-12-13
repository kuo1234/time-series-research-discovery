import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import possub as ps  # noqa: E402


def test_shared_projector_rejects_large_opposite_residual():
    u = np.arange(ps.POSITIONS, dtype=float)
    u -= u.mean()
    cf = np.array([np.column_stack((u, sign * 10 * u)) for sign in (1, -1)])
    B, _ = ps.positional_basis(cf, s=1)
    np.testing.assert_allclose(B @ B.T, np.diag([1, 0]), atol=1e-12)


def test_zero_template_energy_stops():
    a = np.arange(ps.POSITIONS * 2).reshape(ps.POSITIONS, 2)
    with np.testing.assert_raises_regex(ValueError, "template energy"):
        ps.positional_basis(np.stack((a, -a)))


def _cf(seed=0, n=8, d=32, s_true=3):
    rng = np.random.default_rng(seed)
    pos = rng.normal(size=(ps.POSITIONS, s_true)) @ rng.normal(size=(s_true, d))
    return pos[None] + 0.01 * rng.normal(size=(n, ps.POSITIONS, d)), pos


def test_basis_recovers_low_rank_positional_part():
    cf, pos = _cf()
    B, st = ps.positional_basis(cf, var_target=0.99)
    assert st["s"] <= 4
    assert np.allclose(B.T @ B, np.eye(B.shape[1]), atol=1e-8)
    centered = pos - pos.mean(0)
    resid = centered - (centered @ B) @ B.T
    assert (resid ** 2).sum() / (centered ** 2).sum() < 1e-3


def test_project_out_idempotent_and_orthogonal():
    cf, _ = _cf()
    B, _ = ps.positional_basis(cf, s=3)
    x = np.random.default_rng(1).normal(size=(5, ps.POSITIONS, 32)).astype(np.float32)
    y = ps.project_out(x, B)
    z = ps.project_out(y, B)
    assert np.allclose(y, z, atol=1e-5)
    assert np.abs(y.reshape(-1, 32) @ B).max() < 1e-4


def test_template_and_diagnostics():
    cf, pos = _cf()
    t = ps.positional_template(cf)
    assert np.allclose(t.mean(0), 0, atol=1e-10)
    B, _ = ps.positional_basis(cf, s=3)
    clean = pos[None] + np.random.default_rng(2).normal(scale=.01, size=(20, ps.POSITIONS, 32))
    d = ps.contamination_diagnostics(clean, t, B)
    assert d["pos_share_in_basis"] > 0.99 and d["template_cos"] > 0.99
    y = ps.subtract_template(clean.astype(np.float32), t)
    assert y.shape == clean.shape


def test_render_content_free_shapes():
    v, labels = ps.render_content_free()
    assert v.shape == (len(labels), 3, ps.W, ps.W)
    assert labels[0] == "blank"
    # 空白圖只有座標框（與 upstream 渲染一致）；水平線圖多出線條像素
    assert (v[1:] < 1).sum(axis=(1, 2, 3)).min() > (v[0] < 1).sum()


def test_basis_is_position_bound():
    # 每張圖用不同的位置打亂：共享模板消失，v1 的堆疊 SVD 不會察覺，v2 會
    cf, _ = _cf(n=12)
    rng = np.random.default_rng(3)
    shuffled = np.stack([img[rng.permutation(ps.POSITIONS)] for img in cf])
    _, st_ok = ps.positional_basis(cf, s=3)
    _, st_sh = ps.positional_basis(shuffled, s=3)
    assert st_ok["template_to_residual_energy"] > 100 * st_sh["template_to_residual_energy"]


def test_random_basis_orthonormal():
    B = ps.random_basis(32, 5)
    assert np.allclose(B.T @ B, np.eye(5), atol=1e-10)
