import numpy as np
import torch

import p4_pt as pt
import p4_route as route
from run_pt import median_one


def test_spike():
    x = np.array([0, 1, 0, 1, 11, 1, 0, 1, 0])
    np.testing.assert_allclose(pt.point_expert(x), np.array([1,1,1,10,10,10,1,1,1])/1.4826)


def test_constant():
    assert not pt.point_expert(np.ones(12)).any()
    assert not pt.point_expert([1]).any()


def test_zero_mad():
    # d = [0,0,0,1,2], MAD = 0, IQR = 1.
    np.testing.assert_allclose(pt.point_expert([0,0,0,1,3]), np.array([0,0,1,2,2])*1.349)
    assert not pt.point_expert([0]*10 + [9] + [0]*10).any()


def test_channel_max():
    x = np.array([[0,0,0,1,3], [0,1,0,4,1], [4]*5]).T
    np.testing.assert_array_equal(pt.point_expert(x),
        np.maximum(pt.point_expert(x[:, 0]), pt.point_expert(x[:, 1])))


def test_median_subset():
    assert median_one(np.array([1,0,1,0,1,1]))
    assert not median_one(np.array([1,0,1,1]))


def test_zero_weight_exact_route():
    rng = np.random.default_rng(104)
    torch.manual_seed(104)
    length = 4217
    starts = np.arange(0, length-239, 60)
    tok = dict(tokens=rng.normal(size=(len(starts),15,896)).astype(np.float16),
               length=length, starts=starts, token_sha256="synthetic")
    item = route.series(tok, {k: rng.random(length) for k in route.FIXED})
    model = route.Route().eval()
    cpu = torch.device("cpu")
    item.hidden_mean = route.p2._model_hidden_mean(model, item.tokens, cpu)
    expected, _ = route.p2._predict_one(model, "P2", item, item.sequence_stats, cpu)
    pt.augment(item, rng.random(length))

    class ZeroPT(torch.nn.Module):
        def forward(self, tokens, fixed, stats, hidden, **kwargs):
            cols, w, details = model(tokens, fixed[:, :, :6], stats[:, :18], hidden, **kwargs)
            return cols, torch.cat((w[:, :, :6], torch.zeros_like(w[:, :, :1]), w[:, :, 6:]), -1), details

    actual, gate = pt.predict(ZeroPT(), item, item.sequence_stats, cpu)
    assert gate[6] == 0
    np.testing.assert_array_equal(actual, expected)


def test_pt_residual():
    from types import SimpleNamespace
    class PTOnly(torch.nn.Module):
        def forward(self, *args, **kwargs):
            w = torch.zeros(1, 15, 8)
            w[:, :, 6] = 1
            return torch.zeros(1, 15), w, None
    item = SimpleNamespace(starts=np.array([0]), length=240, tokens=np.zeros(1),
        expert_logits=np.zeros(1), hidden_mean=np.zeros(128), pt_rank=np.arange(240)/240)
    score, _ = pt.predict(PTOnly(), item, np.zeros(21), torch.device("cpu"))
    np.testing.assert_allclose(score, .5 + (np.arange(240)%16-7.5)/240)


def test_dot_tail_counterexample():
    from scipy.stats import rankdata
    from types import SimpleNamespace

    class QuarterPT(torch.nn.Module):
        def forward(self, *args, **kwargs):
            w = torch.zeros(1, 15, 8)
            w[:, :, 6] = .25
            w[:, :, 0] = .75
            return torch.zeros(1, 15), w, None

    x = np.arange(280) % 2
    x[240] = 101
    ranks = (rankdata(pt.point_expert(x)) - .5) / len(x)
    item = SimpleNamespace(starts=np.array([0]), length=len(x), tokens=np.zeros(1),
        expert_logits=np.zeros(1), hidden_mean=np.zeros(128), pt_rank=ranks)
    controls = {}
    score, _ = pt.predict(QuarterPT(), item, np.zeros(21), torch.device("cpu"),
                          controls=controls, sid="dot")
    old = controls[pt.LEGACY]["dot"]
    np.testing.assert_allclose(old[279], 5.54408, atol=.00001)
    assert old.argmax() == 279 and score[279] < score.max()
    assert np.all(score[240:] == .5) and np.all(controls[pt.COLUMN]["dot"] == .5)
    np.testing.assert_array_equal(score[:240], old[:240])
    assert pt.tail_flips(controls[pt.LEGACY], {"dot": score})["totals"]["exited"] == 3
