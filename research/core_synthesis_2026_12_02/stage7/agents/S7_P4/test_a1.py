import numpy as np
import pytest
import torch

import p4_route as p4


def test_sequence_gate():
    torch.manual_seed(104)
    series = p4.Route(p4.SERIES).eval()
    route = p4.Route().eval()
    route.load_state_dict(series.state_dict())
    args = (torch.randn(3, 15, 896), torch.randn(3, 15, 6),
            torch.randn(1, 18).expand(3, -1), torch.randn(1, 128).expand(3, -1))
    logits, gate, _ = series(*args, return_gate=True)
    assert torch.equal(gate, gate[:1, :1].expand_as(gate))
    assert logits.std() > 0
    local = route(*args, return_gate=True)[1]
    assert not torch.allclose(local, local[:1, :1].expand_as(local))
    assert p4.counts()[p4.SERIES] == p4.counts()[p4.ARM] == 531240


def test_series_gate_gradient_and_membership():
    torch.manual_seed(104)
    model = p4.Route(p4.SERIES)
    tok = torch.randn(4, 15, 896, requires_grad=True)
    means = torch.rand(2, 128)[[0, 1, 0, 1]]
    _, gate, _ = model(tok, torch.zeros(4,15,6), torch.zeros(4,18), means,
                       sequence_ids=["a","b","a","b"], return_gate=True)
    for i in (0, 1):
        assert torch.equal(gate[i::2], gate[i, 0].expand(2, 15, 7))
    assert not torch.equal(gate[0], gate[1])
    gate[0,0,0].backward()
    assert model.app.proj.weight.grad.abs().sum() > 0
    assert tok.grad[2].abs().sum() > 0 and tok.grad[1::2].abs().sum() == 0
    with pytest.raises(ValueError, match="one cached mean"):
        model(tok, torch.zeros(4,15,6), torch.zeros(4,18), torch.rand(4, 128),
              sequence_ids=["a","b","a","b"])


def series_item(n=130, seed=104):
    rng = np.random.default_rng(seed)
    length = 240 + 60 * (n - 1)
    starts = np.arange(0, length - 239, 60)
    tok = dict(tokens=rng.normal(size=(n, 15, 896)).astype(np.float16), length=length,
               starts=starts, token_sha256="synthetic")
    return p4.series(tok, {k: rng.random(length).astype(np.float32) for k in p4.FIXED})


def test_series_training_gate_equals_full_series_mean():
    """P4-A6: a training batch with 1-3 windows of a series sees the full-series mean."""
    torch.manual_seed(104)
    model = p4.Route(p4.SERIES).eval()
    item, cpu = series_item(), torch.device("cpu")
    item.hidden_mean = p4.p2._model_hidden_mean(model, item.tokens, cpu)
    _, expected = p4.sequence_prediction(model, item, item.sequence_stats, cpu)
    for rows in ([7], [3, 99], [0, 64, 129]):
        k = len(rows)
        _, gate, _ = model(torch.as_tensor(item.tokens[rows], dtype=torch.float32),
                           torch.as_tensor(item.expert_logits[rows]),
                           torch.as_tensor(item.sequence_stats).expand(k, -1),
                           torch.as_tensor(item.hidden_mean).expand(k, -1),
                           sequence_ids=["s"] * k, return_gate=True)
        torch.testing.assert_close(gate[0, 0], torch.as_tensor(expected), rtol=0, atol=1e-6)


def test_series_window_mean_control():
    torch.manual_seed(104)
    model = p4.Route(p4.SERIES).eval()
    item, cpu = series_item(n=70), torch.device("cpu")
    item.hidden_mean = p4.p2._model_hidden_mean(model, item.tokens, cpu)
    with torch.no_grad():
        mean = torch.as_tensor(item.hidden_mean)
        context = torch.cat((torch.as_tensor(item.sequence_stats), model.context_proj(mean)))
        own = model.encode_features(torch.as_tensor(item.tokens, dtype=torch.float32)).mean(1)
        expected = model.gate(torch.cat((own, context.expand(len(own), -1)), -1)).softmax(-1)
        expected = expected.double().mean(0).float()
    score, weights = p4.sequence_prediction(model, item, item.sequence_stats, cpu,
                                            window_mean=True)
    np.testing.assert_allclose(weights, expected.numpy(), rtol=0, atol=1e-6)
    formal, _ = p4.sequence_prediction(model, item, item.sequence_stats, cpu)
    assert score.shape == formal.shape and np.isfinite(score).all()
    with pytest.raises(ValueError, match="requires SERIES"):
        p4.sequence_prediction(p4.Route().eval(), item, item.sequence_stats, cpu,
                               window_mean=True)


def reference_fixture():
    rows, oof, components = [], [], []
    for i in range(200):
        sid = str(i)
        group = str(i // 2)
        rows.append(dict(id=sid, group_id=group, T=300+i+500*(i >= 100),
                         dataset="TSBADU" if i%2 else "UCR2021"))
        oof.append({"id": sid, "group_id": group, "fold": (i//2)%5+1, "B0_VUS-PR": .4})
        for arm in ("R1a", "R1b-x30", "R1b-k3", "R2", "T7"):
            best = "T7" if i < 100 else "R2"
            components.append({"id": sid, "component": arm, "delta_VUS-PR": .1 if arm == best else -.1})
    return rows, dict(outer=dict(oof=oof), single_component_rows=components)


def test_reference_no_test_targets():
    rows, phase = reference_fixture()
    before = p4.select_references(rows, phase)["choices"]
    held = {x["id"] for x in phase["outer"]["oof"] if x["fold"] == 1}
    for row in phase["single_component_rows"]:
        if row["id"] in held:
            row["delta_VUS-PR"] = .5 if row["component"] == "R1a" else -.3
    after = p4.select_references(rows, phase)["choices"]
    for sid in held:
        assert before[p4.LEN][sid] == ("T7" if int(sid) < 100 else "R2")
        for key in (p4.LEN, p4.DB):
            assert before[key][sid] == after[key][sid]


def test_invalid_reference():
    rows, phase = reference_fixture()
    phase["single_component_rows"][0]["delta_VUS-PR"] = float("nan")
    with pytest.raises(ValueError, match="invalid Phase 1"):
        p4.select_references(rows, phase)
