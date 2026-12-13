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
    _, gate, _ = model(tok, torch.zeros(4,15,6), torch.zeros(4,18), torch.zeros(4,128),
                       sequence_ids=["a","b","a","b"], return_gate=True)
    for i in (0, 1):
        assert torch.equal(gate[i::2], gate[i, 0].expand(2, 15, 7))
    assert not torch.equal(gate[0], gate[1])
    gate[0,0,0].backward()
    assert model.app.proj.weight.grad.abs().sum() > 0
    assert tok.grad[2].abs().sum() > 0 and tok.grad[1::2].abs().sum() == 0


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
