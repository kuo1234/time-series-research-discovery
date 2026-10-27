from __future__ import annotations

import importlib.util
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("h5_recovery_policy_test", HERE / "h5_recovery_policy.py")
assert SPEC and SPEC.loader
policy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(policy)


class _Intervals:
    TIME_STEP = 1
    TIME_WIDTH = 8

    @staticmethod
    def intervals_from_mask(mask):
        values = np.asarray(mask, dtype=bool)
        edges = np.diff(np.r_[False, values, False].astype(np.int8))
        return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))


def _score():
    mask = np.ones(8, dtype=bool)
    diagnostic = np.array([True, True, False, False, True, True, True, True])
    fine = np.array([0.0, 2.0, 3.0, 0.0, 0.0, 2.0, 0.0, 0.0])
    branches = {}
    for offset, name in enumerate(policy.BRANCHES):
        values = np.full(8, np.nan)
        values[diagnostic] = np.array([0.0, 10.0, 1.0, 2.0, 3.0, 4.0]) + offset
        branches[name] = values
    edge = np.full(8, np.nan)
    edge[mask] = 0.25
    return {"fine": fine, "branches": branches, "mask": mask, "diagnostic_mask": diagnostic, "edge": edge}


def test_ranks_use_common_diagnostic_support_only(monkeypatch):
    score = _score()
    rank_data = policy._rank_data(score)
    assert all(np.isnan(rank[2:4]).all() for rank in rank_data.values())
    assert all(np.isfinite(rank[score["diagnostic_mask"]]).all() for rank in rank_data.values())


def test_branch_gated_components_drop_missing_diagnostic_region_but_gate_open_keeps_p0(monkeypatch):
    monkeypatch.setattr(policy, "_h4", lambda: _Intervals())
    score = _score()
    scores = {4: score}
    roles = {"4": "new_anchor"}
    gated = policy._components_for_policy(scores, roles, tau_raw=1.0)
    opened = policy._components_for_policy(scores, roles, tau_raw=1.0, branch_gate=False)
    assert [(item["interval"], item["peak_time"]) for item in gated] == [((1, 2), 1), ((5, 6), 5)]
    assert [(item["interval"], item["peak_time"]) for item in opened] == [((1, 3), 2), ((5, 6), 5)]


def test_payload_rejects_diagnostic_support_outside_official_mask():
    score = _score()
    score["mask"][0] = False
    score["fine"][0] = np.nan
    score["edge"][0] = np.nan
    score["diagnostic_mask"][0] = True
    geometry = {"masks": {3: score["mask"].copy()}}
    with pytest.raises(policy.PolicyBlocked, match="diagnostic support is outside"):
        policy._validate_payload(score | {"vector": np.zeros(240), "parity": {}}, 3, geometry, 8)


def test_valid_branch_diagnostic_component_can_still_pass_frozen_anchor_gate(monkeypatch):
    monkeypatch.setattr(policy, "_h4", lambda: _Intervals())
    score = _score()
    components = policy._components_for_policy({4: score}, {"4": "new_anchor"}, tau_raw=1.0)
    result = policy.admit_components(components, {4: "new_anchor"}, {}, len(score["fine"]))
    assert result["stats"]["stable_single_view"] == 1
    assert result["stats"]["q_only_admitted"] == 0


def test_q_only_component_is_never_admitted():
    component = {
        "view": 9,
        "interval": (1, 3),
        "peak_time": 1,
        "score": np.array([np.nan, 2.0, 1.5, np.nan]),
        "branch_ranks": (0.9, 0.9, 0.9),
        "edge_exposure": 0.1,
    }
    result = policy.admit_components([component], {9: "verification_q"}, {}, 4)
    assert result["accepted"] == []
    assert result["stats"]["q_only_components_ignored"] == 1
    assert result["stats"]["q_only_admitted"] == 0


def test_empty_diagnostic_support_has_no_ranks_and_verification_gain_is_zero(monkeypatch):
    monkeypatch.setattr(policy, "_h4", lambda: _Intervals())
    monkeypatch.setattr(policy, "_contracts", lambda: SimpleNamespace(verification_view=lambda anchor, peak, paid, n: 6))
    score = _score()
    score["diagnostic_mask"][:] = False
    for values in score["branches"].values():
        values[:] = np.nan
    rank_data = policy._rank_data(score)
    assert all(np.isnan(values).all() for values in rank_data.values())
    metric = policy._view_metric(4, score)
    assert np.array_equal(metric["disagreement"], np.zeros_like(score["fine"]))
    assert all(np.isnan(values).all() for values in metric["rank_data"].values())

    ledger = {
        "original_k10": [4], "paid_views": [4], "view_roles": {"4": "new_anchor"},
        "verified_anchors": [], "n_windows": 8,
    }
    masks = {4: np.zeros(8, dtype=bool), 6: np.ones(8, dtype=bool)}
    candidates = policy._verification_candidates(
        ledger, {4: score}, np.ones(8), 1.0, masks, np.ones(8, dtype=bool), 1,
    )
    assert candidates == [{"type": "verify", "anchor": 4, "view": 6, "gain": 0.0, "threshold_exceedance_count": 0}]
    assert policy._components_for_policy({4: score}, ledger["view_roles"], 1.0) == []


def test_gate_open_keeps_official_p0_support_when_diagnostic_support_is_empty(monkeypatch):
    monkeypatch.setattr(policy, "_h4", lambda: _Intervals())
    score = _score()
    score["diagnostic_mask"][:] = False
    for values in score["branches"].values():
        values[:] = np.nan
    ledger = {"view_roles": {"4": "new_anchor"}, "actions": []}
    opened = policy._gate_open_admission({4: score}, ledger, tau_raw=1.0, T=8)
    assert opened["observed_mask"].tolist() == [False, True, True, False, False, True, False, False]
    assert opened["fine"][1] == score["fine"][1]
    assert opened["fine"][2] == score["fine"][2]


def test_g4_tuple_permutation_cannot_restore_components_missing_diagnostics(monkeypatch):
    monkeypatch.setattr(policy, "_h4", lambda: _Intervals())
    score = _score()
    score["diagnostic_mask"][:] = False
    for values in score["branches"].values():
        values[:] = np.nan
    scores = {4: score}
    ledger = {"view_roles": {"4": "new_anchor"}, "actions": [], "verified_anchors": []}
    components = policy._components_for_policy(scores, ledger["view_roles"], tau_raw=1.0)
    assert components == []
    overrides = policy._g4_tuple_permutation("A3Benchmark-TS2", components)
    overrides[(4, 1, 3)] = ((1.0, 1.0, 1.0), 0.0)
    admitted, retained = policy._admit_policy_scores(scores, ledger, tau_raw=1.0, tuple_overrides=overrides)
    assert retained == []
    assert admitted["accepted"] == []
