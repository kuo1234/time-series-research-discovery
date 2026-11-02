import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

MODULE = Path(__file__).parents[1] / "research/issue20_integration_design/p06_transfer.py"
SPEC = importlib.util.spec_from_file_location("p06_transfer_test", MODULE)
p06 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(p06)


def test_stream_seeds_are_independent_and_positions_are_random():
    params = p06.draw_parameters(400000)
    a = p06.make_stream(params, 340000, "point")
    b = p06.make_stream(params, 340001, "point")
    assert a.event_spans[0][0] != 400
    assert b.event_spans[0][0] != 400
    assert a.event_spans != b.event_spans
    assert not np.array_equal(a.values, b.values)
    assert p06.stream_phase(345000 + 1_000_000) != p06.stream_phase(345000 + 2_000_000)


def test_frequency_replaces_actual_periodic_component_and_omission_keeps_noise():
    params = p06.draw_parameters(400000)
    freq = p06.make_stream(params, 345000, "frequency")
    lo, hi = freq.event_spans[0]
    bg = p06.make_background(params, 345000 + 4_000_000)
    assert not np.allclose(freq.values[lo:hi], bg[lo:hi])
    assert not np.allclose(freq.values[lo:hi],
                           p06.periodic_component(params, np.arange(lo, hi)))
    omit = p06.make_stream(params, 345000, "omission")
    lo, hi = omit.event_spans[0]
    assert np.std(omit.values[lo:hi]) > 0


def test_hash_checked_before_pickle_load(tmp_path, monkeypatch):
    payload = tmp_path / "bad.pkl"
    payload.write_bytes(b"not a model")
    monkeypatch.setattr(p06.pickle, "loads", lambda *_: pytest.fail("unpickled before hash check"))
    with pytest.raises(ValueError, match="SHA-256"):
        p06.load_frozen_model(payload, "0" * 64)


def test_threshold_stream_does_not_become_empirical_tail_reference(monkeypatch):
    marker = np.array([[999.]])
    seen = []
    monkeypatch.setattr(p06.fusion, "_scores", lambda raw, transformed, heads, cal: seen.append(cal) or {})
    p06.score_stream(np.zeros((1, 7)), np.zeros(7), np.ones(7), {}, marker)
    assert seen == [marker]
    assert p06.VALID.stop - p06.VALID.start == 896


def test_event_precision_and_flank_diagnostics():
    labels = np.zeros(100, dtype=np.int8)
    labels[20:25] = 1
    scores = np.zeros(100)
    scores[21] = 3
    scores[60] = 2
    metrics = p06.metrics_for(scores, labels, threshold=1)
    assert metrics["event_recall"] == 1
    assert metrics["event_precision"] == pytest.approx(.5)
    assert metrics["normal_fpr"] == pytest.approx(1 / 95)
    assert metrics["event_count"] == 1

    spans = [(100, 120)]
    overlap = p06.context_overlap(spans, [105, 164], width=65)
    assert overlap["center_contamination_fraction"] == .5
    assert overlap["flank_anomaly_fraction"] > 0

    observed = np.arange(200, dtype=float)
    clean = -observed
    repaired = p06.paired_flank_repair(observed, clean, center=100, width=65)
    assert np.array_equal(repaired[68:133], observed[68:133])
    assert np.array_equal(repaired[36:68], clean[36:68])
    assert np.array_equal(repaired[133:165], clean[133:165])

    two_events = np.zeros(20, dtype=np.int8)
    two_events[2:4] = 1
    two_events[8:10] = 1
    merged_alarm = np.ones(20)
    merged = p06.metrics_for(merged_alarm, two_events, threshold=0)
    assert merged["event_recall"] == 1
    assert merged["event_precision"] == 1
    assert merged["point_precision"] == pytest.approx(4 / 20)

    one_event = np.zeros(20, dtype=np.int8)
    one_event[5:10] = 1
    duplicate_alarms = np.zeros(20)
    duplicate_alarms[6] = 1
    duplicate_alarms[8] = 1
    duplicate = p06.metrics_for(duplicate_alarms, one_event, threshold=0)
    assert duplicate["event_recall"] == 1
    assert duplicate["event_precision"] == pytest.approx(.5)


def test_prepare_only_does_not_fit(monkeypatch, tmp_path):
    monkeypatch.setattr(p06.fusion, "_fit_heads", lambda *_: pytest.fail("fit called"))
    monkeypatch.setattr(p06, "sha256", lambda _: p06.EXPECTED_MODEL_SHA256)
    monkeypatch.setattr(p06.pickle, "loads", lambda *_: pytest.fail("pickle loaded"))
    args = ["--model", "does-not-have-to-be-loaded", "--out", str(tmp_path / "empty"), "--prepare-only"]
    assert p06.main(args) == 0


def test_control_gate_checks_each_control_separately():
    records = []
    families = (*p06.FAMILIES, *p06.CONTROLS)
    for family in families:
        for method in p06.METHODS:
            ap = .9 if method == "full_head" else (.85 if method == "local_global_head" else .8)
            if family == "point":
                ap = .6 if method != "local_raw" else .6
            records.append({"seed": 1, "family": family, "method": method,
                            "raw_point_ap": ap,
                            "event_recall": .8 if family in ("level", "inversion", "frequency", "repeated", "omission") else None,
                            "event_precision": .8, "point_precision": .8,
                            "normal_fpr": .01, "anomaly_point_recall": .8,
                            "event_top1pct_localization": .8,
                            "alarm_fraction": .04 if family == "unseen_regime" and method == "full_head" else .01})
    result = p06.aggregate_metrics(records)
    assert not result["gates"]["ALL_CONTROL_SAFETY"]
    assert result["control_alarm_fraction"]["unseen_regime"] == .04
    assert result["gates"]["decision"] == "TRANSFER_FAIL/REFRAME"


def test_mocked_run_writes_all_formal_families_and_controls(monkeypatch, tmp_path):
    monkeypatch.setattr(p06, "TEST_SEEDS", (340000,))
    monkeypatch.setattr(p06, "load_frozen_model", lambda _: ({}, p06.EXPECTED_MODEL_SHA256))
    monkeypatch.setattr(p06.fusion, "_raw_channels", lambda values, reference:
                        np.zeros((len(values) - 128, 7)))
    monkeypatch.setattr(p06, "score_stream", lambda raw, mu, sd, heads, scale:
                        {m: np.zeros(896) for m in p06.METHODS})
    monkeypatch.setattr(p06, "_thresholds", lambda scores: {m: 1. for m in p06.METHODS})
    monkeypatch.setattr(p06, "oracle_context_rows", lambda params, seed, family, stream, clean, ref, cal:
                        [{"seed": seed, "family": family, "observed_scale_cal_tail": .5,
                          "repaired_scale_cal_tail": .5, "arm": "ORACLE_CONTEXT_DIAGNOSTIC_ONLY"}])
    out = tmp_path / "mock-run"
    model = tmp_path / "mock-model"
    model.write_bytes(b"mock")
    p06.run(model, out)
    rows = json.loads((out / "test_340000_scores.json").read_text())
    assert len(rows) == 10 * len(p06.METHODS)
    assert {r["family"] for r in rows} == set(p06.FORMAL_FAMILIES)
    with np.load(out / "test_340000_scores.npz") as arrays:
        assert arrays["scores"].shape == (10, len(p06.METHODS), 896)
        assert arrays["scores"].dtype == np.float64
    metrics = json.loads((out / "metrics.json").read_text())
    assert "ALL_CONTROL_SAFETY" in metrics["gates"]
    assert (out / "oracle_context_diagnostic.json").is_file()
