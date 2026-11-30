"""test_i94_eval.py -- unit tests for i94_eval / i94_fixture / i94_pipeline (normalisers).  No model, no encoder.
Run:  python -m pytest -q test_i94_eval.py        (or: python test_i94_eval.py)
Optional (skipped if absent): R3 archive replay  -> set I94_R3_ROOT=<dir with arc1/, result/ and r3_common.py importable>."""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i94_eval as ev  # noqa: E402
import i94_fixture as fx  # noqa: E402
import i94_pipeline as pl  # noqa: E402


# ------------------------------------------------------------------------------------------------ AP / ties
def ap_tiegroup(pos, neg):
    """independent AP by distinct-score groups (no sklearn)"""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    u = np.unique(np.concatenate([pos, neg]))[::-1]
    tp = fp = 0
    ap = 0.0
    for v in u:
        cp, cn = (pos == v).sum(), (neg == v).sum()
        tp += cp
        fp += cn
        ap += cp / len(pos) * tp / (tp + fp)
    return ap


def test_ap_all_tied_is_prevalence_legacy_is_one():
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    s = np.ones(10)
    assert ev.ap_tieaware(y, s) == pytest.approx(0.2)
    vec = s.copy()
    neg = np.ones(10, bool)
    neg[[0, 4]] = False
    # legacy replay (positives = span) gives 1.0 on a fully tied vector -> the bias fixed by the R3 erratum
    assert ev.ap_r3_legacy(vec, (0, 1), np.r_[False, np.ones(9, bool)]) == pytest.approx(1.0)
    assert ev.ap_tieaware(np.r_[1, np.zeros(9)], vec) == pytest.approx(0.1)


def test_ap_mixed_ties_hand_value():
    # scores: pos {3,2}, neg {3,1}: threshold 3 -> TP1 FP1 (P=.5,R=.5); threshold 2 -> TP2 FP1 (P=2/3,R=1); AP = .5*.5 + .5*(2/3)
    y = np.array([1, 1, 0, 0])
    s = np.array([3.0, 2.0, 3.0, 1.0])
    assert ev.ap_tieaware(y, s) == pytest.approx(0.5 * 0.5 + 0.5 * 2 / 3)


def test_ap_vs_independent_tiegroup_random_many_ties():
    g = np.random.default_rng(1)
    for _ in range(300):
        npos, nneg = int(g.integers(1, 6)), int(g.integers(5, 60))
        pos = g.integers(0, 6, npos).astype(float)
        neg = g.integers(0, 6, nneg).astype(float)
        y = np.r_[np.ones(npos), np.zeros(nneg)]
        assert ev.ap_tieaware(y, np.r_[pos, neg]) == pytest.approx(ap_tiegroup(pos, neg), abs=1e-12)


def test_ap_no_positive_nan():
    assert np.isnan(ev.ap_tieaware(np.zeros(5), np.arange(5.0)))


def test_legacy_bias_not_one_directional():
    # tie group with positives only, preceded by many negatives: legacy < standard (erratum remark)
    vec = np.r_[np.full(20, 5.0), np.full(2, 1.0), np.full(10, 0.0)]
    neg = np.r_[np.ones(20, bool), np.zeros(2, bool), np.ones(10, bool)]
    new = ev.ap_tieaware(np.r_[np.ones(2), np.zeros(30)], np.r_[vec[20:22], vec[neg]])
    old = ev.ap_r3_legacy(vec, (20, 22), neg)
    assert new == pytest.approx(ap_tiegroup(vec[20:22], vec[neg]))
    assert old != pytest.approx(new)


# ------------------------------------------------------------------------------------------------ R3 contract
def test_r3_neg_mask_matches_sealed_definition():
    T = 1440
    span, ts = (558, 562), 1038
    ref = np.ones(T, bool)
    ref[max(0, span[0] - 16):span[1] + 16] = False
    ref[max(0, ts - 2 - 16):ts + 2 + 16] = False
    assert np.array_equal(ev.r3_neg_mask(T, span, (ts - 2, ts + 2)), ref)


def test_r3_masked_weak_ap_perfect_and_worst():
    T = 300
    v = np.zeros(T)
    v[100:104] = 1.0
    v[250] = 5.0       # strong event: masked out of the negatives
    assert ev.r3_masked_weak_ap(v, (100, 104), (248, 252)) == pytest.approx(1.0)
    assert ev.r3_masked_weak_ap(v, (100, 104), (248, 252)) != ev.r3_masked_weak_ap(v, (100, 104), None)   # unmasked strong ranks above weak
    w = np.ones(T)
    w[100:104] = 0.0
    assert ev.r3_masked_weak_ap(w, (100, 104), None) < 0.05


# ------------------------------------------------------------------------------------------------ evaluate
def _labels(T=600):
    return ev.make_labels(T, [("weak", 100, 104), ("strong", 400, 404)])


def test_evaluate_point_aps_and_masks():
    lab = _labels()
    s = np.zeros(600)
    s[100:104] = 1.0
    s[400:404] = 2.0
    r = ev.evaluate(s, lab, compute_vus=False)
    assert r["ap_all"] == pytest.approx(1.0) and r["ap_weak_masked"] == pytest.approx(1.0) and r["ap_strong_masked"] == pytest.approx(1.0)
    # points right next to the strong event are inside the +-16 buffer: raising them hurts b0 but not the buffered AP
    s2 = s.copy()
    s2[404:410] = 3.0
    r2 = ev.evaluate(s2, lab, compute_vus=False)
    assert r2["ap_weak_masked"] == pytest.approx(1.0)          # buffered negatives exclude 404..420
    assert r2["ap_weak_masked_b0"] < 1.0
    assert r2["ap_all"] < 1.0


def test_evaluate_weak_ap_equals_r3_for_r3_layout():
    g = np.random.default_rng(3)
    s = g.standard_normal(1440)
    ws, ss = (700, 704), (1180, 1184)
    lab = ev.make_labels(1440, [("weak", *ws), ("strong", *ss)])
    r = ev.evaluate(s, lab, compute_vus=False)
    assert r["ap_weak_masked"] == pytest.approx(ev.r3_masked_weak_ap(s, ws, ss))
    assert r["er_diag_weak"] == pytest.approx(ev.er_r3(s, ws, ev.r3_neg_mask(1440, ws, ss)))


def test_mask_spans_reproduces_r3_paired_w_evaluation():
    g = np.random.default_rng(8)
    s = g.standard_normal(1440)
    ws, ss = (700, 704), (1180, 1184)
    w_only = ev.make_labels(1440, [("weak", *ws)])
    r = ev.evaluate(s, w_only, compute_vus=False, mask_spans=[ss])
    assert r["ap_weak_masked"] == pytest.approx(ev.r3_masked_weak_ap(s, ws, ss))
    assert r["er_diag_weak"] == pytest.approx(ev.er_r3(s, ws, ev.r3_neg_mask(1440, ws, ss)))
    assert ev.evaluate(s, w_only, compute_vus=False)["ap_weak_masked"] != r["ap_weak_masked"]


def test_halo_ap_removes_strong_halo_but_buffered_ap_does_not():
    T = 1000
    lab = ev.make_labels(T, [("weak", 200, 204), ("strong", 700, 704)])
    s = np.zeros(T)
    s[200:204] = 1.0
    s[700:704] = 5.0
    s[704:900] = 2.0                        # halo of the strong event (higher than the weak event)
    r = ev.evaluate(s, lab, compute_vus=False)
    assert r["ap_weak_masked"] < 0.1       # +-16 buffer leaves most of the halo in the negatives
    assert r["ap_weak_halo"] == pytest.approx(1.0)
    assert r["ap_strong_halo"] == pytest.approx(1.0)
    w_only = ev.make_labels(T, [("weak", 200, 204)])
    assert ev.evaluate(s, w_only, compute_vus=False, mask_spans=[(700, 704)])["ap_weak_halo"] == pytest.approx(1.0)


def test_local_ap_uses_only_neighbourhood():
    T = 1000
    lab = ev.make_labels(T, [("weak", 200, 204), ("strong", 700, 704)])
    s = np.zeros(T)
    s[200:204] = 1.0
    s[600:690] = 3.0                         # loud region far (>240) from the weak event: ignored by the local AP
    s[700:704] = 5.0
    r = ev.evaluate(s, lab, compute_vus=False)
    assert r["ap_weak_local"] == pytest.approx(1.0)
    assert r["ap_weak_masked"] < 0.2
    s2 = s.copy()
    s2[300:330] = 2.0                        # a louder neighbour inside 240 of the weak event
    assert ev.evaluate(s2, lab, compute_vus=False)["ap_weak_local"] < 0.2


def test_evaluate_rejects_bad_scores():
    with pytest.raises(ValueError):
        ev.evaluate(np.full(10, np.nan), ev.make_labels(10, []))
    with pytest.raises(ValueError):
        ev.evaluate(np.zeros(9), ev.make_labels(10, []))


# ------------------------------------------------------------------------------------------------ thresholds / recall / FAR
def test_calibrate_threshold_realised_far_le_target():
    g = np.random.default_rng(5)
    calib = [g.standard_normal(1000) for _ in range(4)]
    for far in (0.001, 0.01, 0.05):
        c = ev.calibrate_threshold(calib, far)
        assert c["realised_far"] <= far + 1e-12
        assert c["realised_far"] > far - 2.0 / c["n_points"] - 1e-12
    tied = [np.zeros(100)]
    assert ev.calibrate_threshold(tied, 0.01)["realised_far"] == 0.0     # ties never over-spend the FAR budget


def test_event_recall_tolerance_and_strict_threshold():
    T = 500
    lab = ev.make_labels(T, [("weak", 200, 204)])
    cal = [np.zeros(1000)]
    for pos in (191, 192, 195, 203, 211, 212):          # band is [200-8, 204+8) = [192, 212)
        s = np.zeros(T)
        s[pos] = 1.0
        r = ev.evaluate(s, lab, cal, calib_source="pure_normal", far=(0.01,), tol=8, compute_vus=False)
        inside = 192 <= pos < 212
        assert r["recall_weak@0.01"] == (1.0 if inside else 0.0), pos
    s = np.zeros(T)
    s[202] = 0.0     # score == tau (0) is NOT an alarm (strict >)
    r = ev.evaluate(s, lab, cal, calib_source="pure_normal", far=(0.01,), compute_vus=False)
    assert r["recall_weak@0.01"] == 0.0


def test_recall_strong_weak_joint_and_far_episodes():
    T = 1000
    lab = ev.make_labels(T, [("weak", 200, 204), ("strong", 600, 604)])
    cal = [np.random.default_rng(0).normal(0, 0.1, 5000)]
    tau = ev.calibrate_threshold(cal, 0.01)["tau"]
    s = np.zeros(T)
    s[601] = 10.0                       # strong detected, weak missed
    s[850:853] = 10.0                   # one false-alarm episode away from events
    s[900] = 10.0                       # a second one (gap 47 > merge_gap)
    r = ev.evaluate(s, lab, cal, calib_source="pure_normal", far=(0.01,), compute_vus=False)
    assert r["recall_strong@0.01"] == 1.0 and r["recall_weak@0.01"] == 0.0
    assert r["recall_all@0.01"] == 0.5 and r["joint_recall@0.01"] == 0.0
    assert r["fa_episodes@0.01"] == 2 and r["n_episodes@0.01"] == 3
    assert r["far_point@0.01"] == pytest.approx(4 / (T - (212 - 192) - (612 - 592)))
    s[201] = 10.0
    r = ev.evaluate(s, lab, cal, calib_source="pure_normal", far=(0.01,), compute_vus=False)
    assert r["joint_recall@0.01"] == 1.0 and r["recall_all@0.01"] == 1.0


def test_far_halo_excludes_event_neighbourhood():
    T = 1000
    lab = ev.make_labels(T, [("strong", 500, 504)])
    cal = [np.random.default_rng(0).normal(0, 0.1, 5000)]
    s = np.zeros(T)
    s[500:504] = 10.0
    s[620:625] = 10.0            # 116 points from the event: outside tol (false alarm) but inside the 240 halo
    s[900:903] = 10.0            # far away
    r = ev.evaluate(s, lab, cal, calib_source="pure_normal", far=(0.01,), compute_vus=False)
    assert r["fa_episodes@0.01"] == 2 and r["fa_episodes_halo@0.01"] == 1
    assert r["far_point_halo@0.01"] == pytest.approx(3 / (T - 2 * 240 - 4 + (0)), rel=0.05)


def test_episode_merge_gap():
    a = np.zeros(100, bool)
    a[10:13] = True
    a[18:20] = True        # gap of 5 False points
    assert len(ev.alarm_episodes(a, merge_gap=4)) == 2
    assert ev.alarm_episodes(a, merge_gap=5) == [(10, 20)]
    assert ev.alarm_episodes(np.zeros(5, bool)) == []


def test_normal_and_benign_series_far_and_episodes():
    T = 800
    g = np.random.default_rng(2)
    cal = [g.normal(0, 1, 4000)]
    for kind in ("normal", "benign"):
        lab = ev.make_labels(T, [], kind=kind)
        s = g.normal(0, 1, T)
        s[300:305] = 50.0
        r = ev.evaluate(s, lab, cal, calib_source="pooled_other_bases_normal", far=(0.01, 0.05), compute_vus=False)
        assert r["kind"] == kind and "ap_all" not in r
        assert r["fa_episodes@0.01"] >= 1 and r["far_point@0.01"] >= 5 / T
        assert r["fa_ep_per_1k@0.01"] == pytest.approx(1000 * r["fa_episodes@0.01"] / T)


# ------------------------------------------------------------------------------------------------ calibration legitimacy
def test_illegitimate_calibration_rejected():
    lab = ev.make_labels(100, [("weak", 10, 14)])
    s = np.zeros(100)
    good = ev.make_labels(100, [], kind="normal")
    ben = ev.make_labels(100, [], kind="benign")
    with pytest.raises(ev.IllegitimateCalibration):
        ev.evaluate(s, lab, [np.zeros(100)], calib_labels=[lab], calib_source="pure_normal", compute_vus=False)
    with pytest.raises(ev.IllegitimateCalibration):
        ev.evaluate(s, lab, [np.zeros(100)], calib_labels=[ben], calib_source="pure_normal", compute_vus=False)
    with pytest.raises(ev.IllegitimateCalibration):
        ev.evaluate(s, lab, [np.zeros(100)], calib_labels=[good], calib_source="test_series", compute_vus=False)
    with pytest.raises(ev.IllegitimateCalibration):
        ev.evaluate(s, lab, [s.copy()], calib_labels=[good], calib_source="same_base_normal", compute_vus=False)
    with pytest.raises(ev.IllegitimateCalibration):
        ev.evaluate(s, lab, [np.zeros(100)], calib_labels=None, calib_source=None, compute_vus=False)   # source must be declared
    ev.evaluate(s, lab, [np.zeros(100) + 1e-3], calib_labels=[good], calib_source="same_base_normal", far=(0.01,), compute_vus=False)


def test_make_labels_rejects_events_on_normal():
    with pytest.raises(ValueError):
        ev.make_labels(10, [("weak", 1, 2)], kind="normal")


# ------------------------------------------------------------------------------------------------ statistics
def _r3_boot(x, level=0.95, seed=202611260999, B=2000):      # verbatim sealed r3_metrics.boot
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(m, a)), float(np.quantile(m, 1 - a))


def test_boot_matches_sealed_r3():
    x = np.random.default_rng(9).normal(0.3, 1, 30)
    assert ev.boot_mean_ci(x) == _r3_boot(x)
    assert ev.boot_mean_ci(x, 0.9875) == _r3_boot(x, 0.9875)


def test_paired_bootstrap_base_unit_and_coverage():
    g = np.random.default_rng(4)
    a = {f"b{i}": float(v) for i, v in enumerate(g.normal(0.5, 0.2, 30))}
    b = {k: v - 0.2 for k, v in a.items()}
    r = ev.paired_bootstrap(a, b)
    assert r["mean"] == pytest.approx(0.2) and r["lo"] == pytest.approx(0.2) and r["hi"] == pytest.approx(0.2)   # constant paired difference
    assert r["n_bases"] == 30 and r["frac_gt0"] == 1.0
    r2 = ev.paired_bootstrap({k: v for k, v in a.items() if k != "b0"}, b)
    assert r2["n_bases"] == 29                                    # intersection of bases only
    # CI of the mean covers the true mean in ~95% of simulated experiments (loose check)
    cover = 0
    for rep in range(200):
        d = {f"b{i}": float(v) for i, v in enumerate(np.random.default_rng(100 + rep).normal(1.0, 1.0, 30))}
        c = ev.paired_bootstrap(d, None, B=400, seed=rep)
        cover += c["lo"] <= 1.0 <= c["hi"]
    assert 0.88 <= cover / 200 <= 0.995


def test_by_base_averages_within_base_and_drops_nan():
    rows = [{"base": "A", "v": 1.0}, {"base": "A", "v": 3.0}, {"base": "B", "v": np.nan}, {"base": "C", "v": 2.0}]
    assert ev.by_base(rows, "v") == {"A": 2.0, "C": 2.0}


# ------------------------------------------------------------------------------------------------ VUS-PR (TSB-AD 1.5 pinned)
def test_tsbad_file_is_pinned():
    p = Path(ev.HERE / "tsbad_basic_metrics_v1_5.py")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == ev.TSBAD_FILE_SHA256


def test_vus_pr_sanity():
    T = 400
    y = np.zeros(T, int)
    y[100:116] = 1
    y[300:304] = 1
    perfect = y.astype(float)
    assert ev.vus_pr(y, perfect, window=16) > 0.95
    g = np.random.default_rng(0)
    rnd = np.mean([ev.vus_pr(y, g.random(T), window=16) for _ in range(5)])
    assert rnd < 0.15
    assert np.isnan(ev.vus_pr(np.zeros(T, int), perfect))
    # window=0 degenerates to a (threshold-sampled) point AP: close to sklearn AP on a smooth informative score
    s = np.convolve(y.astype(float), np.ones(9) / 9, "same") + 0.05 * g.random(T)
    assert abs(ev.vus_pr(y, s, window=0) - ev.ap_tieaware(y, s)) < 0.08
    # buffering can only help a score that is smeared around the event
    sm = np.convolve(y.astype(float), np.ones(25) / 25, "same")
    assert ev.vus_pr(y, sm, window=16) >= ev.vus_pr(y, sm, window=0) - 1e-9


def test_tsbad_hash_guard(tmp_path, monkeypatch):
    bad = tmp_path / "x.py"
    bad.write_text("# tampered")
    monkeypatch.setattr(ev, "_TSBAD_MOD", None)
    monkeypatch.setenv("I94_TSBAD_FILE", str(bad))
    monkeypatch.setattr(ev, "HERE", tmp_path)
    with pytest.raises(RuntimeError):
        ev._load_tsbad()


# ------------------------------------------------------------------------------------------------ fixture
def test_seeds_disjoint_and_confirm_locked():
    assert fx.assert_disjoint_from_r3()
    with pytest.raises(PermissionError):
        fx.bases("CONFIRM")
    assert len(fx.bases("DEV")) == 30 and len(fx.bases("SMOKE")) == 6
    assert len(fx.bases("CONFIRM", unlock=fx.CONFIRM_TOKEN, n_per_gen=1)) == 3


def test_base_determinism_and_namespace():
    a = fx.make_base("AR2", fx.DEV_SEEDS[0], 0, "DEV")
    b = fx.make_base("AR2", fx.DEV_SEEDS[0], 0, "DEV")
    assert np.array_equal(a.x0, b.x0) and a.c_w == b.c_w
    r3 = pytest.importorskip("r3_common", reason="R3 module not importable")
    assert not np.allclose(a.x0, r3.base_series("AR2", fx.DEV_SEEDS[0]))      # new namespace -> different series even for equal ints


def test_phase_control_and_balance():
    B = fx.bases("DEV")
    assert all(b.c_w % 4 == b.ph for b in B)
    from collections import Counter
    cnt = Counter(b.ph for b in B)
    assert max(cnt.values()) - min(cnt.values()) <= 1


@pytest.mark.parametrize("pos", list(fx.GAPS))
def test_event_injection_exact_span_and_labels(pos):
    b = fx.bases("SMOKE")[0]
    for w in fx.WEAK_FULL:
        for s in fx.STRONG_FULL:
            c = fx.build(b, "WS", weak=w, strong=s, pos=pos)
            d = c["x"] - b.x0
            nz = np.flatnonzero(d)
            evs = c["labels"]["events"]
            assert len(evs) == 2
            covered = np.zeros(fx.T, bool)
            for e in evs:
                covered[e["start"]:e["end"]] = True
            assert not np.flatnonzero(d[~covered]).size, (w, s, pos)          # nothing changed outside labelled spans
            ws_, ss_ = [(e["start"], e["end"]) for e in evs]
            assert ws_[1] <= ss_[0] - fx.GAPS[pos] + 0 or ss_[1] <= ws_[0] - fx.GAPS[pos] + 0   # spans separated by >= gap
            assert 0 < min(ws_[0], ss_[0]) and max(ws_[1], ss_[1]) < fx.T


def test_far_shares_no_view_same_shares_many():
    b = fx.bases("SMOKE")[0]
    for w in fx.WEAK_FULL:
        for s in fx.STRONG_FULL:
            far = fx.build(b, "WS", weak=w, strong=s, pos="FAR")["meta"]
            same = fx.build(b, "WS", weak=w, strong=s, pos="SAME")["meta"]
            assert far["n_views_both_any"] == 0
            assert same["n_views_both_any"] >= 1


def test_strong_only_is_position_matched_to_ws():
    b = fx.bases("SMOKE")[1]
    ws = fx.build(b, "WS", weak="SPIKE4_a0.4", strong="BUMP64_a3", pos="NEAR")
    so = fx.build(b, "S", strong="BUMP64_a3", pos="NEAR")
    assert [e for e in ws["labels"]["events"] if e["cls"] == "strong"] == so["labels"]["events"]


def test_n1_is_independent_normal():
    b = fx.bases("SMOKE")[0]
    c = fx.build(b, "N1")
    assert c["labels"]["kind"] == "normal" and not c["labels"]["events"] and not np.array_equal(c["x"], b.x0)
    assert np.array_equal(c["x"], b.bank)


def test_extra_normals_independent_and_deterministic():
    b = fx.bases("SMOKE")[1]
    N2, N3 = fx.build(b, "N2"), fx.build(b, "N3")
    assert N2["labels"]["kind"] == "normal" and not np.array_equal(N2["x"], N3["x"]) and not np.array_equal(N2["x"], b.bank)
    assert np.array_equal(N2["x"], fx.build(b, "N2")["x"])
    assert len([k for k in fx.conditions(b, n_normals=4) if k.startswith("N")]) == 4


def test_benign_has_no_labels_and_normal_is_base():
    b = fx.bases("SMOKE")[2]
    for k in ("BEN_LVL", "BEN_AMP"):
        c = fx.build(b, k)
        assert c["labels"]["kind"] == "benign" and not c["labels"]["events"]
        assert not np.array_equal(c["x"], b.x0)
    assert np.array_equal(fx.build(b, "N0")["x"], b.x0)


def test_oracle_ref_name():
    assert fx.oracle_ref("WS|SPIKE4_a0.4|SHIFT128_a3|FAR") == "W|SPIKE4_a0.4"
    assert fx.oracle_ref("S|SHIFT128_a3|FAR") is None


def test_weak_event_height_scales_with_rb():
    b = fx.bases("SMOKE")[0]
    c = fx.build(b, "W", weak="SPIKE4_a0.4")
    assert np.abs(c["x"] - b.x0).max() == pytest.approx(0.4 * b.rb)


# ------------------------------------------------------------------------------------------------ normalisers
def test_normalizers_in_unit_range_and_oracle_equals_own_without_strong():
    b = fx.bases("SMOKE")[0]
    x = fx.build(b, "W", weak="SPIKE4_a0.4")["x"]
    z = pl.Own()(x)
    assert z.min() == pytest.approx(0) and z.max() == pytest.approx(1)
    zf = pl.FullFix(x)(x)
    assert np.allclose(z, zf)                                   # oracle with ref == itself is OWN
    ws = fx.build(b, "WS", weak="SPIKE4_a0.4", strong="SPIKE4_a5", pos="FAR")["x"]
    zo = pl.FullFix(x)(ws)
    same = ws == x                                              # points not touched by the strong event
    assert zo.max() > 1 and np.allclose(zo[same], z[same], atol=1e-12)    # oracle keeps W's scale: untouched points identical to W-only OWN
    assert pl.Own()(ws).max() == pytest.approx(1)


def test_d1_safe_equals_archive_when_nondegenerate_and_handles_degenerate():
    b = fx.bases("SMOKE")[0]
    x = fx.build(b, "WS", weak="SPIKE4_a0.4", strong="SPIKE4_a5", pos="FAR")["x"]
    assert np.allclose(pl.D1Safe()(x), pl.D1Archive()(x), atol=0, rtol=0)
    for deg in (np.zeros(1440), np.full(1440, 3.7), np.linspace(0, 5, 1440)):
        z = pl.D1Safe()(deg)
        assert np.isfinite(z).all() and z.shape == (1440,) and np.ptp(z) < 1e-6      # constant/linear -> flat canvas, no noise amplification
    with np.errstate(all="ignore"):
        assert not np.isfinite(pl.D1Archive()(np.zeros(1440))).all()               # archived behaviour: NaN (documented in R3 erratum C10)
    # q-range degenerate but series not constant: two symmetric spikes on a flat line -> fall back to min-max in [0.1,0.9]
    sp = np.zeros(1440)
    sp[[100, 1339]] = 1.0          # symmetric about the centre => zero fitted slope, q-range of the detrended series ~ 0
    zs = pl.D1Safe()(sp)
    assert np.isfinite(zs).all() and zs.max() == pytest.approx(0.9) and zs.min() >= 0.1 - 1e-9 and np.ptp(zs) > 0.5


def test_own_matches_r3_norm_windows():
    r3 = pytest.importorskip("r3_common")
    x = r3.base_series("SEAS", r3.BASE_SEEDS[0])
    for mode, nz in (("OWN", pl.Own()), ("D1", pl.D1Archive()), ("D2", pl.D2Safe())):
        a, b = r3.norm_windows(x, mode), pl.windows_of(nz(x))
        assert all(np.array_equal(u, v) for u, v in zip(a, b)), mode
    ref = r3.base_series("SEAS", r3.BASE_SEEDS[0])
    ws = ref.copy()
    ws[700:704] += 5 * r3.range_b(ref)
    for mode, nz in (("FULLFIX", pl.FullFix(ref)), ("DTFIX", pl.DtFix(ref))):
        a, b = r3.norm_windows(ws, mode, ref), pl.windows_of(nz(ws))
        assert all(np.allclose(u, v, atol=1e-12, rtol=0) for u, v in zip(a, b)), mode


def test_windows_geometry():
    z = np.arange(1440.0)
    w = pl.windows_of(z)
    assert len(w) == 21 and all(len(a) == 240 for a in w) and w[3][0] == 180
    assert pl.windows_of(pl.D2Safe()(np.sin(np.arange(1440) / 10.0)))[0].shape == (240,)


def test_sha1_dedupe_key_is_content_only():
    a = np.zeros((240, 240), np.uint8)
    assert pl.sha1_img(a) == pl.sha1_img(a.copy()) and pl.sha1_img(a) != pl.sha1_img(a + 1)


# ------------------------------------------------------------------------------------------------ R3 archive replay (optional)
def test_r3_archive_replay_subset():
    root = os.environ.get("I94_R3_ROOT")
    if not root or not (Path(root) / "arc1").exists():
        pytest.skip("I94_R3_ROOT not set")
    import csv
    import json
    r3 = pytest.importorskip("r3_common")
    rows = list(csv.DictReader(open(Path(root) / "result/per_base_stage1.csv")))[::37]
    assert rows
    for r in rows:
        S = np.load(Path(root) / "arc1/scores" / f"{r['gen']}_{r['seed']}.npz")
        meta = json.loads((Path(root) / "arc1/meta" / f"{r['gen']}_{r['seed']}.json").read_text())
        span = r3.weak_span(r["wtype"], meta["t_w"])
        ts = meta["t_s"][r["d"]]
        v = S[f"WS_{r['wtype']}_r{r['r']}_{r['d']}#{r['arm']}"]
        assert float(f"{ev.r3_masked_weak_ap(v, span, (ts - 2, ts + 2)):.6g}") == float(r["AP_WS"])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
