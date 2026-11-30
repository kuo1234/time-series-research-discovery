"""Group-split / leakage checks (protocol §2.2).  Needs I98_CORE_DIR (main's i96 code)."""
import numpy as np
import pytest

pe = pytest.importorskip("pilot_events")
fx = pe.fx
td = pe.td


def test_generators_disjoint_from_dev():
    assert set(pe.TRAIN_GENS).isdisjoint(set(fx.GENERATORS))
    for sp in ("train", "val"):
        assert all(g in pe.TRAIN_GENS for g, _, _ in pe.teacher_plan(sp))


def test_train_val_bases_disjoint_and_seed_namespaces_clean():
    sel = pe.choose_event_bases()
    tr = {(s["gen"], s["seed"]) for s in sel if s["split"] == "train"}
    va = {(s["gen"], s["seed"]) for s in sel if s["split"] == "val"}
    assert tr.isdisjoint(va)
    assert len(tr) == pe.N_TRAIN_EVENTS                       # 150 distinct train bases
    assert len(sel) == pe.N_TRAIN_EVENTS + pe.N_VAL_EVENTS == 190
    assert len(va) == 22                                      # all val bases of the 4 generators
    forbidden = set(fx.DEV_SEEDS) | set(fx.CONFIRM_SEEDS) | set(fx.SMOKE_SEEDS) | set(range(202612980001, 202612980013))
    assert not ({s for _, s in tr | va} & forbidden)
    assert not ({s["event_id"] for s in sel} & forbidden)
    assert len({s["event_id"] for s in sel}) == 190


def test_no_confirm_split_requested():
    # the CONFIRM split is gated by a token in i94_fixture; the pilot code never passes it
    import inspect
    import pilot_data, pilot_events
    for m in (pilot_data, pilot_events):
        assert "CONFIRM_TOKEN" not in inspect.getsource(m)
    with pytest.raises(PermissionError):
        fx.split_seeds("CONFIRM")


def test_events_within_bounds_and_labels_match_mask():
    for s in pe.choose_event_bases()[:30]:
        x0 = td.series(s["gen"], s["seed"], s["split"])
        ev = pe.build_event_series(x0, s["event_id"])
        m = np.zeros(pe.T, bool)
        for e in ev["labels"]["events"]:
            assert 60 <= e["start"] < e["end"] <= pe.T - 60
            m[e["start"]:e["end"]] = True
        assert np.array_equal(m, ev["mask"]) and m.any()
        if ev["family"] != "FQT":                              # library events change x only inside their span
            assert np.allclose(ev["x"][~m], x0[~m])
            assert not np.allclose(ev["x"][m], x0[m])
        assert pe.halo_mask(m).sum() > m.sum()


def test_event_series_deterministic():
    s = pe.choose_event_bases()[3]
    x0 = td.series(s["gen"], s["seed"], s["split"])
    a, b = pe.build_event_series(x0, s["event_id"]), pe.build_event_series(x0, s["event_id"])
    assert np.array_equal(a["x"], b["x"]) and a["family"] == b["family"]
