"""Pre-result unit tests for evaluator/replay bookkeeping. Run: python tests/test_evaluator.py"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import evaluate as E  # noqa: E402
import harness as H  # noqa: E402


def test_events():
    assert E.events([0, 1, 1, 0, 1, 0, 0, 1]) == [(1, 2), (4, 4), (7, 7)]
    assert E.events([0, 0]) == []
    assert E.events([1, 1]) == [(0, 1)]


def test_fixed_threshold():
    lab = np.array([0, 1, 1, 0, 1, 0])
    sc = np.array([0.0, 0.0, 2.0, 2.0, 0.0, 0.0])
    r = E.fixed_threshold_metrics(lab, sc, 1.0, E.events(lab))
    assert r["event_recall"] == 0.5 and r["median_delay_windows"] == 1.0
    assert abs(r["fpr"] - 1 / 3) < 1e-12 and abs(r["window_recall"] - 1 / 3) < 1e-12


def _fake_ledger():
    # 2 batches of 4 windows; batch0 selects hard {1}, mod {0,2}; batch1 mod {5,6}
    sel = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [2, 0, 1, 0], [5, 1, 1, 0], [6, 1, 1, 0]])
    buf = [np.array([0, 2, 5, 6])]  # one moderate update at batch1
    return dict(sel=sel, ev_batch=np.array([1]), ev_queue=np.array([1]), ev_n=np.array([4]),
                ev_skipped=np.array([False]), buf_ids=np.concatenate(buf), buf_ptr=np.array([0, 4]),
                pending_hard=np.array([1]), pending_mod=np.array([], dtype=np.int64), dropped=np.zeros((0, 4)),
                batch_of=np.array([0, 0, 0, 0, 1, 1, 1, 1]))


def test_contamination_and_ref():
    z = _fake_ledger()
    lab = np.array([0, 1, 0, 0, 0, 1, 0, 0])
    c = E.contamination(z, lab, steps=5)
    assert c["hard"]["selected"] == 1 and c["hard"]["selected_anomalous"] == 1 and c["hard"]["committed"] == 0
    assert c["moderate"]["committed"] == 4 and c["moderate"]["committed_anomalous"] == 1
    assert abs(c["moderate"]["weighted_exposure_contamination"] - 0.25) < 1e-12
    assert c["moderate"]["optimizer_steps"] == 5 and c["pending"] == 1
    assert E.first_contaminated_update_window(z, lab) == 8
    with tempfile.TemporaryDirectory() as d:
        np.savez(os.path.join(d, "l.npz"), **z)
        ref = H.ref_from_ledger(os.path.join(d, "l.npz"))
    assert ref["sel_by_batch"][0] == ([1], [0, 2]) and ref["sel_by_batch"][1] == ([], [5, 6])
    assert ref["counts_by_batch"][0] == (1, 2) and ref["sched_mod"] == [1] and ref["sched_hard"] == []


def test_auprc_matches_sklearn_trapezoid():
    rng = np.random.default_rng(0)
    lab = (rng.random(500) < 0.1).astype(int)
    sc = rng.random(500) + lab
    from sklearn.metrics import auc, precision_recall_curve
    p, r, _ = precision_recall_curve(lab, sc)
    assert E.official_auprc(lab, sc) == float(auc(r, p))


def test_drop_logic():
    root = os.environ.get("CANDI_ROOT")
    if not root:
        print("SKIP test_drop_logic (CANDI_ROOT unset)")
        return
    H.setup(root)
    Cls = H.make_ledger_adapter_cls()
    a = object.__new__(Cls)
    a.offset, a.batch_idx, a.dropped = 10, 3, []
    a.oracle_labels = np.zeros(20, int)
    a.oracle_labels[[11, 13]] = 1
    a.drop_mode = "oracle"
    kept = a._drop(np.array([0, 1, 2, 3, 4]), "moderate")
    assert kept.tolist() == [0, 2, 4] and [d[0] for d in a.dropped] == [11, 13]
    a.dropped, a.drop_mode, a.rng = [], "placebo", np.random.default_rng(1)
    kept = a._drop(np.array([0, 1, 2, 3, 4]), "hard")
    assert len(kept) == 3 and len(a.dropped) == 2 and all(d[3] == 2 for d in a.dropped)
    a.drop_mode = None
    assert a._drop(np.array([0, 1]), "hard").tolist() == [0, 1]


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("PASS", k)
