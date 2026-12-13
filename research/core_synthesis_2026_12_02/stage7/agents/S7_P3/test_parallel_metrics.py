import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "S7_P2"))
import numpy as np
import pytest

import p2_eval
import s7_parallel_metrics as par

PARENT = os.getpid()


class Harness:
    """Deterministic stand-in with the official row format."""

    @staticmethod
    def evaluate_one(_row, label, raw, signals):
        out = []
        for method, values in signals.items():
            v = np.asarray(values, dtype=np.float64)
            out += [dict(scope="whole_series", metric="VUS-PR", method=method,
                         value=float(np.sin(v[label > 0]).sum() / (1 + raw.std()))),
                    dict(scope="whole_series", metric="AUC-PR", method=method,
                         value=float(np.cumsum(v)[-1] / len(v)))]
        return out


def fixture(n=23):
    rng = np.random.default_rng(104)
    records, labels, raw, scores = [], {}, {}, {"A": {}, "B": {}, "C": {}}
    for i in range(n):
        sid = f"s{i:02d}"
        T = int(rng.integers(300, 4000))
        y = np.zeros(T, dtype=np.uint8)
        y[rng.integers(0, T - 5):][:5] = 1
        records.append(dict(id=sid, dataset="UCR-Archive-2021", T=T, stratum="UCR"))
        labels[sid], raw[sid] = y, rng.normal(size=T)
        for m in scores:
            scores[m][sid] = rng.random(T)
    return dict(records=records, scores_by_method=scores, labels_by_id=labels,
                raw_x_by_id=raw, s4_metrics=Harness)


def test_identical_and_ordered():
    kw = fixture()
    serial = par.SERIAL(**kw)
    parallel = par.official_metrics_by_id(**kw, max_workers=4)
    assert parallel == serial
    for m in serial:
        assert list(parallel[m]) == list(serial[m]) == [r["id"] for r in kw["records"]]


def test_id_contract_and_worker_error():
    kw = fixture()
    kw["labels_by_id"].pop("s03")
    with pytest.raises(p2_eval.P2EvaluationError, match="ID sets differ"):
        par.official_metrics_by_id(**kw, max_workers=4)
    kw = fixture()
    kw["scores_by_method"]["B"]["s07"] = np.full_like(kw["scores_by_method"]["B"]["s07"], np.nan)
    with pytest.raises(p2_eval.P2EvaluationError, match="s07: score length"):
        par.official_metrics_by_id(**kw, max_workers=4)


def test_broken_pool_falls_back_to_serial(capsys):
    class Dies(Harness):
        @staticmethod
        def evaluate_one(*args):
            if os.getpid() != PARENT:
                os._exit(3)
            return Harness.evaluate_one(*args)

    kw = fixture()
    kw["s4_metrics"] = Dies
    assert par.official_metrics_by_id(**kw, max_workers=4) == par.SERIAL(**kw)
    assert "recomputing serially" in capsys.readouterr().out


def test_install_routes_callers():
    original = p2_eval.official_metrics_by_id
    try:
        assert par.install() is p2_eval.official_metrics_by_id
        assert p2_eval.official_metrics_by_id.serial is par.SERIAL
    finally:
        p2_eval.official_metrics_by_id = original
