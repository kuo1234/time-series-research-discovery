"""Run on CPU with the frozen environment. No real inputs or answers."""
import json
from itertools import product

import numpy as np
from TSB_AD.evaluation.basic_metrics import generate_curve

import judge as J
import score_u as U
import summary_u as S


def test_metrics():
    rng = np.random.default_rng(9)
    for n, w in [(17, 0), (63, 7), (1024, 24)]:
        y = (rng.random(n) < .14).astype(int)
        y[[0, 1, -1]] = [1, 0, 1]
        for h in (rng.random(n), rng.integers(0, 3, n), np.ones(n)):
            expected = generate_curve(y, h, w, "opt", 250)[-2:]
            np.testing.assert_allclose(U.volume(y, h, w), expected, atol=1e-10, rtol=0)


def test_counts():
    for labels in product([0, 1], repeat=5):
        y = np.array(labels)
        for alarms in product([0, 1], repeat=5):
            b = U.boxes(np.array(alarms), np.arange(5))
            ref = J.M.count(b, U.runs(y), len(y))
            row, _ = U.count(y, b)
            for k in ("TP", "FP", "FN", "outside", "match", "short_N", "short_C", "short_P"):
                assert ref[k] == row[k], (k, ref, row)
    row, _ = U.count(np.array([1, 0, 1]), [(0, 3, 0)], [2], [1])
    assert (row["TP"], row["match"], row["multi_P"], row["height_P"]) == (2, 1, 2, 1)
    assert U.boxes([1, 1, 0, 1], np.ones(4)) == [(0, 2, 0), (3, 4, 3)]


def test_dev():
    by = J.defaultdict(list)
    for cell in J.F.route("p1dev").values():
        by[cell["key"]].append(cell)
    for src in J.F.series("p1dev")[::28]:
        _, d, p = J.K.load(src)
        cells = by[src[0]]
        arrays = U.predict(src[0], d, p, cells)
        expected = J.boxes_of(arrays["FULL"], d, cells, "micro_first")
        actual = U.readout(U.smooth(arrays["FULL"], "Bi"), d, arrays["loc"], "Bi", {})["0.1"]
        assert actual == expected
        assert len(arrays) == 24
    for stage in ("fixcheck", "p1check"):
        doc = json.loads((U.PUB / f"{stage}_gate.json").read_text())
        assert U.passed(stage, doc)
        doc["conditions"][doc["deciding"][0]]["passed"] = False
        assert not U.passed(stage, doc)


def test_evaluate():
    rng = np.random.default_rng(27)
    curves = {k: rng.random(1200) for k in ("M2", "N0", "FULL", "NUM", "SCORE", "PERM0")}
    y = np.zeros(1200, int)
    y[25:29] = y[410:495] = 1
    files, alarms, trans = U.evaluate(y, 6, curves, [27])
    assert len(files) == 18 and len(alarms) == 78 and len(trans) == 12
    for arm in ("M2", "N0"):
        k = next(r["points"] for r in alarms if r["smooth"] == "Bi" and r["arm"] == arm and r["alpha"] == "0.1")
        assert all(r["points"] == k for r in alarms if r["alpha"] == "K_"+arm)


def test_paired():
    data = U.pd.DataFrame(dict(source=["C", "A", "B", "C"], a=[4, 1, 0, 1], b=[5, 1, 1, 1]))
    g = data.groupby("source").sum()
    zeros = g.assign(a=0)
    result, leave = S.pair(g.a, g.b, zeros.a, zeros.b)
    assert result["delta"] == .75 and result["valid"] == 10000
    assert leave == {"A": 5/7, "B": 6/7, "C": .5}
    result, _ = S.pair(g.a, g.a, zeros.a, g.b)
    assert result["status"] == "INSUFFICIENT"
    t = U.pd.DataFrame(dict(source=["X", "X"], alpha=["0.01", "0.1"], TP=[1, 2],
                            FP=[1, 2], FN=[0, 0], match=[1, 1], boxes=[2, 4], events=[1, 2]))
    f = S.f1(t)
    assert f.loc["X", "author_alpha"] == "0.1" and f.loc["X", "author_max"] == 2/3


if __name__ == "__main__":
    test_counts()
    test_metrics()
    test_dev()
    test_evaluate()
    test_paired()
    print("OK: alarm counts, VUS parity, synthetic FULL replay, gate rejection")
