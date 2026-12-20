"""CPU checks. Run directly, without -O."""
import sys
import json
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detect as d


def test_detection():
    x = np.arange(1000, dtype=float)
    assert np.array_equal(d.Bi(x), d.Bi(x[::-1])[::-1])
    assert d.intervals([1, 0, 0, 1, 1]) == [(0, 1), (3, 5)]
    assert d.shift(x, 16)[-17:].tolist() == [999] * 17
    assert d.shift(x, -16)[:17].tolist() == [0] * 17
    assert d.peak(np.array([3., 2., 2., 4.]), 1, 3) == (1, 2., "1;2")
    c = np.full(100, .1)
    assert not d.Z(c).any()
    v = {k: c.copy() for k in d.POINTS}
    assert d.predict(v, len(c)) == ([], [])
    v["rot3"][0] = np.inf
    with np.testing.assert_raises(ValueError):
        d.predict(v, len(c))
    v["rot3"][0] = np.nan
    with np.testing.assert_raises(ValueError):
        d.predict(v, len(c))
    v = {k: np.zeros(100) for k in d.POINTS}
    v["A"][4:6] = v["A11"][4:6] = 1.
    alarms, markers = d.predict(v, 100)
    assert all(set(r) == set(d.ALARM_COLUMNS) for r in alarms)
    assert all(set(r) == set(d.MARKER_COLUMNS) for r in markers)
    assert {r["alpha"] for r in markers if r["arm"] == "A+D"} == set(d.ALPHAS)
    assert all(r["action"] == "delete" for r in alarms if r["arm"] in d.CONTROLS[:3])
    assert all(r["peak"] == 4 for r in markers)
    v["local_P"][5] = v["overview_P"][4] = 1.
    alarms, markers = d.predict(v, 100)
    assert any(r["rescued"] for r in alarms)
    for r in alarms:
        assert (r["action"] == "delete") == (r["arm"] == d.CONTROLS[0])


def test_counts():
    import evaluate as ev
    for pred, gold, result in [
        ([], [], (0, 0, 0, 0)),
        ([(0, 1)], [], (0, 1, 0, 0)),
        ([], [(5, 6)], (0, 0, 1, 0)),
        ([(0, 1), (2, 3)], [(1, 2)], (0, 2, 1, 0)),
        ([(0, 2), (3, 4)], [(1, 4)], (2, 0, 0, 1)),
        ([(0, 6)], [(0, 1), (5, 6)], (2, 0, 0, 1)),
    ]:
        assert ev.count(pred, gold) == result
        exact = ev.author().window_wise_metrics(ev.closed(gold), ev.closed(pred))
        assert tuple(exact[k] for k in ("TP", "FP", "FN")) == result[:3]
    y = ev.author().align_anomaly_vector(np.arange(240), 247, 240, 60, 1)
    assert np.array_equal(y, np.arange(247))
    assert ev.lag(np.ones(1440), np.ones(1440))[-1] == "constant"
    rng = np.random.default_rng(42)
    x = rng.normal(size=1440)
    assert ev.lag(d.shift(x, 16), x)[0] == 16
    v = {k: rng.normal(size=1440) for k in d.POINTS}
    v.update(A11=v["A"], B11=v["B"], D111=v["D"])
    y = np.zeros(1440, dtype=bool)
    y[0] = y[120:124] = y[600:710] = y[-1] = True
    s, e = ev.assess(v, y, d.predict(v, len(y)), ev.author())
    assert len(s) == (len(d.arms())+4)*6
    assert all(t["peak"] <= t["covered"] for t in e)
    assert all(t["FP"] >= t["parent_fp"] for t in s if t["arm"] == "trim")


def test_smoke():
    """Synthetic point streams, real SMOKE manifest and serialization."""
    import cohorts
    import evaluate as ev
    import seal
    import scores
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        m = cohorts.manifest("SMOKE")
        cfg = dict(batch="SMOKE", impl_sha="test", plan_sha=scores.PLAN_SHA,
                   seed=cohorts.SEEDS["SMOKE"], code=scores.code_hashes(),
                   manifest_sha256=scores.manifest_hash(m))
        (root/"predict_config.json").write_bytes(scores.dump(cfg))
        m["status"] = "ok"
        m.to_csv(root/"manifest.csv", index=False)
        rng = np.random.default_rng(73)
        for meta in m.to_dict("records"):
            v = {k: rng.normal(size=meta["T"]) for k in d.POINTS}
            v["rot3"].fill(.1)
            v.update(A11=v["A"], B11=v["B"], D111=v["D"])
            scores.store(root, meta, v)
        seal.run(root)
        h = ev.digest(root/"seal.json")
        with patch.object(cohorts, "truth", side_effect=AssertionError("premature reveal")):
            with np.testing.assert_raises(ValueError):
                ev.run(root, "SMOKE", "bad")
            assert json.loads((root/"checks.json").read_bytes())["status"] == "INCOMPLETE"
            (root/"checks.json").rename(root/"bad_seal.json")
            with patch.object(d, "predict", return_value=([], [])):
                with np.testing.assert_raises(AssertionError):
                    ev.run(root, "SMOKE", h)
            assert json.loads((root/"checks.json").read_bytes())["phase"] == "replay"
            (root/"checks.json").rename(root/"bad_replay.json")
        ev.run(root, "SMOKE", h)
        checks = json.loads((root/"checks.json").read_bytes())
        assert checks["status"] == "PASS" and checks["pairs"] == 4
        assert len(checks["constants"]) == 9 and checks["author"] == 54
        import pandas as pd
        import stats
        def table(name):
            return pd.read_csv(root/"tables"/(name+".csv.gz"),float_precision="round_trip",
                               dtype={"F1_ties":str,"match_F1_ties":str})
        s = table("per_series")
        pd.testing.assert_frame_equal(ev.thresholds(s), table("thresholds"), check_exact=True)
        m = table("markers")
        s = s[s.side!="tail"]
        fake = [s.assign(batch=batch, seed=i) for i,batch in enumerate(stats.S_BATCHES)]
        out = stats.summarize(pd.concat(fake), pd.concat([m]*3), [ev.thresholds(x) for x in fake], 30)
        decisions = out["decisions"]
        assert decisions[decisions.scope=="R"].status.eq("NOT_RUN").all()
        assert decisions[decisions.test=="localization"].query("scope == 'S'").status.eq("INSUFFICIENT").all()
        assert out["contrasts"].draws.eq(256).all()
        assert out["contrasts"].pair_draws.eq(30).all()
        # Synthetic square fields only, on smoke pairs.
        q = s.assign(condition="outside",block=s.pair,h=2,s=1,r=0,platform_v=1)
        assert ev.paired(q).block.nunique() == 4


def test_stats():
    import pandas as pd
    import stats
    import evaluate as ev
    rows = []
    for seed in (1, 2, 3):
        for src in ("w","x","y","z"):
            for pair in ("a","b"):
                for arm in ("A","A+D"):
                    for alpha in d.ALPHAS:
                        for side in ("normal","injected"):
                            hit = int((seed == 1) == (alpha == .1) and side == "injected")
                            fp = int(side == "normal" and arm == "A" and pair == "a")
                            r = dict.fromkeys(ev.COUNTS,0)
                            r.update(batch=f"S{seed}", source=src, seed=seed, pair=pair, T=1440,
                                     direction="F", arm=arm, alpha=alpha, side=side,
                                     TP=hit, FP=fp, FN=int(side=="injected")-hit,
                                     covered=hit, events=int(side=="injected"), normal_fp=fp,
                                     tp11=hit, fp11=fp, fn11=int(side=="injected")-hit)
                            rows.append(r)
    s = pd.DataFrame(rows)
    pooled = ev.thresholds(s.assign(batch="S"))
    assert pooled[pooled.arm=="A+D"].F1max.eq(.8).all()
    assert pooled[pooled.arm=="A+D"].F1_alpha.eq(.01).all()
    assert pooled[pooled.arm=="A+D"].F1_ties.eq("0.01;0.001").all()
    boot = stats.paired_boot(s, 100)
    assert np.all(boot["S"]["A+D","F"][:,3,0] == .8)
    assert np.all(boot["S1"]["A+D","F"][:,3,0] == 1.)
    assert np.array_equal(boot["S"]["A","F"],stats.paired_boot(s, 100)["S"]["A","F"])
    z = stats.stability(np.array([1.,1.,1.,-1.]), ["w","x","y","z"])
    assert z["draws"] == 256 and z["drop_max"] == 1. and z["loss"] == 1


if __name__ == "__main__":
    test_detection()
    test_counts()
    test_smoke()
    test_stats()
    print("W2 PASS")
