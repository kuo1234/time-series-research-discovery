"""Synthetic CPU tests for S12-PREFIX (PREREG §2 combination logic, §4 F1 / F2)."""
import os
import tempfile
from pathlib import Path

import numpy as np

TMP = Path(tempfile.mkdtemp(prefix="s12prefix_test_", dir=os.environ.get("TMPDIR")))
os.environ["S12_PREFIX_OUT"] = str(TMP)

import cells as K  # noqa: E402
import prefix as P  # noqa: E402
import visual as v  # noqa: E402

P.DEVICE = "cpu"
rng = np.random.default_rng(20261216)


def test_cells_routing():
    """Each cell takes N's tokens, C's fit range and R's reference bank — nothing else."""
    n, cut = 2400, 1000
    starts, first, refs = K.layout(n, cut, v.b0.reference_ids, v.b0.legal_reference_mask)
    assert first == int(((starts+K.W) <= cut).sum()) and starts[first]+K.W > cut
    assert (starts[refs["p"]]+K.W <= cut).all() and len(refs["p"]) == first
    assert np.array_equal(refs["f"], np.arange(len(starts)))
    tokens = {"f": np.full((len(starts), 4, 3), 1., np.float32),
              "p": np.full((len(starts), 4, 3), 2., np.float32)}
    log = {}

    def pcw(t, c, fit):
        return dict(N=float(t[0, 0, 0]), fit=fit)

    def score(feats, r):
        return dict(feats, refs=r)

    out = K.run_cells(tokens, starts, first, refs, pcw, score)
    assert sorted(out) == sorted(K.CELLS)
    for name, o in out.items():
        nf, c, r = name
        assert o["N"] == (1. if nf == "f" else 2.), name
        assert o["fit"] == (len(starts) if c == "f" else first), name
        assert o["refs"] is refs[r], name
    log["cells"] = len(out)
    # Long series: the prefix bank is still prefix-only when the full bank is subsampled.
    starts2, first2, refs2 = K.layout(100_000, 95_000, v.b0.reference_ids,
                                      v.b0.legal_reference_mask)
    assert len(refs2["f"]) == 1500 and (starts2[refs2["p"]]+K.W <= 95_000).all()
    assert K.layout(1200, 500, v.b0.reference_ids, v.b0.legal_reference_mask) is None


def test_stat_sources():
    """C=p / R=p never read test windows; C=f does.  Uses the real PCW + kNN on CPU."""
    n, cut = 1500, 900
    starts, first, refs = K.layout(n, cut, v.b0.reference_ids, v.b0.legal_reference_mask)
    t = rng.normal(size=(len(starts), 9, 8)).astype(np.float32)
    t2 = t.copy()
    t2[first:] += 50   # change only windows that are not fully inside the prefix
    a = v.prefix_pcw(t, first, TMP/"a.npy", "cpu")
    b = v.prefix_pcw(t2, first, TMP/"b.npy", "cpu")
    assert np.array_equal(a[:first], b[:first])           # C = p: statistics prefix-only
    fa, fb = v.b0.fit_pcw(t), v.b0.fit_pcw(t2)
    assert not np.allclose(fa[:first], fb[:first])        # C = f: statistics see the test
    # R = p: query scores depend only on the query and prefix references.
    old = v.b0.W
    v.b0.W = K.W
    try:
        g1 = v.b0.score_patch_grid_variants(np.asarray(a), starts, refs["p"], schemes=["B0"],
                                            device="cpu", query_start=first)["B0"]
        a2 = np.array(a)
        a2[first+1:] += 7  # perturb every test window except the first query
        g2 = v.b0.score_patch_grid_variants(a2, starts, refs["p"], schemes=["B0"],
                                            device="cpu", query_start=first)["B0"]
        assert np.array_equal(g1[0], g2[0])
        g3 = v.b0.score_patch_grid_variants(a2, starts, refs["f"], schemes=["B0"],
                                            device="cpu", query_start=first)["B0"]
        g4 = v.b0.score_patch_grid_variants(np.asarray(a), starts, refs["f"], schemes=["B0"],
                                            device="cpu", query_start=first)["B0"]
        assert not np.array_equal(g3[0], g4[0])          # R = f: bank includes test windows
    finally:
        v.b0.W = old
    # N = p: prefix normalisation ignores the test values (beyond-range values unclipped
    # in z, clipped only by the fixed y-axis at render time).
    x = rng.normal(size=n)
    z = v.prefix_normalize(x, cut)
    x2 = x.copy()
    x2[cut:] *= 100
    assert np.array_equal(z[:cut], v.prefix_normalize(x2, cut)[:cut])


def test_f2_prior():
    """Prior comes only from the other half; alpha = n/(n+100); alpha->1 equals prefix PCW."""
    rows = [dict(id=f"d{i}", half="dev") for i in range(3)] + \
           [dict(id=f"v{i}", half="validation") for i in range(2)]
    P.MOM.mkdir(exist_ok=True)
    for r in rows:
        level = 1. if r["half"] == "dev" else -1.
        t = (level + .1*rng.normal(size=(5, 4, 3))).astype(np.float32)
        c, pos, xx = K.token_moments(t, 0, len(t))
        P.save(P.MOM/(P.sha(r["id"])[:24]+".npz"), half=r["half"], count=c, pos=pos, xx=xx)
    pd, pv = P.prior("dev", rows), P.prior("validation", rows)
    assert set(pd[2]) == {"d0", "d1", "d2"} and set(pv[2]) == {"v0", "v1"}
    assert np.all(pd[0] > .5) and np.all(pv[0] < -.5)
    assert P.other_half("dev") == "validation" and P.other_half("validation") == "dev"
    # pooled moments == direct concatenated estimate
    allt = [(1.+.1*rng.normal(size=(6, 4, 3))).astype(np.float32) for _ in range(3)]
    mom = [K.token_moments(t, 0, len(t)) for t in allt]
    mu, cov = K.prior_from_moments(sum(m[0] for m in mom), sum(m[1] for m in mom),
                                   sum(m[2] for m in mom))
    cat = np.concatenate(allt).astype(np.float64)
    c = (cat-cat.mean(0)).reshape(-1, 3)
    np.testing.assert_allclose(mu, cat.mean(0), atol=1e-12)
    np.testing.assert_allclose(cov, c.T @ c / len(c), atol=1e-12)
    # missing series -> prior not ready
    (P.MOM/(P.sha("v1")[:24]+".npz")).unlink()
    assert P.prior("validation", rows) is None
    # alpha and the alpha -> 1 limit
    t = rng.normal(size=(30, 9, 8)).astype(np.float32)
    prior = (rng.normal(size=(9, 8)), np.eye(8)*3)
    f, a = P.f2_pcw(t, 12, prior, TMP/"f2.npy")
    assert a == 12/112
    g, a1 = P.f2_pcw(t, 12, prior, TMP/"f2b.npy", k=0.)
    assert a1 == 1.
    np.testing.assert_allclose(g, v.prefix_pcw(t, 12, TMP/"pp.npy", "cpu"), atol=1e-5)
    assert not np.allclose(f, g, atol=1e-3)
    # blended statistics: numpy reference implementation
    pos, mean, cov, a2 = K.shrink_toward_prior(K.prefix_stats(t, 12), prior, 12)
    np.testing.assert_allclose(K.zca_apply(t, pos.astype(np.float32), mean, cov), f, atol=1e-4)


def test_f1_no_clipping():
    """F1 windows use their own detrend + min-max: no clipping however far the test drifts."""
    from scipy.signal import detrend
    n, cut = 1500, 900
    x = np.sin(np.arange(n)/7.)
    x[1200:1260] += 40      # far outside the prefix range
    starts = np.arange(0, n-K.W+1, K.STEP)
    up = lambda a: (lambda d: (d-d.min())/np.ptp(d))(detrend(a))  # upstream preprocess
    wins = K.window_normalize(x, starts, up)
    for s, w in zip(starts, wins):
        assert np.isclose(w.min(), 0) and np.isclose(w.max(), 1)
        np.testing.assert_allclose(w, up(x[s:s+K.W]))
    k = int(np.flatnonzero(starts == 1140)[0])
    # pixel-identical to visual.render when every window equals the global array slice
    z = v.prefix_normalize(x, cut)
    same = [z[s:s+K.W] for s in starts[:4]]
    assert np.array_equal(next(P.render_windows(same, starts[:4]))[1],
                          next(v.render(z, K.W, starts[:4]))[1])
    img = next(P.render_windows(wins, starts[k:k+1]))[1][0, 0]
    dark = np.flatnonzero((img < .5).any(1))
    assert dark.min() <= 3 and dark.max() >= 236      # spans the full height, nothing cut
    assert z[1200:1260].max() > 1                      # N=p is clipped at the axis instead


def test_level():
    """PX-A1: L = 1 - exp(-e/IQR) keeps the exceedance magnitude; fallbacks std, then 0."""
    n, cut = 1000, 600
    x = np.sin(np.arange(n)/5.) + np.arange(n)*.01
    for i, a in zip((700, 800, 900), (.5, 2., 10.)):
        x[i] += a + 1.5
    lev = K.level_expert(x, cut)
    assert np.all(lev[:cut] == 0) and np.all((lev >= 0) & (lev < 1))
    r = K.prefix_residual(x, cut)
    iqr = np.subtract(*np.percentile(r[:cut], [75, 25]))
    for i in (700, 800, 900):
        e = r[i]-r[:cut].max()
        assert e > 0 and np.isclose(lev[i], 1-np.exp(-e/iqr))
    assert 0 < lev[700] < lev[800] < lev[900]          # magnitude preserved, monotone
    low = x.copy()
    low[850] = x[:cut].min() - 5                       # below-range side counts too
    assert K.level_expert(low, cut)[850] > 0
    # IQR = 0 -> prefix standard deviation (trend removal bypassed to get an exact 0 IQR)
    keep = K.prefix_residual
    K.prefix_residual = lambda a, c: np.asarray(a, float)
    try:
        y = np.zeros(n)
        y[100], y[200], y[700] = 1., -1., 3.
        ly = K.level_expert(y, cut)
        assert np.subtract(*np.percentile(y[:cut], [75, 25])) == 0 and y[:cut].std() > 0
        assert np.isclose(ly[700], 1-np.exp(-2./y[:cut].std()))
    finally:
        K.prefix_residual = keep
    # constant prefix -> L == 0 everywhere
    z = np.zeros(n)
    z[700] = 9.
    assert np.all(K.level_expert(z, cut) == 0)
    q = K.prefix_quantile([0., 1., 5.], [0., 0., 1., 2.])
    np.testing.assert_allclose(q, [.25, .625, 1.])
    comb = K.combine_level(np.array([1., 3.]), np.array([0., 2., 4.]), lev[[650, 900]])
    np.testing.assert_allclose(comb, [.5*(1/3)+.5*lev[650], .5*(2/3)+.5*lev[900]])


def _gate_fixture():
    arms = {"a": {"status": "ok", "fff": {"VUS-PR": .5}, "ppp": {"VUS-PR": .3}},
            "b": {"status": "ok", "fff": {"VUS-PR": .7}, "ppp": {"VUS-PR": .2}},
            "c": {"status": "insufficient"},
            "d": {"status": "no_event"}}
    fix = {"a": {"status": "ok", "VUS-PR": .5 + 1e-5}, "b": {"status": "ok", "VUS-PR": .7},
           "c": {"status": "ok", "VUS-PR": .4}, "d": {"status": "no_event"}}
    pref = {"a": {"status": "ok", "VUS-PR": .3}, "b": {"status": "ok", "VUS-PR": .2},
            "c": {"status": "insufficient"}, "d": {"status": "no_event"}}
    gaps = {"a": 0., "b": 0., "d": 0.}
    return arms, fix, pref, gaps


def test_gate():
    """PX-A1 gate: pass -> 0 (cross-host fff gap only disclosed), each failure -> 3."""
    import copy
    import json
    import subprocess
    import sys
    import metrics as M
    arms, fix, pref, gaps = _gate_fixture()
    out, code = M.gate(arms, fix, pref, gaps)
    assert code == 0 and out["pass"] and not out["original_rule_pass"]
    assert out["gate_deviation"]["over_tol"] == 1 and out["fff"]["over_tol"] == 1
    s = json.loads(M.summary(out))          # the summary line must not crash
    assert s["pass"] is True and s["fff_vs_P1_OFF"]["identical"] == 3
    json.dumps(out)
    fails = []
    a2, f2, p2, g2 = copy.deepcopy(_gate_fixture()); p2["a"]["VUS-PR"] += 2e-9; fails.append((a2, f2, p2, g2))
    a2, f2, p2, g2 = copy.deepcopy(_gate_fixture()); g2["b"] = 1e-7; fails.append((a2, f2, p2, g2))
    a2, f2, p2, g2 = copy.deepcopy(_gate_fixture()); del g2["d"]; fails.append((a2, f2, p2, g2))
    a2, f2, p2, g2 = copy.deepcopy(_gate_fixture()); p2["c"] = {"status": "ok", "VUS-PR": .1}
    fails.append((a2, f2, p2, g2))
    a2, f2, p2, g2 = copy.deepcopy(_gate_fixture()); p2["d"] = {"status": "ok", "VUS-PR": .1}
    fails.append((a2, f2, p2, g2))
    for case in fails:
        out, code = M.gate(*case)
        assert code == M.GATE_FAILED == 3 and not out["pass"]
        json.loads(M.summary(out))
    # CLI: program errors exit with something other than 0 / 3
    empty = TMP/"empty_out"
    empty.mkdir(exist_ok=True)
    env = dict(os.environ, S12_PREFIX_OUT=str(empty))
    rc = subprocess.run([sys.executable, str(Path(M.__file__)), "check"], env=env,
                        capture_output=True).returncode
    assert rc not in (0, 3), rc


def test_trend_control_and_flags():
    import metrics as M
    n, cut = 3000, 1000
    t = np.arange(n)
    x = np.sin(t/6.)
    x[cut:] += np.linspace(0, 6, n-cut)       # slow normal drift beyond the prefix range
    y = np.zeros(n-cut, int)
    y[1500:1520] = 1
    x[cut+1500:cut+1520] += 8
    lev = K.level_expert(x, cut)[cut:]
    f1 = rng.normal(size=n-cut)
    c = M.trend_control(x, y, cut, lev, f1, K.combine_level(f1, rng.normal(size=500), lev))
    assert c["blocks"] >= 6 and c["ctrl_L_pos"] > .5 and c["event_L_pos"] == 1.
    assert c["ctrl_points"] == 240*c["blocks"]
    assert 0 <= c["ctrl_top1_F1"] <= 1 and 0 <= c["ctrl_top1_F1L"] <= 1
    # a flat F1 puts the 1% budget wherever L is largest: the late drift + event points
    x2 = np.sin(np.arange(2920)/6.)
    x2[cut:] += np.linspace(0, 6, 1920)
    y2 = np.zeros(1920, int)
    y2[1500:1520] = 1                      # labelled event without a bump
    l2 = K.level_expert(x2, cut)[cut:]
    c2 = M.trend_control(x2, y2, cut, l2, np.zeros(1920), l2)
    assert c2["ctrl_top1_F1L"] > 0 and c2["ctrl_top1_F1"] >= 0
    flat = np.r_[np.zeros(cut), rng.normal(size=500)]
    assert M.prefix_flags(flat, cut)["const_prefix"] and not M.prefix_flags(x, cut)["const_prefix"]
    assert np.all(K.level_expert(flat, cut) == 0)   # L is blind on a constant prefix


def test_f2pref_prior():
    """F2-PREF prior: other half only, prefix windows only (test windows never read)."""
    import prefix_f2pref as Q
    rows = [dict(id=f"d{i}", half="dev") for i in range(2)] + \
           [dict(id=f"v{i}", half="validation") for i in range(2)]
    d = TMP/"mp"
    d.mkdir(exist_ok=True)
    stats = {}
    for r in rows:
        t = rng.normal(size=(20, 4, 3)).astype(np.float32)
        first = 8
        a = K.token_moments(t, 0, first)
        t[first:] += 1e3                       # test windows: must not matter
        b = K.token_moments(t, 0, first)
        assert a[0] == b[0] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
        stats[r["id"]] = a
        P.save(d/(P.sha(r["id"])[:24]+".npz"), half=r["half"], count=a[0], pos=a[1], xx=a[2],
               prefix_only=True, first=first)
    pd = Q.prefix_prior("dev", rows, d)
    assert set(pd[2]) == {"d0", "d1"} and pd[3] == 16
    mu, cov = K.prior_from_moments(16, stats["d0"][1]+stats["d1"][1], stats["d0"][2]+stats["d1"][2])
    np.testing.assert_allclose(pd[0], mu) and np.testing.assert_allclose(pd[1], cov)
    assert P.other_half("validation") == "dev"
    P.save(d/(P.sha("v1")[:24]+".npz"), half="validation", count=1, pos=np.zeros((4, 3)),
           xx=np.zeros((3, 3)), prefix_only=False, first=8)
    try:
        Q.prefix_prior("validation", rows, d)
        raise RuntimeError("whole-series moments must be rejected")
    except AssertionError:
        pass


def test_masked_calibration():
    """Review §二-1: zero-legal prefix queries are masked out, not scored as 0."""
    import torch
    import torch.nn.functional as F
    import calib_fix as CF
    for cut, pattern in ((594, [2, 1, 0, 0, 1, 2]), (623, [3, 2, 1, 0, 1, 2, 3])):
        starts, first, refs = K.layout(3000, cut, v.b0.reference_ids, v.b0.legal_reference_mask)
        counts = CF.legal_counts(starts, first, refs["p"], v.b0.legal_reference_mask)
        assert counts.tolist() == pattern and CF.needs_fix(counts)
        asked = []

        def grid_fn(a, b):
            asked.extend(range(a, b))
            return np.repeat(np.arange(a, b, dtype=np.float32)[:, None]+1, 225, 1)

        def vec_fn(g):
            return np.repeat(g[:, :1], K.W, 1)

        pts, pos, _ = CF.masked_calibration(starts, first, refs["p"],
                                            v.b0.legal_reference_mask, grid_fn, vec_fn)
        valid = [i for i, c in enumerate(pattern) if c >= 1]
        assert asked == valid                                   # zero-legal windows never scored
        for p, val in zip(pos, pts):
            cover = [i for i in valid if starts[i] <= p < starts[i]+K.W]
            assert cover and np.isclose(val, np.mean([i+1 for i in cover]))   # valid-only mean
        assert pos.min() == starts[valid[0]] and pos.max() == starts[valid[-1]]+K.W-1
        assert pos.max() < cut
    assert not CF.needs_fix(np.array([3, 4, 5])) and not CF.needs_fix(np.array([0, 0, 1, 2]))
    assert CF.needs_fix(np.array([1, 0, 1]))
    # sparse holes: points covered by no valid window are dropped, not interpolated
    vec = np.ones((2, K.W), np.float32)
    pts, pos = CF.sparse_stitch(vec, np.array([0, 600]))
    assert len(pts) == 2*K.W and not ((pos >= K.W) & (pos < 600)).any()
    # contiguous legal set: identical to visual.stitch over the covered span
    g = rng.normal(size=(9, 225)).astype(np.float32)
    s = np.arange(120, 120+60*9, 60)
    t = torch.as_tensor(g).reshape(-1, 1, 15, 15)
    vecs = v.s4.view_reduce(F.interpolate(t, size=(240, K.W), mode="bilinear").squeeze(1),
                            torch, F).numpy()
    a, pos = CF.sparse_stitch(vecs, s)
    b = v.stitch(g, s, 2000, K.W, "cpu")[:int(s[-1])+K.W-int(s[0])]
    assert np.array_equal(a, b) and pos[0] == 120


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("CPU_SYNTHETIC_PASS")
