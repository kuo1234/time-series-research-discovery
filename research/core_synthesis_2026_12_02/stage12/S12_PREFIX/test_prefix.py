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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("CPU_SYNTHETIC_PASS")
