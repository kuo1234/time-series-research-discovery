"""CPU unit tests for the S12-X engineering contract (plan section 2). Writes test_xlib.json."""
import json
import tempfile
from pathlib import Path

import numpy as np

import s4_vit4ts as s4
import s7_p1 as b0
import xlib as L
from a_run import arms, arm_starts

HARNESS = Path(s4.__file__).parent


def render_parity():
    rng = np.random.default_rng(799)
    x = rng.uniform(size=900)
    with tempfile.TemporaryDirectory() as tmp:
        _, original = s4.render_views(x, lambda z: z, None, .1, Path(tmp))
    starts = np.arange(0, 661, 60)
    assert np.array_equal(original, next(L.render(x, 240, starts))[1])
    return True


def pulse(W, t):
    """Pixel column of a single-sample pulse at offset t inside a W window."""
    z = np.zeros(W)
    z[t] = 1.
    im = next(L.render(z, W, np.array([0])))[1][0, 0]
    base = next(L.render(np.zeros(W), W, np.array([0])))[1][0, 0]
    # Difference to the pulse-free render (removes the axes frame); rows near the top are
    # reached only by the pulse apex (antialiased, darkness-weighted centroid).
    dark = np.clip(base[:40]-im[:40], 0, None).sum(0)
    return float((dark*np.arange(240)).sum()/dark.sum())


def pulse_table():
    out = {}
    for W in (8, 24, 98, 117, 156, 240, 470, 1410, 2350):
        devs = []
        for t in sorted(set(np.clip(np.linspace(.05*W, .95*W, 9).round().astype(int), 1, W-2))):
            px = pulse(W, t)
            nominal = (px+.5)*W/240-.5          # official bilinear column -> time map
            renderer = px*(W-1)/239             # Agg x-limits [0, W-1] over 240 px
            devs.append(dict(t=int(t), px=float(px), nominal_t=float(nominal), renderer_t=float(renderer)))
        d = np.array([r['nominal_t']-r['t'] for r in devs])
        r = np.array([r['renderer_t']-r['t'] for r in devs])
        out[W] = dict(max_abs_nominal_minus_true_samples=float(np.abs(d).max()),
                      max_abs_nominal_minus_true_columns=float(np.abs(d).max()*15/W),
                      max_abs_renderer_minus_true_samples=float(np.abs(r).max()), rows=devs)
    return out


def stitch_parity():
    rng = np.random.default_rng(1)
    for T in (900, 1140):
        starts = np.arange(0, T-239, 60)
        g = rng.normal(size=(len(starts), 225)).astype(np.float32)
        off = b0.patch_grids_to_official_points(g, starts, T, HARNESS)
        mine, cov = L.stitch(g, starts, T, 240, s4, device='cpu')
        assert cov.all()
        np.testing.assert_allclose(mine, off, atol=2e-6)
    # PER1 stitch at W=240 equals official too
    T = 1000
    starts = np.arange(0, T-239, 60)
    g = rng.normal(size=(len(starts), 225)).astype(np.float32)
    p1, o = L.stitch_per1(g, starts, T, 240, s4, device='cpu')
    np.testing.assert_allclose(p1, b0.patch_grids_to_official_points(g, starts, T, HARNESS), atol=2e-6)
    return True


def geometry():
    res = {}
    for r in L.rows():
        T, p = int(r['T']), int(r['P0'])
        x, _ = L.load(r['id'])
        t0 = L.anchor(x, int(r['train_end']), p)
        res[r['id']] = {}
        for name, a in arms(T, p, t0).items():
            st, ex = arm_starts(a, T, p)
            cov = np.zeros(T, bool)
            for s in st:
                cov[s:s+a['W']] = True
            assert np.all(np.diff(st) > 0) and st[0] >= 0 and st[-1]+a['W'] <= T
            if a['kind'] not in ('official', 'per1'):
                assert cov.all(), name
            res[r['id']][name] = dict(W=a['W'], S=a['S'], offset=a['offset'], n=int(len(st)),
                                      extra=int(ex.sum()), alias=a['alias'], coverage=float(cov.mean()))
    return res


if __name__ == '__main__':
    out = dict(render_parity=render_parity(), stitch_parity=stitch_parity(), pulse=pulse_table(),
               geometry=geometry())
    Path('test_xlib.json').write_text(json.dumps(out, indent=1))
    for W, v in out['pulse'].items():
        print(W, {k: round(x, 3) for k, x in v.items() if k != 'rows'})
    print('TEST_XLIB_PASS')
