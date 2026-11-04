#!/usr/bin/env python3
"""AUDIT-2 F-only synthetic fixtures. usage: python test_audit2_f.py <upstream_src_dir>   (synthetic data only)"""
import os, sys, ast, json, time, tempfile, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import audit1_core as C1, audit2_core as C2
SRC = pathlib.Path(sys.argv[1]).resolve()
res = []
def check(name, ok, detail=""):
    res.append((name, bool(ok), detail)); print(("PASS" if ok else "FAIL"), name, detail, flush=True)

# ---- upstream renderer + preprocess function (verbatim via ast) ----
txt = (SRC / "preprocessing" / "preprocess.py").read_text()
node = [n for n in ast.parse(txt).body if isinstance(n, ast.FunctionDef) and n.name == "preprocess_time_series"][0]
ns = {"np": np, "detrend": __import__("scipy.signal", fromlist=["detrend"]).detrend}
exec(compile(ast.get_source_segment(txt, node), "pts", "exec"), ns)
sys.path.insert(0, str(SRC)); cwd = os.getcwd()
from preprocessing.draw_image import draw_windowed_images
rng = np.random.default_rng(1)
T = 1680; t = np.arange(T)
x = 0.4 * np.sin(2 * np.pi * t / 97) + 0.02 * rng.standard_normal(T) + 0.001 * t
x[60] += 3.0; x[1620] -= 3.0          # global extremes (outside the test spikes) so test spikes sit mid-canvas
spikes = [205, 333, 470, 611, 777, 905, 1049, 1180, 1333, 1499]
for j, s in enumerate(spikes): x[s] += (0.8 if j % 2 == 0 else -0.8)
z_up = np.asarray(ns["preprocess_time_series"](list(x)), float)
check("F-T0 zseries == upstream preprocess_time_series", np.max(np.abs(z_up - C2.zseries(x))) < 1e-12, f"max|d|={np.max(np.abs(z_up - C2.zseries(x))):.1e}")
tmp = tempfile.mkdtemp()
draw_windowed_images(base_series_id="syn", save_path=tmp, time_series=z_up, time_points=list(range(T)), anomaly_intervals=None,
                     window_size=240, step_size=60, override=True, save_image=False, image_size=(240, 240), dpi=100,
                     plot_params=("-", 1, "*", 0.1, "black", (0, 1)), transform_type="line")
os.chdir(cwd)
imgs = np.load(os.path.join(tmp, "syn_line_img.npy")); n = imgs.shape[0]
check("F-T0b rendered windows", n == (T - 240) // 60 + 1, f"n={n}")
# F-T1 geometry: every in-window point lies on ink within +-1 px of (x_px, y_px)
errs, miss = [], 0
for w in range(n):
    ink = C1.ink(imgs[w])
    for tau in range(0, 240, 7):
        xp, yp = C2.xpx(tau), C2.ypx(z_up[60 * w + tau])
        xc, yc = int(np.clip(round(xp), 0, 239)), int(np.clip(round(yp), 0, 239))
        nb = ink[max(0, yc - 1):yc + 2, max(0, xc - 1):xc + 2]
        if nb.max() < 0.2: miss += 1
for w in range(n):   # spike apex error: extreme ink row in the spike column vs predicted y (frame ring ignored)
    ink = C1.ink(imgs[w]).copy(); ink[:2, :] = 0; ink[-2:, :] = 0; ink[:, :2] = 0; ink[:, -2:] = 0
    for s in spikes:
        tau = s - 60 * w
        if 3 <= tau <= 236:
            xc = int(round(C2.xpx(tau))); col = ink[:, max(0, xc - 1):xc + 2].max(1); rows = np.flatnonzero(col > 0.2)
            yp = C2.ypx(z_up[s]); ap = rows.min() if z_up[s] > z_up[s - 1] else rows.max()
            errs.append(abs(ap - yp))
check("F-T1 time->pixel: every sampled point has ink within +-1 px", miss == 0, f"miss={miss}")
check("F-T1b spike apex row within 1.5 px of y_px", max(errs) <= 1.5, f"max_err={max(errs):.2f}px n={len(errs)}")
# F-T2 stroke positives exist for non-boundary spikes, and share the same patch row across overlapping windows
fg = np.stack([C2.fg_frac_F(imgs[w]) for w in range(n)]); inkp = fg > 0
# F-T1c axes-frame artefact: present in every window; F-ink ignores it (constant series -> no ink patches)
fr = float((1.0 - imgs[:, :, 0, :].min(axis=1)).mean())
zc = np.full(480, 0.5); tmp2 = tempfile.mkdtemp()
draw_windowed_images(base_series_id="cst", save_path=tmp2, time_series=zc, time_points=list(range(480)), anomaly_intervals=None,
                     window_size=240, step_size=60, override=True, save_image=False, image_size=(240, 240), dpi=100,
                     plot_params=("-", 1, "*", 0.1, "black", (0, 1)), transform_type="line"); os.chdir(cwd)
ic = np.load(os.path.join(tmp2, "cst_line_img.npy"))
n_a1 = int((C1.fg_frac(C1.ink(ic[0])) > 0).sum()); n_f = int((C2.fg_frac_F(ic[0]) > 0).sum())
check("F-T1c frame present (row 0 ink mean ~1) and flat line at z=0.5 gives only line patches under F-ink", fr > 0.9 and n_f == 15 and n_a1 > n_f, f"row0_ink={fr:.2f} audit1_def={n_a1} F_def={n_f}")
lab = C2.series_labels(spikes, z_up, inkp)
found, tot, rows_by_spike = 0, 0, {}
for w in range(n):
    for s in spikes:
        tau = s - 60 * w
        if 0 <= tau < 240:
            xe = C2.xpx(tau); c = int(xe // 16)
            if c <= 14 and min(xe - 16 * c, 16 * (c + 1) - xe) >= C2.BOUNDARY_PX:
                tot += 1; pr = np.flatnonzero(lab[w][:, c] == 1)
                if pr.size: found += 1; rows_by_spike.setdefault(s, set()).add(int(int(C2.ypx(z_up[s])) // 16) in pr.tolist())
check("F-T2 positives found for every non-boundary spike occurrence", found == tot and tot > 0, f"{found}/{tot}")
check("F-T2b apex patch row is positive in every overlapping window", all(v == {True} for v in rows_by_spike.values()), str({k: sorted(v) for k, v in rows_by_spike.items()}))
# F-T3 negatives never within +-1 patch column of an event; positives only in the event column
ok = True
for w in range(n):
    for s in spikes:
        tau = s - 60 * w
        if -32 <= tau < 272:
            c = min(int(C2.xpx(tau) // 16), 14) if 0 <= tau < 240 else (-1 if tau < 0 else 15)
            for cc in (c - 1, c, c + 1):
                if 0 <= cc < 15 and (lab[w][:, cc] == 0).any(): ok = False
check("F-T3 no negative within +-1 column of any event", ok)
check("F-T3b all positives are ink patches", bool(np.all(inkp[lab == 1])))
# F-T4 boundary rule: event placed 1 px from a column boundary is excluded
tau_b = 16 * 5 - 1; lab_b = C2.window_labels([tau_b], z_up, 0, inkp[0])
check("F-T4 boundary event -> no positives", (lab_b == 1).sum() == 0, f"x_px={C2.xpx(tau_b):.2f}")
la = C2.series_labels(spikes, z_up, inkp, (), 3, 5); lb = C2.series_labels(spikes, z_up, inkp, (), 3, 5)
check("F-T4b negative sampling deterministic and only stroke patches (each negative column has >=1 negative)", np.array_equal(la, lb) and bool(np.all(inkp[la == 0])))
# F-T5 relocation: legality, determinism, preservation, fail-closed
iv = [(100, 100), (400, 405), (900, 900)]
r1 = C2.relocate_events(iv, T, np.random.default_rng(np.random.SeedSequence([C2.SEED, 1, 0])))
r2 = C2.relocate_events(iv, T, np.random.default_rng(np.random.SeedSequence([C2.SEED, 1, 0])))
true = set(C2.pts_of(iv)); legal = all(min(abs(p - q) for q in true) > C2.MARGIN_PTS for p in C2.pts_of(r1))
check("F-T5 relocation deterministic, legal, preserves count/lengths", r1 == r2 and legal and [b - a for a, b in r1] == [b - a for a, b in iv])
dense = [(i, i) for i in range(0, 400, 20)]
check("F-T5b fail-closed when no legal position", C2.relocate_events(dense, 400, np.random.default_rng(0)) is None)
# F-T6 fold isolation: fold-f model depends only on training rows
rng = np.random.default_rng(2); N = 6000; nser = 40; sid = rng.integers(0, nser, N); X = rng.standard_normal((N, 80)).astype(np.float32)
y = (rng.random(N) < 0.1).astype(int); folds = C2.fold_of(np.arange(nser))
s1, _ = C2.oof_scores(X, y, sid, folds, 0, 0)
X2 = X.copy(); va0 = folds[sid] == 0; X2[va0] *= 7.0; X2[va0] += 3.0
s2, _ = C2.oof_scores(X2, y, sid, folds, 0, 0)
tr0 = ~va0; d0, _ = C2.fit_predict(X[tr0], y[tr0], X2[va0], np.random.SeedSequence([C2.SEED, 0, 0, 0]).generate_state(1)[0])
check("F-T6 fold-0 scores == model fitted on train rows only applied to perturbed val", np.allclose(s2[va0], d0, atol=1e-9))
check("F-T6b other folds change when fold-0 rows (their training data) change", not np.allclose(s1[~va0], s2[~va0]))
# F-T7 fold insufficiency -> None
yb = np.zeros(N, int); yb[:30] = 1
check("F-T7 insufficient fold classes -> F_NOT_EVALUABLE path", C2.oof_scores(X, yb, sid, folds, 0, 0)[0] is None)
# F-T8 weighted AUROC == sklearn with sample weights (ties included)
from sklearn.metrics import roc_auc_score
sc = np.round(rng.standard_normal(N), 1); mult = rng.integers(0, 4, nser)
check("F-T8 auroc_w == sklearn weighted", abs(C2.auroc_w(sc, y, sid, mult) - roc_auc_score(y, sc, sample_weight=mult[sid])) < 1e-12)
# F-T9 null on uninformative vs informative synthetic features (K = 20)
def null_check(signal):
    rng = np.random.default_rng(3); nser = 50; per = 400; sid = np.repeat(np.arange(nser), per); N = sid.size
    yy = np.zeros(N, int); yy[rng.choice(N, 1500, replace=False)] = 1
    X = rng.standard_normal((N, 100)).astype(np.float32); X[:, :5] += signal * yy[:, None]
    obs = C2.auroc_w(C2.oof_scores(X, yy, sid, C2.fold_of(np.arange(nser)), 0, 0)[0], yy, sid); nulls = []
    for k in range(1, 21):
        yk = np.zeros(N, int); yk[np.random.default_rng(k).choice(N, 1500, replace=False)] = 1
        nulls.append(C2.auroc_w(C2.oof_scores(X, yk, sid, C2.fold_of(np.arange(nser)), k, 0)[0], yk, sid))
    return obs, np.array(nulls)
o0, n0 = null_check(0.0); o1, n1 = null_check(1.0)
check("F-T9 uninformative: null mean in 0.50+-0.02 and observed not above null p99", abs(n0.mean() - 0.5) <= 0.02 and o0 <= np.percentile(n0, 99), f"obs={o0:.3f} null_mean={n0.mean():.3f}")
check("F-T9b informative: observed above null p99", o1 > np.percentile(n1, 99), f"obs={o1:.3f} null_p99={np.percentile(n1, 99):.3f}")
# F-T10 decision table reachable
labs = {C2.decide(*a) for a in [(100, 60, .5, .5, 0, .8, .7, [.05, .1]), (900, 60, .6, .5, 0, .8, .7, [.05, .1]),
        (900, 60, .5, .5, 0, .98, .99, [-.01, .01]), (900, 60, .5, .5, 0, .8, .7, [.05, .1]), (900, 60, .5, .5, 0, .7, .8, [-.1, -.05]),
        (900, 60, .5, .5, 0, .8, .8, [-.01, .01]), (900, 60, .5, .5, 0, .8, .8, [-.05, .01]), (900, 60, .5, .5, 9, .8, .8, [0, 1])]}
check("F-T10 all decision labels reachable", len(labs) == 7, str(sorted(labs)))
npass = sum(r[1] for r in res); print(f"\nRESULT {'ALL_PASS' if npass == len(res) else 'FAIL'} {npass}/{len(res)}")
json.dump([{"test": a, "pass": b, "detail": c} for a, b, c in res], open("test_audit2_f_results.json", "w"), indent=1)
