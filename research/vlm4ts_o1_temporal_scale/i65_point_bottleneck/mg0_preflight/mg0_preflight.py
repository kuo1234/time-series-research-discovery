"""M-G0 numerical preflight S1-S5 (MG0_PROTOCOL_v1_AMENDMENT_1.md §A4). Synthetic only: no tokens, no labels, no model.
Usage: python mg0_preflight.py <amendment.md> <out_dir>"""
import hashlib, json, os, platform, sys, time, pathlib
import numpy as np, sklearn, scipy
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr

AMD, OUT = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
D, SEED, NW, NP, OVL, K = 896, 20261107, 25, 225, 3, 3
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def fit_metric(X):
    X = np.asarray(X, dtype=np.float64); info = {}
    if not np.isfinite(X).all(): return None, {"status": "CELL_FAIL", "why": "nonfinite_input"}
    mu = X.mean(0); lw = LedoitWolf(assume_centered=False).fit(X); S = lw.covariance_
    info["shrinkage"] = float(lw.shrinkage_)
    if not np.isfinite(S).all(): return (mu, None), {**info, "status": "FALLBACK", "why": "nonfinite_sigma"}
    lam, V = np.linalg.eigh(S); lm = float(lam.mean())
    info.update(lam_min=float(lam.min()), lam_max=float(lam.max()), lam_mean=lm,
                cond_before=float(lam.max() / max(lam.min(), 1e-300)), participation_ratio=float(lam.sum() ** 2 / (lam ** 2).sum()))
    if lm <= 1e-12: return None, {**info, "status": "CELL_FAIL", "why": "lam_mean<=1e-12"}
    lf = np.maximum(lam, 1e-6 * lm); info["cond_after"] = float(lf.max() / lf.min()); info["n_floored"] = int((lam < 1e-6 * lm).sum())
    if (not np.isfinite(lf).all()) or lf.min() <= 0: return (mu, None), {**info, "status": "FALLBACK", "why": "not_pd_after_floor"}
    W = (V * lf ** -0.5) @ V.T
    return (mu, W), {**info, "status": "OK"}

def transform(X, mu, W, mode):
    if mode == "cos": Z = X
    elif mode == "C": Z = X - mu
    else: Z = (X - mu) @ W
    n = np.linalg.norm(Z, axis=-1, keepdims=True)
    return Z, n

def unit(X, mu, W, mode):
    Z, n = transform(X, mu, W, mode)
    if (n <= 1e-12).any(): return None
    return Z / n

def oewk_P(U):                                     # U [n, N, d] unit -> s [n, N]
    n, N, d = U.shape; s = np.empty((n, N))
    for i in range(n):
        refs = [j for j in range(n) if abs(i - j) > OVL]
        sim = U[i] @ U[refs].reshape(-1, d).T          # [N, |V| N]
        dist = 0.5 * (1.0 - sim.reshape(N, len(refs), N).max(axis=2))   # [N, |V|]
        k = min(K, len(refs)); s[i] = np.partition(dist, k - 1, axis=1)[:, k - 1]
    return s

def oewk_brute(U):
    n, N, d = U.shape; s = np.empty((n, N))
    for i in range(n):
        refs = [j for j in range(n) if abs(i - j) > OVL]
        for p in range(N):
            dj = sorted(min(0.5 * (1 - float(U[i, p] @ U[j, r])) for r in range(N)) for j in refs)
            s[i, p] = dj[min(K, len(refs)) - 1]
    return s

def orth(rng, d, k):
    q, _ = np.linalg.qr(rng.standard_normal((d, k))); return q[:, :k]

def scores(X3, mode, fit):
    mu, W = fit if fit is not None else (None, None)
    X = X3.reshape(-1, D); Uf = unit(X, mu, W, mode)
    if Uf is None: return None
    return oewk_P(Uf.reshape(X3.shape))

def main():
    t0 = time.time(); res = {"amendment_sha256": sha(AMD), "script_sha256": sha(__file__),
                             "env": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__,
                                     "scipy": scipy.__version__, "dtype": "float64", "eigh": "numpy.linalg.eigh", "cpu_count": os.cpu_count()}}
    # self-test
    rng = np.random.default_rng([SEED, 0]); Ut = rng.standard_normal((9, 6, 5)); Ut /= np.linalg.norm(Ut, axis=-1, keepdims=True)
    st = float(np.abs(oewk_P(Ut) - oewk_brute(Ut)).max()); res["selftest_maxabs"] = st
    if st > 1e-12: res["label"] = "TECH_STOP"; json.dump(res, open(OUT / "preflight_result.json", "w"), indent=1); print(res); return
    req = {}; cases = {}
    # S1
    r = np.random.default_rng([SEED, 1]); A = orth(r, D, 50); X = r.standard_normal((500, 50)) @ A.T + 1e-3 * r.standard_normal((500, D))
    f, info = fit_metric(X); cases["S1"] = info; req["S1"] = info["status"] == "OK" and info["cond_after"] <= 1e8
    # S2
    r = np.random.default_rng([SEED, 2]); A = orth(r, D, 200); B = r.standard_normal((1407, 200)) @ A.T + 0.05 * r.standard_normal((1407, D))
    X = np.repeat(B, 4, axis=0) + 1e-4 * r.standard_normal((5628, D))
    tt = time.time(); f, info = fit_metric(X); info["fit_seconds"] = round(time.time() - tt, 3); cases["S2"] = info
    req["S2"] = info["status"] == "OK" and info["cond_after"] <= 1e8
    # S3
    r = np.random.default_rng([SEED, 3]); A = orth(r, D, 200); X = r.standard_normal((5625, 200)) @ A.T + 0.05 * r.standard_normal((5625, D))
    O = orth(r, D, 3); idx = r.choice(5625, 113, replace=False); med = float(np.median(np.linalg.norm(X, axis=1)))
    for k_, i_ in enumerate(idx): X[i_] += 10 * med * O[:, k_ % 3]
    f, info = fit_metric(X); cases["S3"] = info; req["S3"] = info["status"] == "OK" and info["cond_after"] <= 1e8
    if f is not None and f[1] is not None:
        W = f[1]; rv = r.standard_normal((200, D)); rv /= np.linalg.norm(rv, axis=1, keepdims=True)
        info["outlier_dir_gain_over_random_median"] = [float(np.linalg.norm(W @ O[:, k_]) / np.median(np.linalg.norm(rv @ W, axis=1))) for k_ in range(3)]
    # S4
    r = np.random.default_rng([SEED, 4]); e = r.standard_normal(D); e /= np.linalg.norm(e)
    X3 = 3 * e + r.standard_normal((NW, NP, D)); f, info = fit_metric(X3.reshape(-1, D)); cases["S4"] = info
    tt = time.time(); sC = scores(X3, "C", f); info["oewk_P_seconds"] = round(time.time() - tt, 3)
    sW = scores(X3, "Wcos", f) if (f is not None and f[1] is not None) else None
    if sC is None or sW is None or not (np.isfinite(sC).all() and np.isfinite(sW).all()): req["S4"] = False; info["rho_W_C"] = None
    else:
        rho = float(spearmanr(sW.ravel(), sC.ravel())[0]); info["rho_W_C"] = rho; req["S4"] = info["status"] == "OK" and rho >= 0.999
    # S5
    r = np.random.default_rng([SEED, 5]); es = r.standard_normal(D); es /= np.linalg.norm(es)
    Bn = orth(r, D, 33); Bn = Bn - np.outer(es, es @ Bn); Bn, _ = np.linalg.qr(Bn); Bn = Bn[:, :32] * 3.0
    mu0 = 3 * orth(r, D, 1)[:, 0]
    a = 0.05 * r.standard_normal((NW, NP)); lab = np.zeros((NW, NP), dtype=int)
    for w_ in (6, 12, 18): a[w_, 0:3] = 1.0; lab[w_, 0:3] = 1
    X3 = mu0 + r.standard_normal((NW, NP, 32)) @ Bn.T + 0.1 * r.standard_normal((NW, NP, D)) + a[..., None] * es
    f, info = fit_metric(X3.reshape(-1, D)); cases["S5"] = info
    sC = scores(X3, "C", f); sW = scores(X3, "Wcos", f) if (f is not None and f[1] is not None) else None
    if sC is None or sW is None or not (np.isfinite(sC).all() and np.isfinite(sW).all()): req["S5"] = False; info["rho_W_C"] = None
    else:
        rho = float(spearmanr(sW.ravel(), sC.ravel())[0]); info["rho_W_C"] = rho; req["S5"] = info["status"] == "OK" and rho < 0.99
        info["synthetic_auroc_C"] = float(roc_auc_score(lab.ravel(), sC.ravel())); info["synthetic_auroc_Wcos"] = float(roc_auc_score(lab.ravel(), sW.ravel()))
    res["cases"] = cases; res["requirements"] = req
    res["label"] = "MG0_NUMERIC_PREFLIGHT_PASS" if all(req.values()) else "MG0_NUMERIC_PREFLIGHT_FAIL"
    res["wall_s"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT / "preflight_result.json", "w"), indent=1); print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
