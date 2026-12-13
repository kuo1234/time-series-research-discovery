"""捷徑基線審計：特徵分組、邏輯迴歸（訓練參數擬合、留出參數評估）與向量對照。"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------------- feature groups
def _g(rec, mode):
    return rec[mode]


def feat(rec, group, mode="raw"):
    """-> 1D float array. Groups follow PREREG_W2 §8(b) plus extras."""
    f, s = rec[mode], rec["scal"]
    if group == "dt":            # min|dt|, dt of rank 1
        return np.array([f["mindt"], f["dt1"], f["mindt_nc"]])
    if group == "dprof":         # d(1)..d(6) full profile (K=8 is unreachable under the 240-dedup on 22 slots)
        return np.asarray(f["dprof"])
    if group == "copies_x30":    # copy count, x30, k3, min
        return np.array([f["ncopy"], f["x30"], f["k3"], f["min"]])
    if group == "colrr":         # per-column RR-like summary (k3, x30 over 15 columns)
        return np.concatenate([f["colk3"], f["colx30"]])
    if group == "prereg":        # the prereg list: min|dt|, d profile, copies, x30, rank-1 dt, per-column RR
        return np.concatenate([feat(rec, "dt", mode), feat(rec, "dprof", mode), feat(rec, "copies_x30", mode),
                               feat(rec, "colrr", mode)])
    if group == "qonly":         # query-only scalar summaries (stand-in for the A-arm logit; no A arm is trained here)
        return np.array([s["q_ink"], s["q_tv"], s["q_max"], s["q_cent"]])
    if group == "pool":          # reference-only (pool-level) summaries
        return np.array([s["p_tv_mean"], s["p_tv_std"], s["p_ink_mean"], s["p_ink_std"], s["p_spread"]])
    if group == "sdiff":         # simple scalar summaries of (query - pool mean): readable directions leak here
        return np.array([s["d_ink"], abs(s["d_ink"]), s["d_tv"], abs(s["d_tv"])])
    if group == "norm":          # min-max leakage: global lo / hi
        return np.array([s["lo"], s["hi"]])
    if group == "prereg_plus":   # prereg + q-only + pool-level + norm stats
        return np.concatenate([feat(rec, "prereg", mode), feat(rec, "qonly", mode), feat(rec, "pool", mode),
                               feat(rec, "norm", mode)])
    if group == "subres":        # Gram rule statistic: out-of-span fraction of q - r_bar  (uses ref-ref geometry)
        return np.asarray(f["sub"], float)[:1]
    if group == "res2":          # per-coordinate squared residual energy (direction-sensitive, sign-free)
        return np.asarray(f["res2"], float) * 100
    if group == "subres6":
        return np.asarray(f["sub6"], float)[:1]
    if group == "gram":          # pieces of the Gram matrix: |q-rbar|^2, within-pool spread, out-of-span energy
        return np.asarray(f["sub"], float)
    if group == "align":         # pooled-residual norm / mean residual norm (needs vectors; B has only the d_j)
        return np.array([f["align"]])
    if group == "res":
        return np.asarray(f["res"], float)
    if group == "rmean":
        return np.asarray(f["rmean"], float)
    if group == "qmean":
        return np.asarray(f["qmean"], float)
    raise KeyError(group)


def design(recs, group, mode="raw"):
    X = np.stack([feat(r, group, mode) for r in recs])
    return np.nan_to_num(X)


def labels(recs):
    return np.array([r["label"] for r in recs])


def split(recs):
    tr = [r for r in recs if r["fam"] == "train" and r.get("part", "fit") == "fit"]
    idt = [r for r in recs if r["fam"] == "train" and r.get("part") == "idtest"]
    ho = [r for r in recs if r["fam"] == "heldout"]
    return tr, idt, ho


# ---------------------------------------------------------------------------------- models
def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


def gbm():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_depth=3, random_state=0)


def auc_ci(y, p, pair_ids, n_boot=400, seed=0):
    """AUC with pair-level bootstrap (matched pairs share an idx)."""
    a = roc_auc_score(y, p)
    rng = np.random.default_rng(seed)
    ids = np.unique(pair_ids)
    by = {i: np.where(pair_ids == i)[0] for i in ids}
    bs = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids))
        idx = np.concatenate([by[i] for i in pick])
        if len(np.unique(y[idx])) == 2:
            bs.append(roc_auc_score(y[idx], p[idx]))
    return a, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fit_eval(recs, group, mode="raw", model="lr", Xfun=None):
    tr, idt, ho = split(recs)
    mk = logreg if model == "lr" else gbm
    Xtr = design(tr, group, mode) if Xfun is None else Xfun(tr)
    ytr = labels(tr)
    m = mk().fit(Xtr, ytr)
    out = {}
    for name, ev in (("idtest", idt), ("heldout", ho)):
        if not ev:
            continue
        Xe = design(ev, group, mode) if Xfun is None else Xfun(ev)
        p = m.predict_proba(Xe)[:, 1]
        pid = np.array([r["idx"] for r in ev])
        out[name] = auc_ci(labels(ev), p, pid)
    return out


# ---------------------------------------------------------------------------------- vector controls
def nuisance_basis(recs_train, mode="raw", var=0.90):
    """PCA basis of mean residuals of NORMAL training pools (label 0) = nuisance subspace estimated on training parameters only."""
    R = np.stack([np.asarray(r[mode]["res"], float) for r in recs_train if r["label"] == 0 and r[mode]["nres"] > 0])
    U, S, Vt = np.linalg.svd(R - 0, full_matrices=False)
    c = np.cumsum(S ** 2) / np.sum(S ** 2)
    k = int(np.searchsorted(c, var) + 1)
    return Vt[:k].T


def v2_energy(recs, B, mode="raw"):
    out = []
    for r in recs:
        e = np.asarray(r[mode]["res"], float)
        out.append([np.sum((e - B @ (B.T @ e)) ** 2), np.sum(e ** 2)])
    return np.array(out)


def vector_controls(recs, mode="raw"):
    tr, idt, ho = split(recs)
    res = {}
    B = nuisance_basis(tr, mode)
    res["V2_nuisance_subspace_energy"] = fit_eval(recs, None, mode, "lr",
                                                  Xfun=lambda rr: np.log1p(1e4 * v2_energy(rr, B, mode)[:, :1]))
    # V1: learned residual axis (GBM on |res| PCA comps, trained on training parameters)
    from sklearn.decomposition import PCA
    R = np.stack([np.asarray(r[mode]["res"], float) for r in tr])
    pca = PCA(n_components=16, random_state=0).fit(R)
    f1 = lambda rr: np.abs(pca.transform(np.stack([np.asarray(r[mode]["res"], float) for r in rr])))
    res["V1_learned_residual_axis_GBM"] = fit_eval(recs, None, mode, "gbm", Xfun=f1)
    # V3: query-only content vector; V4: reference-only content vector (should be ~0.5)
    for nm, key in (("V3_query_only_vector_GBM", "qmean"), ("V4_reference_only_vector_GBM", "rmean")):
        P = PCA(n_components=16, random_state=0).fit(np.stack([np.asarray(r[mode][key], float) for r in tr]))
        fk = lambda rr, key=key, P=P: P.transform(np.stack([np.asarray(r[mode][key], float) for r in rr]))
        res[nm] = fit_eval(recs, None, mode, "gbm", Xfun=fk)
    # V5: joint (q, r) content without the residual itself and without distances (XOR of content) -- the mechanism the C arm may use
    Pq = PCA(n_components=8, random_state=0).fit(np.stack([np.asarray(r[mode]["qmean"], float) for r in tr]))
    Pr = PCA(n_components=8, random_state=0).fit(np.stack([np.asarray(r[mode]["rmean"], float) for r in tr]))
    f5 = lambda rr: np.hstack([Pq.transform(np.stack([np.asarray(r[mode]["qmean"], float) for r in rr])),
                               Pr.transform(np.stack([np.asarray(r[mode]["rmean"], float) for r in rr]))])
    res["V5_joint_q_r_content_GBM"] = fit_eval(recs, None, mode, "gbm", Xfun=f5)
    # V6: alignment of q - r_j across references (second-order vector statistic |mean_j e_j| / mean_j |e_j|)
    res["V6_residual_alignment_LR"] = fit_eval(recs, "align", mode, "lr")
    res["V6b_prereg_plus_alignment_LR"] = fit_eval(recs, None, mode, "lr", Xfun=lambda rr: np.hstack(
        [design(rr, "prereg", mode), design(rr, "align", mode)]))
    return res
