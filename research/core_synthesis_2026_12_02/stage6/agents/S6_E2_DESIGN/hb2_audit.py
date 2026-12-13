"""hb2_audit: 特徵分組、邏輯迴歸／梯度提升樹的捷徑基線審計（只在訓練參數上擬合）、oracle AUC 與 gate 3 對照。固定種子。"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import hb2_geom as G

warnings.filterwarnings("ignore")
SEED = 20261211


def ensure_feats(pools, space):
    for p in pools:
        if "feat" not in p:
            p["feat"] = {}
        if space not in p["feat"]:
            p["feat"][space] = G.features(p["spaces"][space])


GROUPS = {
    "dt": lambda f, s: np.array([f["mindt"], f["dt1"], f["mindt_nc"]]),
    "dprof": lambda f, s: np.asarray(f["dprof"]),
    "copies_x30": lambda f, s: np.array([f["ncopy"], f["x30"], f["k3"], f["min"]]),
    "colrr": lambda f, s: np.concatenate([f["colk3"], f["colx30"]]),
    "qonly": lambda f, s: np.array([s["q_ink"], s["q_tv"], s["q_max"], s["q_cent"]]),
    "pool_px": lambda f, s: np.array([s["p_tv_mean"], s["p_tv_std"], s["p_ink_mean"], s["p_ink_std"], s["p_spread"]]),
    "sdiff_px": lambda f, s: np.array([s["d_ink"], abs(s["d_ink"]), s["d_tv"], abs(s["d_tv"])]),
    "norm_px": lambda f, s: np.array([s["lo"], s["hi"]]),
    "tscal": lambda f, s: np.asarray(f["tscal"]),
    "gram": lambda f, s: np.asarray(f["sub"]),
    "res2": lambda f, s: np.asarray(f["res2"], float) * 100,
}
GROUPS["prereg"] = lambda f, s: np.concatenate([GROUPS[g](f, s) for g in ("dt", "dprof", "copies_x30", "colrr")])
GROUPS["ext"] = lambda f, s: np.concatenate([GROUPS[g](f, s) for g in ("prereg", "qonly", "pool_px", "sdiff_px", "norm_px", "tscal")])


def design(pools, group, space):
    ensure_feats(pools, space)
    return np.nan_to_num(np.stack([GROUPS[group](p["feat"][space], p["scal"]) for p in pools]))


def logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


def gbm():
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_depth=3, random_state=SEED)


def auc_ci(y, p, pid, n_boot=300, seed=SEED):
    a = roc_auc_score(y, p)
    r = np.random.default_rng(seed)
    ids = np.unique(pid)
    by = {i: np.where(pid == i)[0] for i in ids}
    bs = []
    for _ in range(n_boot):
        idx = np.concatenate([by[i] for i in r.choice(ids, len(ids))])
        if len(np.unique(y[idx])) == 2:
            bs.append(roc_auc_score(y[idx], p[idx]))
    return float(a), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def split(pools):
    return ([p for p in pools if p["part"] == "fit"], [p for p in pools if p["part"] == "idtest"],
            [p for p in pools if p["part"] == "heldout"])


def labels(ps):
    return np.array([p["label"] for p in ps])


def fit_eval(pools, group, space, model="lr"):
    tr, idt, ho = split(pools)
    m = (logreg if model == "lr" else gbm)().fit(design(tr, group, space), labels(tr))
    out = {}
    for nm, ev in (("id", idt), ("ho", ho)):
        pr = m.predict_proba(design(ev, group, space))[:, 1]
        out[nm] = auc_ci(labels(ev), pr, np.array([p["idx"] for p in ev]))
    return out


# ------------------------------------------------------------------------------------------- oracle
def oracle_auc(pools, space, kind="primary", donor=None):
    """kind: primary | energy | aligned。donor: dict (part,label,idx)->donor 池（gate 3 跨池打亂）。"""
    res = {}
    for nm, part in (("id", "idtest"), ("ho", "heldout")):
        ps = [p for p in pools if p["part"] == part]
        sc, y, pid = [], [], []
        for p in ps:
            rec = p["spaces"][space]
            if kind == "aligned":
                s = rec["orc_al"]
            else:
                a, b = G.oracle_scores(rec, None if donor is None else donor[(p["part"], p["label"], p["idx"])]["spaces"][space])
                s = a if kind == "primary" else b
            sc.append(s); y.append(p["label"]); pid.append(p["idx"])
        sc, y, pid = np.array(sc), np.array(y), np.array(pid)
        ok = np.isfinite(sc)
        res[nm] = auc_ci(y[ok], sc[ok], pid[ok])
        # 配對 AUC：同一配對內 A 池分數大於 N 池分數的比例
        d = {}
        for s_, y_, i_ in zip(sc, y, pid):
            d.setdefault(i_, {})[y_] = s_
        pr = [(v[1] > v[0]) + 0.5 * (v[1] == v[0]) for v in d.values() if 0 in v and 1 in v and np.isfinite(v[0]) and np.isfinite(v[1])]
        res[nm + "_paired"] = float(np.mean(pr)) if pr else float("nan")
    return res


def make_donors(pools, shift=37):
    """同分割、同標籤內做確定性位移（不同配對）；回傳 (part,label,idx)->donor 池。"""
    donor = {}
    for part in ("idtest", "heldout", "fit"):
        for lab in (0, 1):
            ps = sorted([p for p in pools if p["part"] == part and p["label"] == lab], key=lambda p: p["idx"])
            n = len(ps)
            if n < 2:
                continue
            sh = shift % n or 1
            for i, p in enumerate(ps):
                donor[(part, lab, p["idx"])] = ps[(i + sh) % n]
    return donor


def match_stats(pools, space):
    from scipy.stats import ks_2samp
    ensure_feats(pools, space)
    out = {}
    for nm, fn in [("d1", lambda f: f["dprof"][0]), ("d3", lambda f: f["dprof"][2]), ("d6", lambda f: f["dprof"][5]),
                   ("d8", lambda f: f["dprof"][7]), ("k3", lambda f: f["k3"]), ("x30", lambda f: f["x30"]),
                   ("ncopy", lambda f: f["ncopy"]), ("mindt", lambda f: f["mindt"]), ("tscal_disp", lambda f: f["tscal"][0])]:
        a = [fn(p["feat"][space]) for p in pools if p["label"] == 0]
        b = [fn(p["feat"][space]) for p in pools if p["label"] == 1]
        out[nm] = dict(mean0=float(np.mean(a)), mean1=float(np.mean(b)), ks=float(ks_2samp(a, b).statistic))
    a = [p["scal"]["p_spread"] for p in pools if p["label"] == 0]
    b = [p["scal"]["p_spread"] for p in pools if p["label"] == 1]
    out["p_spread_px"] = dict(mean0=float(np.mean(a)), mean1=float(np.mean(b)), ks=float(ks_2samp(a, b).statistic))
    return out
