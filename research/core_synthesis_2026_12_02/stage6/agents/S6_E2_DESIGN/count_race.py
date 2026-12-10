"""計數競賽（count race）：為什麼「多數決型」綁定無法同時滿足 P1 與 P3 並維持純量匹配。

抽象層級（不渲染）。4 種型態 = 2x2 配對 (u,h) ∈ {A,B}²；序列的綁定 b=0：{AA,BB} 為正常配對；b=1：{AB,BA}。
距離只由型態決定：同型 0（精確副本）、一個特徵不同 m、兩個特徵都不同 sqrt(2)m。
參考池 = 綁定配對視窗 n_b 個 + 異型（污染）視窗 n_c 個（P1：query 型態的副本）。
規則（多數決）：query 型態屬於池中佔多數的配對 → 正常，否則異常。
純量特徵 = (距離 0 的視窗數, 距離 m 的視窗數, 距離 sqrt2*m 的視窗數)，即距離剖面的計數版。
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

rng = np.random.default_rng(20261210)
TYPES = ["AA", "AB", "BA", "BB"]
BOUND = {0: {"AA", "BB"}, 1: {"AB", "BA"}}


def dist_class(a, b):
    k = sum(x != y for x, y in zip(a, b))
    return k                         # 0,1,2 features differ


def make(n=20000, maj_gap=1, match_copies=False):
    X, y = [], []
    for _ in range(n):
        b = int(rng.integers(2))
        # pool: bound-type windows (n_b) and contaminating unbound-type windows (n_c) with n_b >= n_c + maj_gap  (majority rule well-defined)
        n_c = int(rng.integers(0, 6))
        n_b = n_c + maj_gap + int(rng.integers(0, 6))
        bound = sorted(BOUND[b])
        unb = sorted(set(TYPES) - BOUND[b])
        pool = [bound[int(rng.integers(2))] for _ in range(n_b)] + [unb[int(rng.integers(2))] for _ in range(n_c)]
        qtype = TYPES[int(rng.integers(4))]
        # label by majority-binding semantics: query is normal iff its pairing is the bound one
        label = 0 if qtype in BOUND[b] else 1
        d = np.array([dist_class(qtype, p) for p in pool])
        X.append([(d == 0).sum(), (d == 1).sum(), (d == 2).sum()])
        y.append(label)
    return np.array(X, float), np.array(y)


def auc_cv(X, y):
    p = cross_val_predict(LogisticRegression(max_iter=2000), X, y, cv=5, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


def auc_gbm(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=100, max_depth=3), X, y, cv=5, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, p))


if __name__ == "__main__":
    out = {}
    X, y = make()
    out["majority_rule_tuple_LR"] = auc_cv(X, y)
    out["majority_rule_tuple_GBM"] = auc_gbm(X, y)
    out["majority_rule_copies_only_LR"] = auc_cv(X[:, :1], y)
    # try to "match" the copy count: resample normal queries so that the marginal of #exact copies equals the anomalous one
    idx0, idx1 = np.where(y == 0)[0], np.where(y == 1)[0]
    c0, c1 = X[idx0, 0].astype(int), X[idx1, 0].astype(int)
    keep0 = []
    for k in np.unique(np.concatenate([c0, c1])):
        a, b_ = idx0[c0 == k], idx1[c1 == k]
        m = min(len(a), len(b_))
        keep0 += list(rng.choice(a, m, replace=False)) if m else []
    # match both marginals by the copy count
    keep1 = []
    for k in np.unique(np.concatenate([c0, c1])):
        a, b_ = idx0[c0 == k], idx1[c1 == k]
        m = min(len(a), len(b_))
        keep1 += list(rng.choice(b_, m, replace=False)) if m else []
    sel = np.array(keep0 + keep1)
    Xm, ym = X[sel], y[sel]
    out["copy_count_matched_copies_only_LR"] = auc_cv(Xm[:, :1], ym)
    out["copy_count_matched_tuple_LR"] = auc_cv(Xm, ym)
    out["copy_count_matched_tuple_GBM"] = auc_gbm(Xm, ym)
    out["copy_count_matched_n"] = int(len(sel))
    # exclusivity rule (no contaminants at all): P1 impossible; pool is pure bound type
    n_c_zero = 0
    json.dump(out, open("results/count_race.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
