"""診斷：各個像素層級純量的單變量 AUC（N vs A；同分布 + 留出合併），以及配對內差異的符號一致性。"""
import pickle, sys, numpy as np
from sklearn.metrics import roc_auc_score
pools = pickle.load(open(sys.argv[1], "rb"))
keys = ["q_ink","q_tv","q_max","q_cent","p_tv_mean","p_tv_std","p_ink_mean","p_ink_std","p_spread","d_ink","d_tv","lo","hi"]
y = np.array([p["label"] for p in pools])
for k in keys:
    v = np.array([p["scal"][k] for p in pools])
    a = roc_auc_score(y, v)
    # 配對內：A - N 的差，符號一致比例
    d = {}
    for p in pools: d.setdefault((p["part"], p["idx"]), {})[p["label"]] = p["scal"][k]
    diff = np.array([v_[1] - v_[0] for v_ in d.values()])
    print(f"{k:11s} AUC={a:.3f}  paired P(A>N)={np.mean(diff>0):.3f}  mean diff={diff.mean():+.4g} (sd {diff.std():.3g})")
