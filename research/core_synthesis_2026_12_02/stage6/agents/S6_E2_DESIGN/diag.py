"""診斷：哪一組特徵撐起梯度提升樹的 AUC，以及配對後的邊際 KS。"""
import pickle, sys, json, numpy as np
import audit as A
import run_final as F
name = sys.argv[1]
recs = pickle.load(open(sys.argv[2], "rb"))
print(name, "pools", len(recs))
for g in ["dt", "dprof", "copies_x30", "colrr", "prereg", "pool", "gram", "subres", "subres6"]:
    r1 = A.fit_eval(recs, g, "raw", "lr"); r2 = A.fit_eval(recs, g, "raw", "gbm")
    print(f"  {g:12s} LR id/ho {r1['idtest'][0]:.3f}/{r1['heldout'][0]:.3f}   GBM id/ho {r2['idtest'][0]:.3f}/{r2['heldout'][0]:.3f}")
for k, v in F.stats_match(recs).items():
    print(f"  match {k:18s} {v['mean0']:.4f} {v['mean1']:.4f} ks={v['ks']:.2f}")
md = [r["match_dist"] for r in recs if r["label"] == 1]
print("  match_dist mean", np.mean(md), "frac<0.1", np.mean(np.array(md) < 0.1))
