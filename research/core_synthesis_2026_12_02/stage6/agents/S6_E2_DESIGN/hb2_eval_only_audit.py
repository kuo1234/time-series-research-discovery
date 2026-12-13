"""描述性 token 層級純量審計（只用 stage 1 的 eval 紀錄，無 GPU）。
擬合：idtest 的 300 個池（訓練參數族）；評估：heldout（留出參數族）；同分布：依配對分組的 5 折交叉驗證。
這不是 gate 2（gate 2 需要 300 對的 fit 分割）；它超出「gate 1 失敗就停止」的範圍，只用來描述 token 層級的純量洩漏，n 很小。
用法：python hb2_eval_only_audit.py <pickle ...>  -> $HB2_OUT/eval_only_audit.json
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

import hb2_audit as A

GROUPS = ["dt", "dprof", "copies_x30", "colrr", "prereg", "pool_px", "sdiff_px", "tscal", "ext"]


def run(pools, space):
    A.ensure_feats(pools, space)
    tr = [p for p in pools if p["part"] == "idtest"]
    ho = [p for p in pools if p["part"] == "heldout"]
    out = {}
    for g in GROUPS:
        for mname in ("lr", "gbm"):
            mk = A.logreg if mname == "lr" else A.gbm
            X, y, pid = A.design(tr, g, space), A.labels(tr), np.array([p["idx"] for p in tr])
            oof = np.zeros(len(tr))
            for a, b in GroupKFold(5).split(X, y, pid):
                oof[b] = mk().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
            id_ = A.auc_ci(y, oof, pid, n_boot=200)
            m = mk().fit(X, y)
            ho_ = A.auc_ci(A.labels(ho), m.predict_proba(A.design(ho, g, space))[:, 1], np.array([p["idx"] for p in ho]), n_boot=200)
            out[f"{g}|{mname}"] = {"cv_id": [round(v, 3) for v in id_], "ho": [round(v, 3) for v in ho_]}
    return out


if __name__ == "__main__":
    res = {}
    for path in sys.argv[1:]:
        pools = pickle.load(open(path, "rb"))
        name = Path(path).stem
        res[name] = {sp: run(pools, sp) for sp in pools[0]["spaces"]}
        for sp, r in res[name].items():
            print(name, sp, " ".join(f"{k}={v['cv_id'][0]:.2f}/{v['ho'][0]:.2f}" for k, v in r.items() if k.split("|")[0] in ("prereg", "ext", "pool_px", "tscal")), flush=True)
    json.dump(res, open(Path(os.environ.get("HB2_OUT", ".")) / "eval_only_audit.json", "w"), indent=1)
