"""oracle 的敏感度變體（只讀已存的 token 紀錄，CPU）。gate 1 的預先指定統計量是 primary（投影比例）；
這裡的 tstat 只是事後的敏感度分析，不用於 gate 判定：
  tstat = median_i |mean_j <e_ij, dhat_i>| / (sd_j <e_ij, dhat_i> / sqrt(n))   （把池內自身的變異當作雜訊）
用法：python hb2_oracle_variants.py <pickle ...> -> 印出與寫入 results/oracle_variants.json
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import hb2_audit as A

SEED = 20261211


def tstat(rec):
    Eq = rec["Eq_t"].astype(np.float32); R = rec["Rsel_t"].astype(np.float32); dh = rec["dhat_t"].astype(np.float32)
    nc = np.where(~np.asarray(rec["copy"], bool))[0]
    ts = []
    for i in range(len(Eq)):
        p = (Eq[i][None] - R[i, nc]) @ dh[i]
        ts.append(abs(p.mean()) / (p.std(ddof=1) / np.sqrt(len(p)) + 1e-9))
    return float(np.median(ts))


def auc_part(pools, space, fn):
    out = {}
    for nm, part in (("id", "idtest"), ("ho", "heldout")):
        ps = [p for p in pools if p["part"] == part]
        sc = np.array([fn(p["spaces"][space]) for p in ps]); y = np.array([p["label"] for p in ps]); pid = np.array([p["idx"] for p in ps])
        out[nm] = A.auc_ci(y, sc, pid, n_boot=200)
    return out


if __name__ == "__main__":
    res = {}
    for path in sys.argv[1:]:
        pools = pickle.load(open(path, "rb"))
        name = Path(path).stem
        res[name] = {}
        for sp in pools[0]["spaces"]:
            r = auc_part(pools, sp, tstat)
            res[name][sp] = {"tstat": {k: [round(x, 3) for x in v] for k, v in r.items()}}
            print(name, sp, "tstat id/ho", round(r["id"][0], 3), round(r["ho"][0], 3), flush=True)
    out = Path(os.environ.get("HB2_OUT", ".")) / "oracle_variants.json"
    json.dump(res, open(out, "w"), indent=1)
