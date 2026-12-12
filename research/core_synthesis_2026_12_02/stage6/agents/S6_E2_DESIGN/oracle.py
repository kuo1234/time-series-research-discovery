"""Oracle 上界：已知型態軸方向時，殘差在該方向的投影能否分開 N 與 A（代理 token 空間）。
這不是可部署的讀出；只回答「訊號在代理空間是否存在」，用來解讀向量探針偏弱是訊號缺席還是探針太弱。"""
from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

import hb_sim as H

SCR = Path(os.environ["E2_SCRATCH"])


def type_delta(pr):
    """unit vector (mean over the 8 target patches) of E(P + type shift) - E(P) in raw-embedding space, using the pair's own geometry"""
    fam, d0, ft = pr["fam"], pr["d0"], pr["f_type"]
    var_t = H.GEN[pr["gen"]][1][pr["swap"]]
    tau = d0 * np.sqrt(ft / 2)
    mu = H.inv_cal(fam, var_t, pr["tsign"], tau)
    base = dict(pr["P"]); base["col"] = pr["P"]["col"]
    seed = pr["q_seed"]
    P0 = H.ink_patches(H.render_x(H.make_x(base, seed))[0])
    P1 = H.ink_patches(H.render_x(H.make_x(H.apply_variant(base, var_t, pr["tsign"], mu), seed))[0])
    E = H.Embedder("raw")(np.stack([P0, P1]))
    tg = H.target_idx(P0, H.template_patches())
    dv = (E[1][tg] - E[0][tg]).mean(0)
    return dv / (np.linalg.norm(dv) + 1e-12)


def main(tag, f_type, gen, seed=20261210, d0=0.04):
    H.CAL = pickle.load(open(SCR / "cal.pkl", "rb"))
    recs = pickle.load(open(SCR / f"ds_{tag}.pkl", "rb"))
    out = {"idtest": [], "heldout": []}
    for part in ("idtest", "heldout"):
        sc, y = [], []
        for r in recs:
            if r.get("part") != part:
                continue
            idx, fam = r["idx"], r["fam"]
            pr = H.draw_pair(idx, fam, f_type, seed, 0, d0, 1.0, gen)
            dv = type_delta(pr)
            e = np.asarray(r["raw"]["res"], float)
            sc.append(abs(e @ dv) / (np.linalg.norm(e) + 1e-12)); y.append(r["label"])
        out[part] = float(roc_auc_score(y, sc))
    return out


if __name__ == "__main__":
    res = {}
    for tag, f, gen in [("template10_f0.75_iso_v2", 0.75, "template10"), ("template10_f0.75_naive_v2", 0.75, "template10"),
                        ("template10_f1.0_iso_v2", 1.0, "template10"), ("template10_f0.5_iso_v2", 0.5, "template10")]:
        res[tag] = main(tag, f, gen)
        print(tag, res[tag], flush=True)
    json.dump(res, open(H.HERE / "results/oracle_axis.json", "w"), indent=1)
