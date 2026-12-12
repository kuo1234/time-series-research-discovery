"""最終實驗驅動：每個條件輸出 AUC 表（JSON + CSV）。用法：python3 run_final.py [main|pcw|norm|copies|all]"""
from __future__ import annotations

import csv
import json
import sys

import numpy as np

import audit as A
import hb_sim as H
import run_sim as R

N_FIT, N_ID, N_HO = 300, 150, 150
GROUPS_LR = ["dt", "dprof", "copies_x30", "colrr", "prereg", "qonly", "pool", "sdiff", "norm", "subres", "subres6", "gram", "res2", "prereg_plus"]


def table(recs, mode="raw"):
    out = {}
    for g in GROUPS_LR:
        out[g + "|LR"] = A.fit_eval(recs, g, mode, "lr")
    out["prereg|GBM"] = A.fit_eval(recs, "prereg", mode, "gbm")
    out["prereg_plus|GBM"] = A.fit_eval(recs, "prereg_plus", mode, "gbm")
    out["res2|GBM"] = A.fit_eval(recs, "res2", mode, "gbm")
    out.update(A.vector_controls(recs, mode))
    return out


def stats_match(recs, mode="raw"):
    """KS statistics between label-0 and label-1 for the matched scalars (pair-pooled)."""
    from scipy.stats import ks_2samp
    res = {}
    for nm, fn in [("d1", lambda f: f["dprof"][0]), ("d3", lambda f: f["dprof"][2]), ("d6", lambda f: f["dprof"][5]),
                   ("k3", lambda f: f["k3"]), ("x30", lambda f: f["x30"]), ("ncopy", lambda f: f["ncopy"]),
                   ("mindt", lambda f: f["mindt"])]:
        a = [fn(r[mode]) for r in recs if r["label"] == 0]
        b = [fn(r[mode]) for r in recs if r["label"] == 1]
        res[nm] = dict(mean0=float(np.mean(a)), mean1=float(np.mean(b)), ks=float(ks_2samp(a, b).statistic))
    a = [r["scal"]["p_spread"] for r in recs if r["label"] == 0]
    b = [r["scal"]["p_spread"] for r in recs if r["label"] == 1]
    res["p_spread(ref-ref)"] = dict(mean0=float(np.mean(a)), mean1=float(np.mean(b)), ks=float(ks_2samp(a, b).statistic))
    return res


def run_cond(name, gen, f_type, alpha_mode, modes=("raw",), norm="fixed", mc_shift=0, tag=None, tries=0):
    d0 = 0.04
    if alpha_mode == "naive":
        rho = 0.0
    elif alpha_mode == "iso":
        rho = 1.0
    else:
        rho = R.calibrate_rho(f_type, d0, gen=gen)
    recs = R.build_dataset(f_type, N_FIT, N_ID, N_HO, modes=modes, norm=norm, mc_shift_anom=mc_shift, tag=tag or name,
                           d0=d0, rho=rho, gen=gen, tries=tries)
    res = {"name": name, "gen": gen, "f_type": f_type, "alpha_mode": alpha_mode, "alpha_adj": rho, "norm": norm,
           "mc_shift": mc_shift, "tries": tries}
    for md in modes:
        res[f"auc_{md}"] = {k: [list(map(float, v[s])) for s in ("idtest", "heldout")] for k, v in table(recs, md).items()}
        res[f"match_{md}"] = stats_match(recs, md)
    if norm == "minmax" or True:
        pairs = {}
        for r in recs:
            pairs.setdefault((r["fam"], r["idx"]), {})[r["label"]] = r["q_hash"]
        res["query_pixels_identical_across_pair"] = float(np.mean([v[0] == v[1] for v in pairs.values()]))
    json.dump(res, open(R.RES / f"cond_{name}.json", "w"), ensure_ascii=False, indent=1)
    return res


def brief(res, mode="raw"):
    t = res[f"auc_{mode}"]
    ks = ["prereg|LR", "prereg_plus|LR", "prereg|GBM", "prereg_plus|GBM", "sdiff|LR", "pool|LR", "V2_nuisance_subspace_energy",
          "V1_learned_residual_axis_GBM", "V6_residual_alignment_LR", "V6b_prereg_plus_alignment_LR", "subres|LR", "gram|LR", "res2|LR", "res2|GBM"]
    return {k: f"{t[k][0][0]:.3f}/{t[k][1][0]:.3f}" for k in ks if k in t}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "main"
    allres = []
    if which in ("main", "all"):
        for gen in ("structured", "template"):
            for f in (0.25, 0.5, 0.75):
                for am in ("naive", "iso", "cal"):
                    nm = f"{gen}_f{f}_{am}"
                    res = run_cond(nm, gen, f, am)
                    allres.append(res)
                    print(nm, res["alpha_adj"], json.dumps(brief(res)), flush=True)
    if which in ("pcw", "all"):
        res = run_cond("template10_f0.75_iso_pcw", "template10", 0.75, "iso", modes=("raw", "frozen", "persample"))
        for md in ("raw", "frozen", "persample"):
            print("pcw", md, json.dumps(brief(res, md)), flush=True)
    if which in ("matched", "all"):
        for gen in ("structured", "template"):
            for f in (0.5, 0.75):
                res = run_cond(f"{gen}_f{f}_iso_matched", gen, f, "iso", tries=8)
                print(res["name"], json.dumps(brief(res)), flush=True)
                t = res["auc_raw"]
                print("   subres|LR", t["subres|LR"], "subres6|LR", t["subres6|LR"], "gram|LR", t["gram|LR"], flush=True)
    if which in ("t10", "all"):
        for ft, ams in ((0.75, (("naive", 0), ("iso", 0), ("iso", 8))), (1.0, (("naive", 0), ("iso", 0), ("iso", 8))),
                        (0.5, (("iso", 0),))):
            for am, tr in ams:
                nm = f"template10_f{ft}_{am}" + ("_matched" if tr else "") + "_v2"
                res = run_cond(nm, "template10", ft, am, tries=tr)
                print(nm, json.dumps(brief(res)), flush=True)
    if which in ("align", "all"):
        for ft, am in ((0.75, "naive"), (0.75, "iso"), (1.0, "iso")):
            nm = f"template10al_f{ft}_{am}"
            res = run_cond(nm, "template10_al", ft, am)
            print(nm, json.dumps(brief(res)), flush=True)
    if which in ("norm", "all"):
        res = run_cond("template_f0.5_cal_minmax", "template", 0.5, "cal", norm="minmax")
        print("minmax", res["query_pixels_identical_across_pair"], json.dumps(brief(res)), flush=True)
    if which in ("copies", "all"):
        for sh in (2, -2):
            res = run_cond(f"template_f0.5_cal_copyshift{sh}", "template", 0.5, "cal", mc_shift=sh)
            print("copyshift", sh, json.dumps(brief(res)), flush=True)
