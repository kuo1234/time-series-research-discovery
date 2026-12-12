"""生成資料集並執行審計。用法見 __main__。所有輸出寫入 results/；暫存 pickle 放在 $E2_SCRATCH。"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import audit as A
import hb_sim as H

RES = H.HERE / "results"
RES.mkdir(exist_ok=True)
SCR = Path(os.environ.get("E2_SCRATCH", "/tmp/e2_scratch"))
SCR.mkdir(parents=True, exist_ok=True)
NPROC = min(14, os.cpu_count() or 4)


def get_cal():
    f = SCR / "cal.pkl"
    if f.exists():
        H.CAL = pickle.load(open(f, "rb"))
        return H.CAL
    t0 = time.time()
    with ProcessPoolExecutor(NPROC) as ex:
        H.CAL = H.build_cal(ex)
    pickle.dump(H.CAL, open(f, "wb"))
    print(f"[calibration] {time.time() - t0:.0f}s", flush=True)
    return H.CAL


def build_dataset(lam, n_fit, n_idtest, n_heldout, modes=("raw",), norm="fixed", seed=20261210, mc_shift_anom=0,
                  n_calib=60, tag=None, d0=0.04, rho=1.0, gen="structured", tries=0):  # rho == alpha_adj (isometry calibration)
    f = SCR / f"ds_{tag}.pkl" if tag else None
    if f and f.exists():
        return pickle.load(open(f, "rb"))
    cal = get_cal()
    prs = []
    for i in range(n_fit):
        prs.append((H.draw_pair(i, "train", lam, seed, mc_shift_anom, d0, rho, gen), "fit"))
    for i in range(n_idtest):
        prs.append((H.draw_pair(100000 + i, "train", lam, seed, mc_shift_anom, d0, rho, gen), "idtest"))
    for i in range(n_heldout):
        prs.append((H.draw_pair(200000 + i, "heldout", lam, seed, mc_shift_anom, d0, rho, gen), "heldout"))
    stats = {}
    t0 = time.time()
    if any(m == "frozen" for m in modes):
        calpairs = [H.draw_pair(300000 + i, "train", lam, seed + 1, 0, d0, rho, gen) for i in range(n_calib)]
        with ProcessPoolExecutor(NPROC, initializer=H._init, initargs=({}, cal)) as ex:
            P = list(ex.map(H.work_calib, [(c, norm) for c in calpairs], chunksize=2))
        P_all = np.concatenate(P, 0)
        stats["frozen"] = H.Embedder.fit_stats(P_all)
    with ProcessPoolExecutor(NPROC, initializer=H._init, initargs=(stats, cal)) as ex:
        out = list(ex.map(H.work_pair, [(p, list(modes), norm, tries) for p, _ in prs], chunksize=2))
    recs = []
    for (p, part), pair in zip(prs, out):
        for r in pair:
            r["part"] = part
            recs.append(r)
    print(f"[dataset {tag}] f_type={lam} norm={norm} pools={len(recs)} in {time.time() - t0:.0f}s", flush=True)
    if f:
        pickle.dump(recs, open(f, "wb"))
    return recs


def calibrate_rho(f_type, d0=0.04, n=100, iters=5, gen="structured"):
    """label-free geometric matching of the q-r distance level: tune alpha_adj (centre shift toward the query along nuisance axes)
    until mean x30 of the two pools agree. Fixed calibration pairs (seed 900000 block, n pairs), never held-out pairs."""
    f = SCR / f"alpha_{gen}_{f_type}_{d0}.json"
    if f.exists():
        return json.load(open(f))["rho"]
    rho = 1.0
    hist = []
    for it in range(iters):
        recs = build_dataset(f_type, n, 0, 0, tag=None, d0=d0, rho=rho, seed=900000, gen=gen)
        xN = np.mean([r["raw"]["x30"] for r in recs if r["label"] == 0])
        xA = np.mean([r["raw"]["x30"] for r in recs if r["label"] == 1])
        hist.append((rho, xN, xA))
        print(f"  [{gen} f={f_type}] alpha_adj iter {it}: {rho:.3f} x30 N={xN:.5f} A={xA:.5f}", flush=True)
        rho = float(np.clip(rho * (1 + 1.2 * (xA - xN) / xN), 0.0, 3.0))
    json.dump({"rho": rho, "hist": hist}, open(f, "w"))
    return rho


def quick_table(recs, mode="raw"):
    rows = {}
    for g in ("dt", "dprof", "copies_x30", "colrr", "prereg", "prereg_plus"):
        rows[g + "_LR"] = A.fit_eval(recs, g, mode, "lr")
    rows["prereg_plus_GBM"] = A.fit_eval(recs, "prereg_plus", mode, "gbm")
    rows.update(A.vector_controls(recs, mode))
    return rows


def fmt(d):
    return {k: f"{v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]" for k, v in d.items()}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "sweep"
    if mode == "calib":
        cal = get_cal()
        for fam in cal:
            for k, (mu, d) in cal[fam].items():
                print(fam, k, np.round(d, 3).tolist())
    if mode == "sweep":
        out = {}
        for lam in [0.25, 0.5, 0.75]:
            rho = calibrate_rho(lam)
            recs = build_dataset(lam, 150, 100, 100, tag=f"sweepm_{lam}", rho=rho)
            tab = quick_table(recs)
            out[str(lam)] = {k: fmt(v) for k, v in tab.items()}
            x30N = np.mean([r["raw"]["x30"] for r in recs if r["label"] == 0])
            x30A = np.mean([r["raw"]["x30"] for r in recs if r["label"] == 1])
            out[str(lam)]["_rho"] = rho
            out[str(lam)]["_x30_mean_N_A"] = [float(x30N), float(x30A)]
            print(lam, json.dumps(out[str(lam)], ensure_ascii=False, indent=1), flush=True)
        json.dump(out, open(RES / "sweep_ftype_matched_quick.json", "w"), ensure_ascii=False, indent=1)
