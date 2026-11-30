"""Build the per-(base, condition, arm) table used by phases A-C.

Columns: background quantiles on bg8/bg240 masks, matched-mask N0 quantiles, LOBO tau0 and realised FAR (via the
unchanged i94 evaluator), label-free proxies of the raw series, oracle kappa (diagnostic only).

usage: python r6b_rows.py <vendor_dir> <score_dir> <meta_dir> <out.csv.gz> --arms A B ... [--tag SA]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r6b_data as rd  # noqa: E402

QS = (0.5, 0.95, 0.99)
ALPHAS = (0.01, 0.02)
MIN_BG240 = 100


def qstats(v: np.ndarray, pre: str) -> dict:
    if len(v) == 0:
        return {f"{pre}_n": 0, **{f"{pre}_q{int(q * 100)}": np.nan for q in QS}, f"{pre}_iqr": np.nan}
    q = np.quantile(v, QS)
    i = np.quantile(v, [0.25, 0.75])
    return {f"{pre}_n": len(v), **{f"{pre}_q{int(a * 100)}": float(b) for a, b in zip(QS, q)}, f"{pre}_iqr": float(i[1] - i[0])}


def build(fx, ev, store: dict, arms, tag: str) -> pd.DataFrame:
    taus = {(arm, a): rd.lobo_taus(store, arm, a) for arm in arms for a in ALPHAS}
    prox = {}
    rows = []
    for b, D in store.items():
        M = D["meta"]
        for (arm, cond), s in D["scores"].items():
            if arm not in arms:
                continue
            lab = M[cond]["labels"]
            meta = M[cond]["meta"]
            if (b, cond) not in prox:
                prox[(b, cond)] = rd.proxies(rd.raw_series(fx, b, cond))
            m8, m240 = rd.bg_mask(lab, rd.TOL), rd.bg_mask(lab, rd.HALO)
            n0 = D["scores"].get((arm, "N0"))
            r = {"tag": tag, "base": b, "gen": meta["gen"], "arm": arm, "cond": cond, **rd.cond_fields(cond),
                 "kappa": meta.get("kappa", np.nan), **prox[(b, cond)]}
            r.update(qstats(s[m8], "bg8"))
            r.update(qstats(s[m240], "bg240") if m240.sum() >= MIN_BG240 else qstats(np.array([]), "bg240"))
            if n0 is not None:                                   # matched-mask aligned N0 (same point set)
                r.update(qstats(n0[m8], "n0bg8"))
                r.update(qstats(n0[m240], "n0bg240") if m240.sum() >= MIN_BG240 else qstats(np.array([]), "n0bg240"))
            r["mean_all"], r["med_all"] = float(s.mean()), float(np.median(s))
            r["mad_all"] = float(np.median(np.abs(s - np.median(s))))
            for a in ALPHAS:
                t = taus[(arm, a)][b]
                e = ev.evaluate(s, lab, thresholds={a: t}, compute_vus=False)
                tg = f"@{a:g}"
                r[f"tau0{tg}"] = t
                for key in ("far_point", "far_point_halo", "fa_ep_per_1k", "recall_weak", "recall_strong", "cover_weak",
                            "cover_strong", "joint_recall"):
                    r[f"{key}{tg}"] = e.get(f"{key}{tg}", np.nan)
                r[f"oracle_tau{tg}"] = rd.series_tau(s[m8], a)
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vendor")
    ap.add_argument("score_dir")
    ap.add_argument("meta_dir")
    ap.add_argument("out")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--tag", default="SA")
    a = ap.parse_args()
    fx, ev = rd.import_vendor(a.vendor)
    store = rd.load_store(a.score_dir, a.meta_dir, arms=set(a.arms))
    df = build(fx, ev, store, a.arms, a.tag)
    df.to_csv(a.out, index=False, compression="gzip")
    print(a.out, df.shape)


if __name__ == "__main__":
    main()
