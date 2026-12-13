#!/usr/bin/env python3
"""Main-model confirmation evaluator (remote, AFTER unsealing).  Implements PREREG_S4.md §3–§4 and PREREG_S4_A1.md.

Scores : S4_BENCH confirm run (manifest `confirm_run_manifest_merged.json`; per-series vit4ts.npz path in the manifest;
         CPU baselines in <confirm>/baselines/<sha256(series_id)[:24]>.npz).
Labels : INCART  ~/core2612/S4_DATA/confirm_incart_v1/unsealed/{eligible_records.csv, labels/<record>.npz}
         MCM     ~/core2612/S4_DATA/confirm_v1/unsealed_mcm/{mcm_domain_map.csv, labels/<sha16>.npz}
Metrics: harness s4_metrics.evaluate_one (official TSB-AD VUS-PR etc.; identical to DEV).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

H = Path.home()
M_STAR, A1, A2, A3 = "AP_k3_ovl_PCW_PONLY", "AP_k3_ovl_PONLY", "AP_k3_ovl", "FIXED"
G6 = "AP_x30_ovl_PCW_PONLY"
SEED, NBOOT = 202712070001, 10000


def npz(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def scores_for(s, confirm_dir, T):
    out = {}
    vp = Path(s["vit4ts"]["path"])
    for k, v in npz(vp).items():
        if k.startswith("score_") and np.asarray(v).size == T:
            out[k[6:]] = np.asarray(v, float).reshape(-1)
    bp = confirm_dir / "baselines" / f"{hashlib.sha256(s['series_id'].encode()).hexdigest()[:24]}.npz"
    if bp.exists():
        for k, v in npz(bp).items():
            if k.startswith("score_") and np.asarray(v).size == T:
                out[k[6:]] = np.asarray(v, float).reshape(-1)
    return out


def boot(df, a, b):
    d = df[["unit", a, b]].dropna()
    g = d.groupby("unit")[[a, b]].mean()
    diff = (g[a] - g[b]).to_numpy()
    if len(diff) == 0:
        return {"a": a, "b": b, "n_units": 0}
    rng = np.random.default_rng(SEED)
    bs = np.array([rng.choice(diff, len(diff)).mean() for _ in range(NBOOT)])
    return {"a": a, "b": b, "n_series": int(len(d)), "n_units": int(len(diff)), "mean_a": float(g[a].mean()), "mean_b": float(g[b].mean()),
            "diff": float(diff.mean()), "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)),
            "pos": int((diff > 0).sum()), "neg": int((diff < 0).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-dir", type=Path, default=H / "core2612/S4_BENCH/out/confirm_prereg_plus_rarity_v1")
    ap.add_argument("--harness", type=Path, default=H / "core2612/S4_BENCH/code/harness")
    ap.add_argument("--out", type=Path, default=H / "core2612/S4_MAIN/confirm_eval_v1")
    a = ap.parse_args()
    sys.path.insert(0, str(a.harness))
    import s4_metrics
    man = json.loads((a.confirm_dir / "confirm_run_manifest_merged.json").read_text())
    inc = H / "core2612/S4_DATA/confirm_incart_v1"
    elig = pd.read_csv(inc / "unsealed/eligible_records.csv", dtype=str)
    ok_inc = set(elig.loc[elig.eligible.str.lower() == "true", "record_id"])
    mcm_root = H / "core2612/S4_DATA/confirm_v1"
    mmap = pd.read_csv(mcm_root / "unsealed_mcm/mcm_domain_map.csv", dtype=str).set_index("series_id")
    rows, status = [], []
    for s in man["series"]:
        sid = s["series_id"]
        if s.get("status") != "ok":
            status.append({"series_id": sid, "status": "not_scored"})
            continue
        if s["family"] == "INCART":
            rid = s["metadata"]["record_id"]
            if rid not in ok_inc:
                status.append({"series_id": sid, "status": "excluded_sealed_eligibility"})
                continue
            x = npz(inc / "numeric_npz" / f"{rid}.npz")["x"].astype(float)
            lab = npz(inc / "unsealed/labels" / f"{rid}.npz")["label"].astype(int)
            unit, dset, tr = s["group_id"], "INCART", int(s["train_end"])
        else:
            key = sid.removeprefix("CONFIRM::")
            if key not in mmap.index:
                status.append({"series_id": sid, "status": "mcm_label_missing"})
                continue
            lab = npz(mcm_root / "unsealed_mcm" / mmap.loc[key, "label_npz"])["label"].astype(int)
            x = pd.read_csv(s["input_path"], sep="\t")["Value"].to_numpy(float)
            unit, dset, tr = s["group_id"], "MCM", 0
        if len(lab) != len(x):
            status.append({"series_id": sid, "status": f"length_mismatch {len(lab)} vs {len(x)}"})
            continue
        if lab.sum() == 0:
            status.append({"series_id": sid, "status": "no_positive_label"})
            continue
        sc = scores_for(s, a.confirm_dir, len(lab))
        r = SimpleNamespace(id=sid, dataset=dset, family=dset, train_end=tr)
        for row in s4_metrics.evaluate_one(r, lab, x, sc):
            row["unit"] = unit
            rows.append(row)
        status.append({"series_id": sid, "status": "evaluated", "dataset": dset, "unit": unit, "n_methods": len(sc),
                       "pos_frac": float(lab.mean()), "n_events": int(np.sum(np.diff(np.r_[0, lab, 0]) == 1))})
        print(sid, "ok", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    long = pd.DataFrame(rows)
    long.to_csv(a.out / "confirm_per_series_metrics.csv.gz", index=False)
    st = pd.DataFrame(status)
    st.to_csv(a.out / "confirm_series_status.csv", index=False)
    res = []
    for metric, scope in (("VUS-PR", "whole_series"), ("AUC-PR", "whole_series"), ("VUS-PR", "test_only"), ("AUC-PR", "test_only"),
                          ("op_event_recall_tol8", "test_operating_point"), ("op_point_far", "test_operating_point"),
                          ("op_false_episodes_per_1000", "test_operating_point")):
        sub = long[(long.metric == metric) & (long.scope == scope)].copy()
        sub["value"] = pd.to_numeric(sub["value"], errors="coerce")
        w = sub.pivot_table(index=["id", "dataset", "unit"], columns="method", values="value").reset_index()
        for dset in ("INCART", "MCM"):
            dd = w[w.dataset == dset]
            if dd.empty:
                continue
            for cand in (M_STAR, G6):
                for b in [c for c in dd.columns if c not in ("id", "dataset", "unit", cand)]:
                    rr = boot(dd, cand, b)
                    rr.update(dataset=dset, metric=metric, scope=scope)
                    res.append(rr)
    R = pd.DataFrame(res)
    R.to_csv(a.out / "confirm_contrasts.csv", index=False)

    def pick(dset, ca, b):
        q = R[(R.dataset == dset) & (R.a == ca) & (R.b == b) & (R.metric == "VUS-PR") & (R.scope == "whole_series")]
        return q.iloc[0].to_dict() if len(q) else {}
    hyp = {"H1": pick("INCART", M_STAR, A1), "H2": pick("INCART", M_STAR, A3), "H3": pick("INCART", M_STAR, "MatrixProfile"),
           "H4": pick("MCM", M_STAR, A1), "H6": pick("INCART", G6, A1), "H7": pick("INCART", G6, M_STAR), "H8": pick("MCM", G6, A1)}
    verdict = {}
    for k in ("H1", "H2", "H3", "H6", "H7"):
        v = hyp[k]
        verdict[k] = bool(v) and v.get("diff", -1) > 0 and v.get("ci_lo", -1) > 0
    for k in ("H4", "H8"):
        verdict[k] = bool(hyp[k]) and hyp[k].get("diff", -1) >= -0.02
    summ = {"verdict": verdict, "hypotheses": hyp, "n_status": st.status.value_counts().to_dict()}
    (a.out / "confirm_hypotheses.json").write_text(json.dumps(summ, indent=2, default=float))
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
