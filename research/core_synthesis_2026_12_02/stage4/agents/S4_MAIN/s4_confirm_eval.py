#!/usr/bin/env python3
"""Main-model confirmation evaluator (runs on the remote host AFTER unsealing).  Implements PREREG_S4.md §3–§4.

Inputs
  --confirm-dir  S4_BENCH confirm output (manifest json + vit4ts/<h>/vit4ts.npz + baselines/<h>.npz)
  --incart-root  ~/core2612/S4_DATA/confirm_incart_v1   (numeric_npz/, unsealed/eligible_records.csv, unsealed/labels/)
  --mcm-unsealed ~/core2612/S4_DATA/confirm_v1/unsealed_mcm
Metrics: harness s4_metrics.evaluate_one (official TSB-AD VUS-PR whole series etc.) — identical to DEV.
Hypotheses: H1 M*-A1, H2 M*-A3, H3 M*-MatrixProfile (INCART, patient unit); H4 M*-A1 (MCM, domain unit); H5 descriptive.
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

M_STAR, A1, A2, A3 = "AP_k3_ovl_PCW_PONLY", "AP_k3_ovl_PONLY", "AP_k3_ovl", "FIXED"
SEED, NBOOT = 202712070001, 10000


def h24(sid: str) -> str:
    return hashlib.sha256(sid.encode()).hexdigest()[:24]


def load_npz(p: Path) -> dict:
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def method_scores(confirm_dir: Path, sid: str, T: int) -> dict:
    out = {}
    vp = confirm_dir / "vit4ts" / h24(sid) / "vit4ts.npz"
    if vp.exists():
        for k, v in load_npz(vp).items():
            if k.startswith("score_") and np.asarray(v).reshape(-1).shape[0] == T:
                out[k[len("score_"):]] = np.asarray(v, float).reshape(-1)
    bp = confirm_dir / "baselines" / f"{h24(sid)}.npz"
    if bp.exists():
        for k, v in load_npz(bp).items():
            a = np.asarray(v)
            if a.dtype.kind == "f" and a.reshape(-1).shape[0] == T:
                out[k.replace("score_", "")] = a.astype(float).reshape(-1)
    return out


def boot(df: pd.DataFrame, unit: str, a: str, b: str) -> dict:
    d = df[[unit, a, b]].dropna()
    g = d.groupby(unit)[[a, b]].mean()
    diff = (g[a] - g[b]).to_numpy()
    if len(diff) == 0:
        return {"a": a, "b": b, "n_units": 0}
    rng = np.random.default_rng(SEED)
    bs = np.array([rng.choice(diff, len(diff)).mean() for _ in range(NBOOT)])
    return {"a": a, "b": b, "n_series": int(len(d)), "n_units": int(len(diff)), "mean_a": float(g[a].mean()),
            "mean_b": float(g[b].mean()), "diff": float(diff.mean()), "ci_lo": float(np.percentile(bs, 2.5)),
            "ci_hi": float(np.percentile(bs, 97.5)), "pos": int((diff > 0).sum()), "neg": int((diff < 0).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--incart-root", type=Path, default=Path.home() / "core2612/S4_DATA/confirm_incart_v1")
    ap.add_argument("--mcm-unsealed", type=Path, default=Path.home() / "core2612/S4_DATA/confirm_v1/unsealed_mcm")
    ap.add_argument("--harness", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.harness))
    import s4_metrics
    man = json.loads(a.manifest.read_text())
    series = man["series"]
    elig = pd.read_csv(a.incart_root / "unsealed/eligible_records.csv")
    ok_inc = set(elig.loc[elig.eligible.astype(bool), "record_id"].astype(str))
    rows, meta = [], []
    for s in series:
        sid, ds = s["series_id"], s.get("dataset", "")
        if "INCART" in sid or "INCART" in ds:
            rid = sid.split("::")[-1].replace(".npz", "")
            if rid not in ok_inc:
                meta.append({"series_id": sid, "status": "excluded_sealed_eligibility"})
                continue
            x = load_npz(a.incart_root / "numeric_npz" / f"{rid}.npz")["x"].astype(float)
            lab = load_npz(a.incart_root / "unsealed/labels" / f"{rid}.npz")["label"].astype(int)
            unit, dset, fam, tr = s["group_id"], "INCART", "INCART", int(s.get("train_end", 15420))
        else:
            key = sid.split("::")[-1]
            lp = a.mcm_unsealed / "labels" / f"{key}.npz"
            if not lp.exists():
                meta.append({"series_id": sid, "status": "mcm_label_missing"})
                continue
            z = load_npz(lp)
            lab = z["label"].astype(int)
            vp = Path(s["values_path"]) if "values_path" in s else None
            x = np.load(vp).astype(float) if vp is not None and vp.suffix == ".npy" else load_npz(vp)["x"].astype(float)
            unit, dset, fam, tr = s["group_id"], "MCM", "MCM", int(s.get("train_end", 0) or 0)
        if lab.sum() == 0:
            meta.append({"series_id": sid, "status": "no_positive_label"})
            continue
        sc = method_scores(a.confirm_dir, sid, len(lab))
        r = SimpleNamespace(id=sid, dataset=dset, family=fam, train_end=tr)
        for row in s4_metrics.evaluate_one(r, lab, x, sc):
            row["unit"] = unit
            rows.append(row)
        meta.append({"series_id": sid, "status": "evaluated", "unit": unit, "n_methods": len(sc), "pos_frac": float(lab.mean())})
    a.out.mkdir(parents=True, exist_ok=True)
    long = pd.DataFrame(rows)
    long.to_csv(a.out / "confirm_per_series_metrics.csv.gz", index=False)
    pd.DataFrame(meta).to_csv(a.out / "confirm_series_status.csv", index=False)
    res = []
    for metric, scope in (("VUS-PR", "whole_series"), ("AUC-PR", "whole_series"), ("VUS-PR", "test_only"), ("AUC-PR", "test_only"),
                          ("op_event_recall_tol8", "test_operating_point"), ("op_point_far", "test_operating_point"),
                          ("op_false_episodes_per_1000", "test_operating_point")):
        sub = long[(long.metric == metric) & (long.scope == scope)]
        w = sub.pivot_table(index=["id", "dataset", "unit"], columns="method", values="value").reset_index()
        for dset in ("INCART", "MCM"):
            dd = w[w.dataset == dset]
            if dd.empty:
                continue
            comps = [(M_STAR, A1), (M_STAR, A3), (M_STAR, "MatrixProfile"), (M_STAR, A2)]
            comps += [(M_STAR, b) for b in dd.columns if b not in ("id", "dataset", "unit", M_STAR) and (M_STAR, b) not in comps]
            for x_, y_ in comps:
                if x_ in dd and y_ in dd:
                    rr = boot(dd, "unit", x_, y_)
                    rr.update(dataset=dset, metric=metric, scope=scope)
                    res.append(rr)
    R = pd.DataFrame(res)
    R.to_csv(a.out / "confirm_contrasts.csv", index=False)

    def pick(dset, b, metric="VUS-PR", scope="whole_series"):
        q = R[(R.dataset == dset) & (R.b == b) & (R.metric == metric) & (R.scope == scope)]
        return q.iloc[0].to_dict() if len(q) else {}
    h = {"H1": pick("INCART", A1), "H2": pick("INCART", A3), "H3": pick("INCART", "MatrixProfile"), "H4": pick("MCM", A1)}
    verdict = {}
    for k in ("H1", "H2", "H3"):
        v = h[k]
        verdict[k] = bool(v) and v["diff"] > 0 and v["ci_lo"] > 0
    verdict["H4"] = bool(h["H4"]) and h["H4"]["diff"] >= -0.02
    (a.out / "confirm_hypotheses.json").write_text(json.dumps({"contrasts": h, "verdict": verdict}, indent=2, default=float))
    print(json.dumps({"verdict": verdict, "H": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in h.items()}}, indent=1, default=str))


if __name__ == "__main__":
    main()
