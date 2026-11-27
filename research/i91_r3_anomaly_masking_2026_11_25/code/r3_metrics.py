"""Issue #91 R3 metrics + pre-stated decisions (PROTOCOL.md sections 4-6).
Usage: python r3_metrics.py <1|2> <run_root>   (run_root contains stage1/ [and stage2/])"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r3_common as rc  # noqa: E402

STAGE = int(sys.argv[1])
ROOT = Path(sys.argv[2]).resolve()
B, BOOT_SEED = 2000, 202611260999
SELF_ARMS = ("M0", "OEWK")
ARMS = ("M0", "OEWK", "REF")


def neg_mask(span_w, ts):
    m = np.ones(rc.T, bool)
    m[max(0, span_w[0] - 16):span_w[1] + 16] = False
    m[max(0, ts - 2 - 16):ts + 2 + 16] = False
    return m


def er(vec, span, neg):
    mx = vec[max(0, span[0] - 8):span[1] + 8].max()
    v = vec[neg]
    return float((v < mx).mean() + 0.5 * (v == mx).mean())


def ap(vec, span, neg):
    pos = vec[span[0]:span[1]]
    s = np.concatenate([pos, vec[neg]])
    y = np.concatenate([np.ones(len(pos)), np.zeros(int(neg.sum()))])
    o = np.argsort(-s, kind="mergesort")
    y = y[o]
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / y.sum())


def boot(x, level=0.95, seed=BOOT_SEED):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    idx = r.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(m, a)), float(np.quantile(m, 1 - a))


def bases():
    return [(g, s) for g in rc.GENERATORS for s in rc.BASE_SEEDS]


def load(stage_dir, g, s):
    return np.load(stage_dir / "scores" / f"{g}_{s}.npz"), json.loads((stage_dir / "meta" / f"{g}_{s}.json").read_text())


def stage1():
    sd = ROOT / "stage1"
    rows = []
    for g, s in bases():
        S, meta = load(sd, g, s)
        for wt in rc.WTYPES:
            span = rc.weak_span(wt, meta["t_w"])
            for d in rc.DISTS:
                ts = meta["t_s"][d]
                neg = neg_mask(span, ts)
                for r in rc.RATIOS:
                    for arm in ARMS:
                        row = {"gen": g, "seed": s, "wtype": wt, "r": r, "d": d, "arm": arm,
                               "kappa": meta["kappa"][f"{wt}_r{r}_{d}"]}
                        for c, key in (("W", f"W_{wt}"), ("WS", f"WS_{wt}_r{r}_{d}"), ("FULLFIX", f"FULLFIX_{wt}_r{r}_{d}"),
                                       ("DTFIX", f"DTFIX_{wt}_r{r}_{d}")):
                            k = f"{key}#{arm}"
                            if k in S.files:
                                row[f"ER_{c}"] = er(S[k], span, neg)
                                row[f"AP_{c}"] = ap(S[k], span, neg)
                        rows.append(row)
    cells = []
    for arm in ARMS:
        for wt in rc.WTYPES:
            for d in rc.DISTS:
                for r in rc.RATIOS:
                    R = [x for x in rows if x["arm"] == arm and x["wtype"] == wt and x["d"] == d and x["r"] == r]
                    dl = [x["ER_WS"] - x["ER_W"] for x in R]
                    rec = [x["ER_FULLFIX"] - x["ER_WS"] for x in R]
                    c = {"arm": arm, "wtype": wt, "d": d, "r": r, "n": len(R),
                         "ER_W": float(np.mean([x["ER_W"] for x in R])), "ER_WS": float(np.mean([x["ER_WS"] for x in R])),
                         "ER_FULLFIX": float(np.mean([x["ER_FULLFIX"] for x in R])),
                         "AP_W": float(np.mean([x["AP_W"] for x in R])), "AP_WS": float(np.mean([x["AP_WS"] for x in R])),
                         "AP_FULLFIX": float(np.mean([x["AP_FULLFIX"] for x in R])),
                         "kappa_median": float(np.median([x["kappa"] for x in R]))}
                    c["dER"], c["dER_lo95"], c["dER_hi95"] = boot(dl)
                    _, c["dER_lo9875"], c["dER_hi9875"] = boot(dl, 0.9875)
                    c["rec"], c["rec_lo95"], c["rec_hi95"] = boot(rec)
                    c["dAP"], c["dAP_lo95"], c["dAP_hi95"] = boot([x["AP_WS"] - x["AP_W"] for x in R])
                    if r == 16:
                        c["ER_DTFIX"] = float(np.mean([x["ER_DTFIX"] for x in R]))
                        c["dt_share"], c["dt_lo95"], c["dt_hi95"] = boot([x["ER_DTFIX"] - x["ER_WS"] for x in R])
                    c["floor"] = c["ER_W"] < 0.80
                    cells.append(c)

    def cell(arm, wt, d, r):
        return next(c for c in cells if c["arm"] == arm and c["wtype"] == wt and c["d"] == d and c["r"] == r)

    dec = {"self": [], "ref": []}
    for wt in rc.WTYPES:
        for d in rc.DISTS:
            o16, o1, m16 = cell("OEWK", wt, d, 16), cell("OEWK", wt, d, 1), cell("M0", wt, d, 16)
            ok = (not o16["floor"]) and o16["dER"] <= -0.05 and o16["dER_hi9875"] < 0 and m16["dER"] < 0 and o16["dER"] < o1["dER"]
            attrib = ok and o16["rec_lo95"] > 0 and o16["rec"] >= 0.5 * abs(o16["dER"])
            dec["self"].append({"wtype": wt, "d": d, "floor": o16["floor"], "masking": bool(ok), "norm_attributed": bool(attrib),
                                "OEWK_dER": o16["dER"], "OEWK_hi9875": o16["dER_hi9875"], "M0_dER": m16["dER"],
                                "OEWK_dER_r1": o1["dER"], "OEWK_rec": o16["rec"], "OEWK_rec_lo95": o16["rec_lo95"]})
            f16, f1 = cell("REF", wt, d, 16), cell("REF", wt, d, 1)
            okr = (not f16["floor"]) and f16["dER"] <= -0.05 and f16["dER_hi9875"] < 0 and f16["dER"] < f1["dER"]
            dec["ref"].append({"wtype": wt, "d": d, "floor": f16["floor"], "masking": bool(okr), "REF_dER": f16["dER"],
                               "REF_hi9875": f16["dER_hi9875"], "REF_dER_r1": f1["dER"]})
    self_present = any(x["masking"] for x in dec["self"])
    labels = {"self": "MASKING_PRESENT_SELF" if self_present else "MASKING_NOT_SHOWN_SELF",
              "ref": "MASKING_PRESENT_REF" if any(x["masking"] for x in dec["ref"]) else "MASKING_NOT_SHOWN_REF",
              "attribution": {f"{x['wtype']}_{x['d']}": ("NORM_ATTRIBUTED" if x["norm_attributed"] else "NOT_NORM_ATTRIBUTED")
                              for x in dec["self"] if x["masking"]},
              "decision_cells": dec}
    labels["stage2_trigger"] = bool(self_present and any(x["norm_attributed"] for x in dec["self"]))
    write(sd, "per_base_stage1.csv", rows)
    write(sd, "cells_stage1.csv", cells)
    (sd / "labels_stage1.json").write_text(json.dumps(labels, indent=1))
    print(json.dumps({k: v for k, v in labels.items() if k != "decision_cells"}, indent=1))
    for x in dec["self"]:
        print("SELF", x)
    for x in dec["ref"]:
        print("REF ", x)


def own(S1, S2, key, arm):
    """Amendment A1: prefer the same-platform OWN reference rendered in the Stage 2 run."""
    k2 = f"{key}|OWN#{arm}"
    return S2[k2] if k2 in S2.files else S1[f"{key}#{arm}"]


def stage2():
    s1, s2 = ROOT / "stage1", ROOT / "stage2"
    lab1 = json.loads((s1 / "labels_stage1.json").read_text())
    present = {(x["wtype"], x["d"]) for x in lab1["decision_cells"]["self"] if x["masking"]}
    rows = []
    for g, s in bases():
        S1, meta = load(s1, g, s)
        S2, _ = load(s2, g, s)
        tsf = meta["t_s"]["FAR"]
        for D in ("D1", "D2"):
            for arm in ARMS:
                for wt in rc.WTYPES:
                    span = rc.weak_span(wt, meta["t_w"])
                    for d in rc.DISTS:
                        neg = neg_mask(span, meta["t_s"][d])
                        for r in rc.RATIOS:
                            ws_own, ws_d = own(S1, S2, f"WS_{wt}_r{r}_{d}", arm), S2[f"WS_{wt}_r{r}_{d}|{D}#{arm}"]
                            w_own = own(S1, S2, f"W_{wt}", arm)
                            rows.append({"gen": g, "seed": s, "D": D, "arm": arm, "wtype": wt, "d": d, "r": r,
                                         "ER_W_OWN": er(w_own, span, neg), "ER_W_D": er(S2[f"W_{wt}|{D}#{arm}"], span, neg),
                                         "ER_WS_OWN": er(ws_own, span, neg), "ER_WS_D": er(ws_d, span, neg),
                                         "AP_WS_OWN": ap(ws_own, span, neg), "AP_WS_D": ap(ws_d, span, neg),
                                         "AP_W_OWN": ap(w_own, span, neg), "AP_W_D": ap(S2[f"W_{wt}|{D}#{arm}"], span, neg)})
                # strong-event guard (S-only, FAR position; weak band excluded for comparability)
                sspan = (tsf - 2, tsf + 2)
                negs = np.ones(rc.T, bool)
                negs[max(0, sspan[0] - 16):sspan[1] + 16] = False
                negs[meta["t_w"] - 8 - 16:meta["t_w"] + 8 + 16] = False
                for r in rc.RATIOS:
                    rows.append({"gen": g, "seed": s, "D": D, "arm": arm, "wtype": "STRONG", "d": "FAR", "r": r,
                                 "ERs_S_OWN": er(S2[f"S_r{r}|OWN#{arm}"], sspan, negs), "ERs_S_D": er(S2[f"S_r{r}|{D}#{arm}"], sspan, negs),
                                 "APs_S_OWN": ap(S2[f"S_r{r}|OWN#{arm}"], sspan, negs), "APs_S_D": ap(S2[f"S_r{r}|{D}#{arm}"], sspan, negs)})
    cells, dec = [], []
    c1 = {(c["arm"], c["wtype"], c["d"], int(c["r"])): c for c in csv.DictReader(open(s1 / "cells_stage1.csv"))}
    for D in ("D1", "D2"):
        for arm in ARMS:
            sg = [x for x in rows if x["D"] == D and x["arm"] == arm and x["wtype"] == "STRONG" and x["r"] in (4, 16)]
            per = {}
            for x in sg:
                per.setdefault((x["gen"], x["seed"]), []).append(x["ERs_S_D"] - x["ERs_S_OWN"])
            gc = boot([np.mean(v) for v in per.values()])
            for wt in rc.WTYPES:
                for d in rc.DISTS:
                    for r in rc.RATIOS:
                        R = [x for x in rows if x["D"] == D and x["arm"] == arm and x["wtype"] == wt and x["d"] == d and x["r"] == r]
                        c = {"D": D, "arm": arm, "wtype": wt, "d": d, "r": r,
                             "ER_WS_OWN": float(np.mean([x["ER_WS_OWN"] for x in R])), "ER_WS_D": float(np.mean([x["ER_WS_D"] for x in R])),
                             "ER_W_OWN": float(np.mean([x["ER_W_OWN"] for x in R])), "ER_W_D": float(np.mean([x["ER_W_D"] for x in R])),
                             "AP_WS_OWN": float(np.mean([x["AP_WS_OWN"] for x in R])), "AP_WS_D": float(np.mean([x["AP_WS_D"] for x in R])),
                             "AP_W_OWN": float(np.mean([x["AP_W_OWN"] for x in R])), "AP_W_D": float(np.mean([x["AP_W_D"] for x in R]))}
                        c["a_rec"], c["a_lo95"], c["a_hi95"] = boot([x["ER_WS_D"] - x["ER_WS_OWN"] for x in R])
                        c["b_guard"], c["b_lo95"], c["b_hi95"] = boot([x["ER_W_D"] - x["ER_W_OWN"] for x in R])
                        c["c_strong"], c["c_lo95"], c["c_hi95"] = gc
                        cells.append(c)
                        if r == 16 and arm in SELF_ARMS and (wt, d) in present:
                            dS1 = abs(float(c1[(arm, wt, d, 16)]["dER"]))
                            ok = c["a_lo95"] > 0 and c["a_rec"] >= 0.5 * dS1 and c["b_guard"] >= -0.02 and c["b_lo95"] >= -0.05 and c["c_strong"] >= -0.02
                            dec.append({"D": D, "arm": arm, "wtype": wt, "d": d, "stage1_abs_dER": dS1, "a_rec": c["a_rec"], "a_lo95": c["a_lo95"],
                                        "b_guard": c["b_guard"], "b_lo95": c["b_lo95"], "c_strong": c["c_strong"],
                                        "label": "D_SCOPED_FIX" if ok else "D_NOT_SUFFICIENT"})
    write(s2, "per_base_stage2.csv", rows)
    write(s2, "cells_stage2.csv", cells)
    (s2 / "labels_stage2.json").write_text(json.dumps({"decisions": dec}, indent=1))
    for x in dec:
        print(x)


def write(d, name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(d / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    stage1() if STAGE == 1 else stage2()
    print("metrics_sha256", hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
