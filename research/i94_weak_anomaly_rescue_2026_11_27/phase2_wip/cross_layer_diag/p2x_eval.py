"""p2x_eval.py -- generic evaluation harness for score stores (cross-layer track, #94 phase 2).
Store: S[base_name][method][cond] -> (T,) scores ; M[base_name][cond] -> {"labels","meta"}.
method specs: SPEC[method] = {"calib": method whose N0/N1 are used for calibration (default itself),
                              "pair": method whose W/S conditions are used for the paired W-only / S-only rows (default itself)}
Calibration (legit normal only): pooled_other_bases_normal (N0+N1 of every OTHER base; main) and pure_normal (N1 of the same base; N1 rows use N0).
"""
from __future__ import annotations
import numpy as np, pandas as pd
import i94_eval as ev

FARS = (0.01, 0.02, 0.05)
EMPTY = ev.make_labels(1440, [])


def eval_all(S, M, SPEC=None, conds_filter=None, fars=FARS, with_vus=True, calibs=("pooled_other_bases_normal", "pure_normal")):
    SPEC = SPEC or {}
    bases = sorted(S)
    methods = sorted({m for b in bases for m in S[b]})
    rows = []
    for meth in methods:
        sp = SPEC.get(meth, {})
        cm_, pm_ = sp.get("calib", meth), sp.get("pair", meth)
        n0 = {b: S[b].get(cm_, {}).get("N0") for b in bases}
        n1 = {b: S[b].get(cm_, {}).get("N1") for b in bases}
        for b in bases:
            if meth not in S[b]:
                continue
            oth = [x for o in bases if o != b for x in (n0[o], n1[o]) if x is not None]
            for cond, v in S[b][meth].items():
                if conds_filter and not conds_filter(cond):
                    continue
                lab, meta = M[b][cond]["labels"], M[b][cond]["meta"]
                parts = cond.split("|")
                ctype = parts[0] if parts[0] in ("W", "S", "WS") else (cond if cond in ("N0", "N1") else "BEN")
                pure = n0[b] if cond == "N1" else n1[b]
                variants = []
                if "pooled_other_bases_normal" in calibs and oth:
                    variants.append(("pooled_other_bases_normal", oth))
                if "pure_normal" in calibs and pure is not None:
                    variants.append(("pure_normal", [pure]))
                first = True
                for src, calib in variants:
                    r = ev.evaluate(v, lab, calib, calib_source=src, calib_labels=[EMPTY] * len(calib), far=fars, tol=8, compute_vus=(first and with_vus))
                    if first:
                        vus = r.get("vus_pr_all", np.nan)
                    first = False
                    r["vus_pr_all"] = vus
                    r.update({"base": b, "gen": meta["gen"], "ph": meta["ph"], "method": meth, "cond": cond, "ctype": ctype, "weak": meta.get("weak"),
                              "strong": meta.get("strong"), "pos": meta.get("pos"), "calib": src, "kappa": meta.get("kappa"),
                              **{k: meta.get(k) for k in ("n_views_weak_full", "n_views_both_any", "oewk_ref_strong_share", "m0_strong_share")}})
                    if ctype == "WS":
                        w = S[b].get(pm_, {}).get(f"W|{parts[1]}")
                        sps = [e for e in lab["events"] if e["cls"] == "strong"][0]
                        if w is not None:
                            rw = ev.evaluate(w, M[b][f"W|{parts[1]}"]["labels"], compute_vus=False, mask_spans=[(sps["start"], sps["end"])])
                            r["ap_weak_masked_W_paired"], r["ap_weak_halo_W_paired"], r["ap_weak_local_W_paired"] = rw["ap_weak_masked"], rw["ap_weak_halo"], rw["ap_weak_local"]
                        so = S[b].get(pm_, {}).get(f"S|{parts[2]}|{parts[3]}")
                        wsp = [e for e in lab["events"] if e["cls"] == "weak"][0]
                        if so is not None:
                            rs = ev.evaluate(so, M[b][f"S|{parts[2]}|{parts[3]}"]["labels"], calib, calib_source=src, calib_labels=[EMPTY] * len(calib), far=fars, tol=8,
                                             compute_vus=False, mask_spans=[(wsp["start"], wsp["end"])])
                            r["ap_strong_masked_S_paired"], r["ap_strong_halo_S_paired"], r["ap_strong_local_S_paired"] = rs["ap_strong_masked"], rs["ap_strong_halo"], rs["ap_strong_local"]
                            for f in fars:
                                r[f"recall_strong_S_paired@{f:g}"] = rs[f"recall_strong@{f:g}"]
                    rows.append(r)
    return pd.DataFrame(rows)
