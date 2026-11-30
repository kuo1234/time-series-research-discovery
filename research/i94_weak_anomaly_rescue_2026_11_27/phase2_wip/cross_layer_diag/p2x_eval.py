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


def eval_all(S, M, SPEC=None, conds_filter=None, fars=FARS, with_vus=True, calibs=("pooled_other_bases_normal", "pure_normal"), methods=None):
    SPEC = SPEC or {}
    bases = sorted(S)
    if methods is None:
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
            oth = [(score, M[o][name]["labels"]) for o in bases if o != b
                   for name, score in (("N0", n0[o]), ("N1", n1[o])) if score is not None]
            pools = {}
            if "pooled_other_bases_normal" in calibs and oth:
                pools["pooled_other_bases_normal"] = oth
            if "pure_normal" in calibs:
                for name, score in (("N0", n0[b]), ("N1", n1[b])):
                    if score is not None:
                        pools[name] = [(score, M[b][name]["labels"])]
            cutoffs = {}
            for name, pool in pools.items():
                scores, labels = zip(*pool)
                source = "pure_normal" if name in ("N0", "N1") else name
                ev.check_calibration(scores, labels, source)
                cutoffs[name] = {f: ev.calibrate_threshold(scores, f)["tau"] for f in fars}
            for cond, v in S[b][meth].items():
                if conds_filter and not conds_filter(cond):
                    continue
                lab, meta = M[b][cond]["labels"], M[b][cond]["meta"]
                parts = cond.split("|")
                ctype = parts[0] if parts[0] in ("W", "S", "WS") else (cond if cond in ("N0", "N1") else "BEN")
                pure_name = "N0" if cond == "N1" else "N1"
                variants = []
                if "pooled_other_bases_normal" in cutoffs:
                    variants.append(("pooled_other_bases_normal", "pooled_other_bases_normal"))
                if pure_name in cutoffs:
                    variants.append(("pure_normal", pure_name))
                first = True
                for src, pool_key in variants:
                    thresholds = cutoffs[pool_key]
                    pool_scores = [score for score, _ in pools[pool_key]]
                    ev.check_calibration(pool_scores, None, src, v)
                    r = ev.evaluate(v, lab, thresholds=thresholds, tol=8, compute_vus=(first and with_vus))
                    r["calib_source"] = src
                    r["calib_n_points"] = sum(score.size for score in pool_scores)
                    if first:
                        vus = r.get("vus_pr_all", np.nan)
                    first = False
                    r["vus_pr_all"] = vus
                    r.update({"base": b, "gen": meta["gen"], "ph": meta["ph"], "method": meth, "cond": cond, "ctype": ctype, "weak": meta.get("weak"),
                              "strong": meta.get("strong"), "pos": meta.get("pos"), "calib": src, "calib_method": cm_, "pair_method": pm_, "kappa": meta.get("kappa"),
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
                            ev.check_calibration(pool_scores, None, src, so)
                            rs = ev.evaluate(so, M[b][f"S|{parts[2]}|{parts[3]}"]["labels"], thresholds=thresholds, tol=8,
                                             compute_vus=False, mask_spans=[(wsp["start"], wsp["end"])])
                            r["ap_strong_masked_S_paired"], r["ap_strong_halo_S_paired"], r["ap_strong_local_S_paired"] = rs["ap_strong_masked"], rs["ap_strong_halo"], rs["ap_strong_local"]
                            for f in fars:
                                r[f"recall_strong_S_paired@{f:g}"] = rs[f"recall_strong@{f:g}"]
                    rows.append(r)
    return pd.DataFrame(rows)
