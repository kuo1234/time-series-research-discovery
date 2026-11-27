"""i94_smoke_eval.py -- evaluate smoke score directories (core + optional extra) with i94_eval.   Local (numpy/sklearn/pandas).
Usage: python i94_smoke_eval.py <out_dir> <smoke_out_dir> [<smoke_extra_dir>]
Calibration (legitimate normal only; tau at FAR in {0.5,1,2,5}% of calibration POINTS, strict '>' alarm rule):
  pure_normal               N1 (independent normal realisation of the same generator/base index) of the SAME method   [MAIN]   (N1 rows: N0)
  same_base_normal          N0 (the base without events = the normal version of every event series) of the same method (N0 rows skipped)
  pooled_other_bases_normal N0+N1 of all OTHER bases (cross-base transfer; strictest)
FULLFIX has no N0/N1 of its own: its oracle map on a normal series equals OWN, so OWN normal scores are used.
VUS-PR (TSB-AD 1.5, window 16) is computed once per series (calibration independent) and copied to the other variants."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import i94_eval as ev

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
DIRS = [Path(a) for a in sys.argv[2:]]
FARS = (0.005, 0.01, 0.02, 0.05)
METHODS = [("OWN", "M0_ORIG"), ("OWN", "M0"), ("OWN", "OEWK"), ("D1_SAFE", "M0"), ("D1_SAFE", "OEWK"), ("FULLFIX", "M0"), ("FULLFIX", "OEWK")]
bases = sorted(p.stem for p in (DIRS[0] / "scores").glob("*.npz"))
S, M = {}, {}
for b in bases:
    S[b], M[b] = {}, {}
    for d in DIRS:
        z = np.load(d / "scores" / f"{b}.npz")
        S[b].update({k: z[k] for k in z.files})
        M[b].update(json.loads((d / "meta" / f"{b}.json").read_text()))


def sc(b, norm, arm, cond):
    return S[b].get(f"{norm}|{cond}#{arm}")


def calib_norm(norm):
    return "OWN" if norm == "FULLFIX" else norm


EMPTY = ev.make_labels(1440, [])
rows = []
for (norm, arm) in METHODS:
    cn = calib_norm(norm)
    n0 = {b: sc(b, cn, arm, "N0") for b in bases}
    n1 = {b: sc(b, cn, arm, "N1") for b in bases}
    for b in bases:
        oth = [x for o in bases if o != b for x in (n0[o], n1[o]) if x is not None]
        for cond, cm in M[b].items():
            v = sc(b, norm, arm, cond)
            if v is None:
                continue
            lab, meta = cm["labels"], cm["meta"]
            parts = cond.split("|")
            ctype = parts[0] if parts[0] in ("W", "S", "WS") else (cond if cond in ("N0", "N1") else "BEN")
            variants = []
            pure = n0[b] if cond == "N1" else n1[b]
            if pure is not None:
                variants.append(("pure_normal", [pure]))
            if cond != "N0" and n0[b] is not None:
                variants.append(("same_base_normal", [n0[b]]))
            if oth:
                variants.append(("pooled_other_bases_normal", oth))
            first = True
            for src, calib in variants:
                if cond == "N1" and src == "same_base_normal":
                    pass
                r = ev.evaluate(v, lab, calib, calib_source=src, calib_labels=[EMPTY] * len(calib), far=FARS, tol=8, compute_vus=first)
                if first:
                    vus = r.get("vus_pr_all", np.nan)
                first = False
                r["vus_pr_all"] = vus
                r.update({"base": b, "gen": meta["gen"], "ph": meta["ph"], "method": f"{norm}|{arm}", "norm": norm, "arm": arm, "cond": cond, "ctype": ctype,
                          "weak": meta.get("weak"), "strong": meta.get("strong"), "pos": meta.get("pos"), "calib": src, "kappa": meta["kappa"],
                          **{k: meta.get(k) for k in ("n_views_weak_full", "n_views_both_any", "oewk_ref_strong_share", "m0_strong_share")}})
                if ctype == "WS":   # R3 paired contract: the W-only series scored with the Neg set of its paired WS (strong band removed)
                    wn = norm if norm != "FULLFIX" else "OWN"
                    w = sc(b, wn, arm, f"W|{parts[1]}")
                    sp = [e for e in lab["events"] if e["cls"] == "strong"][0]
                    if w is not None:
                        rw = ev.evaluate(w, M[b][f"W|{parts[1]}"]["labels"], compute_vus=False, mask_spans=[(sp["start"], sp["end"])])
                        r["ap_weak_masked_W_paired"], r["ap_weak_halo_W_paired"], r["ap_weak_local_W_paired"] = rw["ap_weak_masked"], rw["ap_weak_halo"], rw["ap_weak_local"]
                    so = sc(b, wn, arm, f"S|{parts[2]}|{parts[3]}")
                    wsp = [e for e in lab["events"] if e["cls"] == "weak"][0]
                    rs = None if so is None else ev.evaluate(so, M[b][f"S|{parts[2]}|{parts[3]}"]["labels"], calib, calib_source=src, calib_labels=[EMPTY] * len(calib), far=FARS,
                                     tol=8, compute_vus=False, mask_spans=[(wsp["start"], wsp["end"])])
                    if rs is not None:
                        r["ap_strong_masked_S_paired"], r["ap_strong_halo_S_paired"], r["ap_strong_local_S_paired"] = rs["ap_strong_masked"], rs["ap_strong_halo"], rs["ap_strong_local"]
                        for f in FARS:
                            r[f"recall_strong_S_paired@{f:g}"] = rs[f"recall_strong@{f:g}"]
                rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(OUT / "smoke_eval_rows.csv", index=False)
print(df.shape, df.calib.value_counts().to_dict())
