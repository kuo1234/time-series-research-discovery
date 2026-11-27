"""i94_smoke_report.py -- summary tables from i94_smoke_eval rows (base = unit; paired bootstrap B=2000).  SMOKE numbers only.
Usage: python i94_smoke_report.py <eval_dir> <out_dir> <smoke_out> <smoke_extra> <smoke_final>"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import i94_eval as ev, i94_fixture as fx

ED, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
SDIRS = [Path(a) for a in sys.argv[3:]]
R = pd.read_csv(ED / "smoke_eval_rows.csv")
core_w, core_only = set(fx.WEAK_CORE), set(fx.STRONG_CORE)
core_s = core_only | {"SPIKE4_a0.8"}        # SPIKE4_a0.8 (now full tier) is kept in the tables for transparency
RA = R.drop_duplicates(["base", "method", "cond"])            # AP metrics do not depend on the calibration variant
RP = R[R.calib == "pure_normal"]
METHOD_ORDER = ["OWN|M0_ORIG", "OWN|M0", "OWN|OEWK", "D1_SAFE|M0", "D1_SAFE|OEWK", "FULLFIX|M0", "FULLFIX|OEWK"]


def ci(df, a, b=None):
    rows = df.to_dict("records")
    return ev.paired_bootstrap(ev.by_base(rows, a), ev.by_base(rows, b) if b else None)


def fmt(x, n=2):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"


def md(df, floatfmt=2):
    if df.empty:
        return "(empty)\n"
    cols = list(df.columns)
    s = "| " + " | ".join(cols) + " |\n|" + "|".join(["---"] * len(cols)) + "|\n"
    for _, r in df.iterrows():
        s += "| " + " | ".join(fmt(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |\n"
    return s


report = ["# i94 SMOKE summary (6 SMOKE bases; provisional; base = statistical unit; CI = paired bootstrap over bases, B=2000)\n"]

# ---------------------------------------------------------------- T1 masking / halo / local
WS = RA[(RA.ctype == "WS") & RA.weak.isin(core_w) & RA.strong.isin(core_s)]
rows = []
for m in METHOD_ORDER:
    for s in sorted(WS.strong.unique()):
        for p in ("SAME", "NEAR", "FAR"):
            d = WS[(WS.method == m) & (WS.strong == s) & (WS.pos == p)]
            d = d[d.ap_weak_masked_W_paired.notna()]
            if d.empty:
                continue
            r = {"method": m, "strong": s, "pos": p, "n_cond": len(d), "n_bases": d.base.nunique()}
            for tag in ("masked", "halo", "local"):
                c = ci(d, f"ap_weak_{tag}", f"ap_weak_{tag}_W_paired")
                r.update({f"W_{tag}": d[f"ap_weak_{tag}_W_paired"].mean(), f"WS_{tag}": d[f"ap_weak_{tag}"].mean(), f"d_{tag}": c["mean"], f"lo_{tag}": c["lo"], f"hi_{tag}": c["hi"]})
            rows.append(r)
T1 = pd.DataFrame(rows); T1.to_csv(OUT / "smoke_T1_masking.csv", index=False)

# ---------------------------------------------------------------- T2 recovery (D1 / FULLFIX minus OWN) on WS weak AP
rows = []
for arm in ("M0", "OEWK"):
    for alt in ("D1_SAFE", "FULLFIX"):
        for s in sorted(WS.strong.unique()):
            for p in ("SAME", "NEAR", "FAR"):
                a = WS[(WS.method == f"{alt}|{arm}") & (WS.strong == s) & (WS.pos == p)]
                b = WS[(WS.method == f"OWN|{arm}") & (WS.strong == s) & (WS.pos == p)]
                if a.empty or b.empty:
                    continue
                r = {"arm": arm, "alt": alt, "strong": s, "pos": p}
                for tag in ("masked", "halo", "local"):
                    A, B = ev.by_base(a.to_dict("records"), f"ap_weak_{tag}"), ev.by_base(b.to_dict("records"), f"ap_weak_{tag}")
                    c = ev.paired_bootstrap(A, B)
                    r.update({f"rec_{tag}": c["mean"], f"lo_{tag}": c["lo"], f"hi_{tag}": c["hi"]})
                rows.append(r)
T2 = pd.DataFrame(rows); T2.to_csv(OUT / "smoke_T2_recovery.csv", index=False)

# ---------------------------------------------------------------- T3 strong guard
rows = []
S_only = RA[(RA.ctype == "S")]
for m in METHOD_ORDER:
    for s in sorted(set(S_only.strong.dropna())):
        for p in ("SAME", "NEAR", "FAR"):
            d = S_only[(S_only.method == m) & (S_only.strong == s) & (S_only.pos == p)]
            if d.empty:
                continue
            r = {"method": m, "strong": s, "pos": p, "n": len(d), "S_only_ap_strong": d.ap_strong_masked.mean(), "S_only_frac_ge_0.99": (d.ap_strong_masked >= 0.99).mean(),
                 "S_only_ap_local": d.ap_strong_local.mean()}
            w = WS[(WS.method == m) & (WS.strong == s) & (WS.pos == p) & WS.ap_strong_masked_S_paired.notna()] if "ap_strong_masked_S_paired" in WS else pd.DataFrame()
            if not w.empty:
                for tag in ("masked", "local"):
                    c = ci(w, f"ap_strong_{tag}", f"ap_strong_{tag}_S_paired")
                    r.update({f"WS_ap_strong_{tag}": w[f"ap_strong_{tag}"].mean(), f"d_strong_{tag}": c["mean"], f"lo_{tag}": c["lo"], f"hi_{tag}": c["hi"]})
            rows.append(r)
T3 = pd.DataFrame(rows); T3.to_csv(OUT / "smoke_T3_guard.csv", index=False)
sat = S_only[S_only.strong.isin(core_only)].groupby(["method"]).apply(lambda d: (d.ap_strong_masked >= 0.99).mean(), include_groups=False).rename("frac_Sonly_AP>=0.99").reset_index()
sat_s = S_only[S_only.method.isin(["OWN|M0", "OWN|OEWK"])].groupby("strong").apply(lambda d: (d.ap_strong_masked >= 0.99).mean(), include_groups=False).rename("frac_ge_0.99_OWN_M0+OEWK").reset_index()

# ---------------------------------------------------------------- T4 normal / benign FAR
rows = []
for calib in ("pure_normal", "same_base_normal", "pooled_other_bases_normal"):
    d0 = R[(R.calib == calib) & R.ctype.isin(["N0", "N1", "BEN"])]
    for m in METHOD_ORDER:
        for cond in ("N0", "N1", "BEN_LVL", "BEN_AMP"):
            d = d0[(d0.method == m) & (d0.cond == cond)]
            if d.empty:
                continue
            r = {"calib": calib, "method": m, "cond": cond, "n_bases": d.base.nunique()}
            for f in ("0.01", "0.02"):
                r[f"far_point@{f}"] = d[f"far_point@{f}"].mean(); r[f"fa_episodes@{f}"] = d[f"fa_episodes@{f}"].mean()
            rows.append(r)
T4 = pd.DataFrame(rows); T4.to_csv(OUT / "smoke_T4_normal_benign_far.csv", index=False)

# ---------------------------------------------------------------- T5 recall at fixed FAR (pure_normal)
rows = []
for m in METHOD_ORDER:
    for f in ("0.01", "0.02"):
        d = RP[RP.method == m]
        if d.empty:
            continue
        Wd = d[(d.ctype == "W") & d.weak.isin(core_w)]
        r = {"method": m, "far": f, "W_only_recall_weak": Wd[f"recall_weak@{f}"].mean(), "n_W": len(Wd)}
        for s in sorted(core_s):
            x = d[(d.ctype == "WS") & d.weak.isin(core_w) & (d.strong == s) & (d.pos == "FAR")]
            if len(x):
                r[f"WS_FAR_{s}:weak"] = x[f"recall_weak@{f}"].mean(); r[f"WS_FAR_{s}:strong"] = x[f"recall_strong@{f}"].mean(); r[f"WS_FAR_{s}:joint"] = x[f"joint_recall@{f}"].mean()
        rows.append(r)
T5 = pd.DataFrame(rows); T5.to_csv(OUT / "smoke_T5_recall.csv", index=False)

# ---------------------------------------------------------------- T6 point metrics
d = RA[RA.ctype.isin(["W", "S", "WS"]) & RA.method.isin(METHOD_ORDER)]
d = d[(d.weak.isna() | d.weak.isin(core_w | {"BUMP32_a0.5"})) & (d.strong.isna() | d.strong.isin(core_s))]
T6 = d.groupby(["method", "ctype"])[["ap_all", "vus_pr_all", "ap_weak_masked", "ap_strong_masked"]].mean().reset_index(); T6.to_csv(OUT / "smoke_T6_point_metrics.csv", index=False)

# ---------------------------------------------------------------- T7 time projection (argmax / centroid vs event, from the raw score NPZ)
S = {}
for dd in SDIRS:
    for p in (dd / "scores").glob("*.npz"):
        z = np.load(p); S.setdefault(p.stem, {}).update({k: z[k] for k in z.files})
M = {}
for dd in SDIRS:
    for p in (dd / "meta").glob("*.json"):
        M.setdefault(p.stem, {}).update(json.loads(p.read_text()))
rows = []
for key, cond, cls in (("OWN", "W|SPIKE4_a0.4", "weak"), ("OWN", "S|SPIKE4_a5|FAR", "strong"), ("D1_SAFE", "S|SPIKE4_a5|FAR", "strong"), ("OWN", "S|SHIFT128_a3|FAR", "strong")):
    for arm in ("M0_ORIG", "M0", "OEWK"):
        offs, cen = [], []
        for b in S:
            v = S[b].get(f"{key}|{cond}#{arm}")
            if v is None:
                continue
            e = [x for x in M[b][cond]["labels"]["events"] if x["cls"] == cls][0]
            c = (e["start"] + e["end"] - 1) / 2
            lo, hi = int(e["start"] - 40), int(e["end"] + 40)
            seg = v[lo:hi]; offs.append(float(lo + int(np.argmax(seg)) - c))
            w = np.clip(seg - np.median(v), 0, None); cen.append(float((np.arange(lo, hi) * w).sum() / max(w.sum(), 1e-12) - c))
        if offs:
            rows.append({"norm": key, "cond": cond, "arm": arm, "n": len(offs), "argmax_offset_median": float(np.median(offs)), "argmax_offset_maxabs": float(np.max(np.abs(offs))),
                         "within_pm8": float(np.mean(np.abs(offs) <= 8)), "centroid_offset_mean": float(np.mean(cen))})
T7 = pd.DataFrame(rows); T7.to_csv(OUT / "smoke_T7_projection.csv", index=False)

# ---------------------------------------------------------------- T8 ORIG vs FIXED M0 (OWN)
rows = []
for tag in ("ap_weak_masked", "ap_weak_local", "ap_strong_masked", "ap_all", "vus_pr_all"):
    for ct in ("W", "S", "WS"):
        a = RA[(RA.method == "OWN|M0") & (RA.ctype == ct)]; b = RA[(RA.method == "OWN|M0_ORIG") & (RA.ctype == ct)]
        a = a[a.weak.isna() | a.weak.isin(core_w)]; b = b[b.weak.isna() | b.weak.isin(core_w)]
        a = a[a.strong.isna() | a.strong.isin(core_s)]; b = b[b.strong.isna() | b.strong.isin(core_s)]
        if a[tag].notna().sum() == 0:
            continue
        A, B = ev.by_base(a.to_dict("records"), tag), ev.by_base(b.to_dict("records"), tag)
        c = ev.paired_bootstrap(A, B)
        rows.append({"metric": tag, "ctype": ct, "FIXED": np.mean(list(A.values())), "ORIG": np.mean(list(B.values())), "d": c["mean"], "lo": c["lo"], "hi": c["hi"]})
T8 = pd.DataFrame(rows); T8.to_csv(OUT / "smoke_T8_orig_vs_fixed.csv", index=False)

# ---------------------------------------------------------------- T9 strata: phase / views (W-only weak AP, OWN OEWK+M0)
Wd = RA[(RA.ctype == "W") & RA.weak.isin(core_w) & RA.method.isin(["OWN|M0", "OWN|OEWK"])]
T9a = Wd.groupby(["ph"]).agg(n_bases=("base", "nunique"), ap_weak_masked=("ap_weak_masked", "mean")).reset_index()
T9b = Wd.groupby(["gen"]).agg(n_bases=("base", "nunique"), ap_weak_masked=("ap_weak_masked", "mean")).reset_index()
T9a.to_csv(OUT / "smoke_T9_phase.csv", index=False); T9b.to_csv(OUT / "smoke_T9_gen.csv", index=False)

# ---------------------------------------------------------------- markdown
sel = T1[T1.method.isin(["OWN|M0_ORIG", "OWN|M0", "OWN|OEWK", "D1_SAFE|OEWK", "FULLFIX|OEWK"]) & T1.pos.isin(["FAR", "SAME"])]
report += ["\n## T1 weak-event AP: W-only (paired Neg) vs WS; masked = R3 contract (+-16), halo = strong +-240 removed, local = weak neighbourhood only\n",
           md(sel[["method", "strong", "pos", "W_masked", "WS_masked", "d_masked", "lo_masked", "hi_masked", "W_halo", "WS_halo", "d_halo", "W_local", "WS_local", "d_local", "lo_local", "hi_local"]]),
           "\n## T2 recovery vs OWN (same arm), weak AP\n", md(T2[T2.pos.isin(["FAR", "SAME"])]),
           "\n## T3 strong guard (S-only baseline vs WS)\n", md(T3[T3.method.isin(["OWN|M0", "OWN|OEWK", "D1_SAFE|M0", "D1_SAFE|OEWK", "FULLFIX|M0", "FULLFIX|OEWK"]) & T3.strong.isin(core_s)]),
           "\n### S-only saturation by design (fraction of base x pos with AP_strong >= 0.99; OWN M0+OEWK)\n", md(sat_s), "\n### by method (core strong designs)\n", md(sat),
           "\n## T4 normal / benign false alarms (point FAR and episodes per series)\n", md(T4), "\n## T5 event recall at fixed FAR (pure_normal calibration)\n", md(T5),
           "\n## T6 point metrics (ap_all / VUS-PR window 16)\n", md(T6), "\n## T7 time projection\n", md(T7), "\n## T8 ORIG vs FIXED M0\n", md(T8),
           "\n## T9 strata (W-only weak AP, OWN M0+OEWK)\n", md(T9a), md(T9b)]
(OUT / "smoke_summary.md").write_text("\n".join(report))
print("done", {k: len(v) for k, v in dict(T1=T1, T2=T2, T3=T3, T4=T4, T5=T5, T6=T6, T7=T7, T8=T8).items()})
