"""PPM x window-kNN integration assessment (Reviewer/owner question, PR #62 comment 6664975559). Docs-only evidence:
- Part 1 reads ONLY committed per-series CSVs (Stage A results/ppm_A_per_series.csv, telco/results/telco_per_series.csv) and the
  committed stage1.json metadata. No new label access: VUS values were computed earlier.
- Part 2 computes the patch-phase admissibility geometry by arithmetic from (P, N).
- Part 3 re-scores the EXISTING synthetic score caches (synthetic_cache/scores5_seed{7,11}.npz, produced 2026-11-05 by exp5.py;
  labels are synthetic by construction). 0 encodes, no real labels.
Usage: python integration_analysis.py   (writes CSVs next to this file)"""
import json, pathlib, numpy as np, pandas as pd
from functools import lru_cache
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score as APs, roc_auc_score
H = pathlib.Path(__file__).resolve().parent; B = H.parent
def boot(x, seed=1, nb=5000):
    x = np.asarray(x, float); m = x[np.random.default_rng(seed).integers(0, len(x), (nb, len(x)))].mean(1)
    return {"mean": round(float(x.mean()), 4), "ci95": [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)], "n": int(len(x))}
# ---------- Part 1: decomposition PPM-kNN = (PPM-RAND) + (RAND-kNN) on committed results ----------
cols = ["VUS|A0_M0", "VUS|A0_APk3_ovl", "VUS|A0_PPM", "VUS|A0_RANDk3_ovl", "VUS|A0_PHWINk3_ovl"]
sa = pd.read_csv(B / "results" / "ppm_A_per_series.csv"); te = pd.read_csv(B / "telco" / "results" / "telco_per_series.csv"); te["group"] = "TELCO"
d = pd.concat([sa[["group", "series"] + cols], te[["group", "series"] + cols]], ignore_index=True)
info = {**json.load(open(B / "results" / "stage1.json"))["info"], **json.load(open(B / "telco" / "results" / "stage1.json"))["info"]}
d["P"] = d.series.map(lambda f: info[f]["P"]); d["N"] = d.series.map(lambda f: info[f]["windows"])
d["phase_gain"] = d["VUS|A0_PPM"] - d["VUS|A0_RANDk3_ovl"]; d["restrict_cost"] = d["VUS|A0_RANDk3_ovl"] - d["VUS|A0_APk3_ovl"]
d["net"] = d["VUS|A0_PPM"] - d["VUS|A0_APk3_ovl"]; d["oracle_gain"] = np.maximum(d["VUS|A0_PPM"], d["VUS|A0_APk3_ovl"]) - d["VUS|A0_APk3_ovl"]
pv = d[d.P.notna()].copy(); out = {"decomposition": {}}
for g in ["A3", "A4", "NABDEV", "NABU", "ELB_SMD", "TELCO"]:
    q = pv[pv.group == g]
    out["decomposition"][g] = {"n_phase_valid": int(len(q)), **{k: boot(q[k]) for k in ("phase_gain", "restrict_cost", "net")},
                               "oracle_gain_mean": round(float(q.oracle_gain.mean()), 4), "frac_ppm_better": round(float((q.net > 0).mean()), 3)}
# ---------- Part 2: geometry (arithmetic only) ----------
@lru_cache(None)
def geom(P, N, S=60, TOL=2, n=15):
    col = np.arange(n); tot = 0.0
    for dj in range(-(N - 1), N):
        if abs(dj) <= 3: continue
        r = np.mod(dj * S + 16 * (col[None, :] - col[:, None]), P); tot += ((r <= TOL) | (r >= P - TOL)).sum(1).mean()
    return tot / max(1, (2 * (N - 1) - 6) * n)
pv["adm_frac"] = [geom(int(p), int(n)) for p, n in zip(pv.P, pv.N)]; pv["cycles_per_window"] = 240 / pv.P
out["geometry_spearman"] = {f"{y}~{x}": [round(float(r.statistic), 3), float(f"{r.pvalue:.2e}")] for y in ("restrict_cost", "phase_gain", "net")
                            for x in ("adm_frac", "cycles_per_window") for r in [spearmanr(pv[x], pv[y])]}
pv["regime"] = pd.cut(pv.cycles_per_window, [0, 1, 3, 100], labels=["<=1 cycle/window", "1-3", ">3"])
out["regimes"] = {str(k): {"n": int(len(g)), **{c: round(float(g[c].mean()), 4) for c in ("phase_gain", "restrict_cost", "net")},
                           "groups": g.group.value_counts().to_dict()} for k, g in pv.groupby("regime", observed=True)}
pv.to_csv(H / "integration_per_series.csv", index=False)
# ---------- Part 3: synthetic zero-encode test of integration operators ----------
def rz(s): return (s - np.median(s)) / (np.median(np.abs(s - np.median(s))) * 1.4826 + 1e-9)
def rk(s): return pd.Series(s).rank(pct=True).to_numpy()
def ev_auc(s, y, half=12):
    dd = np.diff(np.r_[0, y, 0]); ev = list(zip(np.where(dd == 1)[0], np.where(dd == -1)[0])); pos = []; mask = np.zeros(len(y), bool)
    for a, b in ev: pos.append(s[max(0, a - half):b + half].max()); mask[max(0, a - 40):b + 40] = True
    L = max(2 * half + 1, max(b - a for a, b in ev) + 2 * half); neg = [s[c:c + L].max() for c in range(0, len(y) - L, L // 2) if not mask[c:c + L].any()]
    return roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg)
rows = []
for sd in (7, 11):
    Z = dict(np.load(H / "synthetic_cache" / f"scores5_seed{sd}.npz"))
    for L in ("A0", "B7"):
        K, PH, RA, PW = Z[f"{L}_ALL_k3_ovl"], Z[f"{L}_PHASE_k3_ovl"], Z[f"{L}_RAND_k3_ovl"], Z[f"{L}_PHWIN_k3_ovl"]
        arms = {"kNN": K, "PPM": PH, "PXE=kNN+z(PPM-RAND)": [rz(a) + rz(p - r) for a, p, r in zip(K, PH, RA)],
                "kNN+z(PPM-kNN)": [rz(a) + rz(p - a) for a, p in zip(K, PH)], "kNN+z(PPM)": [rz(a) + rz(p) for a, p in zip(K, PH)],
                "rankavg(kNN,PPM)": [(rk(a) + rk(p)) / 2 for a, p in zip(K, PH)],
                "NEG_cardinality kNN+z(RAND-kNN)": [rz(a) + rz(r - a) for a, r in zip(K, RA)],
                "NEG_windowphase kNN+z(PHWIN-RAND)": [rz(a) + rz(w - r) for a, w, r in zip(K, PW, RA)]}
        for i in range(len(Z["fam"])):
            for k, S in arms.items():
                S = np.asarray(S[i]); rows.append({"seed": sd, "layer": L, "i": i, "fam": Z["fam"][i], "P": int(Z["PER"][i]), "arm": k,
                                                   "AP": APs(Z["LAB"][i], S), "ev": ev_auc(S, Z["LAB"][i])})
R = pd.DataFrame(rows); R.to_csv(H / "integration_synthetic.csv", index=False); out["synthetic"] = {}
for L in ("A0", "B7"):
    q = R[R.layer == L]; t = q.groupby(["arm", "fam"])["AP"].mean().unstack("fam")
    t = t.join(q[q.fam == "ctx"].groupby(["arm", "P"])["AP"].mean().unstack("P").add_prefix("ctxAP_P")).round(4)
    out["synthetic"][L] = t.to_dict(orient="index")
    pc = q[q.fam == "ctx"].pivot_table(index=["seed", "i"], columns="arm", values="AP"); pp = q[q.fam == "point"].pivot_table(index=["seed", "i"], columns="arm", values="AP")
    out["synthetic"][L + "_contrasts_ctxAP"] = {f"PXE - {b}": boot(pc["PXE=kNN+z(PPM-RAND)"] - pc[b]) for b in pc.columns if not b.startswith("PXE")}
    out["synthetic"][L + "_contrast_pointAP_PXE-kNN"] = boot(pp["PXE=kNN+z(PPM-RAND)"] - pp["kNN"])
(H / "integration_results.json").write_text(json.dumps(out, indent=1, default=str)); print(json.dumps(out["decomposition"], indent=0)[:1500])
