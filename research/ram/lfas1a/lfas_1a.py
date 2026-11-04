#!/usr/bin/env python3
"""LFAS-1a (sealed; RAM-0 v1 sections 2-5). CPU only, 0 encodes, no GPU import.

usage: lfas_1a.py <p1_root> <p1_manifest.json> <p1_per_series.csv> <p3_root> <p3_manifest.json> <p3_per_series.csv> <out_dir>

Stage 1 (label-free): verify every cached P1 score file against the committed sha256 manifest, then compute
S1' = 1 - Jaccard(Top_q(AP_k1_ovl), Top_q(AP_k3_ovl)) for q = 0.10 (primary) and 0.05 (sensitivity), plus
S2 = 1 - Spearman(k1, k3) (descriptive). Stage 2: leave-one-background-out cross-fitted threshold, gates H-B0a/b/c,
H-B1, full trade-off table. Stage 3 (H-B2, P3 descriptive) runs only if H-B1 = LFAS_SYNTH_GAIN.
"""
import sys, json, hashlib, math, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr

Q_MAIN, Q_ALT, MIN_TOP, MIN_VALID = 0.10, 0.05, 10, 0.99
NB, SEED, FE_MAX, RNFP_MAX = 2000, 20261104, 0.10, 0.05
K1, K3, MED = "AP_k1_ovl", "AP_k3_ovl", "AP_med_ovl"
BGS = ["TT", "RG", "OU"]
DECILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
COMP = ["M0", K1, K3, MED, "MP_k3", "DIFF"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def top_idx(s, n):
    order = np.lexsort((np.arange(len(s)), -s))  # score desc, then earlier time first
    return order[:n]


def s1_stat(k1, k3, q):
    """returns (S1', status, n_valid, n_top, tie_k1, tie_k3)"""
    T = len(k1)
    valid = np.isfinite(k1) & np.isfinite(k3); nv = int(valid.sum())
    if nv < MIN_VALID * T: return (np.nan, "NOT_EVALUABLE_FINITE", nv, 0, 0, 0)
    a, b = k1[valid].astype(float), k3[valid].astype(float)
    n = int(math.ceil(q * nv))
    if n < MIN_TOP: return (np.nan, "NOT_EVALUABLE_SHORT", nv, n, 0, 0)
    ia, ib = top_idx(a, n), top_idx(b, n)
    ta = int(np.sum(a == a[ia[-1]])); tb = int(np.sum(b == b[ib[-1]]))
    A, B = set(ia.tolist()), set(ib.tolist())
    return (1.0 - len(A & B) / len(A | B), "OK", nv, n, ta, tb)


def s2_stat(k1, k3):
    valid = np.isfinite(k1) & np.isfinite(k3)
    if valid.sum() < 3 or np.std(k1[valid]) == 0 or np.std(k3[valid]) == 0: return np.nan
    return 1.0 - float(spearmanr(k1[valid], k3[valid]).correlation)


def stage1(root, manifest, prefix_ok):
    man = json.load(open(manifest)); rows = []; bad = []
    for rel, h in sorted(man.items()):
        p = os.path.join(root, rel)
        if not os.path.exists(p) or sha(p) != h: bad.append(rel); continue
        z = np.load(p, allow_pickle=False)
        if K1 not in z.files or K3 not in z.files: bad.append(rel + ":arms"); continue
        k1, k3 = z[K1], z[K3]
        if k1.shape != k3.shape: bad.append(rel + ":shape"); continue
        name = os.path.basename(rel)[:-4]
        r = {"series": name, "T": len(k1)}
        for q, tag in ((Q_MAIN, ""), (Q_ALT, "_q05")):
            s, st, nv, n, ta, tb = s1_stat(k1, k3, q)
            r.update({f"S1{tag}": s, f"status{tag}": st, f"n_valid{tag}": nv, f"n_top{tag}": n,
                      f"tie_k1{tag}": ta, f"tie_k3{tag}": tb,
                      f"tie_flag{tag}": bool(n > 0 and max(ta, tb) > 0.5 * n)})
        r["S2"] = s2_stat(k1, k3); rows.append(r)
    return pd.DataFrame(rows), bad, len(man)


def route(s, t):  # True = k3; NaN S1 -> k3 (incumbent default)
    s = np.asarray(s, float)
    return np.where(np.isnan(s), True, s >= t)


def calibrate(cal, col):
    vals = cal[col].to_numpy(float); vals = vals[np.isfinite(vals)]
    cands = [-np.inf] + [float(x) for x in np.quantile(vals, DECILES)] + [np.inf]
    best = None
    for t in cands:
        r3 = route(cal[col], t)
        m = float(np.mean(np.where(r3, cal[K3], cal[K1]))); f1 = float(np.mean(~r3))
        if best is None or m > best[1] + 1e-12 or (abs(m - best[1]) <= 1e-12 and f1 < best[2]): best = (t, m, f1)
    return best, cands


def cluster_boot(df, fn, seed):
    cl = df["cluster"].unique(); groups = {c: df[df.cluster == c] for c in cl}
    rng = np.random.default_rng(seed); out = []
    for _ in range(NB):
        pick = rng.choice(cl, len(cl), replace=True)
        out.append(fn(pd.concat([groups[c] for c in pick], ignore_index=True)))
    out = np.array(out, float); out = out[np.isfinite(out)]
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def analyse(P, col):
    """cross-fit + gates for S1 column `col`; returns (per-series frame, result dict)"""
    P = P.copy(); P["t"] = np.nan; P["route_k3"] = True
    folds = {}
    for hold in BGS:
        cal = P[(P.kind == "H1") & (P.bg != hold)]
        (t, m, f1), cands = calibrate(cal, col)
        folds[hold] = {"t": t, "cal_mean_vus": m, "cal_k1_frac": f1, "candidates": cands}
        idx = P.bg == hold
        P.loc[idx, "t"] = t; P.loc[idx, "route_k3"] = route(P.loc[idx, col], t)
    P["VUS_LFAS"] = np.where(P.route_k3, P[K3], P[K1])
    P["RTF_LFAS"] = np.where(P.route_k3, P["RTF_" + K3], P["RTF_" + K1])
    H1 = P[P.kind == "H1"].copy()
    pi = H1.groupby("bg").route_k3.apply(lambda s: float(np.mean(~s))).to_dict()
    P["VUS_RR"] = np.nan; i = P.kind == "H1"
    P.loc[i, "VUS_RR"] = [pi[b] * a + (1 - pi[b]) * c for b, a, c in zip(P.loc[i, "bg"], P.loc[i, K1], P.loc[i, K3])]
    P["VUS_ORACLE"] = np.maximum(P[K1], P[K3])
    H1 = P[P.kind == "H1"].copy()
    R = {"folds": folds, "k1_frac_by_fold_H1": pi}
    # H-B0a
    h = H1[np.isfinite(H1[col])]
    rho = float(spearmanr(h[col], h.R).correlation)
    ci = cluster_boot(h, lambda d: spearmanr(d[col], d.R).correlation, SEED + 1)
    R["H_B0a"] = {"rho": rho, "ci95": ci, "n": int(len(h)), "n_not_evaluable": int((~np.isfinite(H1[col])).sum()),
                  "label": "PASS" if (rho > 0 and ci[0] > 0) else "FAIL"}
    # H-B0b
    rare = P[P.kind == "H4"].copy()
    ctrl = H1[(H1.R == 1) & (H1.L == 120)].copy()
    rare["grp"] = "RARE"; ctrl["grp"] = "CTRL"; rc = pd.concat([rare, ctrl], ignore_index=True)
    key = lambda d: set(zip(d.bg, d.seed, d["shape"]))
    matched = key(rare) == key(ctrl) and len(rare) == len(ctrl) == 30
    fe_fn = lambda d: float(d[d.grp == "RARE"].route_k3.mean() - d[d.grp == "CTRL"].route_k3.mean())
    fe = fe_fn(rc)
    R["H_B0b"] = {"FE": fe, "ci95": cluster_boot(rc, fe_fn, SEED + 2), "p_k3_rare": float(rare.route_k3.mean()),
                  "p_k3_ctrl": float(ctrl.route_k3.mean()), "matched_30_pairs": bool(matched),
                  "label": "PASS" if fe <= FE_MAX else "FAIL"}
    # H-B0c
    rare["d_rtf"] = rare.RTF_LFAS - rare["RTF_" + K3]
    dm = float(rare.d_rtf.mean())
    R["H_B0c"] = {"mean_diff_rtf_LFAS_minus_k3": dm, "ci95": cluster_boot(rare, lambda d: d.d_rtf.mean(), SEED + 3),
                  "rtf_mean": {a: float(rare["RTF_" + a].mean()) for a in ["M0", K1, K3, MED]} | {"LFAS": float(rare.RTF_LFAS.mean())},
                  "label": "PASS" if dm <= RNFP_MAX else "RARE_NORMAL_FP_GUARD_FAIL"}
    # H-B1 (computed always for the trade-off table; verdict only if gates pass)
    H1["d"] = H1.VUS_LFAS - H1[K3]
    d = float(H1.d.mean()); dci = cluster_boot(H1, lambda x: x.d.mean(), SEED + 4)
    gates = R["H_B0a"]["label"] == "PASS" and R["H_B0b"]["label"] == "PASS"
    if not gates: lab = "NOT_EVALUATED_GATE_FAIL"
    else: lab = "LFAS_SYNTH_GAIN" if (dci[0] > 0 and R["H_B0c"]["label"] == "PASS") else "LFAS_SYNTH_NO_GAIN"
    R["H_B1"] = {"delta_LFAS_minus_k3": d, "ci95": dci, "label": lab}
    # secondary contrasts (descriptive)
    sec = {}
    for j, cmp in enumerate([K1, MED, "M0", "VUS_RR", "VUS_ORACLE"]):
        H1["dd"] = H1.VUS_LFAS - H1[cmp]
        sec[f"LFAS-{cmp}"] = {"mean": float(H1.dd.mean()), "ci95": cluster_boot(H1, lambda x: x.dd.mean(), SEED + 10 + j)}
    R["secondary_H1"] = sec
    R["overall"] = "LFAS_STOP_H_B0" if not gates else lab
    return P, R


def tradeoff(P, col):
    rows = []
    def add(name, d):
        r = {"block": name, "n": int(len(d)), "k1_route_frac": float(np.mean(~d.route_k3.astype(bool))),
             "S1_mean": float(np.nanmean(d[col])) if len(d) else np.nan, "S1_median": float(np.nanmedian(d[col])) if len(d) else np.nan}
        for a in COMP + ["VUS_LFAS", "VUS_RR", "VUS_ORACLE"]:
            r[a] = float(d[a].mean()) if a in d and d[a].notna().any() else np.nan
        rows.append(r)
    H1 = P[P.kind == "H1"]
    add("H1_all", H1)
    for v in sorted(H1.R.unique()): add(f"H1_R{v}", H1[H1.R == v])
    for v in sorted(H1.L.unique()): add(f"H1_L{v}", H1[H1.L == v])
    for v in BGS: add(f"H1_bg{v}", H1[H1.bg == v])
    add("H2_L480", P[P.kind == "H2"]); add("H4_RARE", P[P.kind == "H4"]); add("CLEAN", P[P.kind == "CLEAN"])
    return pd.DataFrame(rows)


def main(a):
    p1root, p1man, p1csv, p3root, p3man, p3csv, out = a
    os.makedirs(out, exist_ok=True); log = open(os.path.join(out, "run.log"), "w")
    say = lambda *x: (print(*x), print(*x, file=log), log.flush())
    S, bad, nman = stage1(p1root, p1man, None)
    S.to_csv(os.path.join(out, "lfas_s1_p1.csv"), index=False)
    say("P1 manifest", nman, "verified", len(S), "bad", len(bad))
    if bad or len(S) != 435:
        json.dump({"overall": "TECH_STOP_P1_MANIFEST", "bad": bad}, open(os.path.join(out, "lfas_result.json"), "w"), indent=1); say("STOP"); sys.exit(3)
    D = pd.read_csv(p1csv)
    V = D.pivot_table(index="series", columns="arm", values="VUS", aggfunc="first")
    RT = D.pivot_table(index="series", columns="arm", values="rare_top_frac", aggfunc="first").add_prefix("RTF_")
    meta = D.drop_duplicates("series").set_index("series")[["bg", "seed", "kind", "R", "L", "shape"]]
    P = meta.join(V).join(RT).join(S.set_index("series"), how="inner").reset_index()
    for a_ in ["M0", K1, K3, MED]:
        if "RTF_" + a_ not in P: P["RTF_" + a_] = np.nan
    P["cluster"] = P.bg + "_s" + P.seed.astype(str)
    if len(P) != 435 or P.cluster.nunique() != 15:
        json.dump({"overall": "TECH_STOP_JOIN", "n": int(len(P))}, open(os.path.join(out, "lfas_result.json"), "w")); say("STOP join"); sys.exit(4)
    res = {"protocol": "LFAS-1a (RAM-0 v1)", "n_series": int(len(P)), "q_main": Q_MAIN, "NB": NB, "seed": SEED,
           "n_not_evaluable_main": int((P.status != "OK").sum()), "n_tie_flag_main": int(P.tie_flag.sum())}
    Pm, Rm = analyse(P, "S1"); res["main"] = Rm
    Pm.to_csv(os.path.join(out, "lfas_p1_routing.csv"), index=False)
    tradeoff(Pm, "S1").to_csv(os.path.join(out, "lfas_tradeoff_p1.csv"), index=False)
    Ps, Rs = analyse(P, "S1_q05"); res["sensitivity_q05"] = Rs
    tradeoff(Ps, "S1_q05").to_csv(os.path.join(out, "lfas_tradeoff_p1_q05.csv"), index=False)
    h = P[(P.kind == "H1") & np.isfinite(P.S2)]
    res["descriptive_S2"] = {"spearman_S2_R": float(spearmanr(h.S2, h.R).correlation), "n": int(len(h))}
    res["S1_by_kind"] = P.groupby("kind").S1.describe().round(4).to_dict(orient="index")
    res["S1_by_R_H1"] = P[P.kind == "H1"].groupby("R").S1.describe().round(4).to_dict(orient="index")
    say("H_B0a", Rm["H_B0a"]["label"], "H_B0b", Rm["H_B0b"]["label"], "H_B0c", Rm["H_B0c"]["label"], "H_B1", Rm["H_B1"]["label"])
    # Stage 3: H-B2 only if H-B1 = GAIN
    if Rm["H_B1"]["label"] == "LFAS_SYNTH_GAIN":
        (tf, mf, ff), _ = calibrate(P[P.kind == "H1"], "S1"); res["H_B2"] = {"t_final": tf}
        S3, bad3, n3 = stage1(p3root, p3man, None); S3.to_csv(os.path.join(out, "lfas_s1_p3.csv"), index=False)
        if bad3 or len(S3) != 161: res["H_B2"]["label"] = "TECH_STOP_P3_MANIFEST"; res["H_B2"]["bad"] = bad3
        else:
            E = pd.read_csv(p3csv); E = E[E.labeled]
            W = E.pivot_table(index=["family", "oid"], columns="arm", values="VUS").reset_index()
            S3["oid"] = S3.series.str.split("_", n=1).str[1]
            W = W.merge(S3, on="oid", how="inner"); W["route_k3"] = route(W.S1, tf)
            W["VUS_LFAS"] = np.where(W.route_k3, W[K3], W[K1]); W.to_csv(os.path.join(out, "lfas_p3_routing.csv"), index=False)
            fam = {}
            rng = np.random.default_rng(SEED + 99)
            for f, g in W.groupby("family"):
                dd = (g.VUS_LFAS - g[K3]).to_numpy()
                b = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(NB)]
                fam[f] = {"n": int(len(g)), "k1_route_frac": float(np.mean(~g.route_k3)), K1: float(g[K1].mean()), K3: float(g[K3].mean()),
                          MED: float(g[MED].mean()), "LFAS": float(g.VUS_LFAS.mean()), "oracle_k1k3": float(np.maximum(g[K1], g[K3]).mean()),
                          "delta_LFAS_minus_k3": float(dd.mean()), "ci95_series_boot": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
            res["H_B2"].update(label="EXPLORATORY_DESCRIPTIVE", families=fam)
    else:
        res["H_B2"] = {"label": "H_B2_NOT_RUN (H-B1 != LFAS_SYNTH_GAIN)"}
    json.dump(res, open(os.path.join(out, "lfas_result.json"), "w"), indent=1, default=float)
    say("OVERALL", Rm["overall"], "H_B2", res["H_B2"]["label"])


if __name__ == "__main__":
    if len(sys.argv) != 8: print(__doc__); sys.exit(2)
    main(sys.argv[1:])
