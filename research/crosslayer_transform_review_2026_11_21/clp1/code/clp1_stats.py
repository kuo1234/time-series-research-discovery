"""CLP-1 statistics and pre-registered decision (CLP1_PROTOCOL.md section 5). CPU; reads the per-series metric CSV only.
Usage: python clp1_stats.py <clp1_per_series_arm_DEV.csv> <ledger.json> <out.json>"""
import json, sys
import numpy as np, pandas as pd
PRIMARY = ["NAB_Art", "NAB_AdEx", "NAB_AWS", "NAB_Traffic", "NAB_Tweets", "MSL", "SMAP"]; YAHOO = ["A1", "A2", "A3", "A4"]; ALL11 = PRIMARY + YAHOO
CTRL = ["CLP1|B6", "CLP1|FC", "CLP1|PCA", "DUAL_MAX"]; CAND = "CLP1|R"; SEED, NB = 20261121, 10000
def emean(piv, arm, bs): return float(np.mean([piv.loc[b, arm].mean() for b in bs if b in piv.index.get_level_values(0)]))
def contrast(piv, x, y, benches):
    bs = [b for b in benches if b in piv.index.get_level_values(0)]; pt, boots, per = [], [], {}
    for b in bs:
        d = (piv.loc[b, x] - piv.loc[b, y]).dropna().to_numpy(); rng = np.random.default_rng([SEED, ALL11.index(b)])
        m = d[rng.integers(0, len(d), size=(NB, len(d)))].mean(1); boots.append(m); pt.append(d.mean())
        per[b] = {"n": int(len(d)), "mean": float(d.mean()), "gain": int((d > 0).sum()), "harm": int((d < 0).sum())}
    m = np.mean(boots, axis=0); pt = np.array(pt)
    bb = pt[np.random.default_rng([SEED, 99]).integers(0, len(pt), size=(NB, len(pt)))].mean(1)
    return {"x": x, "y": y, "mean": float(pt.mean()), "ci95_series": [float(np.quantile(m, .025)), float(np.quantile(m, .975))],
            "ci95_benchmark": [float(np.quantile(bb, .025)), float(np.quantile(bb, .975))], "per_benchmark": per}
def main():
    L = pd.read_csv(sys.argv[1]); L = L[L.labeled]; led = json.load(open(sys.argv[2])); res = {"n_labeled_series": int(L[L.arm == CAND].shape[0]), "ledger": led}
    for met in ("VUS", "AP", "AP8"):
        piv = L.pivot_table(index=["benchmark", "series"], columns="arm", values=met)
        tab = {a: {**{b: float(piv.loc[b, a].mean()) for b in ALL11 if b in piv.index.get_level_values(0)},
                   "PRIMARY": emean(piv, a, PRIMARY), "YAHOO": emean(piv, a, YAHOO), "ALL11": emean(piv, a, ALL11)} for a in piv.columns}
        R = res[met] = {"table": tab}
        cP = max(CTRL, key=lambda a: tab[a]["PRIMARY"]); cY = max(CTRL, key=lambda a: tab[a]["YAHOO"])
        R["best_control_PRIMARY"] = cP; R["best_control_YAHOO"] = cY
        R["primary"] = contrast(piv, CAND, cP, PRIMARY); R["yahoo_noninferiority"] = contrast(piv, CAND, cY, YAHOO)
        R["shuffle"] = {k: contrast(piv, CAND, k, PRIMARY) for k in ("CLP1|RLS", "CLP1|RPS")}
        R["descriptive"] = {f"{x} - {y}": {reg: contrast(piv, x, y, bs) for reg, bs in (("PRIMARY", PRIMARY), ("YAHOO", YAHOO), ("ALL11", ALL11))}
                            for x, y in ((CAND, "CLP1|B6"), (CAND, "CLP1|FC"), (CAND, "CLP1|PCA"), (CAND, "CLP1|RP"), (CAND, "CLP1|B6C"), (CAND, "DUAL_MAX"),
                                         (CAND, "INC"), (CAND, "CLP1|SH"), (CAND, "CLP1|CAT"), ("CLP1|FC", "CLP1|F"), ("CLP1|B6C", "CLP1|B6"),
                                         ("CLP1|CAT", "CLP1|B6"), ("CLP1|B6", "INC"), (CAND, "DIFF"), (CAND, "CHRONOS"))
                            if x in piv.columns and y in piv.columns}
    V = res["VUS"]; p, y = V["primary"], V["yahoo_noninferiority"]
    c1 = p["ci95_series"][0] > 0.02 and p["ci95_benchmark"][0] > 0.02
    c2 = all(V["shuffle"][k]["ci95_series"][0] > 0 for k in V["shuffle"]); c3 = y["ci95_series"][0] > -0.02
    res["decision"] = {"C1_primary_gt_0.02_both_CIs": bool(c1), "C2_shuffles_collapse": bool(c2), "C3_yahoo_noninferior": bool(c3),
                       "verdict": "GO_SCOPED_ANALYSIS_ONLY" if (c1 and c2 and c3) else "CROSSLAYER_RESIDUAL_CLOSED"}
    json.dump(res, open(sys.argv[3], "w"), indent=1); print(json.dumps(res["decision"]))
if __name__ == "__main__":
    main()
