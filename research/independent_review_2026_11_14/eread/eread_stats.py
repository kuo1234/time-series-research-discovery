"""E-READ statistics (EREAD_PROTOCOL.md sections 5-7). CPU, no labels (reads the per-series metric CSVs only).
Usage: python eread_stats.py <per_series_arm.csv> <out_prefix> [--cand "<arm>"] [--dual <per_series_arm_DUAL.csv>]
Without --cand the candidate is SELECTED by the sealed rule on the given CSV (DEV only)."""
import argparse, json, itertools
import numpy as np, pandas as pd
TARGET = ["A3", "A4"]; GUARD = ["A1", "A2", "MSL", "SMAP", "NAB_Art", "NAB_AdEx", "NAB_AWS", "NAB_Traffic", "NAB_Tweets"]; ALL11 = TARGET + GUARD
INC = "FINAL|OEWK|LMP|TOP25|MEAN"; FIX = "FINAL|M0|LMP|TOP25|MEAN"; SEED, NB = 20261114, 10000
FEATS = ["FINAL", "PENULT", "B9", "B6", "B3", "B6RAW", "ID1", "ID3", "ID6", "ID12"]; MEMS = ["M0", "OEWK"]
SCALES = ["LMP", "P"]; ROWS = ["TOP25", "MAX"]; STITCH = ["MEAN", "MIN"]
GRID = ["|".join(t) for t in itertools.product(FEATS, MEMS, SCALES, ROWS, STITCH)]; PROD = ("FINAL", "OEWK", "LMP", "TOP25", "MEAN")
def regime_mean(piv, arm, benches): return float(np.mean([piv.loc[b, arm].mean() for b in benches if b in piv.index.get_level_values(0)]))
def n_dev(arm): return sum(a != b for a, b in zip(arm.split("|"), PROD))
def contrast(piv, x, y, benches, tag):
    """Equal-weight mean over benchmarks of the mean paired difference; stratified series bootstrap."""
    bs = [b for b in benches if b in piv.index.get_level_values(0)]; pt, boots, per = [], [], {}
    for i, b in enumerate(bs):
        d = (piv.loc[b, x] - piv.loc[b, y]).dropna().to_numpy(); rng = np.random.default_rng([SEED, ALL11.index(b), len(tag)])
        m = d[rng.integers(0, len(d), size=(NB, len(d)))].mean(1); boots.append(m); pt.append(d.mean())
        per[b] = {"n": int(len(d)), "mean": float(d.mean()), "ci95": [float(np.quantile(m, .025)), float(np.quantile(m, .975))], "gain": int((d > 0).sum()), "harm": int((d < 0).sum())}
    m = np.mean(boots, axis=0)
    return {"x": x, "y": y, "benchmarks": bs, "mean": float(np.mean(pt)), "ci95": [float(np.quantile(m, .025)), float(np.quantile(m, .975))], "per_benchmark": per}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("out"); ap.add_argument("--cand"); ap.add_argument("--dual"); a = ap.parse_args()
    L = pd.read_csv(a.csv); L = L[L.labeled]; res = {"csv": a.csv, "n_labeled_series": int(L[L.arm == INC].shape[0])}
    for met in ("VUS", "AP"):
        piv = L.pivot_table(index=["benchmark", "series"], columns="arm", values=met); R = res[met] = {}
        tab = pd.DataFrame({arm: {**{b: piv.loc[b, arm].mean() for b in ALL11 if b in piv.index.get_level_values(0)},
                                  "TARGET": regime_mean(piv, arm, TARGET), "GUARD": regime_mean(piv, arm, GUARD), "ALL11": regime_mean(piv, arm, ALL11)} for arm in piv.columns}).T
        tab.to_csv(f"{a.out}_table_{met}.csv")
        if met == "VUS":
            if a.cand: cand = a.cand; res["candidate_source"] = "given (frozen from DEV)"
            else:
                g = tab.loc[GRID, "TARGET"]; best = g.max(); ties = [k for k in GRID if g[k] >= best - 1e-12]; cand = sorted(ties, key=n_dev)[0]
                res["candidate_source"] = "selected on this CSV by argmax TARGET VUS over the 160-arm grid"
            res["CAND_LOCAL"] = cand
        cand = res["CAND_LOCAL"]; parts = cand.split("|")
        R["incumbent"] = {k: float(tab.loc[INC, k]) for k in ("TARGET", "GUARD", "ALL11")}; R["candidate"] = {k: float(tab.loc[cand, k]) for k in ("TARGET", "GUARD", "ALL11")}
        refs = {"vs_INCUMBENT_OEWK": INC, "vs_FIXED": FIX, "vs_ORIG": "ORIG", "vs_DIFF": "DIFF", "vs_CHRONOS": "CHRONOS"}
        R["candidate_contrasts"] = {k: {reg: contrast(piv, cand, y, bs, k + reg) for reg, bs in (("TARGET", TARGET), ("GUARD", GUARD), ("ALL11", ALL11))} for k, y in refs.items() if y in piv.columns}
        abl = {}
        for i, name in enumerate(("feature", "memory", "scale", "row", "stitch")):
            if parts[i] != PROD[i]:
                rv = parts.copy(); rv[i] = PROD[i]; rv = "|".join(rv); abl[f"revert_{name}"] = {reg: contrast(piv, cand, rv, bs, name + reg) for reg, bs in (("TARGET", TARGET), ("GUARD", GUARD))}
        R["candidate_one_factor_reversions"] = abl
        # ledger: main effects of each factor on the grid (mean over all other factors), per regime
        G = tab.loc[GRID].copy(); G[["feat", "mem", "scale", "row", "stitch"]] = [k.split("|") for k in G.index]
        R["ledger_main_effects"] = {f: {lvl: {reg: float(G[G[f] == lvl][reg].mean()) for reg in ("TARGET", "GUARD", "ALL11")} for lvl in G[f].unique()} for f in ("feat", "mem", "scale", "row", "stitch")}
        R["ledger_readout_only_FINAL_OEWK"] = {k: {reg: float(tab.loc[k, reg] - tab.loc[INC, reg]) for reg in ("TARGET", "GUARD", "ALL11")} for k in GRID if k.startswith("FINAL|OEWK|")}
        R["ledger_feature_at_production_readout_OEWK"] = {f: {reg: float(tab.loc[f"{f}|OEWK|LMP|TOP25|MEAN", reg] - tab.loc[INC, reg]) for reg in ("TARGET", "GUARD", "ALL11")} for f in FEATS}
        R["ledger_feature_at_P_MAX_MEAN_OEWK"] = {f: {reg: float(tab.loc[f"{f}|OEWK|P|MAX|MEAN", reg] - tab.loc[INC, reg]) for reg in ("TARGET", "GUARD", "ALL11")} for f in FEATS}
        R["ledger_top10_TARGET"] = {k: float(v) for k, v in tab.loc[GRID, "TARGET"].sort_values(ascending=False).head(10).items()}
        R["ledger_top10_ALL11"] = {k: float(v) for k, v in tab.loc[GRID, "ALL11"].sort_values(ascending=False).head(10).items()}
        if "DIFF" in tab.index:
            gap = tab.loc["DIFF", "TARGET"] - tab.loc[INC, "TARGET"]; R["gap_closure_to_DIFF_TARGET"] = {"DIFF": float(tab.loc["DIFF", "TARGET"]), "best_grid_arm": float(tab.loc[GRID, "TARGET"].max()),
                                                                                           "fraction": float((tab.loc[GRID, "TARGET"].max() - tab.loc[INC, "TARGET"]) / gap) if gap > 0 else None}
        R["LN_confound_B6_minus_B6RAW_M0_prod"] = {reg: contrast(piv, "B6|M0|LMP|TOP25|MEAN", "B6RAW|M0|LMP|TOP25|MEAN", bs, "ln" + reg) for reg, bs in (("TARGET", TARGET), ("GUARD", GUARD))}
    if a.dual:
        D = pd.read_csv(a.dual); D = D[D.labeled]; res["DUAL"] = {}
        for met in ("VUS", "AP"):
            piv = D.pivot_table(index=["benchmark", "series"], columns="arm", values=met)
            res["DUAL"][met] = {arm: {reg: contrast(piv, arm, INC, bs, arm + reg) for reg, bs in (("TARGET", TARGET), ("GUARD", GUARD), ("ALL11", ALL11))} for arm in ("DUAL_MAX", "DUAL_MEAN")}
            res["DUAL"][met]["means"] = {arm: {reg: regime_mean(piv, arm, bs) for reg, bs in (("TARGET", TARGET), ("GUARD", GUARD), ("ALL11", ALL11))} for arm in piv.columns}
    json.dump(res, open(f"{a.out}_stats.json", "w"), indent=1); v = res["VUS"]
    print("CAND_LOCAL", res["CAND_LOCAL"], "| TARGET VUS cand", round(v["candidate"]["TARGET"], 4), "inc", round(v["incumbent"]["TARGET"], 4),
          "| d vs INC TARGET", json.dumps({k: v["candidate_contrasts"]["vs_INCUMBENT_OEWK"]["TARGET"][k] for k in ("mean", "ci95")}))
if __name__ == "__main__":
    main()
