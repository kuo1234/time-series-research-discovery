"""E-CAUSE statistics (ECAUSE_PROTOCOL.md sections 5-8). CPU, reads the metric CSV only.
Unit of inference = base series (family x seed), paired across arms; a regime value = mean over the regime's classes within a
base; CI = percentile bootstrap over bases, stratified by family (10,000 resamples, seed 20261115).
Usage: python cf_stats.py <cf_metrics_SET.csv> <out_prefix> [--candidate "<arm>"]"""
import argparse, json
import numpy as np, pandas as pd
REG = {"R_PT": ["SPK1_HI", "SPK4_HI"], "R_PT_LO": ["SPK1_LO", "SPK4_LO"], "R_SHAPE4": ["STK4", "REV4"], "R_MID": ["SPK16_LO", "SPK16_HI", "STK16", "REV16"],
       "R_LONG": ["SPK64_LO", "SPK64_HI", "STK64", "REV64"]}
CLASSES = [c for v in REG.values() for c in v]; FAMS = ("MSEAS", "ARSM", "QPER"); SEED, NB = 20261115, 10000
INC = "A|FINAL|OEWK|LMP|V4"; NUM = ["DIFF", "NK4R", "NK4Z", "NK16R", "NK16Z", "NK60R", "NK60Z", "CHRONOS"]
f = lambda m, ro, v=4, cfg="A", feat="FINAL": f"{cfg}|{feat}|{m}|{ro}|V{v}"
# primary path: one factor per step.  scale readout -> encoder context -> patch time span (magnification, no new pixel
# information) -> rendering density (new pixel information at fixed patch span and context)
PATH = [("A_LMP", f("OEWK", "LMP")), ("A_P", f("OEWK", "P")), ("C_P", f("OEWK", "P", cfg="C")), ("U_P", f("OEWK", "P", cfg="U")), ("B_P", f("OEWK", "P", cfg="B"))]
STEPS = [("S_scale", "A_P", "A_LMP"), ("S_ctx", "C_P", "A_P"), ("S_span", "U_P", "C_P"), ("S_dens", "B_P", "U_P")]
# secondary estimates of the span/density split (token pooling instead of magnification) and of context at 4 px/pt
ALT = [("C_P", f("OEWK", "P", cfg="C")), ("B_H4", f("OEWK", "H4", cfg="B")), ("B_P", f("OEWK", "P", cfg="B")), ("D_P", f("OEWK", "P", cfg="D")), ("U_H4", f("OEWK", "H4", cfg="U"))]
ALT_STEPS = [("S_dens_pooled_span16", "B_H4", "C_P"), ("S_span_pooled_16_to_4", "B_P", "B_H4"), ("S_ctx_at_rho4_240_to_60", "B_P", "D_P"), ("S_magnify_pooled_back_span16", "U_H4", "C_P")]
class T:
    def __init__(s, df, met):
        s.p = df.pivot_table(index=["family", "seed"], columns=["cls", "arm"], values=met); s.fam = s.p.index.get_level_values(0).to_numpy()
        rng = np.random.default_rng([SEED, len(met)]); idx = []
        for fm in FAMS:
            w = np.flatnonzero(s.fam == fm); idx.append(w[rng.integers(0, len(w), size=(NB, len(w)))])
        s.boot = np.concatenate(idx, axis=1)
    def vec(s, arm, classes): return np.mean([s.p[(c, arm)].to_numpy() for c in classes], axis=0)
    def mean(s, arm, classes): return float(s.vec(arm, classes).mean())
    def con(s, x, y, classes):
        d = s.vec(x, classes) - s.vec(y, classes); m = d[s.boot].mean(1)
        return {"mean": float(d.mean()), "ci95": [float(np.quantile(m, .025)), float(np.quantile(m, .975))], "n": int(len(d)), "gain": int((d > 0).sum()), "harm": int((d < 0).sum()),
                "by_family": {fm: float(d[s.fam == fm].mean()) for fm in FAMS}}
    def share(s, x, y, tot_x, tot_y, classes):
        d = s.vec(x, classes) - s.vec(y, classes); t = s.vec(tot_x, classes) - s.vec(tot_y, classes); r = d[s.boot].mean(1) / t[s.boot].mean(1)
        return {"share": float(d.mean() / t.mean()), "ci95": [float(np.quantile(r, .025)), float(np.quantile(r, .975))]}
def label(c, sh):
    lo, hi = c["ci95"]
    if hi < 0: return "ADVERSE"
    if lo <= 0 or sh["share"] < 0.10: return "NEGLIGIBLE"
    return "PRIMARY_CAUSE" if sh["share"] >= 0.50 else ("CONTRIBUTOR" if sh["share"] >= 0.20 else "MINOR")
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("out"); ap.add_argument("--candidate"); a = ap.parse_args()
    df = pd.read_csv(a.csv); arms = set(df.arm.unique()); res = {"csv": a.csv, "n_bases": int(df.groupby(["family", "seed"]).ngroups), "candidate": a.candidate}
    for met in ("AP", "EVT", "APT"):
        t = T(df, met); R = res[met] = {}
        tab = pd.DataFrame({arm: {**{c: t.mean(arm, [c]) for c in CLASSES}, **{r: t.mean(arm, cl) for r, cl in REG.items()}} for arm in sorted(arms)}).T; tab.to_csv(f"{a.out}_table_{met}.csv")
        named = dict(PATH); alt = dict(ALT)
        R["gates"] = {"GV1_DIFF_minus_INC_R_PT": t.con("DIFF", INC, REG["R_PT"]), "GV2_tile_minus_window_LMP_V1_R_PT": t.con(f("OEWK", "LMP", 1, "B"), f("OEWK", "LMP", 1), REG["R_PT"])}
        R["decomposition"] = {}
        for rn, cl in REG.items():
            D = R["decomposition"][rn] = {"levels": {k: t.mean(v, cl) for k, v in PATH}, "total": t.con(named["B_P"], named["A_LMP"], cl), "steps": {}, "alt_levels": {k: t.mean(v, cl) for k, v in ALT if v in arms}, "alt_steps": {}}
            for sn, x, y in STEPS:
                c = t.con(named[x], named[y], cl); sh = t.share(named[x], named[y], named["B_P"], named["A_LMP"], cl); D["steps"][sn] = {**c, **{"share": sh["share"], "share_ci95": sh["ci95"]}, "label": label(c, sh)}
            for sn, x, y in ALT_STEPS:
                if alt[x] in arms and alt[y] in arms: D["alt_steps"][sn] = t.con(alt[x], alt[y], cl)
            D["views"] = {k: t.con(f("OEWK", ro, 4, cfg), f("OEWK", ro, 1, cfg), cl) for k, cfg, ro in (("A_LMP", "A", "LMP"), ("A_P", "A", "P"), ("C_P", "C", "P"), ("U_P", "U", "P"), ("B_P", "B", "P"))}
            D["views_same_phase_4_minus_1"] = {ro: t.con(f("OEWK", ro, 4, "AS"), f("OEWK", ro, 1, "A"), cl) for ro in ("LMP", "P")}
            D["phase_diversity_at_4_views"] = {ro: t.con(f("OEWK", ro, 4, "A"), f("OEWK", ro, 4, "AS"), cl) for ro in ("LMP", "P")}
            D["scale_in_each_config_V4"] = {cfg: {ro: t.con(f("OEWK", ro, 4, cfg), f("OEWK", "P", 4, cfg), cl) for ro in ("LMP", "H2", "H4")} for cfg in ("A", "C", "U", "B")}
            D["memory_rule_FIXED_minus_OEWK"] = {k: t.con(v.replace("|OEWK|", "|FIXED|"), v, cl) for k, v in PATH}
            D["depth_B6_minus_FINAL"] = {k: t.con(f("OEWK", ro, 4, cfg, "B6"), f("OEWK", ro, 4, cfg), cl) for k, cfg, ro in (("A_LMP", "A", "LMP"), ("A_P", "A", "P"), ("B_P", "B", "P"))}
            D["depth_view_vs_short_context"] = t.con(f("OEWK", "P", 4, "A", "B6"), f("OEWK", "P", 4, "C"), cl)
            D["bank_dense_minus_matched_B"] = {ro: t.con(f"B_DB|FINAL|OEWK|{ro}|V4", f("OEWK", ro, 4, "B"), cl) for ro in ("P",)}
            D["ORIG_FIXED_OEWK"] = {"ORIG": t.mean("ORIG", cl), "FIXED": t.mean(f("FIXED", "LMP"), cl), "OEWK": t.mean(INC, cl)}
            D["dual"] = {x: {"ZMEAN_minus_INC": t.con(x, INC, cl), "second_view_alone": t.mean(x[6:-1], cl)} for x in sorted(arms) if x.startswith("ZMEAN[")}
            D["dual_zmax"] = {x: t.con(x, INC, cl) for x in sorted(arms) if x.startswith("ZMAX[")}
            D["numeric"] = {k: t.mean(k, cl) for k in NUM if k in arms}
        R["replaceability"] = {}
        vit = [INC, f("OEWK", "P", 4, "B"), "ZMEAN[B|FINAL|OEWK|P|V1]"] + ([a.candidate] if a.candidate else [])
        for c in CLASSES + list(REG):
            cl = REG.get(c, [c]); best = max((k for k in NUM if k in arms), key=lambda k: t.mean(k, cl))
            R["replaceability"][c] = {"best_numeric": best, "best_numeric_mean": t.mean(best, cl), "vit": {v: {"mean": t.mean(v, cl), "minus_best_numeric": t.con(v, best, cl)} for v in vit if v in arms}}
    json.dump(res, open(f"{a.out}_stats.json", "w"), indent=1); D = res["AP"]["decomposition"]["R_PT"]
    print("GATES", {k: (round(v["mean"], 4), [round(x, 4) for x in v["ci95"]]) for k, v in res["AP"]["gates"].items()})
    print("R_PT AP levels", {k: round(v, 4) for k, v in D["levels"].items()}, "total", round(D["total"]["mean"], 4), [round(x, 4) for x in D["total"]["ci95"]])
    for k, v in D["steps"].items(): print("  ", k, round(v["mean"], 4), [round(x, 4) for x in v["ci95"]], "share", round(v["share"], 3), v["label"])
if __name__ == "__main__":
    main()
