"""E-CAUSE addendum contrasts (written AFTER the seal 92a1b3c and after DEV was read; disclosed in ECAUSE_FREEZE.md).
Reads the metric CSV only and reuses cf_stats.T (same units, same stratified bootstrap, same seed).
 1. dual-view attribution, protocol section 6: ZMEAN[tile view] - ZMEAN[extra standard view] (the sealed cf_stats.py
    reported each fusion against the incumbent but not this paired difference).
 2. triangulation of the span / density / context estimates from arms that already exist.
 3. candidate contrasts (candidate - incumbent, candidate - same arm with FINAL tokens).
 4. does the incumbent add anything to a numeric control (ZMEAN[numeric] - numeric alone).
Usage: python cf_addendum.py <cf_metrics_SET.csv> <out_prefix> [--candidate "<arm>"]"""
import argparse, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cf_stats import T, REG, CLASSES, INC, f
ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("out"); ap.add_argument("--candidate"); a = ap.parse_args()
df = pd.read_csv(a.csv); arms = set(df.arm.unique()); res = {"csv": a.csv, "candidate": a.candidate}
P = lambda cfg, ro="P", v=4: f("OEWK", ro, v, cfg)
Z = lambda x: f"ZMEAN[{x}]"
DUAL = {"tile_B_P_V1_minus_extra_view_A2_LMP": (Z(P("B", "P", 1)), Z(P("A2", "LMP"))), "tile_B_P_V1_minus_extra_view_A2_P": (Z(P("B", "P", 1)), Z(P("A2", "P"))),
        "magnified_U_P_V1_minus_extra_view_A2_LMP": (Z(P("U", "P", 1)), Z(P("A2", "LMP"))), "tile_B_P_V1_minus_magnified_U_P_V1": (Z(P("B", "P", 1)), Z(P("U", "P", 1))),
        "tile_B_P_V1_minus_depth_view_A_B6_P": (Z(P("B", "P", 1)), Z("A|B6|OEWK|P|V4"))}
TRI = {"span__U_P_minus_C_P__ctx60_same_pixels": (P("U"), P("C")), "span__D_P_minus_A_P__ctx240_density_and_PE_also_change": (P("D"), P("A")),
       "span__B_P_minus_B_H4__token_pooling": (P("B"), P("B", "H4")), "span__U_P_minus_U_H4__token_pooling": (P("U"), P("U", "H4")),
       "density__B_P_minus_U_P__span4": (P("B"), P("U")), "density__B_H4_minus_U_H4__pooled_span16": (P("B", "H4"), P("U", "H4")),
       "context__C_P_minus_A_P__1pxpt_blank_canvas": (P("C"), P("A")), "context__B_P_minus_D_P__4pxpt_tiled_PE": (P("B"), P("D")),
       "context_plus_span__U_P_minus_A_P": (P("U"), P("A")), "scale__A_P_minus_A_LMP": (P("A"), P("A", "LMP")), "scale__B_P_minus_B_LMP": (P("B"), P("B", "LMP")),
       "views__A_LMP_V4_minus_V1": (P("A", "LMP"), P("A", "LMP", 1)), "views__B_P_V4_minus_V1": (P("B"), P("B", "P", 1))}
NUMFUS = {k: (Z(k), k) for k in ("DIFF", "NK4R", "CHRONOS")}
for met in ("AP", "EVT", "APT"):
    t = T(df, met); R = res[met] = {}
    for rn in list(REG) + CLASSES:
        cl = REG.get(rn, [rn]); D = R[rn] = {}
        D["dual_attribution"] = {k: t.con(x, y, cl) for k, (x, y) in DUAL.items() if x in arms and y in arms}
        D["triangulation"] = {k: t.con(x, y, cl) for k, (x, y) in TRI.items() if x in arms and y in arms}
        D["incumbent_added_to_numeric"] = {k: t.con(x, y, cl) for k, (x, y) in NUMFUS.items() if x in arms}
        if a.candidate:
            c = a.candidate; D["candidate"] = {"mean": t.mean(c, cl), "incumbent_mean": t.mean(INC, cl), "minus_incumbent": t.con(c, INC, cl),
                                               "minus_same_arm_FINAL": t.con(c, c.replace("|B6|", "|FINAL|"), cl), "minus_A_B6_P_V4": t.con(c, "A|B6|OEWK|P|V4", cl)}
json.dump(res, open(f"{a.out}_addendum.json", "w"), indent=1)
fm = lambda c: f"{c['mean']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]"
for sec in ("dual_attribution", "triangulation", "incumbent_added_to_numeric"):
    print("==", sec, "(AP, R_PT)")
    for k, v in res["AP"]["R_PT"][sec].items(): print("  ", k, fm(v))
if a.candidate:
    for rn in REG: print("CAND-INC", rn, fm(res["AP"][rn]["candidate"]["minus_incumbent"]))
