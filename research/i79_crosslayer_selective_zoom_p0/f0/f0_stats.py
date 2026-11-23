"""Issue #79 F0 statistics + frozen decision (F0_PROTOCOL.md v2 §6). Reads phaseA/series.csv, phaseB/per_event.csv,
phaseB/per_series_metrics.csv. Writes stats/{f0_decision.json, m1_aggregates.csv, contrasts.csv, m2_recall.csv, coverage.csv}.
Usage: python f0_stats.py <OUT> [B]"""
import json, pathlib, sys
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import f0_core as fc
OUT = pathlib.Path(sys.argv[1]).resolve(); B = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
BENCH = ["A1", "A2", "A3", "A4", "MSL", "NAB_AWS", "NAB_AdEx", "NAB_Art", "NAB_Traffic", "NAB_Tweets", "SMAP"]
ROUT = fc.CONT + ["R_RAND"]
ANALYSES = {  # name: (grid, defn, stratum, split, bench subset)
    "PRIMARY": ("G0", "exact", "ALL", None, BENCH), "DEV": ("G0", "exact", "ALL", "DEV", BENCH), "HOLD": ("G0", "exact", "ALL", "HOLD", BENCH),
    "G30": ("G30", "exact", "ALL", None, BENCH), "PM8": ("G0", "pm8", "ALL", None, BENCH),
    "L1_4": ("G0", "exact", "L1_4", None, BENCH), "L5_16": ("G0", "exact", "L5_16", None, BENCH), "L17p": ("G0", "exact", "L17p", None, BENCH),
    "YAHOO": ("G0", "exact", "ALL", None, [b for b in BENCH if b in fc.YAHOO]), "NONYAHOO": ("G0", "exact", "ALL", None, [b for b in BENCH if b not in fc.YAHOO]),
    "G30_PM8": ("G30", "pm8", "ALL", None, BENCH)}
def main():
    SR = pd.read_csv(OUT / "phaseA" / "series.csv"); EV = pd.read_csv(OUT / "phaseB" / "per_event.csv")
    MT = pd.read_csv(OUT / "phaseB" / "per_series_metrics.csv").merge(SR[["benchmark", "series", "split"]], on=["benchmark", "series"])
    so = OUT / "stats"; so.mkdir(exist_ok=True)
    # ---- coverage (N/A accounting) ----
    cov = []
    for b in BENCH:
        e = EV[EV.benchmark == b]; r = dict(benchmark=b, n_series=int((SR.benchmark == b).sum()), n_events=len(e))
        for d in ("exact", "pm8"):
            r[f"{d}_rescuable"] = int(e[f"{d}_rescuable"].sum()) if len(e) else 0
            for g in fc.GRIDS:
                for st in ("mapped", "tail_lost", "tile_not_in_miss"): r[f"{d}_{g}_{st}"] = int((e[f"{d}_{g}_status"] == st).sum()) if len(e) else 0
        m = MT[(MT.benchmark == b) & (MT.grid == "G0") & (MT.defn == "exact") & (MT.stratum == "ALL")]
        r["eligible_series_primary"] = int(np.isfinite(m.M1_R_D6).sum()); r["primary_status"] = "OK" if r["eligible_series_primary"] else "N/A"
        cov.append(r)
    COV = pd.DataFrame(cov); COV.to_csv(so / "coverage.csv", index=False)
    yah = COV.benchmark.isin(fc.YAHOO)
    mapped = int(COV.exact_G0_mapped.sum()); mapped_ny = int(COV.loc[~yah, "exact_G0_mapped"].sum()); elig = int(COV.eligible_series_primary.sum())
    gate0 = dict(rescuable_exact=int(COV.exact_rescuable.sum()), mapped_exact_G0=mapped, mapped_exact_G0_nonyahoo=mapped_ny, eligible_series=elig,
                 eligible_benchmarks=int((COV.eligible_series_primary > 0).sum()), na_benchmarks=COV.loc[COV.eligible_series_primary == 0, "benchmark"].tolist())
    gate0["identifiable"] = bool(mapped >= 30 and elig >= 10); gate0["yahoo_only_scope"] = bool(mapped_ny < 30)
    # ---- M1 aggregates + contrasts ----
    aggrows, conrows, res = [], [], {}
    for name, (g, d, st, sp, bs) in ANALYSES.items():
        m = MT[(MT.grid == g) & (MT.defn == d) & (MT.stratum == st) & MT.benchmark.isin(bs)]
        if sp: m = m[m.split == sp]
        m = m[np.isfinite(m.M1_R_D6)]
        for r in ROUT:
            v, per = fc.agg(m, f"M1_{r}", bs); aggrows.append(dict(analysis=name, router=r, M1=v, n_series=int(np.isfinite(m[f"M1_{r}"]).sum()), n_bench=len(per)))
        ys = [r for r in ROUT if r != "R_D6"]; C, used = fc.boot_contrasts(m, "R_D6", ys, bs, name, B) if len(m) else ({y: dict(point=np.nan, n_series=0, n_bench=0) for y in ys}, [])
        C2, _ = fc.boot_contrasts(m, "R_D6rank", fc.PRIMARY_FAMILY + ["R_B6"], bs, name + "_rank", B) if len(m) else ({}, [])
        if name == "PRIMARY" and len(m):
            hp = fc.holm({y: C[y]["p_one_sided"] for y in fc.PRIMARY_FAMILY})
            for y in fc.PRIMARY_FAMILY: C[y]["p_holm"] = hp[y]
        for x, CC in (("R_D6", C), ("R_D6rank", C2)):
            for y, c in CC.items():
                conrows.append(dict(analysis=name, x=x, y=y, **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in c.items() if k != "_bt"}))
        res[name] = C
    pd.DataFrame(aggrows).to_csv(so / "m1_aggregates.csv", index=False); CON = pd.DataFrame(conrows); CON.to_csv(so / "contrasts.csv", index=False)
    # ---- M2 recall@rho ----
    m2 = []
    for g in fc.GRIDS:
        for d in ("exact", "pm8"):
            m = MT[(MT.grid == g) & (MT.defn == d) & (MT.stratum == "ALL")]
            for rho in fc.RHOS:
                for r in fc.CONT + ["R_PER", "R_RAND"]:
                    v, per = fc.agg(m, f"M2_{r}_{int(rho*100)}", BENCH); m2.append(dict(grid=g, defn=d, rho=rho, router=r, recall=v, n_bench=len(per)))
    pd.DataFrame(m2).to_csv(so / "m2_recall.csv", index=False)
    # ---- frozen decision ----
    P = res["PRIMARY"]; cond = {}
    def pt(a, y): return res[a].get(y, {}).get("point", np.nan)
    cond["C1"] = {y: dict(point=P[y]["point"], p_holm=P[y].get("p_holm"), ok=bool(np.isfinite(P[y]["point"]) and P[y]["point"] >= 0.05 and P[y].get("p_holm", 1) < fc.ALPHA1)) for y in fc.PRIMARY_FAMILY}
    cond["C2"] = dict(point=P["R_B6"]["point"], p=P["R_B6"].get("p_one_sided"), ok=bool(np.isfinite(P["R_B6"]["point"]) and P["R_B6"]["point"] >= 0.03 and P["R_B6"].get("p_one_sided", 1) < fc.ALPHA1))
    cond["C3"] = {a: {y: pt(a, y) for y in fc.COND34} for a in ("DEV", "HOLD", "G30", "PM8")}
    c3ok = all(np.isfinite(v) and v > 0 for a in cond["C3"].values() for v in a.values())
    cond["C4"] = {y: pt("L5_16", y) for y in fc.COND34}; c4ok = all(np.isfinite(v) and v >= 0 for v in cond["C4"].values())
    h1 = all(c["ok"] for c in cond["C1"].values()) and cond["C2"]["ok"] and c3ok and c4ok
    if not gate0["identifiable"]: verdict = "F0_NOT_IDENTIFIABLE_ON_READ_DATA"
    elif not h1: verdict = "F0_H1_FAIL / NO_CROSSLAYER_ROUTING_ADVANTAGE"
    else: verdict = "RETROSPECTIVE_SIGNAL_FOUND_EXPLORATORY"
    tags = (["YAHOO_ONLY_SCOPE"] if gate0["yahoo_only_scope"] else []) + ["RETROSPECTIVE_ORACLE_SCORING_DIAGNOSTIC", "NOT_STREAMING_DEPLOYABLE"]
    pred = dict(P1_C1_fails_on_SCALE_or_SC=bool(not cond["C1"]["R_SCALE"]["ok"] or not cond["C1"]["R_SC"]["ok"]), P2_yahoo_only_scope=gate0["yahoo_only_scope"])
    dec = dict(verdict=verdict, tags=tags, gate0=gate0, h1_pass=bool(h1), c3_ok=bool(c3ok), c4_ok=bool(c4ok), conditions=cond, frozen_predictions_held=pred, B=B)
    json.dump(dec, open(so / "f0_decision.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("F0_VERDICT", verdict, tags)
if __name__ == "__main__": main()
