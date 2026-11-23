"""Q-BF statistics and the single pre-registered decision (FUSION_PROTOCOL.md sections 5-6).
Usage: python qbf_stats.py <METRICS_DIR> <OUT>"""
import json, pathlib, sys
import numpy as np, pandas as pd
MD, OUT = (pathlib.Path(a).resolve() for a in sys.argv[1:3])
NY = ["NAB_Art", "NAB_AdEx", "NAB_AWS", "NAB_Traffic", "NAB_Tweets", "MSL", "SMAP"]; NAB = NY[:5]; NASA = ["MSL", "SMAP"]
SEED, NB, MARGIN, LOC_MARGIN = 9841, 10000, -0.02, -0.05
L1 = 1 - 0.05 / 3                                     # Bonferroni-3 two-sided 98.33 %
PRIMARY = ["VUS", "EVT", "AP"]; METRICS = ["VUS", "AP", "AP8", "EVT"]
CMP = ["INC", "A16_RAW", "A240_RAW", "RAW_APk3_ovl", "FP", "FIXED", "DIFF", "CHRONOS", "MP", "B240_RAW", "A60_RAW"]
LCLS = [(16, "L<=16"), (60, "L17-60"), (240, "L61-240"), (10 ** 12, "L>240")]


def lcls(L): return next(n for t, n in LCLS if L <= t)
def ci(x, level): a = (1 - level) / 2; return [float(np.quantile(x, a)), float(np.quantile(x, 1 - a))]


def ew(d, lv, bs=NY): return float(np.mean([d[lv == b].mean() for b in bs if (lv == b).any()]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = pd.read_csv(MD / "qbf_per_series_arm_DEV.csv"); E = pd.read_csv(MD / "qbf_per_event_arm_DEV.csv")
    Ls = L[L.labeled]; res = {"n_series_labeled": int(Ls[["benchmark", "series"]].drop_duplicates().shape[0])}
    W = {m: Ls.pivot_table(index=["benchmark", "series"], columns="arm", values=m, aggfunc="first") for m in METRICS}
    idx = W["VUS"].index; lv = idx.get_level_values(0).to_numpy()
    for m in METRICS:
        W[m] = W[m].loc[idx]; assert not W[m][["MIX"] + CMP].isna().any().any(), f"missing {m}"
    rng = np.random.default_rng(SEED); groups = {b: np.flatnonzero(lv == b) for b in NY}
    BI = [{b: rng.choice(g, len(g)) for b, g in groups.items() if len(g)} for _ in range(NB)]

    def boot(d, bs=NY): return np.array([np.mean([d[bi[b]].mean() for b in bs if b in bi]) for bi in BI])

    def contrast(m, a, b, levels=(0.95,)):
        d = (W[m][a] - W[m][b]).to_numpy(); bt = boot(d); o = dict(a=a, b=b, metric=m, est=ew(d, lv), n_series=int(len(d)),
                                                               n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()), p_boot=float(min(1, 2 * min((bt <= 0).mean(), (bt >= 0).mean()))))
        for lvl in levels: o[f"ci{round(lvl * 100, 2)}"] = ci(bt, lvl)
        return o

    # ---------------- primary: MIX - INC
    prim = {m: contrast(m, "MIX", "INC", (L1, 0.95)) for m in PRIMARY}
    k98 = f"ci{round(L1 * 100, 2)}"
    for m in PRIMARY: prim[m]["noninferior"] = bool(prim[m][k98][0] > MARGIN); prim[m]["harm"] = bool(prim[m][k98][1] < 0)
    # localisation: pooled fraction of events whose window argmax falls inside the event (LOCERR == 0)
    Ev = E.merge(Ls[["benchmark", "series"]].drop_duplicates(), on=["benchmark", "series"])
    meta = Ev[Ev.arm == "INC"][["benchmark", "series", "ev", "L", "amp"]].copy()
    meta["Lc"] = meta.L.map(lcls); meta["Ac"] = np.where(meta.amp.isna(), "NA", np.where(meta.amp >= 3, "AMP", "SHAPE"))
    Ev = Ev.drop(columns=["L", "amp"]).merge(meta, on=["benchmark", "series", "ev"], validate="many_to_one")
    assert (Ev.groupby("arm").size() == len(meta)).all()
    ser = Ev[["benchmark", "series"]].drop_duplicates().reset_index(drop=True); sidx = {tuple(r): i for i, r in enumerate(ser.to_numpy())}
    rng3 = np.random.default_rng(SEED + 2); sb = {b: np.flatnonzero(ser.benchmark.to_numpy() == b) for b in NY}
    SBI = [np.concatenate([rng3.choice(g, len(g)) for g in sb.values() if len(g)]) for _ in range(NB)]

    def ev_pair(sub, a, b, col):
        wa = sub[sub.arm == a].set_index(["benchmark", "series", "ev"])[col]; wb = sub[sub.arm == b].set_index(["benchmark", "series", "ev"])[col].loc[wa.index]
        if col == "locerr": wa, wb = (wa == 0).astype(float), (wb == 0).astype(float)
        d = (wa - wb).to_numpy(); s_id = np.array([sidx[(i[0], i[1])] for i in wa.index])
        if not len(d): return None
        per = np.bincount(s_id, weights=d, minlength=len(ser)); cnt = np.bincount(s_id, minlength=len(ser))
        bt = np.array([per[ix].sum() / max(cnt[ix].sum(), 1) for ix in SBI])
        return dict(n_events=int(len(d)), n_series=int((cnt > 0).sum()), a_mean=float(wa.mean()), b_mean=float(wb.mean()), est=float(d.mean()), ci95=ci(bt, 0.95))

    loc = ev_pair(Ev, "MIX", "INC", "locerr")
    loc["per_benchmark"] = {b: ev_pair(Ev[Ev.benchmark == b], "MIX", "INC", "locerr") for b in NY}
    loc["benchmark_equal_weight_est"] = float(np.mean([v["est"] for v in loc["per_benchmark"].values() if v]))
    loc["guardrail_pass"] = bool(loc["est"] >= LOC_MARGIN); loc["harm"] = bool(loc["est"] < LOC_MARGIN and loc["ci95"][1] < 0)
    res["primary"] = {"MIX_minus_INC": prim, "localisation_MIX_minus_INC": loc, "margin": MARGIN, "loc_margin": LOC_MARGIN, "level": L1}
    # ---------------- complementarity and existing fusion (95 %)
    comp = {f"MIX-{x}": {m: contrast(m, "MIX", x) for m in METRICS} for x in ("A16_RAW", "A240_RAW", "RAW_APk3_ovl")}
    c1 = comp["MIX-A16_RAW"]["VUS"]["ci95.0"]; c2 = comp["MIX-A240_RAW"]["EVT"]["ci95.0"]
    dominated = any(all(comp[f"MIX-{x}"][m]["ci95.0"][1] < 0 for m in ("VUS", "EVT")) for x in ("A16_RAW", "A240_RAW"))
    comp_lbl = ("COMPLEMENTARITY_REFUTED" if (c1[1] < 0 or c2[1] < 0 or dominated) else
                "COMPLEMENTARITY_SUPPORTED" if (c1[0] > 0 and c2[0] > 0) else "COMPLEMENTARITY_INCONCLUSIVE")
    ex = comp["MIX-RAW_APk3_ovl"]; lo = {m: ex[m]["ci95.0"][0] for m in ("VUS", "EVT")}; hi = {m: ex[m]["ci95.0"][1] for m in ("VUS", "EVT")}
    better = any(v > 0 for v in lo.values()); worse = any(v < 0 for v in hi.values())
    ex_lbl = "TRADEOFF" if (better and worse) else "BETTER" if better else "WORSE" if worse else "NOT_DISTINGUISHED"
    res["complementarity"] = {"contrasts": comp, "C1_MIX-A16_RAW_VUS_ci95": c1, "C2_MIX-A240_RAW_EVT_ci95": c2, "dominated_by_single_arm": dominated,
                              "label": comp_lbl, "vs_RAW_APk3_ovl": ex_lbl}
    # ---------------- source robustness of primary contrasts
    rob = {}; rng2 = np.random.default_rng(SEED + 1)
    for m in PRIMARY:
        for b in ("INC", "A16_RAW", "A240_RAW"):
            d = (W[m]["MIX"] - W[m][b]).to_numpy(); means = np.array([d[lv == x].mean() for x in NY])
            cl = np.array([means[rng2.integers(0, 7, 7)].mean() for _ in range(NB)])
            perb = {}
            for x in NY:
                v = d[lv == x]; bt = np.array([v[rng2.integers(0, len(v), len(v))].mean() for _ in range(2000)])
                perb[x] = dict(n=int(len(v)), est=float(v.mean()), ci95=ci(bt, 0.95))
            lobo = {x: ew(d, lv, [c for c in NY if c != x]) for x in NY}
            rob[f"{m}:MIX-{b}"] = dict(per_benchmark=perb, lobo=lobo, lobo_min=min(lobo.values()), lobo_max=max(lobo.values()), cluster_boot_ci95=ci(cl, 0.95),
                                      NAB_ew=ew(d, lv, NAB), NASA_ew=ew(d, lv, NASA), NAB_ci95=ci(boot(d, NAB), 0.95), NASA_ci95=ci(boot(d, NASA), 0.95),
                                      series_pooled=float(d.mean()))
    res["robustness"] = rob
    sens = []
    for m in PRIMARY:
        r = rob[f"{m}:MIX-INC"]
        if r["cluster_boot_ci95"][0] < MARGIN: sens.append(f"{m}:cluster_lb")
        if r["lobo_min"] < MARGIN: sens.append(f"{m}:lobo_min")
        if min(r["NAB_ew"], r["NASA_ew"]) < MARGIN: sens.append(f"{m}:NAB_or_NASA_point")
    res["source_robustness"] = {"label": "SOURCE_SENSITIVE" if sens else "SOURCE_STABLE", "triggers": sens}
    # ---------------- decision (single, ordered)
    tech = False                                          # metrics stage exits 7 before stats on any technical failure
    ni = all(prim[m]["noninferior"] for m in PRIMARY)
    harm = any(prim[m]["harm"] for m in PRIMARY) or loc["harm"]
    if tech: v = "TECHNICAL_COMPARISON_BLOCKED"
    elif ni and loc["guardrail_pass"] and comp_lbl != "COMPLEMENTARITY_REFUTED" and ex_lbl != "WORSE": v = "NUMERIC_FUSION_CANDIDATE_SUPPORTED"
    elif harm or comp_lbl == "COMPLEMENTARITY_REFUTED" or ex_lbl == "WORSE": v = "NUMERIC_FUSION_INSUFFICIENT"
    else: v = "INCONCLUSIVE"
    res["decision"] = {"VERDICT": v, "noninferior_all3": ni, "loc_guardrail": loc["guardrail_pass"], "harm": harm, "complementarity": comp_lbl,
                       "vs_existing_fusion": ex_lbl, "source_robustness": res["source_robustness"]["label"]}
    # ---------------- secondary descriptive (95 %, all metrics)
    res["secondary"] = {m: [contrast(m, "MIX", x) for x in CMP] for m in METRICS}
    res["arm_means"] = {m: {a: ew(W[m][a].to_numpy(), lv) for a in ["MIX"] + CMP} for m in METRICS}
    res["arm_means_by_source"] = {m: {s: {a: ew(W[m][a].to_numpy(), lv, g) for a in ["MIX"] + CMP} for s, g in (("NAB", NAB), ("NASA", NASA))} for m in METRICS}
    # ---------------- event strata
    strata = {}
    for key, sub in [("ALL", Ev)] + [(f"len:{c}", Ev[Ev.Lc == c]) for _, c in LCLS] + [(f"amp:{c}", Ev[Ev.Ac == c]) for c in ("AMP", "SHAPE", "NA")] + \
                    [(f"len:{lc}|amp:{ac}", Ev[(Ev.Lc == lc) & (Ev.Ac == ac)]) for _, lc in LCLS for ac in ("AMP", "SHAPE")] + \
                    [(f"src:{s}", Ev[Ev.benchmark.isin(g)]) for s, g in (("NAB", NAB), ("NASA", NASA))]:
        if not len(sub): continue
        strata[key] = {"n_events": int((sub.arm == "INC").sum()),
                       "mean_evt_auc": {a: float(sub[sub.arm == a].evt_auc.mean()) for a in ["MIX"] + CMP},
                       "frac_inside": {a: float((sub[sub.arm == a].locerr == 0).mean()) for a in ["MIX"] + CMP},
                       "median_locerr": {a: float(sub[sub.arm == a].locerr.median()) for a in ["MIX"] + CMP},
                       "EVT_MIX_minus": {x: ev_pair(sub, "MIX", x, "evt_auc") for x in ("INC", "A16_RAW", "A240_RAW", "RAW_APk3_ovl")},
                       "INSIDE_MIX_minus": {x: ev_pair(sub, "MIX", x, "locerr") for x in ("INC", "A16_RAW", "A240_RAW", "RAW_APk3_ovl")}}
    res["event_strata"] = strata
    sgn = np.sign(prim["VUS"]["est"]); flags = []
    for key, st in strata.items():
        for col in ("EVT_MIX_minus", "INSIDE_MIX_minus"):
            r = st[col]["INC"]
            if r and r["n_events"] >= 10 and abs(r["est"]) >= 0.05 and ((sgn >= 0 and r["ci95"][1] < 0) or (sgn < 0 and r["ci95"][0] > 0)):
                flags.append(dict(stratum=key, metric=col, **r))
    res["hidden_regression_flags"] = flags
    res["event_counts"] = {"by_len": meta.Lc.value_counts().to_dict(), "by_amp": meta.Ac.value_counts().to_dict(), "by_benchmark": meta.benchmark.value_counts().to_dict(), "total": int(len(meta))}
    json.dump(res, open(OUT / "qbf_stats.json", "w"), indent=1, default=float)
    print("QBF_STATS_DONE", json.dumps(res["decision"]))
    for m in PRIMARY:
        p = prim[m]; print(f"MIX-INC {m}: {p['est']:+.4f} 98.33%[{p[k98][0]:+.4f},{p[k98][1]:+.4f}] 95%[{p['ci95.0'][0]:+.4f},{p['ci95.0'][1]:+.4f}] NI={p['noninferior']}")
    print(f"LOC inside MIX-INC: {loc['est']:+.4f} [{loc['ci95'][0]:+.4f},{loc['ci95'][1]:+.4f}] MIX {loc['a_mean']:.3f} INC {loc['b_mean']:.3f}")
    print("COMP", comp_lbl, "C1", c1, "C2", c2, "vsRAWAPk3", ex_lbl, "ROBUST", res["source_robustness"])


if __name__ == "__main__":
    main()
