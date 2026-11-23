"""Q-B statistics and pre-registered decision (QB_PROTOCOL.md sections 5-6).
Usage: python qb_stats.py <METRICS_DIR> <SCORE_OUT> <OUT>"""
import json, pathlib, sys
import numpy as np, pandas as pd
MD, SO, OUT = (pathlib.Path(a).resolve() for a in sys.argv[1:4])
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import qb_common as q
NY = ["NAB_Art", "NAB_AdEx", "NAB_AWS", "NAB_Traffic", "NAB_Tweets", "MSL", "SMAP"]
NAB = NY[:5]; NASA = ["MSL", "SMAP"]
SEED, NB, DELTA = 9201, 10000, 0.02
METRICS = ["VUS", "AP", "AP8", "EVT"]
PRIMARY_A = [("FP", "A16_RAW"), ("FP", "A16_ZN")]
PRIMARY_B = [("INC", a) for a in q.ARMS_B]
LCLS = [(16, "L<=16"), (60, "L17-60"), (240, "L61-240"), (10 ** 12, "L>240")]


def lcls(L):
    return next(n for t, n in LCLS if L <= t)


def wide(Ls, metric):
    return Ls.pivot_table(index=["benchmark", "series"], columns="arm", values=metric)


def boot_idx(P, rng):
    """stratified within-benchmark resample of series; returns list of index arrays (one per bootstrap draw)."""
    groups = {b: np.flatnonzero(P.index.get_level_values(0) == b) for b in NY}
    return [{b: rng.choice(g, len(g), replace=True) for b, g in groups.items() if len(g)} for _ in range(NB)]


def ew(d, P, sel=None):
    """equal-weight mean over benchmarks of per-benchmark mean of vector d (aligned with P rows)."""
    bs = sel if sel is not None else NY; lv = P.index.get_level_values(0)
    return float(np.mean([d[lv == b].mean() for b in bs if (lv == b).any()]))


def ew_boot(d, P, BI, bs=None):
    bs = bs or NY
    return np.array([np.mean([d[bi[b]].mean() for b in bs if b in bi]) for bi in BI])


def ci(x, level):
    a = (1 - level) / 2; return [float(np.quantile(x, a)), float(np.quantile(x, 1 - a))]


def classify(lo, hi):
    if hi < DELTA: return "NUMERIC_NONINFERIOR"
    if lo > 0: return "VISION_SUPERIOR"
    return "INCONCLUSIVE"


def contrast(P, BI, a, b, level):
    d = (P[a] - P[b]).to_numpy(); bt = ew_boot(d, P, BI); lo, hi = ci(bt, level)
    p = float(2 * min((bt <= 0).mean(), (bt >= 0).mean()))
    return dict(vision=a, numeric=b, est=ew(d, P), lo=lo, hi=hi, level=level, p_boot=min(p, 1.0), cls=classify(lo, hi), numeric_superior=bool(hi < 0),
                n_series=int(len(d)), n_pos=int((d > 0).sum()))


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m - r) * ps[i])); adj[i] = run
    return adj.tolist()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = pd.read_csv(MD / "qb_per_series_arm_DEV.csv"); E = pd.read_csv(MD / "qb_per_event_arm_DEV.csv")
    Ls = L[L.labeled]; res = {"n_series_labeled": int(Ls[["benchmark", "series"]].drop_duplicates().shape[0]),
                              "n_series_total": int(L[["benchmark", "series"]].drop_duplicates().shape[0])}
    P = wide(Ls, "VUS").loc[:, lambda d: d.columns]; assert not P.isna().any().any(), "missing arm values"
    BI = boot_idx(P, np.random.default_rng(SEED))
    # ---- primary
    A = [contrast(P, BI, a, b, 1 - 0.05 / len(PRIMARY_A)) for a, b in PRIMARY_A]
    B = [contrast(P, BI, a, b, 1 - 0.05 / len(PRIMARY_B)) for a, b in PRIMARY_B]
    for grp in (A, B):
        for c, h in zip(grp, holm([c["p_boot"] for c in grp])): c["p_holm"] = h
    lineA = ("VISION_INCREMENT" if all(c["cls"] == "VISION_SUPERIOR" for c in A) else
             "NUMERIC_NONINFERIOR" if any(c["cls"] == "NUMERIC_NONINFERIOR" for c in A) else "INCONCLUSIVE")
    lineB = ("VISION_SUPERIOR" if all(c["cls"] == "VISION_SUPERIOR" for c in B) else
             "NUMERIC_NONINFERIOR" if any(c["cls"] == "NUMERIC_NONINFERIOR" for c in B) else "INCONCLUSIVE")
    final = ("VISION_SCOPED_VALUE_SUPPORTED" if lineA == "VISION_INCREMENT" and lineB == "VISION_SUPERIOR" else
             "NUMERIC_NONINFERIOR_SUPPORTED" if lineB == "NUMERIC_NONINFERIOR" and lineA != "VISION_INCREMENT" else "INCONCLUSIVE")
    res["primary"] = {"lineA": A, "lineB": B, "LINE_A": lineA, "LINE_B": lineB, "VERDICT": final, "delta": DELTA}
    # ---- secondary descriptive (95%, all metrics)
    sec = {}
    pairs = ([("INC", a) for a in q.ARMS_A + q.ARMS_B + ["RAW_APk3_ovl", "FIXED", "DIFF", "MP", "SubPCA", "POLY", "CHRONOS"]] +
             [("FP", a) for a in q.ARMS_A + ["RAW_APk3_ovl"]] + [("MP", a) for a in q.ARMS_B] +
             [(f"{l}{m}_ZN", f"{l}{m}_RAW") for l in "AB" for m in q.MS])
    for met in METRICS:
        Pm = wide(Ls, met); Pm = Pm.loc[P.index]
        sec[met] = [contrast(Pm, BI, a, b, 0.95) for a, b in pairs]
        sec[met + "_arm_means"] = {a: ew(Pm[a].to_numpy(), Pm) for a in Pm.columns}
    res["secondary"] = sec
    # ---- robustness of primary VUS contrasts
    rob = {}; rng2 = np.random.default_rng(SEED + 1)
    for a, b in PRIMARY_A + PRIMARY_B + [("INC", "MP"), ("INC", "RAW_APk3_ovl"), ("INC", "DIFF")]:
        d = (P[a] - P[b]).to_numpy(); lv = P.index.get_level_values(0); key = f"{a}-{b}"
        perb = {}
        for bb in NY:
            x = d[lv == bb]; bt = np.array([x[rng2.integers(0, len(x), len(x))].mean() for _ in range(2000)])
            perb[bb] = dict(n=int(len(x)), est=float(x.mean()), ci95=ci(bt, 0.95))
        lobo = {bb: ew(d, P, [c for c in NY if c != bb]) for bb in NY}
        means = np.array([d[lv == bb].mean() for bb in NY])
        cl = np.array([means[rng2.integers(0, 7, 7)].mean() for _ in range(NB)])
        rob[key] = dict(per_benchmark=perb, lobo=lobo, lobo_range=[min(lobo.values()), max(lobo.values())],
                        cluster_boot_ci95=ci(cl, 0.95), NAB_ew=ew(d, P, NAB), NASA_ew=ew(d, P, NASA),
                        NAB_ci95=ci(ew_boot(d, P, BI, NAB), 0.95), NASA_ci95=ci(ew_boot(d, P, BI, NASA), 0.95),
                        series_pooled=float(d.mean()),
                        delta_sens={str(dl): ("NUMERIC_NONINFERIOR" if c["hi"] < dl else "VISION_SUPERIOR" if c["lo"] > 0 else "INCONCLUSIVE")
                                    for c in [contrast(P, BI, a, b, 1 - 0.05 / (2 if (a, b) in PRIMARY_A else 6))] for dl in (0.01, 0.02, 0.03)})
    res["robustness"] = rob
    # ---- post-hoc best numeric arm (SELECTION_BIAS)
    num = q.ARMS_A + q.ARMS_B; best = max(num, key=lambda a: ew(P[a].to_numpy(), P))
    res["posthoc_best_numeric"] = dict(arm=best, label="POST_HOC_SELECTION_BIAS", vs_INC=contrast(P, BI, "INC", best, 0.95),
                                       vs_FP=contrast(P, BI, "FP", best, 0.95))
    # ---- mechanism strata (events)
    E = E.merge(Ls[["benchmark", "series"]].drop_duplicates(), on=["benchmark", "series"])
    meta = E[E.arm == "INC"][["benchmark", "series", "ev", "L", "amp"]].copy()
    meta["Lc"] = meta.L.map(lcls); meta["Ac"] = np.where(meta.amp.isna(), "NA", np.where(meta.amp >= 3, "AMP", "SHAPE"))
    E = E.drop(columns=["L", "amp"]).merge(meta, on=["benchmark", "series", "ev"], validate="many_to_one")
    assert (E.groupby("arm").size() == len(meta)).all(), "event rows differ across arms"
    ser = E[["benchmark", "series"]].drop_duplicates().reset_index(drop=True); sidx = {tuple(r): i for i, r in enumerate(ser.to_numpy())}
    rng3 = np.random.default_rng(SEED + 2); sb = {bb: np.flatnonzero(ser.benchmark == bb) for bb in NY}
    SBI = [np.concatenate([rng3.choice(g, len(g)) for g in sb.values() if len(g)]) for _ in range(2000)]

    def ev_contrast(sub, a, b):
        wa = sub[sub.arm == a].set_index(["benchmark", "series", "ev"]).evt_auc; wb = sub[sub.arm == b].set_index(["benchmark", "series", "ev"]).evt_auc
        d = (wa - wb.loc[wa.index]); s_id = np.array([sidx[(i[0], i[1])] for i in d.index]); dv = d.to_numpy()
        if len(dv) == 0: return None
        per = np.bincount(s_id, weights=dv, minlength=len(ser)); cnt = np.bincount(s_id, minlength=len(ser))
        bt = np.array([per[ix].sum() / max(cnt[ix].sum(), 1) for ix in SBI])
        return dict(n_events=int(len(dv)), n_series=int((cnt > 0).sum()), est=float(dv.mean()), ci95=ci(bt, 0.95))
    strata = {}
    cmp_arms = q.ARMS_A + q.ARMS_B + ["MP", "DIFF", "RAW_APk3_ovl"]
    for key, sub in [("ALL", E)] + [(f"len:{c}", E[E.Lc == c]) for _, c in LCLS] + [(f"amp:{c}", E[E.Ac == c]) for c in ("AMP", "SHAPE", "NA")] + \
                    [(f"len:{lc}|amp:{ac}", E[(E.Lc == lc) & (E.Ac == ac)]) for _, lc in LCLS for ac in ("AMP", "SHAPE")] + \
                    [(f"src:{s}", E[E.benchmark.isin(g)]) for s, g in (("NAB", NAB), ("NASA", NASA))]:
        if not len(sub): continue
        strata[key] = {"n_events": int(sub[sub.arm == "INC"].shape[0]),
                       "mean_evt_auc": {a: float(sub[sub.arm == a].evt_auc.mean()) for a in ["INC", "FP", "FIXED"] + cmp_arms},
                       "INC_minus": {a: ev_contrast(sub, "INC", a) for a in cmp_arms},
                       "ZN_minus_RAW": {f"{l}{m}": ev_contrast(sub, f"{l}{m}_ZN", f"{l}{m}_RAW") for l in "AB" for m in q.MS}}
    res["event_strata"] = strata
    # hidden regressions: stratum with n_events>=10 where INC - arm CI excludes 0 opposite to the aggregate VUS sign and |est|>=0.05
    flags = []
    for c in B + A:
        sgn = np.sign(c["est"])
        for key, st in strata.items():
            r = st["INC_minus"].get(c["numeric"])
            if r and r["n_events"] >= 10 and abs(r["est"]) >= 0.05 and ((sgn >= 0 and r["ci95"][1] < 0) or (sgn < 0 and r["ci95"][0] > 0)):
                flags.append(dict(contrast=f"{c['vision']}-{c['numeric']}", stratum=key, **r))
    res["hidden_regression_flags"] = flags
    # localisation
    loc = {a: {"median_locerr": float(E[E.arm == a].locerr.median()), "frac_inside": float((E[E.arm == a].locerr == 0).mean()),
               **{f"median_locerr_{c}": float(E[(E.arm == a) & (E.Lc == c)].locerr.median()) for _, c in LCLS if ((E.arm == a) & (E.Lc == c)).any()}}
           for a in ["INC", "FP", "FIXED", "MP", "DIFF", "RAW_APk3_ovl"] + q.ARMS_A + q.ARMS_B}
    res["localisation"] = loc
    # cost
    tm = pd.read_csv(SO / "score_timing.csv"); res["cost_cpu_s_total"] = {k: float(tm[k].sum()) for k in tm.columns if k not in ("benchmark", "series", "T", "n_win")}
    res["event_counts"] = {"by_len": E[E.arm == "INC"].Lc.value_counts().to_dict(), "by_amp": E[E.arm == "INC"].Ac.value_counts().to_dict(),
                           "by_benchmark": E[E.arm == "INC"].benchmark.value_counts().to_dict()}
    json.dump(res, open(OUT / "qb_stats.json", "w"), indent=1, default=float)
    print("QB_STATS_DONE", json.dumps({"LINE_A": lineA, "LINE_B": lineB, "VERDICT": final}))
    for c in A + B: print(f"{c['vision']}-{c['numeric']}: {c['est']:+.4f} [{c['lo']:+.4f},{c['hi']:+.4f}] {c['cls']}")


if __name__ == "__main__":
    main()
