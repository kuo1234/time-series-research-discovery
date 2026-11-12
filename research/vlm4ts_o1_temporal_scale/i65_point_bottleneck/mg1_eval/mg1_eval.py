"""M-G1 (EXPLORATORY / LABEL_REUSED) label evaluation of the sealed M-G0 stitched score vectors. 0 encode, 0 metric fit, 0 scorer change.
Per series x arm VUS-PR / M1 (point AP) / M2 (AP of causal EWMA) are computed by the sealed MM-D function mmd_metrics.one UNCHANGED
(TSB-AD generate_curve 'opt', 250, win = find_length_rank(value, 1); align_anomaly_vector W240/S60; labels via g1_pilot_metrics.labels).
Usage: python mg1_eval.py <RUN> <OUT> <mmd_metrics.py> <mmd_per_series_arm.csv> <mg0_vectors_manifest.json> <mg0_per_series.csv>
       python mg1_eval.py --selftest"""
import hashlib, json, os, pathlib, sys, time
import numpy as np, pandas as pd
SEED, NB, TIE = 20261107, 10000, 1e-12
PAR_TOL = 1e-6
ARMS = ["cos", "C", "Wcos", "WxS", "Wxms", "WcosR64"]
BASE = ["DIFF", "MP", "SubPCA", "POLY", "CHRONOS"]
PRIMARY = ("Wcos", "cos")
CONTRASTS = [("Wcos", "cos"), ("C", "cos"), ("Wcos", "C"), ("WxS", "cos"), ("Wxms", "cos"), ("Wcos", "WxS"), ("WcosR64", "cos"),
             ("cos", "M0"), ("Wcos", "M0"), ("cos", "DIFF"), ("Wcos", "DIFF"), ("cos", "MP"), ("Wcos", "MP"), ("cos", "CHRONOS"), ("Wcos", "CHRONOS")]
STRATA = {"NAB": ["NABDEV", "NABU"], "NABDEV": ["NABDEV"], "NABU": ["NABU"], "A3": ["A3"]}
N_LABELED = {"NABDEV": 11, "NABU": 33, "A3": 100}
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()

def boot(d, groups, seed=SEED, nb=NB):
    """Fixed-stratum series bootstrap: resample series with replacement WITHIN each group, keep group sizes; statistic = mean over all series."""
    d = np.asarray(d, float); groups = np.asarray(groups); assert np.isfinite(d).all()
    rng = np.random.default_rng(seed); tot = np.zeros(nb)
    for g in np.unique(groups):
        x = d[groups == g]; tot += x[rng.integers(0, len(x), size=(nb, len(x)))].sum(1)
    m = tot / len(d)
    return {"mean": float(d.mean()), "ci95": [float(np.quantile(m, .025)), float(np.quantile(m, .975))], "n": int(len(d)),
            "gain": int((d > TIE).sum()), "harm": int((d < -TIE).sum()), "tie": int((np.abs(d) <= TIE).sum()), "median": float(np.median(d))}

def label(b):
    m, (lo, hi) = b["mean"], b["ci95"]
    if lo > 0 and m >= 0.02: return "MG_METRIC_GAIN_EXPLORATORY"
    if lo > 0: return "MG_SMALL_GAIN"
    if hi < 0: return "MG_HARM"
    if lo > -0.01 and hi < 0.01: return "MG_NO_MATERIAL_EFFECT_FOR_THIS_METRIC"
    return "MG_INCONCLUSIVE"

def attribution(bWC):
    lo, hi = bWC["ci95"]
    if lo > 0: return "WHITENING_INCREMENT_OVER_CENTERING_SUPPORTED"
    if hi < 0: return "WHITENING_WORSE_THAN_CENTERING"
    return "NOT_ATTRIBUTABLE_TO_WHITENING_BEYOND_CENTERING"

def contrasts(A, metric):
    out = {}
    for sname, gs in STRATA.items():
        q = A[A.group.isin(gs)]; pv = q.pivot_table(index=["group", "series"], columns="arm", values=metric); out[sname] = {}
        for a, b in CONTRASTS:
            if a in pv and b in pv:
                d = (pv[a] - pv[b]).dropna(); out[sname][f"{a} - {b}"] = boot(d.to_numpy(), d.index.get_level_values(0).to_numpy())
    return out

def selftest():
    rng = np.random.default_rng(0); g = np.array(["NABDEV"] * 11 + ["NABU"] * 33)
    b = boot(np.full(44, 0.03), g); assert abs(b["mean"] - 0.03) < 1e-12 and b["ci95"][0] > 0.029 and label(b) == "MG_METRIC_GAIN_EXPLORATORY"
    assert label(boot(np.full(44, 0.005), g)) == "MG_SMALL_GAIN"; assert label(boot(np.full(44, -0.03), g)) == "MG_HARM"
    assert label(boot(rng.normal(0, 0.005, 44), g)) == "MG_NO_MATERIAL_EFFECT_FOR_THIS_METRIC"
    assert label(boot(rng.normal(0, 0.2, 44), g)) == "MG_INCONCLUSIVE"
    # fixed-stratum: group composition preserved -> stratum with zero variance contributes exactly its mean
    d = np.r_[np.full(11, 1.0), rng.normal(0, 1, 33)]; b = boot(d, g, nb=2000); assert np.isfinite(b["ci95"]).all()
    A = pd.DataFrame([{"group": G, "series": f"s{i}", "arm": a, "VUS": v} for G, n in (("NABDEV", 11), ("NABU", 33)) for i in range(n)
                      for a, v in (("cos", 0.5), ("Wcos", 0.53), ("C", 0.52))])
    c = contrasts(A, "VUS"); assert abs(c["NAB"]["Wcos - cos"]["mean"] - 0.03) < 1e-12 and c["NAB"]["Wcos - cos"]["n"] == 44
    assert attribution(c["NAB"]["Wcos - C"]) == "WHITENING_INCREMENT_OVER_CENTERING_SUPPORTED"; print("SELFTEST_OK")

def main():
    RUN, OUT, MMDM, MMDARM, VMAN, MG0PS = [pathlib.Path(p).resolve() for p in sys.argv[1:7]]
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); claim = RUN / "mg1.claim"
    if claim.exists(): print("MG1_ALREADY_RUN"); sys.exit(2)
    def stop(why, **kw):
        json.dump({"label_NAB_primary": "TECH_STOP", "why": why, **kw}, open(OUT / "mg1_gate.json", "w"), indent=1); print("TECH_STOP", why); sys.exit(3)
    vman = json.loads(VMAN.read_text()); vdir = RUN / "mg0_20261107" / "vectors"
    bad = [k for k, h in vman.items() if not (vdir / f"{k}.npz").exists() or sha(vdir / f"{k}.npz") != h]
    if len(vman) != 145 or bad: stop("vector_sha", n=len(vman), bad=bad[:20])
    print("VECTORS_OK", len(vman), flush=True)
    claim.write_text(time.strftime("%FT%TZ", time.gmtime()))          # label access starts after this line
    ev = OUT / "eval"; ev.mkdir(exist_ok=True); lk = ev / "scores"
    if not lk.exists(): lk.symlink_to(vdir, target_is_directory=True)
    sys.path.insert(0, str(MMDM.parent)); sys.argv = [str(MMDM), str(RUN), str(ev)]; import mmd_metrics as mm
    assert pathlib.Path(mm.__file__).resolve() == MMDM
    from multiprocessing import Pool
    jobs = [tuple(k.split("/", 1)) for k in sorted(vman)]
    with Pool(16) as p: res = p.map(mm.one, jobs, chunksize=1)
    P = pd.DataFrame([r for rs in res for r in rs]); P.to_csv(OUT / "mg1_per_series_arm.csv", index=False)
    L = P[P.labeled].copy()
    nl = L[L.arm == "cos"].groupby("group").series.nunique().to_dict()
    if nl != N_LABELED: stop("labeled_counts", got=nl, want=N_LABELED)
    if not np.isfinite(L[L.arm.isin(ARMS)][["VUS", "M1", "M2"]].to_numpy()).all(): stop("nonfinite_metric")
    # parity: cos and committed baselines must reproduce committed MM-D per-series values
    R = pd.read_csv(MMDARM); R = R[R.labeled]; par = {}
    for mine, ref in [("cos", "AP_k3_ovl")] + [(b, b) for b in BASE]:
        x = L[L.arm == mine].set_index(["group", "series"]); y = R[R.arm == ref].set_index(["group", "series"])
        j = x.join(y, lsuffix="_n", rsuffix="_r", how="inner")
        par[f"{mine}~{ref}"] = {"n": int(len(j)), **{m: float(np.max(np.abs(j[f"{m}_n"] - j[f"{m}_r"]))) for m in ("VUS", "M1", "M2")}}
    json.dump(par, open(OUT / "mg1_parity.json", "w"), indent=1)
    pc = par["cos~AP_k3_ovl"]
    if pc["n"] != 144 or max(pc["VUS"], pc["M1"], pc["M2"]) > PAR_TOL: stop("cos_parity", parity=pc)
    print("PARITY_OK", json.dumps(par), flush=True)
    M0 = R[R.arm == "M0"][["group", "series", "arm", "VUS", "M1", "M2"]]
    A = pd.concat([L[["group", "series", "arm", "VUS", "M1", "M2"]], M0]); A.to_csv(OUT / "mg1_per_series_main.csv", index=False)
    C = {m: contrasts(A, m) for m in ("VUS", "M1", "M2")}; json.dump(C, open(OUT / "mg1_contrasts.json", "w"), indent=1)
    prim = C["VUS"]["NAB"]["Wcos - cos"]; lab = label(prim)
    # pre-specified descriptive mechanism readouts (never gates)
    pv = A[A.group.isin(STRATA["NAB"])].pivot_table(index=["group", "series"], columns="arm", values="VUS"); dW = (pv["Wcos"] - pv["cos"])
    import ec_sets, g1_pilot_metrics as gp
    nev = {}
    for G in ("NABDEV", "NABU"):
        an = pd.read_csv(ec_sets.data_dir(RUN, G) / "anomalies.csv"); nev.update({(G, s): len(json.loads(e)) for s, e in zip(an.signal, an.events)})
    ne = np.array([nev[k] for k in dW.index]); from scipy.stats import spearmanr
    T0 = pd.read_csv(MG0PS); T0 = T0[T0.pair == "Wcos|cos"].set_index(["group", "series"])
    tail = ((T0.O1 < 0.70) | (T0.E_x2ref >= 0.20) | (T0.E_ref2x >= 0.20)).reindex(dW.index)
    mech = {"spearman_dVUS_vs_n_events_NAB": float(spearmanr(dW.to_numpy(), ne)[0]),
            "dVUS_by_MG0_tail_trigger_NAB_DESCRIPTIVE_ONLY": {"tail": {"n": int(tail.sum()), "mean": float(dW[tail].mean())},
                                                              "non_tail": {"n": int((~tail).sum()), "mean": float(dW[~tail].mean())}}}
    gate = {"status": "EXPLORATORY / LABEL_REUSED", "label_NAB_primary": lab, "primary": prim,
            "primary_strata": {s: C["VUS"][s]["Wcos - cos"] for s in ("NABDEV", "NABU", "A3")},
            "attribution_Wcos_minus_C_NAB": {"qualifier": attribution(C["VUS"]["NAB"]["Wcos - C"]), **C["VUS"]["NAB"]["Wcos - C"]},
            "C_minus_cos_NAB": C["VUS"]["NAB"]["C - cos"], "WcosR64_minus_cos_NAB_POSTHOC_DESCRIPTIVE": C["VUS"]["NAB"]["WcosR64 - cos"],
            "mechanism_descriptive": mech, "parity": par, "bootstrap": {"type": "fixed-stratum series bootstrap", "B": NB, "seed": SEED},
            "env": {"mmd_metrics_sha256": sha(MMDM), "runner_sha256": sha(__file__), "numpy": np.__version__, "pandas": pd.__version__},
            "wall_s": round(time.time() - t0, 1)}
    json.dump(gate, open(OUT / "mg1_gate.json", "w"), indent=1)
    print("MG1_DONE", json.dumps({k: gate[k] for k in ("label_NAB_primary", "wall_s")}), json.dumps(prim))

if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["--selftest"] else main()
