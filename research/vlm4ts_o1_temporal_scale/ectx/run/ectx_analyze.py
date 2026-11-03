"""E-CTX-0 v1 analysis (CPU; synthetic; no labels). Implements E_CTX_PREREG.md v1 (48be20b) section 2.6 exactly:
evaluability (epsilon), E1 primary (feature), E2 secondary gatekept (harm), and the listed descriptive tables.
Unit = source series (28); bootstrap = 10,000 resamples of series within background strata (7), percentile 95 % CI,
seed 20261103. ANOM = equal-weight mean over valid SPIKE/LEVEL/NOISE/PHASE at matched (series, k).
Usage: python ectx_analyze.py <GEN_DIR> <SCORE_DIR> <OUT>"""
import sys, json, pathlib, numpy as np
GEN, SC, OUT = (pathlib.Path(a) for a in sys.argv[1:4]); OUT.mkdir(parents=True, exist_ok=True)
TYPES = ("SPIKE", "LEVEL", "NOISE", "PHASE", "BENIGN"); ANOM = (0, 1, 2, 3); BEN = 4
REPS = ("A0", "B6", "B9", "C0"); COL = np.arange(225) % 15; BASEWIN = 6; NB = 10000; SEED = 20261103

def load():
    man = json.loads((GEN / "gen_manifest.json").read_text()); S = []
    for r in man["series"]:
        g = np.load(GEN / "series" / f"{r['name']}.npz"); s = np.load(SC / "scores" / f"{r['name']}.npz")
        S.append(dict(name=r["name"], bg=r["bg"], k=g["cf_k"], t=g["cf_type"], valid=g["cf_valid"], ident=g["cf_identical"],
                      l1=g["cf_l1"], fg=g["fg"], **{key: s[key] for key in s.files}))
    return man, S

def boot(vals, strata, rng):                       # mean over series; stratified resampling of series within strata
    vals = np.asarray(vals, float); strata = np.asarray(strata); keep = np.isfinite(vals); vals, strata = vals[keep], strata[keep]; groups = [np.flatnonzero(strata == u) for u in np.unique(strata)]
    out = np.empty(NB)
    for b in range(NB):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups]); out[b] = vals[idx].mean()
    return float(vals.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

def cf_mean(x, mask):
    return float(x[mask].mean()) if mask.any() else np.nan

def matched(S, rep, metric, sel, use_fg=True):
    """Per series: mean over k of [mean over valid ANOM types of metric(CF) - metric(BENIGN)]; metric over patches sel(d)."""
    out = []
    for s in S:
        fg = s["fg"][BASEWIN] if use_fg else np.ones(225, bool); diffs = []
        for k in range(15):
            idx = {int(t): i for i, (kk, t) in enumerate(zip(s["k"], s["t"])) if kk == k and s["valid"][i]}
            if BEN not in idx or not any(a in idx for a in ANOM): continue
            d = np.abs(COL - k); m = lambda i: metric(s, rep, i, fg & s["ident"][i] & sel(d))
            a = np.nanmean([m(idx[a]) for a in ANOM if a in idx]); b = m(idx[BEN])
            if np.isfinite(a) and np.isfinite(b): diffs.append(a - b)
        out.append(np.mean(diffs) if diffs else np.nan)
    return np.array(out)

def D_metric(s, rep, i, mask): return cf_mean(s[f"{rep}_D_cf"][i], mask)
def tau(s, rep, q=99.0): return float(np.percentile(s[f"{rep}_s_mem"][s["fg"]], q))
def far_metric(s, rep, i, mask):
    return float((s[f"{rep}_s_cf"][i][mask] > tau(s, rep)).mean()) if mask.any() else np.nan

def selfsig(s, rep):                                # G: mean D over FG patches of the edited column, valid ANOM CFs
    fg = s["fg"][BASEWIN]; v = [cf_mean(s[f"{rep}_D_cf"][i], fg & (COL == s["k"][i]))
                                 for i in range(len(s["k"])) if s["valid"][i] and s["t"][i] in ANOM]
    return float(np.nanmean(v))

def main():
    man, S = load(); rng = np.random.default_rng(SEED); strata = [s["bg"] for s in S]; R = {"n_series": len(S)}
    near = lambda d: (d >= 1) & (d <= 2); far1 = lambda d: d >= 1
    # evaluability
    sham = np.concatenate([s["A0_D_sham"] for s in S]); eps = max(1e-4, 10 * float(np.percentile(sham, 99)))
    G = np.array([selfsig(s, "A0") for s in S]); Gbar = float(G.mean())
    R["evaluability"] = {"eps": eps, "sham_D_p99": float(np.percentile(sham, 99)), "sham_D_max": float(sham.max()),
                         "G_bar": Gbar, "G_min": float(G.min()), "frac_series_G_le_eps": float((G <= eps).mean())}
    if (G <= eps).mean() > 0.25:
        R["verdict_E1"] = "NOT_EVALUABLE"; (OUT / "ectx_result.json").write_text(json.dumps(R, indent=1)); print(R); return
    # E1
    e1 = matched(S, "A0", D_metric, near); est, lo, hi = boot(e1, strata, rng)
    if lo > 0 and est >= 0.10 * Gbar: v1 = "CONTEXT_EFFECT_OBSERVED"
    elif hi < 0.05 * Gbar: v1 = "NO_MATERIAL_CONTEXT_EFFECT_IN_TESTED_SETTING"
    else: v1 = "CONTEXT_EFFECT_INCONCLUSIVE"
    R["E1"] = {"delta_feat": est, "ci95": [lo, hi], "screen_0.10G": 0.10 * Gbar, "screen_0.05G": 0.05 * Gbar,
               "ratio_to_G": est / Gbar, "n_series_finite": int(np.isfinite(e1).sum())}; R["verdict_E1"] = v1
    # E2 (fixed-sequence gatekeeping)
    if v1 == "CONTEXT_EFFECT_OBSERVED":
        e2 = matched(S, "A0", far_metric, far1); est2, lo2, hi2 = boot(e2, strata, rng)
        v2 = "HARMFUL_SPILLOVER_OBSERVED" if (lo2 > 0 and est2 >= 0.05) else ("NO_HARMFUL_SPILLOVER_DETECTED" if hi2 < 0.05 else "HARM_INCONCLUSIVE")
        R["E2"] = {"delta_FAR": est2, "ci95": [lo2, hi2], "screen": 0.05}; R["verdict_E2"] = v2
    else:
        R["verdict_E2"] = "NOT_TESTED (E1 gate)"
    # ---------------- descriptive only ----------------
    desc = {}
    for rep in REPS:                                 # D and FAR profiles by type x d (series means), FG admissible patches
        prof = {}
        for ti, typ in enumerate(TYPES):
            row = {}
            for d0 in range(0, 15):
                vD, vF, vS = [], [], []
                for s in S:
                    fg = s["fg"][BASEWIN]; tau_s = tau(s, rep); a, b, c = [], [], []
                    for i in np.flatnonzero((s["t"] == ti) & s["valid"]):
                        d = np.abs(COL - s["k"][i]); m = fg & (d == d0) & (s["ident"][i] if d0 > 0 else True)
                        if not m.any(): continue
                        a.append(s[f"{rep}_D_cf"][i][m].mean()); b.append((s[f"{rep}_s_cf"][i][m] > tau_s).mean())
                        c.append((s[f"{rep}_s_cf"][i][m] - s[f"{rep}_s_mem"][BASEWIN][m]).mean())
                    if a: vD.append(np.mean(a)); vF.append(np.mean(b)); vS.append(np.mean(c))
                row[d0] = {"D": float(np.mean(vD)), "FAR": float(np.mean(vF)), "dS": float(np.mean(vS))} if vD else None
            prof[typ] = row
        clean_far = float(np.mean([(s[f"{rep}_s_mem"][BASEWIN][s["fg"][BASEWIN]] > tau(s, rep)).mean() for s in S]))
        G_rep = float(np.mean([selfsig(s, rep) for s in S]))
        e1_rep = matched(S, rep, D_metric, near); e1_all = matched(S, rep, D_metric, near, use_fg=False)
        desc[rep] = {"profile": prof, "clean_base_FAR": clean_far, "G_bar": G_rep,
                     "E1_stat_FG": float(np.nanmean(e1_rep)), "E1_stat_ALL_rows": float(np.nanmean(e1_all)),
                     "E1_ratio_to_G": float(np.nanmean(e1_rep)) / G_rep if G_rep > 0 else None}
    R["descriptive"] = desc
    # localisation (A0 fused time score): argmax pixel column inside the edited patch column
    loc = {}
    for ti, typ in enumerate(TYPES):
        hits = []
        for s in S:
            for i in np.flatnonzero((s["t"] == ti) & s["valid"]):
                hits.append(int(np.argmax(s["A0_t_cf"][i])) // 16 == s["k"][i])
        loc[typ] = float(np.mean(hits))
    R["descriptive_localisation_A0_fused"] = loc
    # fused time-score shift by patch-column distance (A0), mean over 16 px per column
    tsh = {}
    for ti, typ in enumerate(TYPES):
        row = {}
        for d0 in range(15):
            v = []
            for s in S:
                base = s["A0_t_mem"][BASEWIN]
                for i in np.flatnonzero((s["t"] == ti) & s["valid"]):
                    cols = [c for c in range(15) if abs(c - s["k"][i]) == d0]
                    if cols: v.append(np.mean([(s["A0_t_cf"][i] - base)[c * 16:(c + 1) * 16].mean() for c in cols]))
            row[d0] = float(np.mean(v)) if v else None
        tsh[typ] = row
    R["descriptive_fused_time_shift_A0"] = tsh
    # dose: near-field FG mean D vs changed-pixel L1 mass, all valid CFs (A0)
    xs, ys = [], []
    for s in S:
        fg = s["fg"][BASEWIN]
        for i in np.flatnonzero(s["valid"]):
            d = np.abs(COL - s["k"][i]); m = fg & s["ident"][i] & near(d)
            if m.any(): xs.append(s["l1"][i]); ys.append(s["A0_D_cf"][i][m].mean())
    xs, ys = np.array(xs), np.array(ys); sl = np.polyfit(xs, ys, 1)[0]
    R["descriptive_dose_A0"] = {"slope_D_per_L1": float(sl), "pearson_r": float(np.corrcoef(xs, ys)[0, 1]), "n": int(len(xs))}
    R["sanity_C0_max_D_admissible"] = float(max(s["C0_D_cf"][i][s["ident"][i]].max() for s in S for i in range(len(s["k"]))))
    (OUT / "ectx_result.json").write_text(json.dumps(R, indent=1))
    print("E1", R["verdict_E1"], R.get("E1")); print("E2", R["verdict_E2"], R.get("E2")); print("EVAL", R["evaluability"])

if __name__ == "__main__":
    main()
