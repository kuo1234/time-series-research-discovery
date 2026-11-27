"""R3 Reviewer erratum 1 -- existing-evidence AP audit.  0 encode, 0 new data, 0 training.
Usage: python r3_erratum_1_audit.py <repo_root> <scratch> <out_dir>
Reads ONLY: result/stage{1,2}_scores_npz.tar.gz (+ the committed per-base/cells/labels files and sealed code).
Writes ONLY under <scratch> and <out_dir>.  Never modifies the sealed files.
"""
from __future__ import annotations

import contextlib, hashlib, io, json, os, shutil, sys, tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO, SCR, OUT = (Path(a).resolve() for a in sys.argv[1:4])
RD = REPO / "research/i91_r3_anomaly_masking_2026_11_25"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(RD / "code"))
from r3_erratum_1_ap import ap_old_replay, ap_sklearn, ap_tiegroup, tie_stats, er_half  # noqa: E402

sys.argv = ["r3_metrics", "1", str(SCR / "rootA")]       # the sealed module parses argv at import
import r3_metrics as rm  # noqa: E402  (sealed code, imported unmodified)
import r3_common as rc   # noqa: E402

SCR.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
rep = {}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

# ---------------------------------------------------------------- P0 hashes + extraction + manifest
rep["sealed_hashes"] = {n: sha(RD / n) for n in (
    "result/stage1_scores_npz.tar.gz", "result/stage2_scores_npz.tar.gz", "code/r3_metrics.py", "code/r3_common.py",
    "code/r3_run.py", "result/per_base_stage1.csv", "result/per_base_stage2.csv", "result/cells_stage1.csv",
    "result/cells_stage2.csv", "result/labels_stage1.json", "result/labels_stage2.json", "AMENDMENT_A1.md")}
# claims in R3_RESULT.md: tar prefixes 94d2637f15a2 / 3a844d062fd0, metrics 4423019b, runner 71e5feb9, common 211d291b
H = rep["sealed_hashes"]
rep["hash_claims_ok"] = {
    "stage1_tar_94d2637f15a2": H["result/stage1_scores_npz.tar.gz"].startswith("94d2637f15a2"),
    "stage2_tar_3a844d062fd0": H["result/stage2_scores_npz.tar.gz"].startswith("3a844d062fd0"),
    "metrics_4423019b": H["code/r3_metrics.py"].startswith("4423019b"),
    "runner_71e5feb9": H["code/r3_run.py"].startswith("71e5feb9"),
    "common_211d291b": H["code/r3_common.py"].startswith("211d291b")}
for st in (1, 2):
    dst = SCR / f"ex{st}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir()
    with tarfile.open(RD / f"result/stage{st}_scores_npz.tar.gz") as tf:
        names = tf.getnames()
        assert all(not n.startswith(("/", "..")) for n in names)
        tf.extractall(dst)

ARMS = rm.ARMS
def exp_keys1():
    ks = []
    for wt in rc.WTYPES:
        for a in ARMS:
            ks.append(f"W_{wt}#{a}")
        for r in rc.RATIOS:
            for d in rc.DISTS:
                for a in ARMS:
                    ks += [f"WS_{wt}_r{r}_{d}#{a}", f"FULLFIX_{wt}_r{r}_{d}#{a}"]
                    if r == 16:
                        ks.append(f"DTFIX_{wt}_r{r}_{d}#{a}")
    return set(ks)
def exp_keys2():
    ks = []
    for D in ("OWN", "D1", "D2"):
        for a in ARMS:
            ks += [f"S_r{r}|{D}#{a}" for r in rc.RATIOS]
            for wt in rc.WTYPES:
                ks.append(f"W_{wt}|{D}#{a}")
                ks += [f"WS_{wt}_r{r}_{d}|{D}#{a}" for r in rc.RATIOS for d in rc.DISTS]
    return set(ks)
E1, E2 = exp_keys1(), exp_keys2()
man = {"stage1": {"expected_keys": len(E1)}, "stage2": {"expected_keys": len(E2)}}
base_list = rm.bases()
probs = []
meta_diff_float = 0.0
for st, EK in ((1, E1), (2, E2)):
    d = SCR / f"ex{st}"
    sf = sorted(p.stem for p in (d / "scores").glob("*.npz")); mf = sorted(p.stem for p in (d / "meta").glob("*.json"))
    exp_b = sorted(f"{g}_{s}" for g, s in base_list)
    man[f"stage{st}"].update({"n_npz": len(sf), "n_meta": len(mf), "bases_match_expected": sf == exp_b and mf == exp_b})
    shapes, finite, dtypes, keyok, nkeys = set(), True, set(), True, set()
    for g, s in base_list:
        S = np.load(d / "scores" / f"{g}_{s}.npz")
        nkeys.add(len(S.files))
        if set(S.files) != EK:
            keyok = False; probs.append(f"stage{st} {g}_{s}: key set mismatch missing={sorted(EK-set(S.files))[:3]} extra={sorted(set(S.files)-EK)[:3]}")
        for k in S.files:
            v = S[k]; shapes.add(v.shape); dtypes.add(str(v.dtype)); finite &= bool(np.isfinite(v).all())
    man[f"stage{st}"].update({"shapes": sorted(map(str, shapes)), "dtypes": sorted(dtypes), "all_finite": finite,
                              "keyset_exact_match_all_bases": keyok, "keys_per_base": sorted(nkeys)})
mk_ok = True
for g, s in base_list:
    m1 = json.loads((SCR / "ex1/meta" / f"{g}_{s}.json").read_text()); m2 = json.loads((SCR / "ex2/meta" / f"{g}_{s}.json").read_text())
    if set(m1) != set(m2):
        mk_ok = False; probs.append(f"meta keys differ {g}_{s}")
    def cmp(a, b, path=""):
        global meta_diff_float, mk_ok
        if isinstance(a, dict):
            if set(a) != set(b):
                mk_ok = False; probs.append(f"meta subkeys differ {g}_{s}{path}"); return
            for k in a: cmp(a[k], b[k], path + "/" + k)
        elif isinstance(a, float):
            meta_diff_float = max(meta_diff_float, abs(a - b) / max(1.0, abs(a)))
        elif a != b:
            mk_ok = False; probs.append(f"meta value differs {g}_{s}{path}: {a} vs {b}")
    cmp(m1, m2)
    ev = rc.events(g, s)
    if not (m1["t_w"] == ev["t_w"] and m1["t_s"] == ev["t_s"] and 560 <= m1["t_w"] <= 820):
        mk_ok = False; probs.append(f"meta vs recomputed fixture events differ {g}_{s}")
man["meta_stage1_vs_stage2_identical_ints_strs"] = mk_ok
man["meta_max_rel_float_diff_stage1_vs_stage2"] = meta_diff_float
man["problems"] = probs
rep["manifest"] = man

# ---------------------------------------------------------------- P1 replay of sealed r3_metrics (old ap) + P2 corrected
def make_root(name):
    R = SCR / name
    if R.exists(): shutil.rmtree(R)
    for st in (1, 2):
        (R / f"stage{st}").mkdir(parents=True)
        for sub in ("scores", "meta"):
            os.symlink(SCR / f"ex{st}" / sub, R / f"stage{st}" / sub)
    return R
def run_sealed(root, ap_fn):
    rm.ROOT = root; rm.ap = ap_fn
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rm.stage1(); rm.stage2()
    return buf.getvalue()
RA, RB = make_root("rootA"), make_root("rootB")
orig_ap = rm.ap
log_old = run_sealed(RA, orig_ap)
log_new = run_sealed(RB, ap_sklearn)
cmpf = {}
for st, names in ((1, ("per_base_stage1.csv", "cells_stage1.csv", "labels_stage1.json")), (2, ("per_base_stage2.csv", "cells_stage2.csv", "labels_stage2.json"))):
    for n in names:
        a = (RD / "result" / n).read_bytes(); o = (RA / f"stage{st}" / n).read_bytes(); c = (RB / f"stage{st}" / n).read_bytes()
        cmpf[n] = {"replay_old_ap_byte_identical_to_committed": a == o, "corrected_byte_identical_to_committed": a == c}
rep["replay_vs_committed"] = cmpf
rep["labels_unchanged_after_AP_fix"] = {
    "labels_stage1": (RA / "stage1/labels_stage1.json").read_bytes() == (RB / "stage1/labels_stage1.json").read_bytes(),
    "labels_stage2": (RA / "stage2/labels_stage2.json").read_bytes() == (RB / "stage2/labels_stage2.json").read_bytes()}
for n in ("per_base_stage1.csv", "per_base_stage2.csv", "cells_stage1.csv", "cells_stage2.csv", "labels_stage1.json", "labels_stage2.json"):
    st = 1 if "stage1" in n else 2
    shutil.copy(RB / f"stage{st}" / n, OUT / n.replace(".csv", "_corrected_AP.csv").replace(".json", "_AP_corrected_rerun.json"))
(OUT / "sealed_metrics_stdout_replay_old_ap.txt").write_text(log_old)
(OUT / "sealed_metrics_stdout_corrected_ap.txt").write_text(log_new)

# ---------------------------------------------------------------- P3 per-evaluation long table (independent loops)
rows = []
def rec(stage, col, key, vec, span, neg, **ctx):
    ts = tie_stats(vec, span, neg)
    _p, _n = np.asarray(vec[span[0]:span[1]], float), np.asarray(vec[neg], float)
    ts["dup_within_pos"] = int(len(_p) - len(np.unique(_p))); ts["dup_within_neg"] = int(len(_n) - len(np.unique(_n)))
    ts["er_neg_ties_with_max"] = int((np.asarray(vec)[neg] == np.asarray(vec)[max(0, span[0] - 8):span[1] + 8].max()).sum())
    o, k, t = ap_old_replay(vec, span, neg), ap_sklearn(vec, span, neg), ap_tiegroup(vec, span, neg)
    rows.append({"stage": stage, "col": col, "npz_key": key, **ctx, **ts, "ap_old": o, "ap_sklearn": k, "ap_tiegroup": t,
                 "prevalence": ts["n_pos"] / (ts["n_pos"] + ts["n_neg"])})
fallback = 0; own_checked = 0
for g, s in base_list:
    S1, meta = rm.load(SCR / "ex1" if False else RA / "stage1", g, s)
    for wt in rc.WTYPES:
        span = rc.weak_span(wt, meta["t_w"])
        for d in rc.DISTS:
            neg = rm.neg_mask(span, meta["t_s"][d])
            for r in rc.RATIOS:
                for arm in ARMS:
                    ctx = dict(gen=g, seed=s, D="", arm=arm, wtype=wt, d=d, r=r)
                    for c, key in (("AP_W", f"W_{wt}"), ("AP_WS", f"WS_{wt}_r{r}_{d}"), ("AP_FULLFIX", f"FULLFIX_{wt}_r{r}_{d}"), ("AP_DTFIX", f"DTFIX_{wt}_r{r}_{d}")):
                        k = f"{key}#{arm}"
                        if k in S1.files:
                            rec(1, c, k, S1[k], span, neg, **ctx)
    S2, _ = rm.load(RA / "stage2", g, s)
    tsf = meta["t_s"]["FAR"]
    for D in ("D1", "D2"):
        for arm in ARMS:
            for wt in rc.WTYPES:
                span = rc.weak_span(wt, meta["t_w"])
                for d in rc.DISTS:
                    neg = rm.neg_mask(span, meta["t_s"][d])
                    for r in rc.RATIOS:
                        ctx = dict(gen=g, seed=s, D=D, arm=arm, wtype=wt, d=d, r=r)
                        for c, key, own in (("AP_WS_OWN", f"WS_{wt}_r{r}_{d}", True), ("AP_WS_D", f"WS_{wt}_r{r}_{d}|{D}", False),
                                            ("AP_W_OWN", f"W_{wt}", True), ("AP_W_D", f"W_{wt}|{D}", False)):
                            if own:
                                k2 = f"{key}|OWN#{arm}"; own_checked += 1
                                if k2 in S2.files: vec, kk = S2[k2], k2
                                else: fallback += 1; vec, kk = S1[f"{key}#{arm}"], f"{key}#{arm}(stage1 fallback)"
                            else:
                                kk = f"{key}#{arm}"; vec = S2[kk]
                            rec(2, c, kk, vec, span, neg, **ctx)
            sspan = (tsf - 2, tsf + 2)
            negs = np.ones(rc.T, bool); negs[max(0, sspan[0] - 16):sspan[1] + 16] = False
            negs[meta["t_w"] - 8 - 16:meta["t_w"] + 8 + 16] = False
            for r in rc.RATIOS:
                ctx = dict(gen=g, seed=s, D=D, arm=arm, wtype="STRONG", d="FAR", r=r)
                own_checked += 1
                if f"S_r{r}|OWN#{arm}" not in S2.files: fallback += 1
                rec(2, "APs_S_OWN", f"S_r{r}|OWN#{arm}", S2[f"S_r{r}|OWN#{arm}"], sspan, negs, **ctx)
                rec(2, "APs_S_D", f"S_r{r}|{D}#{arm}", S2[f"S_r{r}|{D}#{arm}"], sspan, negs, **ctx)
L = pd.DataFrame(rows)
L["has_cross_tie"] = L.cross_groups > 0
L["diff_new_minus_old"] = L.ap_sklearn - L.ap_old
L["diff_sklearn_vs_tiegroup"] = L.ap_sklearn - L.ap_tiegroup
L.to_csv(OUT / "ap_evaluations_long.csv", index=False, float_format="%.12g")
rep["stage2_own_keys"] = {"own_lookups": own_checked, "fallback_to_stage1": fallback}
rep["n_ap_evaluations"] = {"stage1": int((L.stage == 1).sum()), "stage2": int((L.stage == 2).sum()), "total": int(len(L))}
rep["old_vs_sklearn_max_abs_all_evals"] = float(L.diff_new_minus_old.abs().max()); rep["old_vs_sklearn_n_gt_1e-12"] = int((L.diff_new_minus_old.abs() > 1e-12).sum())
rep["within_class_dups"] = {"evals_with_dup_in_pos": int((L.dup_within_pos > 0).sum()), "evals_with_dup_in_neg": int((L.dup_within_neg > 0).sum()),
                            "max_dup_pos": int(L.dup_within_pos.max()), "max_dup_neg": int(L.dup_within_neg.max())}
rep["ER_ties_with_event_max"] = {"evals_with_any": int((L.er_neg_ties_with_max > 0).sum()), "max_count": int(L.er_neg_ties_with_max.max())}
rep["sklearn_vs_tiegroup_max_abs"] = float(L.diff_sklearn_vs_tiegroup.abs().max())

# long table vs committed / corrected per-base CSV columns
def chk(stage, csvname, rootdir, valcol, tol=None):
    P = pd.read_csv(rootdir, dtype=str)
    Ls = L[L.stage == stage]
    miss = 0; bad = 0; n = 0; maxd = 0.0
    for col, g in Ls.groupby("col"):
        if stage == 1:
            kcols = ["gen", "seed", "wtype", "r", "d", "arm"]; Q = P
        else:
            kcols = ["gen", "seed", "D", "arm", "wtype", "d", "r"]; Q = P
        Q = Q.copy()
        Q["seed"] = Q["seed"].astype(np.int64); Q["r"] = Q["r"].astype(int)
        gg = g.copy(); gg["seed"] = gg["seed"].astype(np.int64)
        m = gg.merge(Q[kcols + [col]].dropna(subset=[col]), on=kcols, how="left", suffixes=("", "_csv"))
        csvv = m[col + "_csv"] if col + "_csv" in m else m[col]
        n += len(m); miss += int(csvv.isna().sum())
        mine = m[valcol]
        if tol is None:
            bad += int((mine.map(lambda v: f"{v:.6g}") != csvv).sum())
        else:
            mine6 = mine.map(lambda v: float(f"{v:.6g}"))
            dd = (mine6 - csvv.astype(float)).abs(); maxd = max(maxd, float(dd.max())); bad += int((dd > tol).sum())
    return {"compared": n, "missing_in_csv": miss, "mismatch": bad, "max_abs": maxd}
rep["long_vs_committed_csv_old_ap_exact_6g"] = {
    "stage1": chk(1, "", RD / "result/per_base_stage1.csv", "ap_old"), "stage2": chk(2, "", RD / "result/per_base_stage2.csv", "ap_old")}
rep["long_sklearn_rounded6g_vs_corrected_csv_tol1e-12"] = {
    "stage1": chk(1, "", RB / "stage1/per_base_stage1.csv", "ap_sklearn", 1e-12), "stage2": chk(2, "", RB / "stage2/per_base_stage2.csv", "ap_sklearn", 1e-12)}
# number of AP cells in committed CSVs (completeness)
pb1 = pd.read_csv(RD / "result/per_base_stage1.csv"); pb2 = pd.read_csv(RD / "result/per_base_stage2.csv")
apcols1 = [c for c in pb1.columns if c.startswith("AP")]; apcols2 = [c for c in pb2.columns if c.startswith("AP")]
rep["committed_csv_ap_cells"] = {"stage1_cols": apcols1, "stage1_nonnull": int(pb1[apcols1].notna().sum().sum()),
                                 "stage2_cols": apcols2, "stage2_nonnull": int(pb2[apcols2].notna().sum().sum())}
rep["rows"] = {"per_base_stage1": len(pb1), "per_base_stage2": len(pb2)}

# ---------------------------------------------------------------- P4 tie summary + affected cells
def summ(x):
    return pd.Series({
        "n_eval": len(x), "n_with_cross_tie": int(x.has_cross_tie.sum()), "n_all_tied": int(x.all_tied.sum()),
        "tie_groups_total": int(x.cross_groups.sum()), "pos_samples_in_cross_groups": int(x.pos_in_cross.sum()),
        "neg_samples_in_cross_groups": int(x.neg_in_cross.sum()), "n_changed_gt1e-9": int((x.diff_new_minus_old.abs() > 1e-9).sum()),
        "max_abs_diff": float(x.diff_new_minus_old.abs().max()), "mean_abs_diff": float(x.diff_new_minus_old.abs().mean()),
        "mean_diff_new_minus_old": float(x.diff_new_minus_old.mean()),
        "max_pos_diff": float(x.diff_new_minus_old.max()), "max_neg_diff": float(x.diff_new_minus_old.min())})
S_all = pd.concat([summ(L).rename("ALL"), summ(L[L.stage == 1]).rename("stage1"), summ(L[L.stage == 2]).rename("stage2")], axis=1).T
S_col = L.groupby(["stage", "col"]).apply(summ, include_groups=False).reset_index()
S_all.to_csv(OUT / "tie_summary_overall.csv"); S_col.to_csv(OUT / "tie_summary_by_column.csv", index=False)
rep["tie_overall"] = S_all.to_dict(orient="index")
top = L.reindex(L.diff_new_minus_old.abs().sort_values(ascending=False).index).head(25)
top.to_csv(OUT / "top25_affected_evaluations.csv", index=False)
ck = ["stage", "col", "D", "arm", "wtype", "d", "r"]
cell = L.groupby(ck).agg(n=("ap_old", "size"), n_cross_tie=("has_cross_tie", "sum"), ap_old_mean=("ap_old", "mean"), ap_new_mean=("ap_sklearn", "mean"),
                         max_abs_eval_diff=("diff_new_minus_old", lambda v: float(v.abs().max()))).reset_index()
cell["cell_mean_diff"] = cell.ap_new_mean - cell.ap_old_mean
cell.to_csv(OUT / "ap_cell_means_old_vs_corrected.csv", index=False, float_format="%.9g")
rep["top_cell_mean_diffs"] = cell.reindex(cell.cell_mean_diff.abs().sort_values(ascending=False).index).head(10).to_dict(orient="records")
rep["n_cells_with_any_cross_tie"] = int((cell.n_cross_tie > 0).sum()); rep["n_cells"] = int(len(cell))
rep["tie_by_gen"] = L.groupby("gen").has_cross_tie.sum().to_dict()
rep["tie_by_D_col"] = L[L.has_cross_tie].groupby(["stage", "col", "D"]).size().reset_index(name="n").to_dict(orient="records")

# ---------------------------------------------------------------- P5 paired contrasts, protocol bootstrap (B=2000, seed 202611260999), old vs corrected
def boot_row(x):
    return rm.boot(np.asarray(x, float))
def contrasts(pb1o, pb2o):
    out = []
    for arm in ARMS:
        for wt in rc.WTYPES:
            for d in rc.DISTS:
                for r in rc.RATIOS:
                    R = pb1o[(pb1o.arm == arm) & (pb1o.wtype == wt) & (pb1o.d == d) & (pb1o.r == r)]
                    defs = {"dAP_WS_minus_W": R.AP_WS - R.AP_W, "FULLFIX_minus_W": R.AP_FULLFIX - R.AP_W,
                            "FULLFIX_minus_WS_recovery": R.AP_FULLFIX - R.AP_WS, "WS_minus_FULLFIX_C2_compression": R.AP_WS - R.AP_FULLFIX}
                    if r == 16: defs["DTFIX_minus_WS"] = R.AP_DTFIX - R.AP_WS
                    for k, v in defs.items():
                        m, lo, hi = boot_row(v)
                        out.append({"stage": 1, "contrast": k, "D": "", "arm": arm, "wtype": wt, "d": d, "r": r, "n": len(v), "mean": m, "lo95": lo, "hi95": hi})
    for D in ("D1", "D2"):
        for arm in ARMS:
            for wt in rc.WTYPES:
                for d in rc.DISTS:
                    for r in rc.RATIOS:
                        R = pb2o[(pb2o.D == D) & (pb2o.arm == arm) & (pb2o.wtype == wt) & (pb2o.d == d) & (pb2o.r == r)]
                        defs = {"D_recovery_AP_WS_D_minus_OWN": R.AP_WS_D - R.AP_WS_OWN, "D_guard_AP_W_D_minus_OWN": R.AP_W_D - R.AP_W_OWN,
                                "AP_WS_D_minus_AP_W_OWN": R.AP_WS_D - R.AP_W_OWN}
                        for k, v in defs.items():
                            m, lo, hi = boot_row(v)
                            out.append({"stage": 2, "contrast": k, "D": D, "arm": arm, "wtype": wt, "d": d, "r": r, "n": len(v), "mean": m, "lo95": lo, "hi95": hi})
            for r in rc.RATIOS:
                R = pb2o[(pb2o.D == D) & (pb2o.arm == arm) & (pb2o.wtype == "STRONG") & (pb2o.r == r)]
                m, lo, hi = boot_row(R.APs_S_D - R.APs_S_OWN)
                out.append({"stage": 2, "contrast": "C1_strong_guard_APs_D_minus_OWN", "D": D, "arm": arm, "wtype": "STRONG", "d": "FAR", "r": r, "n": len(R), "mean": m, "lo95": lo, "hi95": hi})
                m, lo, hi = boot_row(R.ERs_S_D - R.ERs_S_OWN)
                out.append({"stage": 2, "contrast": "C1_strong_guard_ERs_D_minus_OWN(unchanged)", "D": D, "arm": arm, "wtype": "STRONG", "d": "FAR", "r": r, "n": len(R), "mean": m, "lo95": lo, "hi95": hi})
    return pd.DataFrame(out)
pbA1, pbA2 = pd.read_csv(RA / "stage1/per_base_stage1.csv"), pd.read_csv(RA / "stage2/per_base_stage2.csv")
pbB1, pbB2 = pd.read_csv(RB / "stage1/per_base_stage1.csv"), pd.read_csv(RB / "stage2/per_base_stage2.csv")
Co, Cn = contrasts(pbA1, pbA2), contrasts(pbB1, pbB2)
key = ["stage", "contrast", "D", "arm", "wtype", "d", "r", "n"]
C = Co.merge(Cn, on=key, suffixes=("_old", "_new"))
C["mean_diff"] = C.mean_new - C.mean_old
C["ci_sign_change"] = (np.sign(C.lo95_old) * np.sign(C.hi95_old) > 0) != (np.sign(C.lo95_new) * np.sign(C.hi95_new) > 0)
C.to_csv(OUT / "paired_AP_contrasts_old_vs_corrected.csv", index=False, float_format="%.6g")
# the sealed cells CSV carries dAP (WS-W) with the protocol bootstrap: the contrast code must reproduce it exactly (same base order)
c1s = pd.read_csv(RD / "result/cells_stage1.csv"); chk_rows = []
for _, c in c1s.iterrows():
    q = Cn[(Cn.stage == 1) & (Cn.contrast == "dAP_WS_minus_W") & (Cn.arm == c.arm) & (Cn.wtype == c.wtype) & (Cn.d == c.d) & (Cn.r == c.r)].iloc[0]
    chk_rows.append(max(abs(q["mean"] - c.dAP), abs(q.lo95 - c.dAP_lo95), abs(q.hi95 - c.dAP_hi95)))
rep["contrast_reproduces_sealed_cells_dAP_CI_max_abs"] = float(max(chk_rows))
rep["contrast_max_abs_mean_diff"] = float(C.mean_diff.abs().max())
rep["contrast_n_rows"] = int(len(C)); rep["contrast_n_ci_zero_status_changed"] = int(C.ci_sign_change.sum())
# ER columns identical?
er_cols1 = [c for c in pbA1.columns if c.startswith("ER")]; er_cols2 = [c for c in pbA2.columns if c.startswith("ER")]
rep["ER_columns_identical_old_vs_corrected"] = bool(pbA1[er_cols1].equals(pbB1[er_cols1]) and pbA2[er_cols2].equals(pbB2[er_cols2]))
# ER replay vs er_half copy
def er_check():
    mm = 0.0
    for g, s in base_list[:]:
        S1, meta = rm.load(RA / "stage1", g, s)
        for wt in rc.WTYPES:
            span = rc.weak_span(wt, meta["t_w"])
            for d in rc.DISTS:
                neg = rm.neg_mask(span, meta["t_s"][d])
                for k in (f"W_{wt}#OEWK", f"WS_{wt}_r16_{d}#OEWK"):
                    mm = max(mm, abs(er_half(S1[k], span, neg) - rm.er(S1[k], span, neg)))
    return mm
rep["er_copy_vs_sealed_max_abs"] = er_check()

# ---------------------------------------------------------------- P6 platform parity of OWN references (CPU stage1 vs GPU stage2), existing arrays only
mxd, minrho, nvec = 0.0, 1.0, 0
for g, s in base_list:
    S1, _ = rm.load(RA / "stage1", g, s); S2, _ = rm.load(RA / "stage2", g, s)
    for arm in ARMS:
        for wt in rc.WTYPES:
            pairs = [(f"W_{wt}#{arm}", f"W_{wt}|OWN#{arm}")] + [(f"WS_{wt}_r{r}_{d}#{arm}", f"WS_{wt}_r{r}_{d}|OWN#{arm}") for r in rc.RATIOS for d in rc.DISTS]
            for a, b in pairs:
                va, vb = S1[a], S2[b]; nvec += 1
                mxd = max(mxd, float(np.abs(va - vb).max())); minrho = min(minrho, float(spearmanr(va, vb).statistic))
rep["platform_parity_raw_OWN"] = {"n_vectors": nvec, "max_abs_score_diff": mxd, "min_spearman": minrho}
m1 = pbA1.merge(pbA2[pbA2.D == "D1"], on=["gen", "seed", "arm", "wtype", "d", "r"], suffixes=("_s1", "_s2"))
mb1 = pbB1.merge(pbB2[pbB2.D == "D1"], on=["gen", "seed", "arm", "wtype", "d", "r"], suffixes=("_s1", "_s2"))
rep["platform_parity_metrics_OWN_stage1_vs_stage2"] = {
    "n_pairs": int(len(m1)),
    "max_ER_WS_diff": float((m1.ER_WS - m1.ER_WS_OWN).abs().max()), "max_ER_W_diff": float((m1.ER_W - m1.ER_W_OWN).abs().max()),
    "max_AP_WS_diff_old": float((m1.AP_WS - m1.AP_WS_OWN).abs().max()), "max_AP_W_diff_old": float((m1.AP_W - m1.AP_W_OWN).abs().max()),
    "max_AP_WS_diff_corrected": float((mb1.AP_WS - mb1.AP_WS_OWN).abs().max()), "max_AP_W_diff_corrected": float((mb1.AP_W - mb1.AP_W_OWN).abs().max())}
rep["bootstrap"] = {"B": rm.B, "seed": rm.BOOT_SEED}
import subprocess
for tag, R in (("replay_old_ap", RA), ("corrected_ap", RB)):
    pr = subprocess.run([sys.executable, str(RD / "reviews/r3_self_audit_1.py"), str(R)], capture_output=True, text=True)
    (OUT / f"self_audit_1_rerun_{tag}.txt").write_text(pr.stdout + pr.stderr)
a = (OUT / "self_audit_1_rerun_replay_old_ap.txt").read_text(); b = (OUT / "self_audit_1_rerun_corrected_ap.txt").read_text()
c0 = (RD / "reviews/r3_self_audit_1_out.txt").read_text()
rep["self_audit_rerun"] = {"replay_old_ap_identical_to_committed_out": a == c0, "corrected_identical_to_committed_out": b == c0}
json.dump(rep, open(OUT / "audit_report.json", "w"), indent=1, default=str)
print(json.dumps({k: rep[k] for k in rep if k not in ("top_cell_mean_diffs", "tie_by_D_col", "tie_overall")}, indent=1, default=str)[:7000])
