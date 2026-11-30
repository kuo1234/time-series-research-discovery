"""R6-B Review Erratum 1 — end-to-end replay (0 encode, CPU). Reviewer 6115017674.

usage: python e1_run.py <vendor_dir> <inputs_dir> <real_archive_dir> <results_dir_of_e894065> <out_dir>
  inputs_dir   : stageA/{scores,meta}, stageA_run_summary.json, vit_dev_baselines/, vit_dev_candidates/, numeric_sub/ (REPLAY.md)
  results_dir  : the committed results/ of the original study (rows_SA.csv.gz, rows_DV.csv.gz, phaseC_series.csv.gz)
Fails explicitly on any manifest/hash, base/arm/condition-set, length/finite or label mismatch (P1 replay integrity).
"""
from __future__ import annotations

import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
_ORIG = next(p / "code" for p in HERE.parents if (p / "code" / "r6b_data.py").exists())
sys.path.insert(0, str(_ORIG))                           # original study code (r6b_data, r6b_phaseC) — imported, not modified
import e1_folds as F  # noqa: E402
import e1_oracle as OR  # noqa: E402
import r6b_data as rd  # noqa: E402
import r6b_phaseC as pC  # noqa: E402

ARMS = ("BASE_LMP", "M0_LMP", "ZFUSE")
SA_EXTRA = ("BASE_P", "TILE_P")
N_BASES, SA_CONDS, DV_CONDS, T = 30, 53, 28, 1440
KEYS = ("far_point", "far_point_halo", "fa_ep_per_1k", "recall_weak", "recall_strong", "cover_weak", "cover_strong", "joint_recall")


class IntegrityError(RuntimeError):
    pass


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check_store(fx, store, run_summary: Path | None, score_dir: Path, arms, n_conds, label="SA"):
    if len(store) != N_BASES:
        raise IntegrityError(f"{label}: expected {N_BASES} bases, got {len(store)}")
    if run_summary is not None:
        man = json.loads(run_summary.read_text())["bases"]
        for b in store:
            if _sha(score_dir / f"{b}.npz") != man[b]["sha256"]:
                raise IntegrityError(f"{label}: sha256 mismatch for {b}")
    for b, D in store.items():
        conds = set(D["meta"])
        if len(conds) != n_conds:
            raise IntegrityError(f"{label}: {b} has {len(conds)} conditions, expected {n_conds}")
        for arm in arms:
            have = {c for (a, c) in D["scores"] if a == arm}
            if have != conds:
                raise IntegrityError(f"{label}: {b} arm {arm} condition set mismatch")
        for (a, c), s in D["scores"].items():
            if s.shape != (T,) or not np.isfinite(s).all():
                raise IntegrityError(f"{label}: {b} {a}|{c} bad shape or non-finite")
        gen, seed = b.split("_")
        base = [x for x in fx.bases("DEV") if x.gen == gen and x.seed == int(seed)]
        C = fx.conditions(base[0])
        for c in conds:
            if C[c]["labels"] != D["meta"][c]["labels"]:
                raise IntegrityError(f"{label}: label mismatch {b} {c}")
    return True


def boot(x, seed, B=4000):
    x = np.asarray(x, float)
    bs = x[np.random.default_rng(seed).integers(0, len(x), size=(B, len(x)))].mean(1)
    return x.mean(), np.quantile(bs, .025), np.quantile(bs, .975), int((x > 0).sum()), int((x < 0).sum()), len(x)


def main():
    vendor, inp, arc, old, out = map(Path, sys.argv[1:6])
    out.mkdir(parents=True, exist_ok=True)
    fx, ev = rd.import_vendor(str(vendor))
    log = {}
    # ---------------------------------------------------------------- integrity
    SA = rd.load_store(inp / "stageA/scores", inp / "stageA/meta", set(ARMS + SA_EXTRA))
    check_store(fx, SA, inp / "stageA_run_summary.json", inp / "stageA/scores", ARMS + SA_EXTRA, SA_CONDS, "SA")
    for d_ in ("vit_dev_baselines", "vit_dev_candidates"):
        man = json.loads((inp / d_ / "run_summary.json").read_text())["bases"]
        bad = [b for b in man if _sha(inp / d_ / "scores" / f"{b}.npz") != man[b]["sha256"]]
        if bad or len(man) != N_BASES:
            raise IntegrityError(f"{d_}: manifest mismatch {bad[:3]}")
    log["integrity"] = "SA 30x53x5 hashes/sets/lengths/labels OK; DV manifests OK"

    # ---------------------------------------------------------------- P0-1..5 fold-contained Phase B
    Tall, NRM = F.series_table(SA, list(ARMS), rd)
    rS = pd.read_csv(old / "rows_SA.csv.gz")
    Tall = Tall.merge(rS.drop_duplicates(["base", "cond"])[["base", "cond", "c1", "c2", "c3", "kappa"]], on=["base", "cond"], how="left")
    chk = Tall.merge(rS[["base", "arm", "cond", "bg8_q99"]], on=["base", "arm", "cond"])
    log["qlin_vs_original_bg8_q99_max_abs"] = float((chk["qlin@0.01"] - chk.bg8_q99).abs().max())
    res = []
    for arm in ARMS:
        T_ = Tall[Tall.arm == arm].reset_index(drop=True)
        for alpha in (0.01, 0.02):
            for qk, sm in (("disc", "pooled"), ("lin", "pooled"), ("disc", "medser")):
                for px in ("c1", "c2", "c3", "kappa"):
                    for sch in ("LOBO", "LTYPE", "LGEN"):
                        h = F.heldout(T_, NRM[arm], px, sch, alpha, qk, sm)
                        groups = h.groupby("strong") if sch == "LTYPE" else [(None, h)]
                        for t, g in groups:
                            res.append(dict(arm=arm, alpha=alpha, q=qk, s=sm, proxy=px, scheme=f"LTYPE:{t}" if t else sch, **F.mae_table(g)))
                for px in ("c1", "c2", "c3"):
                    h = F.heldout(T_, NRM[arm], px, "LOBO", alpha, qk, sm, train_filter=(T_.kind == "N").to_numpy())
                    res.append(dict(arm=arm, alpha=alpha, q=qk, s=sm, proxy=px, scheme="NONLY", **F.mae_table(h)))
    RB = pd.DataFrame(res)
    RB.to_csv(out / "e1_phaseB_heldout.csv", index=False)

    def verdict(sub):
        r = sub.set_index("scheme").ratio_vs_mean
        lobo = r["LOBO"] <= 0.7
        typ = all(r[f"LTYPE:{t}"] <= 0.85 for t in ("BUMP64_a3", "SHIFT128_a3", "SPIKE4_a5"))
        return "IDENTIFIED" if lobo and typ else ("TYPE_SPECIFIC" if lobo else "NOT_IDENTIFIED")
    log["phaseB_verdicts_c1"] = {f"{a}|{al}|{q}|{s}": verdict(g) for (a, al, q, s), g in RB[RB.proxy == "c1"].groupby(["arm", "alpha", "q", "s"])}

    # ---------------------------------------------------------------- post-hoc PH (fold-contained, alpha-specific targets)
    recs = []
    for scheme, arms in (("LOBO", ARMS), ("LTYPE", ("BASE_LMP",))):
        for arm in arms:
            T_ = Tall[Tall.arm == arm].reset_index(drop=True)
            for alpha in (0.01, 0.02):
                for px in ("c1", "c3", "kappa"):
                    for r in F.ph_thresholds(T_, NRM[arm], px, alpha, scheme).itertuples(index=False):
                        e = ev.evaluate(SA[r.base]["scores"][(arm, r.cond)], SA[r.base]["meta"][r.cond]["labels"], thresholds={alpha: r.tau},
                                        compute_vus=False)
                        recs.append(dict(scheme=scheme, arm=arm, alpha=alpha, method=f"PH_{px}", base=r.base, cond=r.cond, kind=r.kind,
                                         strong=r.strong, tau=r.tau, outside=r.outside, **{k: e.get(f"{k}@{alpha:g}", np.nan) for k in KEYS}))
    pd.DataFrame(recs).to_csv(out / "e1_posthoc_series.csv.gz", index=False, compression="gzip")

    # ---------------------------------------------------------------- matched realised FP-budget scalar oracle vs VLM_SLIDE
    recs = []
    for arm in ARMS:
        for alpha in (0.01, 0.02):
            for b, D in SA.items():
                for (a, c), s in D["scores"].items():
                    if a != arm:
                        continue
                    lab = D["meta"][c]["labels"]
                    m8 = rd.bg_mask(lab, rd.TOL)
                    sl = s - pC.slide_tau(s, alpha)
                    B = OR.fp_count(sl > 0, m8)
                    tau = OR.budget_tau(s, m8, B)
                    for meth, sc, th in (("VLM_SLIDE", sl, 0.0), ("ORACLE_MATCHED_FP", s, tau)):
                        e = ev.evaluate(sc, lab, thresholds={alpha: th}, compute_vus=False)
                        recs.append(dict(arm=arm, alpha=alpha, base=b, cond=c, kind=rd.kind_of(c), strong=rd.cond_fields(c)["strong"], method=meth,
                                         fp=OR.fp_count(sc > th, m8), budget=B, n_bg8=int(m8.sum()), **{k: e.get(f"{k}@{alpha:g}", np.nan) for k in KEYS}))
    MB = pd.DataFrame(recs)
    MB.to_csv(out / "e1_matched_budget_series.csv.gz", index=False, compression="gzip")
    rows, sd = [], 0
    for arm in ARMS:
        for alpha in (0.01, 0.02):
            spec = [(("WS",), None, c) for c in ("recall_weak", "cover_weak", "cover_strong", "joint_recall", "fa_ep_per_1k")]
            spec += [(("W",), None, c) for c in ("recall_weak", "cover_weak", "fa_ep_per_1k")] + [(("S",), None, c) for c in ("cover_strong", "fa_ep_per_1k")]
            spec += [(("N", "BEN"), None, "fa_ep_per_1k")]
            spec += [(("WS",), t, c) for t in ("BUMP64_a3", "SHIFT128_a3", "SPIKE4_a5") for c in ("recall_weak", "cover_strong")]
            for kinds, t, col in spec:
                sd += 1
                d = MB[(MB.arm == arm) & (MB.alpha == alpha) & MB.kind.isin(kinds)]
                if t:
                    d = d[d.strong == t]
                A = d[d.method == "VLM_SLIDE"].groupby("base")[col].mean()
                Bv = d[d.method == "ORACLE_MATCHED_FP"].groupby("base")[col].mean()
                m, lo, hi, npos, nneg, n = boot((A - Bv).dropna().sort_index().to_numpy(), 202612300500 + sd)
                rows.append(dict(arm=arm, alpha=alpha, kinds="+".join(kinds), strong=t or "all", metric=col, diff=m, lo=lo, hi=hi, n_pos=npos, n_neg=nneg, n=n))
    pd.DataFrame(rows).to_csv(out / "e1_matched_budget_paired.csv", index=False)
    oo = MB[MB.method == "ORACLE_MATCHED_FP"]
    log["oracle_budget_shortfall_max"] = int((oo.budget - oo.fp).max())
    log["oracle_budget_violations"] = int((oo.fp > oo.budget).sum())
    log["zero_budget_series"] = int((MB[MB.method == "VLM_SLIDE"].budget == 0).sum())

    # ---------------------------------------------------------------- added FP vs aligned N0 (SA, DV) and vs BASE (REAL)
    def added_fp(store, arms, taus, tag):
        rows_ = []
        for b, D in store.items():
            for (arm, c), s in D["scores"].items():
                if arm not in arms or rd.kind_of(c) not in ("W", "S", "WS") or (arm, "N0") not in D["scores"]:
                    continue
                n0, lab = D["scores"][(arm, "N0")], D["meta"][c]["labels"]
                m8 = rd.bg_mask(lab, rd.TOL)
                hs, hw = np.zeros(T, bool), np.zeros(T, bool)
                for st, en, cl in rd.event_spans(lab):
                    (hs if cl == "strong" else hw)[max(0, st - rd.HALO):min(T, en + rd.HALO)] = True
                tau, n8 = taus[(b, arm, c)], m8.sum()
                r = dict(tag=tag, base=b, arm=arm, cond=c, kind=rd.kind_of(c), strong=rd.cond_fields(c)["strong"], n_bg8=int(n8))
                for k, m in (("strong_halo", m8 & hs), ("weak_only_halo", m8 & hw & ~hs), ("far", m8 & ~hs & ~hw)):
                    r[f"fp_{k}"], r[f"fpN0_{k}"] = (s[m] > tau).sum() / n8, (n0[m] > tau).sum() / n8
                    r[f"added_{k}"] = r[f"fp_{k}"] - r[f"fpN0_{k}"]
                rows_.append(r)
        return pd.DataFrame(rows_)
    rDV = pd.read_csv(old / "rows_DV.csv.gz")
    S1 = rd.load_store(inp / "vit_dev_baselines/scores", inp / "vit_dev_baselines/meta", {"OWN:OEWK", "D1_SAFE:OEWK", "TRIM:OEWK", "OWN:M0"})
    S2 = rd.load_store(inp / "vit_dev_candidates/scores", inp / "vit_dev_candidates/meta", {"RS_SOFT:OEWK", "ASINH_a0.5:OEWK", "FIX0:OEWK"})
    S3 = rd.load_store(inp / "numeric_sub/scores", inp / "numeric_sub/meta", {"num:knn_ens", "num:num_ens", "num:knn1_m4", "num:diff1"})
    DV = {}
    for b in S1:
        sc = dict(S1[b]["scores"])
        sc.update(S2[b]["scores"])
        for c in ("N0", "N1"):
            sc[("FIX0:OEWK", c)] = S1[b]["scores"][("OWN:OEWK", c)]
        sc.update({k: v for k, v in S3[b]["scores"].items() if k[1] in S1[b]["meta"]})
        DV[b] = {"scores": sc, "meta": S1[b]["meta"]}
    tau = lambda R: dict(zip(zip(R.base, R.arm, R.cond), R["tau0@0.01"]))  # noqa: E731
    AF = pd.concat([added_fp(SA, ARMS + SA_EXTRA, tau(rS), "SA"), added_fp(DV, list(rDV.arm.unique()), tau(rDV), "DV")])
    AF.to_csv(out / "e1_added_fp_series.csv.gz", index=False, compression="gzip")
    cc = [c for c in AF.columns if c.startswith(("fp_", "fpN0_", "added_"))]
    (AF.groupby(["tag", "arm", "kind", "base"])[cc].mean().groupby(["tag", "arm", "kind"]).mean() * 100).to_csv(out / "e1_added_fp_summary_pp.csv")

    def mk(n, spans, pad):
        m = np.ones(n, bool)
        for a_, b_ in spans:
            m[max(0, a_ - pad):min(n, b_ + pad)] = False
        return m
    rows = []
    for f in sorted(glob.glob(str(arc / "out_inj/scores/*.npz"))):
        z = np.load(f)
        M = json.loads(Path(f.replace("scores", "meta").replace(".npz", ".json")).read_text())
        rs = [(e["s"], e["e"] + 1) for e in M["events"]]
        for mode in ("OWN", "D1"):
            for arm in ("OEWK", "M0"):
                sB = z[f"BASE|{mode}#{arm}"]
                n = len(sB)
                tauB = rd.series_tau(sB[mk(n, rs, 8)], 0.01)
                for ck, inj in M["inj"].items():
                    if inj is None:
                        continue
                    s = z[f"INJ_{ck}|{mode}#{arm}"]
                    isp = [(inj["a"], inj["b"])]
                    m8, ih, rh = mk(n, rs + isp, 8), ~mk(n, isp, 240), ~mk(n, rs, 240)
                    regs = {"inj_halo": m8 & ih, "real_halo": m8 & rh & ~ih, "far": m8 & ~ih & ~rh}
                    r = dict(series=M["series"], bench=M["bench"], mode=mode, arm=arm, cond=ck, L=inj["L"], r=inj["r"], n_bg8=int(m8.sum()),
                             n_far=int(regs["far"].sum()))
                    for k, m in regs.items():
                        r[f"fp_{k}"] = (s[m] > tauB).sum() / m8.sum()
                        r[f"added_{k}"] = ((s[m] > tauB).sum() - (sB[m] > tauB).sum()) / m8.sum()
                    rows.append(r)
    RA = pd.DataFrame(rows)
    RA["degenerate"] = RA.series.eq("art_increase_spike_density")
    RA.to_csv(out / "e1_real_added_fp_rows.csv.gz", index=False, compression="gzip")
    ac = ["added_inj_halo", "added_real_halo", "added_far"]

    def rs_(d):
        ps = d.groupby(["mode", "arm", "L", "r", "series"])[ac].mean()
        g = ps.groupby(["mode", "arm", "L", "r"]).mean() * 100
        g["n_series"] = ps.groupby(["mode", "arm", "L", "r"]).size()
        return g
    pd.concat([rs_(RA[~RA.degenerate]).assign(variant="exclude_degenerate"), rs_(RA).assign(variant="include_degenerate")]).to_csv(
        out / "e1_real_added_fp_summary.csv")

    # ---------------------------------------------------------------- per-series tolerance of existing threshold controls (no recompute)
    C2 = pd.read_csv(old / "phaseC_series.csv.gz")
    d = C2[C2.method.isin(["T0", "TMAD", "TMS", "VLM_MS"])].copy()
    d["ok"] = ((d.far_point - d.alpha).abs() <= 0.5 * d.alpha).astype(float)
    d["over2x"] = (d.far_point > 2 * d.alpha).astype(float)
    d["zero"] = (d.far_point == 0).astype(float)
    d.groupby(["arm", "alpha", "method", "kind"])[["ok", "over2x", "zero", "far_point"]].mean().reset_index().to_csv(out / "e1_per_series_tolerance.csv", index=False)

    (out / "e1_run_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1)[:3000])


if __name__ == "__main__":
    main()
