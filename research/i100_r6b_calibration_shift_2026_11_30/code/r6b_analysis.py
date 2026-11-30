"""I100 R6-B end-to-end replay (0 encode, CPU only).

usage:
  python r6b_analysis.py <vendor_dir> <inputs_dir> <real_archive_dir> <out_dir>
inputs_dir holds stageA/, vit_dev_baselines/, vit_dev_candidates/, numeric_sub/, p1/scoring_final/ (REPLAY.md).
real_archive_dir is the extracted #95 phase-1 i94_scores_meta.tar.gz (out_inj/...).
Writes every CSV under results/ (see README); the figure is drawn by r6b_figure.py from these CSVs.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r6b_data as rd  # noqa: E402
import r6b_phaseB as pB  # noqa: E402
import r6b_phaseC as pC  # noqa: E402
import r6b_rows as rr  # noqa: E402

SA_ARMS = ["BASE_LMP", "M0_LMP", "ZFUSE", "BASE_P", "TILE_P"]
DV_A = ["OWN:OEWK", "D1_SAFE:OEWK", "TRIM:OEWK", "OWN:M0"]
DV_B = ["RS_SOFT:OEWK", "ASINH_a0.5:OEWK", "FIX0:OEWK"]
DV_N = ["num:knn_ens", "num:num_ens", "num:knn1_m4", "num:diff1"]
C_ARMS = ["BASE_LMP", "M0_LMP", "ZFUSE"]
BOOT_SEED, BOOT_B = 202612300001, 2000
AL_FRONTIER = [0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12]


# ------------------------------------------------------------------------------------------ smoke (E2 parity)
def smoke_p1(ev, inp: Path, vendor: Path) -> float:
    P1 = rd.load_store(inp / "p1/scoring_final/scores", inp / "p1/scoring_final/meta")
    rows = []
    for arm in sorted({a for b in P1 for a, _ in P1[b]["scores"]}):
        tau = rd.lobo_taus(P1, arm, 0.01)
        for b in P1:
            for (a, c), s in P1[b]["scores"].items():
                if a == arm and rd.kind_of(c) in ("W", "S", "WS"):
                    r = ev.evaluate(s, P1[b]["meta"][c]["labels"], thresholds={0.01: tau[b]}, compute_vus=False)
                    rows.append(dict(arm=arm, kind=rd.kind_of(c), far=r["far_point@0.01"]))
    mine = pd.DataFrame(rows).groupby(["arm", "kind"]).far.mean().unstack()
    e2 = pd.read_csv(vendor.parents[1] / "reviews/erratum2/results/insample_far.csv").set_index("arm")
    return float(max((mine[k] - e2[k]).abs().max() for k in ("S", "W", "WS")))


# ------------------------------------------------------------------------------------------ phase A
def halo_decomp(store, taus, arms):
    out = []
    for b, D in store.items():
        for (arm, c), s in D["scores"].items():
            if arm not in arms or rd.kind_of(c) not in ("W", "S", "WS"):
                continue
            lab = D["meta"][c]["labels"]
            m8 = rd.bg_mask(lab, rd.TOL)
            hs, hw = np.zeros(len(s), bool), np.zeros(len(s), bool)
            for st, en, cl in rd.event_spans(lab):
                (hs if cl == "strong" else hw)[max(0, st - rd.HALO):min(len(s), en + rd.HALO)] = True
            al = (s > taus[(b, arm, c)]) & m8
            n8 = m8.sum()
            out.append(dict(base=b, arm=arm, cond=c, kind=rd.kind_of(c), fa_strong_halo=(al & hs).sum() / n8,
                            fa_weak_halo_only=(al & hw & ~hs).sum() / n8, fa_far=(al & ~hs & ~hw).sum() / n8,
                            frac_bg8_in_shalo=(m8 & hs).sum() / n8))
    return pd.DataFrame(out)


def phase_a(rows: pd.DataFrame, hd: pd.DataFrame) -> pd.DataFrame:
    s = rows[rows.kind == "N"].groupby("arm").bg8_iqr.median()          # descriptive scale only
    d = rows.copy()
    d["s"] = d.arm.map(s)
    for q in ("q50", "q99"):
        d[f"d{q}_240"] = (d[f"bg240_{q}"] - d[f"n0bg240_{q}"]) / d.s
    pb = d.groupby(["arm", "kind", "base"]).agg(far=("far_point@0.01", "mean"), far240=("far_point_halo@0.01", "mean"),
                                                 dq50=("dq50_240", "mean"), dq99=("dq99_240", "mean")).reset_index()
    agg = pb.groupby(["arm", "kind"]).agg(far=("far", "mean"), far240=("far240", "mean"), dq50=("dq50", "mean"), dq99=("dq99", "mean"),
                                          n_neg_dq99=("dq99", lambda v: int((v < 0).sum())), n_base=("base", "nunique"))
    h = hd.groupby(["arm", "kind", "base"])[["fa_strong_halo", "fa_weak_halo_only", "fa_far"]].mean().groupby(["arm", "kind"]).mean()
    return agg.join(h).reset_index()


# ------------------------------------------------------------------------------------------ phase B
def phase_b(rows: pd.DataFrame):
    res, sp = [], []
    for arm in C_ARMS:
        for bg in ("bg8", "bg240"):
            d = pB.add_target(rows[rows.arm == arm], bg=bg)
            d = d[np.isfinite(d.y)].reset_index(drop=True)
            for px in pB.PROXIES:
                sp.append(dict(arm=arm, bg=bg, proxy=px, **pB.spearman_table(d, px)))
                for sch in ("LOBO", "LTYPE", "LGEN"):
                    h = pB.heldout(d, px, sch)
                    if sch == "LTYPE":
                        for t, g in h.groupby("strong"):
                            res.append(dict(arm=arm, bg=bg, proxy=px, scheme=f"LTYPE:{t}", **pB.mae_ratio(g)))
                    else:
                        res.append(dict(arm=arm, bg=bg, proxy=px, scheme=sch, **pB.mae_ratio(h)))
        d = pB.add_target(rows[rows.arm == arm]).reset_index(drop=True)
        for px in ("c1", "c2", "c3"):
            h = pB.heldout(d, px, "LOBO", train_filter=(d.kind == "N"))
            res.append(dict(arm=arm, bg="bg8", proxy=px, scheme="NONLY_SUPPORT", **pB.mae_ratio(h)))
    res, sp = pd.DataFrame(res), pd.DataFrame(sp)
    r = res[(res.arm == "BASE_LMP") & (res.bg == "bg8") & (res.proxy == "c1")].set_index("scheme").ratio
    lobo_ok = r["LOBO"] <= 0.7
    type_ok = all(r[f"LTYPE:{t}"] <= 0.85 for t in ("BUMP64_a3", "SHIFT128_a3", "SPIKE4_a5"))
    verdict = "IDENTIFIED" if lobo_ok and type_ok else ("TYPE_SPECIFIC" if lobo_ok else "NOT_IDENTIFIED")
    return res, sp, verdict


# ------------------------------------------------------------------------------------------ phase C
def summ(C, arm, alpha):
    d = C[(C.arm == arm) & (C.alpha == alpha)].copy()
    d["abserr"], d["serr"] = (d.far_point - alpha).abs(), d.far_point - alpha
    d["ok"] = (d.abserr <= 0.5 * alpha).astype(float)
    pb = d.groupby(["method", "kind", "base"]).agg(abserr=("abserr", "mean"), serr=("serr", "mean"), ok=("ok", "mean"), far=("far_point", "mean"),
                                                    far240=("far_point_halo", "mean"), ep=("fa_ep_per_1k", "mean"), rw=("recall_weak", "mean"),
                                                    cw=("cover_weak", "mean"), cs=("cover_strong", "mean"), jr=("joint_recall", "mean")).reset_index()
    g = pb.groupby(["method", "kind"]).mean(numeric_only=True)
    return g.join(d.groupby(["method", "kind"]).abserr.quantile(0.9).rename("p90")), pb


def pboot(pb, m1, m2, kinds, col, bidx):
    a = pb[(pb.method == m1) & pb.kind.isin(kinds)].groupby("base")[col].mean()
    b = pb[(pb.method == m2) & pb.kind.isin(kinds)].groupby("base")[col].mean()
    dd = (a - b).dropna().sort_index().to_numpy()
    bs = dd[bidx[:, :len(dd)] % len(dd)].mean(1)
    return dict(m1=m1, m2=m2, kinds="+".join(kinds), metric=col, diff=dd.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975),
                npos=int((dd > 0).sum()), nneg=int((dd < 0).sum()), n=len(dd))


def phase_c(ev, SA, rows):
    C = pd.concat([pC.run(ev, SA, rows, arm, a, posthoc_proxies=("c1", "c3", "kappa")) for arm in C_ARMS for a in (0.01, 0.02)]
                  + [pC.run_extra(ev, SA, arm, a) for arm in C_ARMS for a in (0.01, 0.02)], ignore_index=True)
    bidx = np.random.default_rng(BOOT_SEED).integers(0, 30, size=(BOOT_B, 30))
    summ_rows, pairs = [], []
    for arm in C_ARMS:
        for alpha in (0.01, 0.02):
            g, pb = summ(C, arm, alpha)
            g = g.reset_index()
            g.insert(0, "alpha", alpha)
            g.insert(0, "arm", arm)
            summ_rows.append(g)
            for m1, m2 in [("TMAD", "T0"), ("TMS", "T0"), ("VLM_MS", "T0"), ("TSELF", "T0"), ("VLM_SLIDE", "T0"), ("TMS", "TMAD"),
                           ("PH_c1", "T0"), ("PH_c1", "TMAD"), ("PH_c1", "TMS"), ("PH_c3", "T0"), ("ORACLE", "T0")]:
                for kinds in [("N",), ("BEN",), ("W",), ("S", "WS")]:
                    pairs.append(dict(arm=arm, alpha=alpha, **pboot(pb, m1, m2, kinds, "abserr", bidx)))
                for kinds, col in [(("WS",), "rw"), (("W",), "rw"), (("S", "WS"), "cs"), (("N", "BEN"), "ep")]:
                    pairs.append(dict(arm=arm, alpha=alpha, **pboot(pb, m1, m2, kinds, col, bidx)))
    return C, pd.concat(summ_rows), pd.DataFrame(pairs)


def posthoc_ltype(ev, SA, rows, arm="BASE_LMP", alpha=0.01):
    recs = []
    for px in ("c1", "c3", "kappa"):
        d = pB.add_target(rows[rows.arm == arm]).reset_index(drop=True)
        for t in ("BUMP64_a3", "SHIFT128_a3", "SPIKE4_a5"):
            for b in sorted(d.base.unique()):
                tr = d[(d.base != b) & (d.strong != t)]
                f = pB.fit_bin(tr[px].to_numpy(float), tr.y.to_numpy(float))
                te = d[(d.base == b) & (d.strong == t)]
                p, out = pB.pred_bin(f, te[px].to_numpy(float))
                for (_, r), pp, oo in zip(te.iterrows(), p, out):
                    e = ev.evaluate(SA[b]["scores"][(arm, r.cond)], SA[b]["meta"][r.cond]["labels"],
                                    thresholds={alpha: r[f"tau0@{alpha:g}"] + r.s * pp}, compute_vus=False)
                    recs.append(dict(arm=arm, proxy=px, held_type=t, base=b, cond=r.cond, kind=r.kind, far=e[f"far_point@{alpha:g}"],
                                     rw=e[f"recall_weak@{alpha:g}"], cs=e[f"cover_strong@{alpha:g}"], outside=bool(oo)))
    return pd.DataFrame(recs)


def oracle_frontier(ev, SA):
    fr = []
    for arm in C_ARMS:
        for b in SA:
            for (a, c), s in SA[b]["scores"].items():
                if a != arm or rd.kind_of(c) not in ("W", "WS"):
                    continue
                lab = SA[b]["meta"][c]["labels"]
                m8 = rd.bg_mask(lab, rd.TOL)
                for al in AL_FRONTIER:
                    e = ev.evaluate(s, lab, thresholds={0.01: rd.series_tau(s[m8], al)}, compute_vus=False)
                    fr.append(dict(arm=arm, base=b, cond=c, kind=rd.kind_of(c), alpha=al, far=e["far_point@0.01"],
                                   rw=e["recall_weak@0.01"], cs=e["cover_strong@0.01"]))
    return pd.DataFrame(fr)


# ------------------------------------------------------------------------------------------ real (secondary diagnostic)
def real_semisyn(arc: Path):
    def mk(n, spans, pad):
        m = np.ones(n, bool)
        for a, b in spans:
            m[max(0, a - pad):min(n, b + pad)] = False
        return m
    rows = []
    for f in sorted(glob.glob(str(arc / "out_inj/scores/*.npz"))):
        z = np.load(f)
        M = json.loads(Path(f.replace("scores", "meta").replace(".npz", ".json")).read_text())
        rs = [(e["s"], e["e"] + 1) for e in M["events"]]
        Rf0, Rq0 = M["R_full0"], M["R_q0"]
        for mode in ("OWN", "D1"):
            for arm in ("OEWK", "M0"):
                sB = z[f"BASE|{mode}#{arm}"]
                n = len(sB)
                mB8 = mk(n, rs, 8)
                tauB = rd.series_tau(sB[mB8], 0.01)
                iqrB = np.subtract(*np.quantile(sB[mB8], [.75, .25]))
                for ck, inj in M["inj"].items():
                    if inj is None:
                        continue
                    s = z[f"INJ_{ck}|{mode}#{arm}"]
                    isp = [(inj["a"], inj["b"])]
                    m8, mfar = mk(n, rs + isp, 8), mk(n, rs + isp, 240)
                    hal = (~mk(n, isp, 240)) & m8
                    if mfar.sum() < 100:
                        continue
                    al = s > tauB
                    rows.append(dict(series=M["series"], bench=M["bench"], mode=mode, arm=arm, cond=ck, L=inj["L"], pos=inj["pos"], r=inj["r"],
                                     kappa_own=inj["kappa_own"], c1=inj["kappa_own"] * Rf0 / (inj["kappa_q"] * Rq0), c1_base=Rf0 / Rq0,
                                     dq50_far=(np.median(s[mfar]) - np.median(sB[mfar])) / iqrB,
                                     dq99_far=(np.quantile(s[mfar], .99) - np.quantile(sB[mfar], .99)) / iqrB,
                                     far_bg8=(al & m8).sum() / m8.sum(), far_inj_halo=(al & hal).sum() / m8.sum(),
                                     far_far=(al & mfar).sum() / mfar.sum(), far_far_base=(sB[mfar] > tauB).mean()))
    RE = pd.DataFrame(rows)
    RE["degenerate_base"] = RE.series.eq("art_increase_spike_density")
    R2 = RE[~RE.degenerate_base]
    ps = R2.groupby(["mode", "arm", "L", "r", "series"])[["dq99_far", "far_bg8", "far_inj_halo", "far_far", "far_far_base"]].mean().reset_index()
    gr = ps.groupby(["mode", "arm", "L", "r"]).agg(n=("series", "size"), dq99_med=("dq99_far", "median"),
                                                  n_neg=("dq99_far", lambda v: int((v < 0).sum())), far_bg8=("far_bg8", "mean"),
                                                  far_inj_halo=("far_inj_halo", "mean"), far_far=("far_far", "mean"),
                                                  far_far_base=("far_far_base", "mean")).reset_index()
    rho = pd.DataFrame([dict(mode=mo, arm=a, rho_c1=spearmanr(g.c1, g.dq99_far)[0], rho_kappa=spearmanr(g.kappa_own, g.dq99_far)[0], n=len(g))
                        for (mo, a), g in R2.groupby(["mode", "arm"])])
    return RE, gr, rho


def main():
    vendor, inp, arc, out = map(Path, sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    fx, ev = rd.import_vendor(str(vendor))
    log = {"smoke_p1_max_abs_diff_vs_E2": smoke_p1(ev, inp, vendor)}
    SA = rd.load_store(inp / "stageA/scores", inp / "stageA/meta", set(SA_ARMS))
    rSA = rr.build(fx, ev, SA, SA_ARMS, "SA")
    rSA.to_csv(out / "rows_SA.csv.gz", index=False, compression="gzip")
    S1 = rd.load_store(inp / "vit_dev_baselines/scores", inp / "vit_dev_baselines/meta", set(DV_A))
    S2 = rd.load_store(inp / "vit_dev_candidates/scores", inp / "vit_dev_candidates/meta", set(DV_B))
    S3 = rd.load_store(inp / "numeric_sub/scores", inp / "numeric_sub/meta", set(DV_N))
    DV = {}
    for b in S1:
        sc = dict(S1[b]["scores"])
        sc.update(S2[b]["scores"])
        for c in ("N0", "N1"):                         # FIX0 normal = OWN (#95 protocol: S-only/threshold reuse same-arm OWN)
            sc[("FIX0:OEWK", c)] = S1[b]["scores"][("OWN:OEWK", c)]
        sc.update({k: v for k, v in S3[b]["scores"].items() if k[1] in S1[b]["meta"]})
        DV[b] = {"scores": sc, "meta": S1[b]["meta"]}
    rDV = rr.build(fx, ev, DV, DV_A + DV_B + DV_N, "DV")
    rDV.to_csv(out / "rows_DV.csv.gz", index=False, compression="gzip")
    log["SA_vs_DV_OEWK_max_abs"] = float(max(np.abs(SA[b]["scores"][("BASE_LMP", c)] - DV[b]["scores"][("OWN:OEWK", c)]).max()
                                             for b in SA for c in DV[b]["meta"]))
    def tau(R):
        return dict(zip(zip(R.base, R.arm, R.cond), R["tau0@0.01"]))
    hSA = halo_decomp(SA, tau(rSA), ["BASE_LMP", "M0_LMP", "ZFUSE", "BASE_P", "TILE_P"])
    hDV = halo_decomp(DV, tau(rDV), DV_A + DV_B + DV_N)
    pd.concat([phase_a(rSA, hSA).assign(tag="SA"), phase_a(rDV, hDV).assign(tag="DV")]).to_csv(out / "phaseA_summary.csv", index=False)
    pd.concat([hSA.assign(tag="SA"), hDV.assign(tag="DV")]).to_csv(out / "phaseA_halo_series.csv.gz", index=False, compression="gzip")
    resB, spB, verdict = phase_b(rSA)
    resB.to_csv(out / "phaseB_heldout.csv", index=False)
    spB.to_csv(out / "phaseB_spearman.csv", index=False)
    log["phaseB_verdict_BASE_LMP_c1"] = verdict
    C, S, P = phase_c(ev, SA, rSA)
    C.to_csv(out / "phaseC_series.csv.gz", index=False, compression="gzip")
    S.to_csv(out / "phaseC_summary.csv", index=False)
    P.to_csv(out / "phaseC_paired.csv", index=False)
    posthoc_ltype(ev, SA, rSA).to_csv(out / "posthoc_ltype_series.csv.gz", index=False, compression="gzip")
    oracle_frontier(ev, SA).to_csv(out / "oracle_frontier.csv.gz", index=False, compression="gzip")
    RE, gr, rho = real_semisyn(arc)
    RE.to_csv(out / "real_semisyn_rows.csv.gz", index=False, compression="gzip")
    gr.to_csv(out / "real_semisyn_summary.csv", index=False)
    rho.to_csv(out / "real_semisyn_rho.csv", index=False)
    (out / "run_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()
