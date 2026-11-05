"""PXE Phase I zero-encode replay (PXE_PHASE1_PRERUN.md). 0 encodes, CPU only, on kuo.
Re-uses ALREADY-READ labels (Stage A six groups; TELCO labels read in the sealed TELCO run) -> exploratory evidence only.
Inputs: saved stitched+aligned score vectors ($RUN/ppm_20261105/scores, $RUN/telco_20261106/scores), the committed Stage A and
TELCO runners (imported only for their frozen series/label loaders), committed stage1.json (P per series) and per-series CSVs
(parity gate), and TELCO_labels_test.csv.
Arms are fixed, parameter-free operators on the saved vectors (identical to integration_analysis.py Part 3):
  rz(s) = (s - median) / (1.4826 MAD + 1e-9);  rk(s) = percentile rank
  kNN = A0_APk3_ovl; PPM = A0_PPM; PXE = rz(kNN) + rz(PPM - RAND); H2p = rz(kNN) + rz(PPM - kNN); FUSE = rz(kNN) + rz(PPM);
  RANKAVG = (rk(kNN) + rk(PPM)) / 2; NEG_CARD = rz(kNN) + rz(RAND - kNN); NEG_WINPHASE = rz(kNN) + rz(PHWIN - RAND).
Metric: VUS-PR = TSB-AD generate_curve(lab, s, find_length_rank(value, 1), 'opt', 250)[7] (same as Stage A / TELCO).
Usage: python phase1_replay.py <RUN> <OUT> <INPUT_DIR>"""
import os, sys, json, pathlib
import numpy as np, pandas as pd
RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve(); IN = pathlib.Path(sys.argv[3]).resolve()
OUT.mkdir(parents=True, exist_ok=True); NB, SEED = 10000, 20261107
ARMS = ["kNN", "PPM", "PXE", "H2p", "FUSE", "RANKAVG", "NEG_CARD", "NEG_WINPHASE"]

def rz(s): s = np.nan_to_num(np.asarray(s, float)); m = np.median(s); return (s - m) / (np.median(np.abs(s - m)) * 1.4826 + 1e-9)
def rk(s): return pd.Series(np.nan_to_num(np.asarray(s, float))).rank(pct=True).to_numpy()
def build(z):
    K, PH, RA, PW = (np.nan_to_num(np.asarray(z[k], float)) for k in ("A0_APk3_ovl", "A0_PPM", "A0_RANDk3_ovl", "A0_PHWINk3_ovl"))
    return {"kNN": K, "PPM": PH, "PXE": rz(K) + rz(PH - RA), "H2p": rz(K) + rz(PH - K), "FUSE": rz(K) + rz(PH),
            "RANKAVG": (rk(K) + rk(PH)) / 2, "NEG_CARD": rz(K) + rz(RA - K), "NEG_WINPHASE": rz(K) + rz(PW - RA)}

def loaders():
    sys.path.insert(0, str(IN)); argv = sys.argv
    sys.argv = ["x", str(RUN), str(OUT / "_importA")]; import ppm_stageA as A
    sys.argv = ["x", str(RUN), str(OUT / "_importT")]; import telco_confirm as Tc
    sys.argv = argv; return A, Tc

def one(job):
    from TSB_AD.utils.slidingWindows import find_length_rank
    from TSB_AD.evaluation.metrics import generate_curve
    A, Tc = loaders(); G, ds, f, P = job
    if G == "TELCO":
        x = Tc.values(f); lab = Tc.load_labels(str(IN / "TELCO_labels_test.csv"))[f]; z = dict(np.load(RUN / "telco_20261106" / "scores" / f"{f}.npz"))
    else:
        x, lab, _, _ = A.load_series(G, ds, f); z = dict(np.load(RUN / "ppm_20261105" / "scores" / f"{G}__{f}.npz"))
    if not lab.any(): return None
    win = int(find_length_rank(x.reshape(-1, 1), rank=1)); sig = build(z)
    row = {"group": G, "series": f, "P": P, "phase_valid": P is not None,
           "fallback_identity": bool(np.allclose(z["A0_PPM"], z["A0_APk3_ovl"]) and np.allclose(z["A0_RANDk3_ovl"], z["A0_APk3_ovl"]))}
    for k, s in sig.items(): row[f"VUS|{k}"] = float(generate_curve(lab.astype(int), s, win, "opt", 250)[7])
    return row

def boot(d, cl, rng):
    g = pd.Series(np.asarray(d, float)).groupby(np.asarray(cl)).mean().to_numpy()
    b = g[rng.integers(0, len(g), (NB, len(g)))].mean(1)
    return {"mean": round(float(np.mean(d)), 4), "ci95": [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)],
            "n": int(len(d)), "n_clusters": int(len(g)), "wins": int((np.asarray(d) > 0).sum()), "losses": int((np.asarray(d) < 0).sum())}

if __name__ == "__main__":
    from multiprocessing import Pool
    A, Tc = loaders()
    iA = json.load(open(IN / "stage1_A.json"))["info"]; iT = json.load(open(IN / "stage1_TELCO.json"))["info"]
    J = [(G, ds, f, iA[f]["P"]) for G, ds, f in A.jobs() if f in iA]  # amendment 1: restrict to the 288 committed Stage A series + [("TELCO", "TELCO", f, iT[f]["P"]) for f in Tc.NAMES]
    with Pool(12) as p: rows = [r for r in p.map(one, J, chunksize=1) if r is not None]
    df = pd.DataFrame(rows)
    # parity gate against committed per-series VUS (kNN, PPM)
    ref = pd.concat([pd.read_csv(IN / "ppm_A_per_series.csv")[["series", "cluster", "VUS|A0_APk3_ovl", "VUS|A0_PPM"]],
                     pd.read_csv(IN / "telco_per_series.csv").assign(cluster=lambda q: q.series)[["series", "cluster", "VUS|A0_APk3_ovl", "VUS|A0_PPM"]]])
    df = df.merge(ref, on="series", how="left")
    par = float(np.nanmax(np.abs(np.r_[df["VUS|kNN"] - df["VUS|A0_APk3_ovl"], df["VUS|PPM"] - df["VUS|A0_PPM"]])))
    R = {"n_rows": len(df), "parity_max_abs": par, "parity_pass": bool(par <= 1e-4 and df["VUS|A0_APk3_ovl"].notna().all()),
         "nonphase_fallback_identity_all": bool(df.loc[~df.phase_valid, "fallback_identity"].all())}
    df = df.drop(columns=["VUS|A0_APk3_ovl", "VUS|A0_PPM"]); df["cycles_per_window"] = 240 / df.P.astype(float)
    df.round(5).to_csv(OUT / "phase1_per_series.csv", index=False)
    pv = df[df.phase_valid].copy(); rng = np.random.default_rng(SEED)
    sparse = pv[pv.cycles_per_window <= 3]; sparse_nt = sparse[sparse.group != "TELCO"]
    sets = {g: pv[pv.group == g] for g in ["A3", "A4", "NABDEV", "NABU", "ELB_SMD", "TELCO"]}
    sets.update({"SPARSE_le3_all": sparse, "SPARSE_le3_noTELCO": sparse_nt, "DENSE_gt3": pv[pv.cycles_per_window > 3], "ALL_phase_valid": pv,
                 "ALL_eligible": df})
    R["group_mean_VUS"] = {s: {a: round(float(q[f"VUS|{a}"].mean()), 4) for a in ARMS} for s, q in sets.items()}
    R["contrasts"] = {s: {f"PXE - {b}": boot(q["VUS|PXE"] - q[f"VUS|{b}"], q.cluster, rng) for b in ARMS if b != "PXE"} |
                         {f"{a} - kNN": boot(q[f"VUS|{a}"] - q["VUS|kNN"], q.cluster, rng) for a in ("H2p", "NEG_CARD", "NEG_WINPHASE", "FUSE", "RANKAVG")}
                      for s, q in sets.items()}
    C = R["contrasts"]; fires = []
    for s in ("SPARSE_le3_all", "SPARSE_le3_noTELCO"):
        if C[s]["PXE - kNN"]["mean"] <= 0: fires.append(f"(i) PXE-kNN<=0 in {s}")
    for g in ["A3", "A4", "NABDEV", "NABU", "ELB_SMD", "TELCO"]:
        gain = C[g]["PXE - kNN"]["mean"]; neg = C[g]["NEG_CARD - kNN"]["mean"]
        if gain > 0 and neg >= 0.5 * gain: fires.append(f"(ii) NEG_CARD recovers >=50% of gain in {g}")
        if gain < -0.02: fires.append(f"(iii) PXE-kNN<-0.02 in {g}")
    R["stop_rules_fired"] = fires
    R["label"] = "PARITY_FAIL" if not R["parity_pass"] else ("PHASE_I_STOP_NO_UNIQUE_INTEGRATION_GAIN" if fires else "PHASE_I_PASS_COMPLEMENTARITY_RESEARCHABLE")
    R["parsimony_carry_forward"] = "PXE" if C["SPARSE_le3_all"]["PXE - H2p"]["mean"] > 0 and C["SPARSE_le3_noTELCO"]["PXE - H2p"]["mean"] > 0 else "H2p"
    (OUT / "phase1_result.json").write_text(json.dumps(R, indent=1))
    print(json.dumps({k: R[k] for k in ("n_rows", "parity_max_abs", "parity_pass", "nonphase_fallback_identity_all", "stop_rules_fired", "label", "parsimony_carry_forward")}))
