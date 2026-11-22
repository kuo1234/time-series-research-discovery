"""Q-BF Gate 0 (FUSION_PROTOCOL.md section 3). LABEL-FREE: opens no anomaly label of any DEV/HOLD series, 0 CLIP.
Checks the sealed Q-B score vectors, the alignment contract, Q / tie / constant / monotone behaviour on real vectors,
and (on SYNTHETIC labels only) that the sealed Q-B metric formulas are invariant to Q (strictly increasing map).
Usage: python qbf_gate0.py <RUN> <QB_SCORES> <EREAD_SCORES> <tarball_sha_csv> <manifest> <split> <OUT>"""
import hashlib, json, os, pathlib, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import get_context
import numpy as np, pandas as pd
RUN, QBS, ESC, TSHA, MANCSV, SPLITCSV, OUT = (pathlib.Path(a).resolve() for a in sys.argv[1:8])
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import p11_common as pc, qbf_common as qc
NY = ["NAB_Art", "NAB_AdEx", "NAB_AWS", "NAB_Traffic", "NAB_Tweets", "MSL", "SMAP"]
INC_KEY = "FINAL|OEWK|LMP|TOP25|MEAN"


def sha_arr(v):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(v, np.float64)).tobytes()).hexdigest()


def spear(a, b):
    from scipy.stats import spearmanr
    if np.ptp(a) == 0 or np.ptp(b) == 0: return float("nan")
    return float(spearmanr(a, b).statistic)


def topj(a, b, q=0.01):
    k = max(1, int(round(q * len(a)))); A = set(np.argsort(-a, kind="stable")[:k]); B = set(np.argsort(-b, kind="stable")[:k])
    return len(A & B) / len(A | B)


def one(args):
    b, f, tsha, man = args
    sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
    eu = gp.load(RUN / "VLM4TS" / "src" / "evaluation" / "evaluation_utils.py", "eu")
    p = pc.paths(RUN, b, f); csv = p["data"] / f"{f}.csv"
    x = pd.read_csv(csv)["value"].to_numpy(float); T = len(x); n = qc.nwin(T); L = qc.prealign_len(T)
    qp = QBS / b / f"{f}.npz"; z = np.load(qp); r = dict(benchmark=b, series=f, T=T, n_win=n, L_prealign=L, tail_pad=T - L)
    r["qb_npz_sha"] = pc.sha(qp); r["qb_npz_sha_match_tarball"] = r["qb_npz_sha"] == tsha
    r["value_csv_sha_match_manifest"] = pc.sha(csv) == man["value_csv_sha"]; r["T_match_manifest"] = T == int(man["T"])
    r["n_match_manifest"] = n == int(man["n_win"])
    r["prealign_len_ok"] = all(z[k].shape == (L,) for k in ("A16_RAW", "A240_RAW", "RAW_APk3_ovl"))
    r["lineB_len_ok"] = all(z[k].shape == (T,) for k in z.files if k.startswith("B"))
    r["finite_ok"] = all(np.isfinite(z[k]).all() for k in z.files)
    fa = qc.fused_arms(eu, z, T); fb = qc.fused_arms(eu, np.load(qp), T)          # re-read determinism
    r["reread_identical"] = all(np.array_equal(fa[k], fb[k]) for k in fa)
    s16, s240, M = fa["s16"], fa["s240"], fa["MIX"]
    for k, v in (("s16", s16), ("s240", s240), ("MIX", M)):
        r[f"tiefrac_{k}"] = 1.0 - len(np.unique(v)) / T; r[f"const_{k}"] = bool(np.ptp(v) == 0)
    r["mix_min"], r["mix_max"] = float(M.min()), float(M.max())
    r["mix_sha"] = sha_arr(M); r["s16_sha"] = sha_arr(s16); r["s240_sha"] = sha_arr(s240)
    # strictly increasing maps applied to the base scores: MIX must not change except where float rounding merges values
    for name, g in (("affine", lambda v: 3.0 * v + 7.0), ("cube", lambda v: v ** 3), ("log1p", np.log1p)):
        M2 = qc.mix(g(s16), g(s240)); r[f"inv_{name}_maxabs"] = float(np.abs(M2 - M).max())
        r[f"inv_{name}_nchanged"] = int((M2 != M).sum())
        r[f"inv_{name}_new_ties"] = int((len(np.unique(s16)) - len(np.unique(g(s16)))) + (len(np.unique(s240)) - len(np.unique(g(s240)))))
    # label-free relations (descriptive)
    e = np.load(ESC / b / f"{f}.npz"); inc = qc.align_once(eu, e[INC_KEY], T); rap = qc.align_once(eu, z["RAW_APk3_ovl"], T)
    r["eread_npz_sha"] = pc.sha(ESC / b / f"{f}.npz")
    r["rho_s16_s240"] = spear(s16, s240); r["rho_MIX_s16"] = spear(M, s16); r["rho_MIX_s240"] = spear(M, s240)
    r["rho_MIX_INC"] = spear(M, inc); r["rho_MIX_RAWAPk3"] = spear(M, rap); r["rho_s240_INC"] = spear(s240, inc)
    r["j1_MIX_INC"] = topj(M, inc); r["j1_MIX_RAWAPk3"] = topj(M, rap); r["j1_s16_s240"] = topj(s16, s240)
    return r


def fixture():
    """Synthetic labels only. Sealed Q-B metric formulas (VUS-PR generate_curve opt/250, AP, AP8, EVT, LOCERR) on s vs Q(s)."""
    from TSB_AD.evaluation.metrics import generate_curve
    from TSB_AD.utils.slidingWindows import find_length_rank
    from sklearn.metrics import average_precision_score as aps
    rng = np.random.default_rng(20261122); out = []
    def dil(l, rr=8):
        o = np.zeros_like(l)
        for i in np.flatnonzero(l): o[max(0, i - rr): i + rr + 1] = 1
        return o
    def evt_loc(v, lab):
        lab8 = dil(lab); sn = np.sort(v[lab8 == 0]); d = np.diff(np.r_[0, lab, 0]); S0 = np.flatnonzero(d == 1); E0 = np.flatnonzero(d == -1) - 1
        a, l = [], []
        for s0, e0 in zip(S0, E0):
            sc = v[s0:e0 + 1].max(); a.append((np.searchsorted(sn, sc, "left") + 0.5 * (np.searchsorted(sn, sc, "right") - np.searchsorted(sn, sc, "left"))) / len(sn))
            lo, hi = max(0, s0 - 240), min(len(v), e0 + 241); t = lo + int(np.argmax(v[lo:hi])); l.append(0 if s0 <= t <= e0 else int(min(abs(t - s0), abs(t - e0))))
        return np.array(a), np.array(l)
    for i in range(12):
        T = int(rng.integers(1500, 4000)); t = np.arange(T); x = np.sin(2 * np.pi * t / rng.integers(40, 300)) + 0.2 * rng.normal(size=T)
        lab = np.zeros(T, int)
        for _ in range(int(rng.integers(1, 4))):
            s0 = int(rng.integers(100, T - 400)); lab[s0:s0 + int(rng.integers(17, 300))] = 1
        s = np.round(np.abs(rng.normal(size=T)) + 1.5 * lab * rng.random(), 2 if i % 2 else 6)    # ties on even/odd
        s = np.repeat(s[::60], 60)[:T] if i % 3 == 0 else s                                         # piecewise-constant like A240
        q = qc.Q(s); win = int(find_length_rank(x.reshape(-1, 1), rank=1))
        dv = abs(generate_curve(lab, s, win, "opt", 250)[7] - generate_curve(lab, q, win, "opt", 250)[7])
        da = abs(aps(lab, s) - aps(lab, q)); d8 = abs(aps(dil(lab), s) - aps(dil(lab), q))
        a1, l1 = evt_loc(s, lab); a2, l2 = evt_loc(q, lab)
        out.append(dict(i=i, T=T, win=win, dVUS=dv, dAP=da, dAP8=d8, dEVT=float(np.abs(a1 - a2).max()), dLOC=int(np.abs(l1 - l2).max()),
                        tiefrac=1 - len(np.unique(s)) / T))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv(MANCSV).merge(pd.read_csv(SPLITCSV), on=["benchmark", "series"]); M = M[(M.split == "DEV") & M.benchmark.isin(NY)]
    ts = pd.read_csv(TSHA, header=None, names=["sha", "path"]); ts["key"] = ts.path.str.replace("scores/", "", regex=False).str.replace(".npz", "", regex=False)
    tsd = dict(zip(ts.key, ts.sha))
    jobs = [(r.benchmark, r.series, tsd.get(f"{r.benchmark}/{r.series}"), r._asdict()) for r in M.itertuples()]
    with get_context("spawn").Pool(16) as p: rows = p.map(one, jobs, chunksize=1)
    D = pd.DataFrame(rows); D.to_csv(OUT / "qbf_gate0_per_series.csv", index=False)
    fx = pd.DataFrame(fixture()); fx.to_csv(OUT / "qbf_gate0_rank_invariance_fixture.csv", index=False)
    src = (HERE / "qbf_score.py").read_text() if (HERE / "qbf_score.py").exists() else ""
    no_knn = all(t not in src for t in ("lineA(", "lineB(", "raw_apk3_ovl(", "lineA_window_scores("))
    bools = [c for c in D.columns if c.endswith(("_ok", "_match_tarball", "_match_manifest", "_identical"))]
    g = dict(n_series=int(len(D)), expected=65, tarball_series=int(len(tsd)), series_set_equal=set(tsd) == {f"{b}/{f}" for b, f, _, _ in jobs},
             all_checks={c: bool(D[c].all()) for c in bools}, any_const_MIX=bool(D.const_MIX.any()),
             const_s16=int(D.const_s16.sum()), const_s240=int(D.const_s240.sum()),
             mix_range=[float(D.mix_min.min()), float(D.mix_max.max())],
             invariance={k: dict(max_abs=float(D[f"inv_{k}_maxabs"].max()), series_changed=int((D[f"inv_{k}_nchanged"] > 0).sum()),
                                 series_changed_without_new_ties=int(((D[f"inv_{k}_nchanged"] > 0) & (D[f"inv_{k}_new_ties"] == 0)).sum()))
                         for k in ("affine", "cube", "log1p")},
             fixture_max=dict(dVUS=float(fx.dVUS.max()), dAP=float(fx.dAP.max()), dAP8=float(fx.dAP8.max()), dEVT=float(fx.dEVT.max()), dLOC=int(fx.dLOC.max())),
             score_stage_has_no_knn_calls=no_knn,
             median=dict(rho_s16_s240=float(D.rho_s16_s240.median()), rho_MIX_INC=float(D.rho_MIX_INC.median()), rho_MIX_RAWAPk3=float(D.rho_MIX_RAWAPk3.median()),
                         rho_s240_INC=float(D.rho_s240_INC.median()), j1_MIX_INC=float(D.j1_MIX_INC.median()), j1_s16_s240=float(D.j1_s16_s240.median()),
                         tiefrac_s16=float(D.tiefrac_s16.median()), tiefrac_s240=float(D.tiefrac_s240.median()), tiefrac_MIX=float(D.tiefrac_MIX.median())),
             tail_pad_range=[int(D.tail_pad.min()), int(D.tail_pad.max())],
             mix_sha_manifest_sha=hashlib.sha256("\n".join(f"{a}/{b},{c}" for a, b, c in D[["benchmark", "series", "mix_sha"]].itertuples(index=False)).encode()).hexdigest())
    g["GATE0_PASS"] = bool(g["n_series"] == 65 and g["series_set_equal"] and all(g["all_checks"].values()) and not g["any_const_MIX"]
                           and max(v for k, v in g["fixture_max"].items()) <= 1e-9 and no_knn)
    json.dump(g, open(OUT / "qbf_gate0.json", "w"), indent=1); print("QBF_GATE0", json.dumps(g))


if __name__ == "__main__":
    main()
