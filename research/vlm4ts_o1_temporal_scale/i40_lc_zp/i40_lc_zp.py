"""Issue #40 — score->interval mechanism: causal vs LC vs ZP on the Stage 2 candidate intervals.
Read-only CPU replay of SAVED ViT4TS stitched scores (ORIG/FIXED); 0 encodes, 0 VLM, 0 training, no new data.
Extends PR #39 i38_candidates.py. Smoothing paths are copied verbatim from E-CONFIRM ec_metrics.py:
  causal = upstream compute_detection_intervals(smoothing=True)  [EWMA span=max(1,int(0.01T))]
  LC     = causal output shifted EARLIER by L=int(round((span-1)/2)) (Python round), tail filled with causal[T-1];
           then compute_detection_intervals(smoothing=False). Uses L future samples -> an alert at t is available at t+L.
  ZP     = 0.5*(forward EWMA + reversed EWMA), same span; then smoothing=False. Offline only.
Usage: python i40_lc_zp.py <RUN> <OUT>
"""
import json, pathlib, sys, hashlib
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import ec_sets, g1_pilot_metrics as gp

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve()
ARMS = ["ORIG", "FIXED"]; PATHS = ["causal", "LC", "ZP"]; ALPHAS = [0.1, 0.01, 0.001]; NEAR = 3
SETS = {"A3": ("A3", "e_align_20261027/scores/A3_w240", 240, 60, "primary"),
        "NABDEV": ("NABDEV", "e_align_20261027/scores/NAB_w240", 240, 60, "primary"),
        "A3P20_w28": ("A3", "e_align_20261027/scores/A3P20_w28", 28, 7, "supplementary"),
        "A4": ("A4", "e_confirm/out/scores/A4", 240, 60, "supplementary"),
        "NABU": ("NABU", "e_confirm/out/scores/NABU", 240, 60, "supplementary")}
PAIRS = [("ORIG|causal", "FIXED|causal"), ("FIXED|causal", "FIXED|LC"), ("FIXED|LC", "FIXED|ZP"),
         ("ORIG|causal", "FIXED|LC"), ("ORIG|causal", "FIXED|ZP"), ("ORIG|causal", "ORIG|LC"), ("ORIG|LC", "ORIG|ZP")]

def span(T): return max(1, int(T * 0.01))
def causal(x): return pd.Series(x).ewm(span=span(len(x))).mean().to_numpy()
def zero_phase(x):
    sp = span(len(x)); f = pd.Series(x).ewm(span=sp).mean().to_numpy()
    b = pd.Series(x[::-1]).ewm(span=sp).mean().to_numpy()[::-1]; return 0.5 * (f + b)
def lag_L(T): return int(round((span(T) - 1) / 2))
def lag_comp(x):
    c = causal(x); L = lag_L(len(x))
    return c if L == 0 else np.concatenate([c[L:], np.full(L, c[-1])])

def overlap(a, b): return not (a[1] < b[0] or b[1] < a[0])
def signed_gap(e, d):  # >0: candidate entirely AFTER event (late); <0: entirely before (early); 0: overlap
    if overlap(e, d): return 0
    return d[0] - e[1] if d[0] > e[1] else -(e[0] - d[1])

def geom(e, det):
    if not det: return "NONE", None
    g = min((signed_gap(e, d) for d in det), key=lambda v: (abs(v), -v))
    if g == 0: return "OVERLAP", 0
    if 1 <= g <= NEAR: return "LATE_1_3", g
    if -NEAR <= g <= -1: return "EARLY_1_3", g
    return "FAR", g

def one(job):
    S, ds, f = job
    G, sd, W, St, role = SETS[S]
    co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co); data = ec_sets.data_dir(RUN, G)
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T, iv, lab = gp.labels(data, f, an); n = int((T - W) / St) + 1
    z = np.load(RUN / sd / f"{f}.npz")
    rows, evr, cand = [], [], {}
    for v in ARMS:
        raw = eu.align_anomaly_vector(z[v], T, W, St, n)
        for p in PATHS:
            for a in ALPHAS:
                if p == "causal": det, thr, sm = eu.compute_detection_intervals(raw, a, smoothing=True)
                elif p == "LC": det, thr, sm = eu.compute_detection_intervals(lag_comp(raw), a, smoothing=False)
                else: det, thr, sm = eu.compute_detection_intervals(zero_phase(raw), a, smoothing=False)
                det = [tuple(map(int, x)) for x in det]; key = f"{v}|{p}"; cand[(key, a)] = (det, float(thr), sm)
                hit = [any(overlap(e, d) for d in det) for e in iv]; ctp = [any(overlap(e, d) for e in iv) for d in det]
                # FP candidates that sit just after / before an event ("shadows")
                late_sh = sum(1 for d, t in zip(det, ctp) if not t and any(1 <= d[0] - e[1] <= NEAR for e in iv))
                early_sh = sum(1 for d, t in zip(det, ctp) if not t and any(1 <= e[0] - d[1] <= NEAR for e in iv))
                if iv and det: _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, det, start=0, end=T - 1, weighted=False)
                elif iv: ofp, ofn, otp = 0, len(iv), 0
                else: ofp, ofn, otp = len(det), 0, 0
                ok = lab.any() and not lab.all(); w = [d[1] - d[0] + 1 for d in det]
                sd_ = float(np.std(sm))
                rows.append(dict(set=S, role=role, dataset=ds, series=f, T=T, L=lag_L(T), events=len(iv), arm=v, path=p, alpha=a,
                                 n_cand=len(det), cand_tp=int(sum(ctp)), cand_fp=len(det) - int(sum(ctp)), fp_late_shadow=late_sh,
                                 fp_early_shadow=early_sh, width_sum=int(sum(w)), ev_hit=int(sum(hit)),
                                 orion_tp=int(otp), orion_fp=int(ofp), orion_fn=int(ofn), thr=float(thr), sm_std=sd_,
                                 AP_raw=float(average_precision_score(lab, raw)) if ok else np.nan,
                                 AP_post=float(average_precision_score(lab, sm)) if ok else np.nan))
    # per-event geometry per arm and per pair transitions (non-exclusive flags)
    for a in ALPHAS:
        for k, e in enumerate(iv):
            base = dict(set=S, series=f, alpha=a, event=k, ev_len=e[1] - e[0] + 1)
            info = {}
            for key in [f"{v}|{p}" for v in ARMS for p in PATHS]:
                det, thr, sm = cand[(key, a)]; gcls, g = geom(e, det)
                lo, hi = max(0, e[0] - 20), min(T, e[1] + 21)
                info[key] = dict(hit=gcls == "OVERLAP", geom=gcls, gap=g, emax=float(sm[e[0]:e[1] + 1].max()), thr=thr,
                                 peak_off=int(lo + np.argmax(sm[lo:hi]) - e[0]),
                                 marg=float((sm[e[0]:e[1] + 1].max() - thr) / (np.std(sm) + 1e-12)))
            for A_, B_ in PAIRS:
                x, y = info[A_], info[B_]
                kind = ("both" if x["hit"] else "neither") if x["hit"] == y["hit"] else ("lost" if x["hit"] else "gained")
                r = dict(base, pair=f"{A_}->{B_}", kind=kind)
                if kind in ("lost", "gained"):
                    lo_, wi = (y, x) if kind == "lost" else (x, y)   # loser = arm without the hit
                    r.update(loser_geom=lo_["geom"], loser_gap=lo_["gap"], loser_peak_off=lo_["peak_off"],
                             loser_below_own_thr=lo_["emax"] <= lo_["thr"],
                             thr_shift=(lo_["emax"] > wi["thr"]) and (lo_["emax"] <= lo_["thr"]),
                             score_below=lo_["emax"] <= min(lo_["thr"], wi["thr"]), loser_margin=lo_["marg"], winner_margin=wi["marg"])
                if kind == "both":  # boundary motion of the overlapping candidate
                    dA = [d for d in cand[(A_, a)][0] if overlap(e, d)][0]; dB = [d for d in cand[(B_, a)][0] if overlap(e, d)][0]
                    r.update(d_start=dB[0] - dA[0], d_end=dB[1] - dA[1])
                evr.append(r)
    par = None
    jf = co / "results" / ds / f / f"{f}_vision_metrics_windowwise.json"
    if W == 240 and jf.exists():
        J = json.load(open(jf)); par = all([tuple(x) for x in J[str(a)]["detected_intervals"]] == cand[("ORIG|causal", a)][0] for a in ALPHAS)
    return rows, evr, (S, f, par)

def tree_sha(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        for q in sorted(pathlib.Path(p).rglob("*")):
            if q.is_file(): h.update(str(q).encode()); h.update(q.read_bytes())
    return h.hexdigest()

def toy():  # fixed label-free shapes; no GT, no tuning
    T, t0, out = 1680, 800, {}
    shapes = {"impulse": np.eye(1, T, t0)[0],
              "tri_hw8": np.clip(1 - np.abs(np.arange(T) - t0) / 8, 0, None),
              "tri_hw16": np.clip(1 - np.abs(np.arange(T) - t0) / 16, 0, None)}
    for nm, x in shapes.items():
        r = {}
        for p, fn in (("raw", lambda s: s), ("causal", causal), ("LC", lag_comp), ("ZP", zero_phase)):
            y = fn(x); m = y > 0.5 * y.max(); idx = np.where(m)[0]
            r[p] = dict(peak_off=int(np.argmax(y) - t0), half_max_start=int(idx[0] - t0), half_max_end=int(idx[-1] - t0),
                        centroid=float((np.arange(T) * y).sum() / y.sum() - t0), peak=float(y.max()))
        out[nm] = r
    return {"T": T, "span": span(T), "L": lag_L(T), "shapes": out}

def main():
    OUT.mkdir(parents=True, exist_ok=False)
    srcs = [RUN / "e_align_20261027" / "scores", RUN / "e_confirm" / "out" / "scores"]; before = tree_sha(srcs)
    jobs = []
    for S, (G, sd, W, St, role) in SETS.items():
        mem = ec_sets.members(RUN, G)
        if S == "A3P20_w28":
            have = {p.stem for p in (RUN / sd).glob("*.npz")}; mem = [(d, f) for d, f in mem if f in have]
        jobs += [(S, d, f) for d, f in mem]
    with Pool(16) as pool: R = pool.map(one, jobs, chunksize=1)
    pd.DataFrame([r for x in R for r in x[0]]).to_csv(OUT / "i40_series_arm.csv", index=False)
    pd.DataFrame([r for x in R for r in x[1]]).to_csv(OUT / "i40_events_private.csv", index=False)
    par = [x[2] for x in R]; after = tree_sha(srcs)
    summ = {"n_jobs": len(jobs), "per_set": pd.Series([j[0] for j in jobs]).value_counts().to_dict(),
            "stage2_input_parity": {"checked": sum(p is not None for _, _, p in par), "equal": sum(p is True for _, _, p in par),
                                    "mismatch": [f"{s}/{f}" for s, f, p in par if p is False]},
            "archive_sha_before": before, "archive_sha_after": after, "ARCHIVE_UNCHANGED": before == after,
            "new_encodes": 0, "vlm_calls": 0, "toy": toy()}
    (OUT / "i40_run_summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps({k: v for k, v in summ.items() if k != "toy"}, indent=1))

if __name__ == "__main__":
    main()
