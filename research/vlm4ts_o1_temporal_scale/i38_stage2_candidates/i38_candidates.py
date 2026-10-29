"""Issue #38 — Stage 1 -> Stage 2 candidate replay (read-only, CPU, 0 encodes, 0 VLM).

Reads SAVED ViT4TS stitched scores (ORIG / FIXED / PONLY) from the E-ALIGN and E-CONFIRM archives,
aligns them with the upstream 0be0fc5 `align_anomaly_vector`, and extracts the candidate intervals with the
upstream `compute_detection_intervals` (the same function whose output is written to
`<file>_vision_metrics_windowwise.json` and read by `src/models/VLM_inference.py` as the Stage 2 input).

Paths: causal = upstream (EWMA span=max(1,int(0.01T)) inside compute_detection_intervals);
       ZP     = offline two-sided EWMA (same span; E-ALIGN/E-CONFIRM definition), then the same threshold/extraction
                with smoothing=False.
Sets (all series of each set; no selection): A3 w240 (100), NABDEV w240 (Art 6 + AdEx 5) = primary;
A3P20 w28 (G1 pilot 20), A4 w240 (100), NABU w240 (34; zero-event series kept for FP counts) = supplementary.
Usage: python i38_candidates.py <RUN> <OUT>
"""
import json, pathlib, sys, hashlib
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ec_sets, g1_pilot_metrics as gp

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve()
ARMS = ["ORIG", "FIXED", "PONLY"]; PATHS = ["causal", "ZP"]; ALPHAS = [0.1, 0.01, 0.001]; NEAR = 3

def span(T): return max(1, int(T * 0.01))
def zero_phase(x):
    sp = span(len(x)); f = pd.Series(x).ewm(span=sp).mean().to_numpy()
    b = pd.Series(x[::-1]).ewm(span=sp).mean().to_numpy()[::-1]; return 0.5 * (f + b)

SETS = {  # name: (ec_sets group for data/labels, score dir, W, S, role)
    "A3": ("A3", "e_align_20261027/scores/A3_w240", 240, 60, "primary"),
    "NABDEV": ("NABDEV", "e_align_20261027/scores/NAB_w240", 240, 60, "primary"),
    "A3P20_w28": ("A3", "e_align_20261027/scores/A3P20_w28", 28, 7, "supplementary"),
    "A4": ("A4", "e_confirm/out/scores/A4", 240, 60, "supplementary"),
    "NABU": ("NABU", "e_confirm/out/scores/NABU", 240, 60, "supplementary"),
}

def gap(a, b):  # distance in points between closed intervals (0 = overlap)
    return max(0, max(a[0], b[0]) - min(a[1], b[1]))

def one(job):
    S, ds, f = job
    G, sd, W, St, role = SETS[S]
    co = RUN / "VLM4TS"; eu, oc, _, _ = gp.setup(co, co); data = ec_sets.data_dir(RUN, G)
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    T, iv, lab = gp.labels(data, f, an); n = int((T - W) / St) + 1
    z = np.load(RUN / sd / f"{f}.npz")
    raw = {v: eu.align_anomaly_vector(z[v], T, W, St, n) for v in ARMS}
    rows, ev_rows, cand = [], [], {}
    for v in ARMS:
        for p in PATHS:
            for a in ALPHAS:
                if p == "causal":
                    det, thr, sm = eu.compute_detection_intervals(raw[v], a, smoothing=True)
                else:
                    det, thr, sm = eu.compute_detection_intervals(zero_phase(raw[v]), a, smoothing=False)
                det = [tuple(map(int, x)) for x in det]; cand[(v, p, a)] = (det, float(thr), sm)
                hit = [any(gap(e, d) == 0 for d in det) for e in iv]
                ctp = sum(1 for d in det if any(gap(e, d) == 0 for e in iv))
                if iv and det:
                    _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, det, start=0, end=T - 1, weighted=False)
                elif iv:
                    ofp, ofn, otp = 0, len(iv), 0
                else:  # zero-event series (NABU ec2_cpu_utilization_c6585a): every candidate is a false alarm
                    ofp, ofn, otp = len(det), 0, 0
                w = [d[1] - d[0] + 1 for d in det]
                ok = lab.any() and not lab.all()
                rows.append(dict(set=S, role=role, dataset=ds, series=f, T=T, events=len(iv), arm=v, path=p, alpha=a,
                                 n_cand=len(det), cand_tp=ctp, cand_fp=len(det) - ctp, width_sum=int(sum(w)),
                                 width_med=float(np.median(w)) if w else 0.0, width_max=int(max(w)) if w else 0,
                                 ev_hit=int(sum(hit)), orion_tp=int(otp), orion_fp=int(ofp), orion_fn=int(ofn),
                                 near_miss=int(sum(1 for e, h in zip(iv, hit) if not h and det and min(gap(e, d) for d in det) <= NEAR)),
                                 AP_raw=float(average_precision_score(lab, raw[v])) if ok else np.nan,
                                 AP_post=float(average_precision_score(lab, sm)) if ok else np.nan, thr=float(thr)))
    # per-event transitions ORIG -> FIXED (and ORIG -> PONLY), same path and alpha
    for tgt in ("FIXED", "PONLY"):
        for p in PATHS:
            for a in ALPHAS:
                d0, t0, s0 = cand[("ORIG", p, a)]; d1, t1, s1 = cand[(tgt, p, a)]
                for k, e in enumerate(iv):
                    h0 = any(gap(e, d) == 0 for d in d0); h1 = any(gap(e, d) == 0 for d in d1)
                    if h0 == h1: kind = "both" if h0 else "neither"
                    else: kind = "lost" if h0 else "gained"
                    rec = dict(set=S, series=f, tgt=tgt, path=p, alpha=a, event=k, ev_len=e[1] - e[0] + 1, kind=kind)
                    if kind in ("lost", "gained"):
                        loser_det, loser_s, win_thr, loser_thr = (d1, s1, t0, t1) if kind == "lost" else (d0, s0, t1, t0)
                        g = min((gap(e, d) for d in loser_det), default=None)
                        emax = float(loser_s[e[0]:e[1] + 1].max())
                        if g is not None and g <= NEAR: cause = "NEAR_TIMING"
                        elif emax > win_thr: cause = "THRESHOLD_SHIFT"
                        else: cause = "SCORE_BELOW"
                        lo, hi = max(0, e[0] - 20), min(T, e[1] + 21)
                        rec.update(cause=cause, loser_gap=g, loser_peak_off=int(lo + np.argmax(loser_s[lo:hi]) - e[0]))
                    ev_rows.append(rec)
    # parity with the real Stage 2 input file written by Phase R (ORIG, causal), when it exists
    par = None
    jf = co / "results" / ds / f / f"{f}_vision_metrics_windowwise.json"
    if W == 240 and jf.exists():
        J = json.load(open(jf))
        par = all([tuple(x) for x in J[str(a)]["detected_intervals"]] == cand[("ORIG", "causal", a)][0] for a in ALPHAS)
    det_out = {f"{v}|{p}|{a}": cand[(v, p, a)][0] for v in ARMS for p in PATHS for a in ALPHAS}
    return rows, ev_rows, (S, f, par), (S, f, det_out)

def tree_sha(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        for q in sorted(pathlib.Path(p).rglob("*")):
            if q.is_file(): h.update(str(q).encode()); h.update(q.read_bytes())
    return h.hexdigest()

def main():
    OUT.mkdir(parents=True, exist_ok=False)
    srcs = [RUN / "e_align_20261027" / "scores", RUN / "e_confirm" / "out" / "scores"]
    before = tree_sha(srcs)
    jobs = []
    for S, (G, sd, W, St, role) in SETS.items():
        mem = ec_sets.members(RUN, G)
        if S == "A3P20_w28":
            have = {p.stem for p in (RUN / sd).glob("*.npz")}; mem = [(d, f) for d, f in mem if f in have]
        jobs += [(S, d, f) for d, f in mem]
    with Pool(16) as pool:
        R = pool.map(one, jobs, chunksize=1)
    pd.DataFrame([r for x in R for r in x[0]]).to_csv(OUT / "i38_series_arm.csv", index=False)
    pd.DataFrame([r for x in R for r in x[1]]).to_csv(OUT / "i38_events_private.csv", index=False)
    par = [x[2] for x in R]
    json.dump({f"{s}/{f}": d for s, f, d in (x[3] for x in R)}, open(OUT / "i38_candidates_private.json", "w"))
    after = tree_sha(srcs)
    summ = {"n_jobs": len(jobs), "per_set": pd.Series([j[0] for j in jobs]).value_counts().to_dict(),
            "stage2_input_parity": {"checked": sum(p is not None for _, _, p in par), "equal": sum(p is True for _, _, p in par),
                                    "mismatch": [f"{s}/{f}" for s, f, p in par if p is False]},
            "archive_sha_before": before, "archive_sha_after": after, "ARCHIVE_UNCHANGED": before == after,
            "new_encodes": 0, "vlm_calls": 0}
    (OUT / "i38_run_summary.json").write_text(json.dumps(summ, indent=1)); print(json.dumps(summ, indent=1))

if __name__ == "__main__":
    main()
