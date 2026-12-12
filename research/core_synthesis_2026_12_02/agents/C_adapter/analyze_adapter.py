#!/usr/bin/env python3
"""Offline #99 adapter geometry and H3 false-alarm attribution.

Run on kuo (no CLIP encode, no training):
  source ~/vlm4ts_phase_r/venv/bin/activate
  PYTHONPATH=~/i98_adapter/pilot/code:~/i98_adapter/p2/code:~/i98_adapter/p3/code:~/i98_r2/code:~/i96_r1/code_v5:~/i96_r1/code_v5/vendor_i94 \
    OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 nice -n 10 \
    python ~/core2612/C_adapter/analyze_adapter.py ~/core2612/C_adapter
All source caches/checkpoints are read-only. Outputs are confined to ~/core2612/C_adapter.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.linalg import eigh
from scipy.stats import spearmanr

import adapter as ad
import guides as G
import p2_lib as P2
import p3_heldout as H3


HOME = Path.home()
PILOT = HOME / "i98_adapter" / "pilot"
P2ROOT = HOME / "i98_adapter" / "p2"
P3ROOT = HOME / "i98_adapter" / "p3"
TEACHER = HOME / "i96_r1" / "teacher"
DEVICE = "cuda"
SEED = 2026120203
N_PC_NORMAL_SERIES = 64
N_DELTA_SAMPLE_PER_CASE = 1024


def normal_pcs():
    """Estimate top normal-token PCs from a deterministic stratified subset of train normals."""
    rng = np.random.default_rng(SEED)
    meta = json.loads((TEACHER / "train_meta.json").read_text())["series"]
    coarse = np.load(TEACHER / "train_coarse.npy", mmap_mode="r")
    plan = ad.core  # import has already installed i96_core
    del plan
    import pilot_events as pe

    eligible = pe.teacher_plan("train")
    chosen = []
    # Balance across the four training generators, then sample seeds within generator.
    for gen in pe.TRAIN_GENS:
        candidates = [entry for entry in eligible if entry[0] == gen]
        ix = rng.choice(len(candidates), size=N_PC_NORMAL_SERIES // len(pe.TRAIN_GENS), replace=False)
        chosen.extend(candidates[int(i)] for i in ix)
    samples = []
    for _, _, i in chosen:
        r0, r1 = meta[i]["rows"]
        arr = np.asarray(coarse[r0:r1]).reshape(-1, 896)
        take = rng.choice(len(arr), size=min(512, len(arr)), replace=False)
        samples.append(arr[take].astype(np.float32))
    X = np.concatenate(samples)
    mu = X.mean(axis=0, dtype=np.float64).astype(np.float32)
    X -= mu
    cov = (X.T @ X) / max(1, len(X) - 1)
    vals, vecs = eigh(cov, subset_by_index=(896 - 256, 895), check_finite=False)
    vals = vals[::-1].copy()
    U = vecs[:, ::-1].astype(np.float32, copy=True)
    return mu, vals, U, len(X)


def load_model(path, seed):
    m = ad.Adapter(din=4 * G.SUB).to(DEVICE)
    m.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    m.eval()
    return m


def common_center(d):
    return d - d.mean(dim=1, keepdim=True)


def event_masks(labels, tol):
    T = int(labels["T"])
    out = np.zeros(T, bool)
    for e in labels["events"]:
        a, b = int(e["start"]), int(e["end"])
        out[max(0, a - tol):min(T, b + tol)] = True
    return out


def min_distance(points, spans):
    dist = np.full(len(points), np.inf)
    for a, b in spans:
        dist = np.minimum(dist, np.where(points < a, a - points, np.where(points >= b, points - (b - 1), 0)))
    return dist


def shares_view(points, spans, starts=range(0, 1201, 60), win=240):
    result = np.zeros(len(points), bool)
    for s in starts:
        covers_event = any(max(s, a) < min(s + win, b) for a, b in spans)
        if covers_event:
            result |= (points >= s) & (points < s + win)
    return result


def weak_strong_features(cond, labels):
    weak = [e for e in labels["events"] if e["cls"] == "weak"]
    strong = [e for e in labels["events"] if e["cls"] == "strong"]
    if not weak or not strong:
        return dict(weak_type="", strong_type="", separation=np.nan, shared=np.nan, pair_type="NA")
    w, s = weak[0], strong[0]
    gap = max(0, int(s["start"]) - int(w["end"]), int(w["start"]) - int(s["end"]))
    shared = any(
        max(v, int(w["start"])) < min(v + 240, int(w["end"]))
        and max(v, int(s["start"])) < min(v + 240, int(s["end"]))
        for v in range(0, 1201, 60)
    )
    # Specs are carried in the frozen condition name; labels preserve exact event spans/classes.
    spec = cond.split("|")
    weak_type = re.sub(r"_a[-+0-9.]+$", "", spec[1]) if len(spec) > 1 else "?"
    strong_type = re.sub(r"_a[-+0-9.]+$", "", spec[2]) if len(spec) > 2 else "?"
    return dict(weak_type=weak_type, strong_type=strong_type, separation=gap, shared=int(shared),
                pair_type=f"{weak_type}/{strong_type}/{'shared' if shared else 'unshared'}")


def input_column_features(z, start, col):
    a = start + col * 16
    q = np.asarray(z[max(0, a):min(len(z), a + 16)], dtype=float)
    if len(q) < 2:
        q = np.pad(q, (0, 2 - len(q)), mode="edge")
    d = np.diff(q)
    # A local 32-point spectrum is only a descriptive feature, not a matched STFT control.
    c = a + 7
    lo, hi = max(0, c - 16), min(len(z), c + 16)
    r = np.asarray(z[lo:hi], dtype=float)
    if len(r) < 8:
        r = np.pad(r, (0, max(0, 8 - len(r))), mode="edge")
    spec = np.abs(np.fft.rfft((r - r.mean()) * np.hanning(len(r))))
    freqs = np.fft.rfftfreq(len(r))
    band = (freqs >= 1 / 40) & (freqs <= 1 / 4)
    return {
        "raw_abs_mean": float(np.mean(np.abs(q))),
        "raw_sd": float(np.std(q)),
        "slope_rms": float(np.sqrt(np.mean(d * d))),
        "local_range": float(np.ptp(q)),
        "band_energy": float(np.sqrt(np.mean(spec[band] ** 2))) if band.any() else 0.0,
    }


def corr_safe(x, y):
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return float(spearmanr(x, y).statistic)


def geometry_and_correlations(outdir):
    mu, eigvals, U, n_pc = normal_pcs()
    plan = json.loads((P3ROOT / "h3" / "plan.json").read_text())["cases"]
    cases = H3.all_cases()
    raw = {(c["set"], c["base"], c["cond"]): c for c in cases}
    selected = [p for p in plan if p["set"] == "H3D" and
                (p["cond"] in ("N0", "N1") or p["cond"].startswith("WS|"))]
    ckpts = [
        ("P1_NONE", PILOT / "runs" / "NONE_s0.pt", False),
        ("P2_A4", P2ROOT / "runs" / "A4_s0.pt", True),
        ("P3_R4", P3ROOT / "runs" / "R4_s0.pt", True),
    ]
    zero = ad.tok_guide(torch.zeros(21, 15, 4 * G.SUB, device=DEVICE))
    pcu = torch.as_tensor(U, device=DEVICE)
    geom_rows, corr_rows, case_rows = [], [], []

    # Reuse the official stored base score curves for a query-response correlation feature.
    bscore = np.load(P3ROOT / "h3score" / "scores" / "baselines.npz")
    for tag, ckpt, gp in ckpts:
        model = load_model(ckpt, 0)
        sampled_delta = []
        pca_energy = defaultdict(float)
        pca_total = 0.0
        for p in selected:
            key3 = (p["set"], p["base"], p["cond"])
            c = raw[key3]
            tokpath = P3ROOT / "h3" / p["token_file"]
            x = torch.from_numpy(np.load(tokpath)).float().to(DEVICE).reshape(21, 225, 896)
            with torch.no_grad():
                draw = model.delta(x, zero)
                d = common_center(draw) if gp else draw
                # Sample the same deterministic token locations for all candidates.
                rng = np.random.default_rng(SEED + int(p["index"]))
                idx = rng.choice(d.shape[0] * d.shape[1], size=min(N_DELTA_SAMPLE_PER_CASE, d.shape[0] * d.shape[1]), replace=False)
                flatd = d.reshape(-1, 896)
                flatx = x.reshape(-1, 896)
                ds = flatd[idx]
                xs = flatx[idx]
                dn = torch.linalg.vector_norm(ds, dim=1)
                xn = torch.linalg.vector_norm(xs, dim=1)
                rel = (dn.square() / (xn.square() + 1e-12))
                cs = (F.cosine_similarity(ds, xs, dim=1))
                proj = ds @ pcu
                for k in (1, 5, 10, 32, 64, 128, 256):
                    pca_energy[k] += float(proj[:, :k].square().sum().item())
                pca_total += float(ds.square().sum().item())
                sampled_delta.append(ds.float().cpu().numpy())

                d_np = d.reshape(21, 15, 15, 896).float().cpu().numpy()
                x_np = x.reshape(21, 15, 15, 896).float().cpu().numpy()
                rawd_np = draw.reshape(21, 15, 15, 896).float().cpu().numpy()
                # Energy of raw output's view-common component and actually applied delta.
                cm_raw = rawd_np.mean(axis=(1, 2), keepdims=True)
                cm_applied = d_np.mean(axis=(1, 2), keepdims=True)
                raw_e = float(np.mean(np.sum(rawd_np ** 2, axis=-1)))
                raw_cm_e = float(np.mean(np.sum(cm_raw ** 2, axis=-1)))
                app_e = float(np.mean(np.sum(d_np ** 2, axis=-1)))
                app_cm_e = float(np.mean(np.sum(cm_applied ** 2, axis=-1)))
                x_e = float(np.mean(np.sum(x_np ** 2, axis=-1)))
                relenergy = float(np.mean(np.sum(d_np ** 2, axis=-1) / (np.sum(x_np ** 2, axis=-1) + 1e-12)))
                geom_rows.append(dict(
                    model=tag, set=p["set"], base=p["base"], cond=p["cond"],
                    raw_common_frac=raw_cm_e / max(raw_e, 1e-20),
                    applied_common_frac=app_cm_e / max(app_e, 1e-20),
                    applied_rel_residual=relenergy,
                    mean_delta_norm=float(np.sqrt(app_e)),
                    mean_token_norm=float(np.sqrt(x_e)),
                    mean_cos_x_delta=float(np.mean(np.sum(x_np * d_np, axis=-1) /
                        (np.linalg.norm(x_np, axis=-1) * np.linalg.norm(d_np, axis=-1) + 1e-12))),
                ))

                # Correlations on the native 16-point plot column, averaged over 15 patch rows.
                token_delta = np.sqrt(np.mean(np.sum(d_np ** 2, axis=-1), axis=2))  # [view,col]
                token_norm = np.sqrt(np.mean(np.sum(x_np ** 2, axis=-1), axis=2))
                p_dist = P2.token_dist(x).reshape(21, 15, 15).mean(dim=2).detach().cpu().numpy()
                point_scores = bscore[f"{p['set']}|{p['base']}|{p['cond']}::BASE_LMP"]
                base_lmp_col = np.zeros((21, 15))
                for vi, st in enumerate(range(0, 1201, 60)):
                    for col in range(15):
                        base_lmp_col[vi, col] = np.mean(point_scores[st + col * 16:st + (col + 1) * 16])
                feats = {k: np.zeros((21, 15)) for k in ("raw_abs_mean", "raw_sd", "slope_rms", "local_range", "band_energy")}
                z = H3.pl.Own()(c["x"])
                for vi, st in enumerate(range(0, 1201, 60)):
                    for col in range(15):
                        f = input_column_features(z, st, col)
                        for name, val in f.items():
                            feats[name][vi, col] = val
                # For scale/context, report one Spearman per base-condition; series/views are not iid.
                f_all = {
                    "token_norm": token_norm,
                    "base_P_kNN": p_dist,
                    "base_LMP_score": base_lmp_col,
                    **feats,
                }
                meta = weak_strong_features(p["cond"], c["labels"])
                row = dict(model=tag, base=p["base"], cond=p["cond"], family="normal" if p["cond"] in ("N0", "N1") else "WS",
                           **meta)
                for fname, fv in f_all.items():
                    row[f"rho_delta_{fname}"] = corr_safe(token_delta.ravel(), fv.ravel())
                corr_rows.append(row)

        Ds = np.concatenate(sampled_delta, axis=0).astype(np.float32)
        # Center delta samples before estimating direction concentration. The uncentered mean is separately represented by common-mode.
        D0 = Ds - Ds.mean(axis=0, keepdims=True)
        cov = (D0.T @ D0) / max(1, len(D0) - 1)
        evals = np.linalg.eigvalsh(cov)[::-1]
        evals = np.maximum(evals, 0)
        rank_rows = []
        cumulative = np.cumsum(evals) / max(float(evals.sum()), 1e-20)
        r90 = int(np.searchsorted(cumulative, 0.90) + 1)
        for k in (1, 5, 10, 32, 64, 128, 256):
            rank_rows.append(dict(model=tag, metric=f"delta_cov_top{k}_frac", value=float(cumulative[min(k, len(cumulative))-1])))
        rank_rows.append(dict(model=tag, metric="delta_cov_rank90", value=float(r90)))
        for k in (1, 5, 10, 32, 64, 128, 256):
            rank_rows.append(dict(model=tag, metric=f"normal_pc_top{k}_energy_frac", value=pca_energy[k] / max(pca_total, 1e-20)))
        pd.DataFrame(rank_rows).to_csv(outdir / f"direction_{tag}.csv", index=False)
        print("GEOM", tag, "sampled", len(Ds), "rank90", r90, flush=True)
        del Ds, D0, cov, evals, sampled_delta, model
        torch.cuda.empty_cache()

    pd.DataFrame(geom_rows).to_csv(outdir / "geometry_per_case.csv", index=False)
    pd.DataFrame(corr_rows).to_csv(outdir / "correlation_per_case.csv", index=False)


def bootstrap_ci(vals, seed=2026120204, B=10000):
    x = np.asarray(vals, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(seed)
    draws = x[rng.integers(0, len(x), size=(B, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.quantile(draws, .025)), float(np.quantile(draws, .975)), int(len(x))


def fp_and_weak_strata(outdir):
    h3dir = P3ROOT / "h3"
    plan = json.loads((h3dir / "plan.json").read_text())["cases"]
    rows = pd.read_csv(P3ROOT / "h3score" / "eval_rows_h3.csv.gz")
    rows["seed"] = rows["seed"].fillna("-").astype(str)
    baseline = np.load(P3ROOT / "h3score" / "scores" / "baselines.npz")
    c1scores = [np.load(P3ROOT / "h3score" / "scores" / f"C1_s{s}.npz") for s in range(3)]
    case_by_key = {(p["set"], p["base"], p["cond"]): p for p in plan}
    event_rows = []
    weak_rows = []
    tau_rows = []
    for p in plan:
        if p["set"] != "H3D" or not p["cond"].startswith("WS|"):
            continue
        key = f"H3D|{p['base']}|{p['cond']}"
        labels = p["labels"]
        evs = labels["events"]
        weak = [e for e in evs if e["cls"] == "weak"][0]
        strong = [e for e in evs if e["cls"] == "strong"][0]
        spans = [(int(e["start"]), int(e["end"])) for e in evs]
        strongspan = [(int(strong["start"]), int(strong["end"]))]
        info = weak_strong_features(p["cond"], labels)
        base_row = rows[(rows["set"] == "H3D") & (rows["base"] == p["base"]) & (rows["cond"] == p["cond"]) &
                        (rows["arm"] == "BASE_LMP") & (rows["readout"] == "-")].iloc[0]
        base_tau = float(base_row["tau@0.01"])
        base_score = baseline[f"{key}::BASE_LMP"]
        points = np.arange(len(base_score))
        dist = min_distance(points, strongspan)
        share = shares_view(points, strongspan)
        nonev = ~event_masks(labels, int(base_row["tol"]))
        bins = np.select(
            [dist <= 16, dist <= 32, dist <= 60, dist <= 120, dist < 240],
            ["09-16", "17-32", "33-60", "61-120", "121-239"], default="240+"
        )
        stratum_masks = {
            "all_event_out": nonev,
            "shared_window": nonev & share,
            "no_shared_window": nonev & ~share,
        }
        for b in ("09-16", "17-32", "33-60", "61-120", "121-239", "240+"):
            stratum_masks[f"strong_dist_{b}"] = nonev & (bins == b)
        for si, cs in enumerate(c1scores):
            c1key = f"{key}::LMP"
            c1 = cs[c1key]
            c1row = rows[(rows["set"] == "H3D") & (rows["base"] == p["base"]) & (rows["cond"] == p["cond"]) &
                         (rows["arm"] == "C1") & (rows["seed"] == str(si)) & (rows["readout"] == "LMP")].iloc[0]
            tau1 = float(c1row["tau@0.01"])
            tau_rows.append(dict(base=p["base"], cond=p["cond"], seed=si, tau_base=base_tau, tau_c1=tau1,
                                 tau_delta=tau1-base_tau, ratio=tau1/(base_tau if abs(base_tau)>1e-12 else np.nan)))
            a0, a1 = base_score > base_tau, c1 > tau1
            for sname, mask in stratum_masks.items():
                n = int(mask.sum())
                if n == 0:
                    continue
                event_rows.append(dict(
                    base=p["base"], cond=p["cond"], seed=si, stratum=sname, n=n,
                    base_fp=int((a0 & mask).sum()), c1_fp=int((a1 & mask).sum()),
                    extra_c1=int((a1 & ~a0 & mask).sum()), lost_c1=int((a0 & ~a1 & mask).sum()),
                    net=int(((a1.astype(int)-a0.astype(int)) * mask).sum()),
                    mean_score_delta=float(np.mean(c1[mask]-base_score[mask])),
                    weak_type=info["weak_type"], strong_type=info["strong_type"],
                    separation=info["separation"], shared=info["shared"],
                    pair_type=info["pair_type"],
                ))
            # Exact evaluator local APs already computed from the sealed score arrays.
            b_w = float(base_row["ap_weak_local"])
            c_w = float(c1row["ap_weak_local"])
            weak_rows.append(dict(base=p["base"], cond=p["cond"], seed=si,
                                  weak_type=info["weak_type"], strong_type=info["strong_type"],
                                  separation=info["separation"], shared=info["shared"],
                                  pair_type=info["pair_type"], ap_base=b_w, ap_c1=c_w, diff=c_w-b_w,
                                  vus_base=float(base_row["vus_pr_all"]), vus_c1=float(c1row["vus_pr_all"])))

    evdf = pd.DataFrame(event_rows)
    wdf = pd.DataFrame(weak_rows)
    tdf = pd.DataFrame(tau_rows)
    evdf.to_csv(outdir / "fp_strata_per_case_seed.csv", index=False)
    wdf.to_csv(outdir / "weak_local_per_case_seed.csv", index=False)
    tdf.to_csv(outdir / "threshold_shift_per_case_seed.csv", index=False)

    # Aggregate seed scores within each base, then bootstrap bases. For point FAR use pooled counts per base/stratum.
    summary = []
    for stratum, sg in evdf.groupby("stratum"):
        perbase = []
        for base, bg in sg.groupby("base"):
            # First average the seed-specific rates for each condition, then combine the conditions by their valid-point count.
            rates = bg.groupby(["cond", "seed"], as_index=False).agg(n=("n", "first"), b=("base_fp", "sum"), c=("c1_fp", "sum"),
                e=("extra_c1", "sum"), l=("lost_c1", "sum"), net=("net", "sum"))
            rates["base_rate"] = rates.b / rates.n
            rates["c1_rate"] = rates.c / rates.n
            rates["extra_rate"] = rates.e / rates.n
            rates["lost_rate"] = rates.l / rates.n
            rates["net_rate"] = rates.net / rates.n
            seedbase = []
            for _, q in rates.groupby("seed"):
                seedbase.append({k: np.average(q[k], weights=q.n) for k in
                                 ("base_rate", "c1_rate", "extra_rate", "lost_rate", "net_rate")})
            perbase.append(dict(base=base, **pd.DataFrame(seedbase).mean().to_dict()))
        pb = pd.DataFrame(perbase)
        for metric in ("base_rate", "c1_rate", "extra_rate", "lost_rate", "net_rate"):
            m, lo, hi, n = bootstrap_ci(pb[metric].values, SEED + sum(map(ord, stratum + metric)))
            summary.append(dict(stratum=stratum, metric=metric, estimate=m, lo=lo, hi=hi, n_base=n,
                                positive_bases=int((pb[metric] > 0).sum()) if metric in ("net_rate", "extra_rate") else np.nan,
                                note="bootstrap resamples bases; not points"))
    pd.DataFrame(summary).to_csv(outdir / "fp_strata_summary.csv", index=False)

    # Weak-local AP grouped by planned separation, actual view overlap, and pair type.
    weak_summary = []
    for group_name, grouper in (("pair_type", "pair_type"), ("shared", "shared")):
        for label, sg in wdf.groupby(grouper):
            x = sg.groupby("base")["diff"].mean().values
            m, lo, hi, n = bootstrap_ci(x, SEED + sum(map(ord, f"{group_name}{label}")))
            weak_summary.append(dict(stratifier=group_name, stratum=str(label), metric="ap_weak_local_C1_minus_BASE",
                                     estimate=m, lo=lo, hi=hi, n_base=n,
                                     positive_bases=int((x > 0).sum()), note="seed-averaged, base bootstrap"))
    # Explicit near/far from actual strong-event distance (planned condition name is also recorded).
    wdf["distance_band"] = np.where(wdf["separation"] < 240, "near<240", "far>=240")
    for label, sg in wdf.groupby("distance_band"):
        x = sg.groupby("base")["diff"].mean().values
        m, lo, hi, n = bootstrap_ci(x, SEED + sum(map(ord, f"distance{label}")))
        weak_summary.append(dict(stratifier="distance_band", stratum=label, metric="ap_weak_local_C1_minus_BASE",
                                 estimate=m, lo=lo, hi=hi, n_base=n, positive_bases=int((x > 0).sum()),
                                 note="seed-averaged, base bootstrap"))
    pd.DataFrame(weak_summary).to_csv(outdir / "weak_local_strata_summary.csv", index=False)
    print("FP_STRATA rows", len(evdf), "weak AP rows", len(wdf), flush=True)


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: analyze_adapter.py OUT_DIR")
    out = Path(sys.argv[1]).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    geometry_and_correlations(out)
    fp_and_weak_strata(out)
    led = dict(no_encode=True, no_training=True, outputs=sorted(p.name for p in out.glob("*.csv")),
               source_roots=[str(PILOT), str(P2ROOT), str(P3ROOT), str(TEACHER)])
    (out / "analysis_ledger.json").write_text(json.dumps(led, indent=2))
    print(json.dumps(led, indent=2))


if __name__ == "__main__":
    main()
