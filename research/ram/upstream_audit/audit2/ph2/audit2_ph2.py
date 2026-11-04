#!/usr/bin/env python3
"""AUDIT-2 PH2 — slope-matched incremental-information test (POST-HOC, exploratory, A3_READ).
Declared in AUDIT_2_PH2_DECLARATION.md and committed BEFORE running. Same patches, labels (A1-A3), null relocations
(K=100), series-grouped folds and seeds as the sealed L1 / PH1.
usage: python audit2_ph2.py <RUN> <token_manifest.json> <L0_OUT> <l0_manifest_sha256> <OUT> [cpu_workers]"""
import os, sys, json, hashlib, pathlib, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "2")
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import audit2_core as C2
RUN = pathlib.Path(sys.argv[1]).resolve(); TOKMAN = json.loads(pathlib.Path(sys.argv[2]).read_text())
L0 = pathlib.Path(sys.argv[3]).resolve(); EXP = sys.argv[4]; OUT = pathlib.Path(sys.argv[5]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
WK = int(sys.argv[6]) if len(sys.argv) > 6 else 12
TOK = RUN / "mmd_tokens_w240"; sys.path.insert(0, str(RUN / "e_confirm_scripts")); import ec_sets
KEYS = sorted(k for k in TOKMAN if k.startswith("A3/")); assert len(KEYS) == 100
DSMAP = {f: ds for ds, f in ec_sets.members(RUN, "A3")}
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def img_path(f): return RUN / "VLM4TS" / "results" / DSMAP[f] / f / f"{f}_line_img.npy"
NGEO = 13

def window_labels_tau(ev_pts, z, w, ink, excl_pts, rng):
    """Mirror of audit2_core.window_labels (identical rng use) that also returns the generating point tau per patch."""
    G, W, S, PS = C2.G, C2.W, C2.S, C2.PS
    lab = np.full((G, G), -1, np.int8); tmap = np.full((G, G), -1, np.int32); t0 = S * w; zw = z[t0:t0 + W]
    allpts = [t - t0 for t in list(ev_pts) + list(excl_pts) if t0 - C2.MARGIN_PTS - PS <= t < t0 + W + C2.MARGIN_PTS + PS]
    bad = set()
    for tau in allpts:
        c = min(int(np.floor(C2.xpx(tau) / PS)), G - 1) if 0 <= tau < W else (-1 if tau < 0 else G)
        bad.update({c - 1, c, c + 1})
    cand = {}
    for tau in range(W):
        ok, c = C2.interior_ok(tau)
        if ok: cand.setdefault(c, []).append(tau)
    for c in range(G):
        if c in bad or c not in cand: continue
        tau = cand[c][int(rng.integers(0, len(cand[c])))]
        for (r, cc) in C2.stroke_in_col(tau, zw, c, ink): lab[r, cc] = 0; tmap[r, cc] = tau
    for t in ev_pts:
        tau = t - t0
        if not (0 <= tau < W): continue
        ok, c = C2.interior_ok(tau)
        if not ok: continue
        for (r, cc) in C2.stroke_in_col(tau, zw, c, ink): lab[r, cc] = 1; tmap[r, cc] = tau
    return lab, tmap

def series_lab_tau(ev, z, ink, excl, k, sidx):
    L, Tm = [], []
    for w in range(ink.shape[0]):
        a, b = window_labels_tau(ev, z, w, ink[w], excl, np.random.default_rng(np.random.SeedSequence([C2.SEED, 7, k, sidx, w])))
        L.append(a); Tm.append(b)
    return np.stack(L), np.stack(Tm)

def geo_feats(z, w, tau, r, fg):
    """13 label-free local-geometry features of the generating point (global z, fixed ylim)."""
    t = 60 * w + tau; d1 = z[t] - z[t - 1]; d2 = z[t + 1] - z[t]; seg = z[max(0, t - 8):t + 9]
    yp = C2.ypx(z[t]); sx = 240 / 239
    return [d1, d2, abs(d1), abs(d2), abs(d1) + abs(d2), d2 - d1, z[t], seg.std(), seg.max() - seg.min(),
            np.hypot(sx, 240 * d1), np.hypot(sx, 240 * d2), (yp - (16 * r + 8)) / 16.0, fg]

G_ = {}
def hgb_oof(X, y, sid, folds, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.decomposition import PCA
    s = np.full(y.size, np.nan)
    for f in range(C2.NFOLD):
        tr = folds[sid] != f; va = ~tr
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, class_weight="balanced",
                                             early_stopping=False, random_state=int(seed + f))
        clf.fit(X(tr, f), y[tr]); s[va] = clf.decision_function(X(va, f))
    return s

def within(s, y, sid, nser):
    v = np.full(nser, np.nan)
    for i in range(nser):
        q = sid == i
        if 0 < y[q].sum() < q.sum(): v[i] = C2.auroc_w(s[q], y[q], sid[q])
    return v

def _cpu_rep(k):
    lab = G_["labs"][k]
    if lab is None: return {"k": k, "invalid": True}
    m = lab >= 0; y = lab[m].astype(int); sid = G_["sid"][m]; folds = G_["folds"]; nser = G_["nser"]
    geo = G_["geo"][k]; Xc = G_["Xc"][m]; out = {"k": k}
    # CLIP PCA-64 fitted per fold on TRAIN rows only (as sealed); reused for GEO+CLIP
    from sklearn.decomposition import PCA
    pcs = {}
    for f in range(C2.NFOLD):
        tr = folds[sid] != f
        p = PCA(n_components=C2.PCA_DIM, svd_solver="randomized", random_state=C2.SEED).fit(Xc[tr]); pcs[f] = p.transform(Xc)
    sc = {"SLOPE": geo[:, 4],
          "GEO": hgb_oof(lambda idx, f: geo[idx], y, sid, folds, 1000 * k + 11),
          "GEO_CLIP": hgb_oof(lambda idx, f: np.hstack([geo[idx], pcs[f][idx]]), y, sid, folds, 1000 * k + 23),
          "CLIP_HGB": hgb_oof(lambda idx, f: pcs[f][idx], y, sid, folds, 1000 * k + 37)}
    clin, _ = C2.oof_scores(Xc, y, sid, folds, k, 0); sc["CLIP_LIN"] = clin
    for a, s in sc.items():
        out[a] = C2.auroc_w(s, y, sid); out[f"w_{a}"] = within(s, y, sid, nser)
    if k == 0: out["scores"] = sc; out["mask"] = m
    return out

def cnn_rep(k, Xp, dev):
    import torch, torch.nn as nn
    lab = G_["labs"][k]
    if lab is None: return None
    m = lab >= 0; y = lab[m].astype(int); sid = G_["sid"][m]; folds = G_["folds"]; X = Xp[m]
    s = np.full(y.size, np.nan)
    for f in range(C2.NFOLD):
        torch.manual_seed(C2.SEED + 101 * k + f); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        net = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(), nn.Linear(64 * 16, 128), nn.ReLU(),
                            nn.Linear(128, 1)).to(dev)
        tr = np.flatnonzero(folds[sid] != f); va = np.flatnonzero(folds[sid] == f)
        Xt = torch.from_numpy(X[tr].reshape(-1, 3, 16, 16)).to(dev); yt = torch.from_numpy(y[tr].astype(np.float32)).to(dev)
        pw = torch.tensor((y[tr] == 0).sum() / max(1, (y[tr] == 1).sum()), device=dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3); lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
        g = torch.Generator(device="cpu").manual_seed(C2.SEED + 7 * k + f)
        for ep in range(8):
            perm = torch.randperm(tr.size, generator=g).to(dev)
            for i in range(0, tr.size, 512):
                b = perm[i:i + 512]; opt.zero_grad(); lossf(net(Xt[b]).squeeze(1), yt[b]).backward(); opt.step()
        with torch.no_grad():
            Xv = torch.from_numpy(X[va].reshape(-1, 3, 16, 16)).to(dev)
            s[va] = torch.cat([net(Xv[i:i + 4096]).squeeze(1) for i in range(0, va.size, 4096)]).cpu().numpy()
    return {"k": k, "CNN": C2.auroc_w(s, y, sid), "w_CNN": within(s, y, sid, G_["nser"]), "scores": s if k == 0 else None}

def main():
    if sha(L0 / "l0_manifest.json") != EXP: print("PH2_STOP manifest"); sys.exit(20)
    man = json.loads((L0 / "l0_manifest.json").read_text())
    import pandas as pd, torch, g1_pilot_metrics as gp
    t0 = time.time(); Xc, Xp, SID, Z, INK, TT, FGs = [], [], [], {}, {}, {}, {}
    for sidx, k in enumerate(KEYS):
        f = k.split("/")[1]
        if sha(L0 / "series" / f"{f}.npz") != man[f]["npz"] or sha(TOK / f"{k}.pt") != man[f]["token"] or sha(img_path(f)) != man[f]["image"]:
            print("PH2_STOP input sha", f); sys.exit(22)
        zz = np.load(L0 / "series" / f"{f}.npz"); ink = zz["fgfrac"] > 0; Z[sidx] = zz["z"]; INK[sidx] = ink; TT[sidx] = len(zz["z"]); FGs[sidx] = zz["fgfrac"]
        P = torch.load(TOK / f"{k}.pt", map_location="cpu").float().numpy(); imgs = np.load(img_path(f)); w_, r_, c_ = np.nonzero(ink)
        Xc.append(P[w_, r_ * 15 + c_].astype(np.float32))
        Xp.append(np.stack([imgs[a, :, 16 * b:16 * b + 16, 16 * c:16 * c + 16].reshape(-1) for a, b, c in zip(w_, r_, c_)]).astype(np.float32))
        SID.append(np.full(w_.size, sidx))
    Xc, Xp, SID = map(np.concatenate, (Xc, Xp, SID)); nser = len(KEYS)
    data = ec_sets.data_dir(RUN, "A3"); an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    IV, TRUEPTS = {}, {}
    for sidx, k in enumerate(KEYS):
        f = k.split("/")[1]; T, iv, labv = gp.labels(data, f, an)
        IV[sidx] = [(int(a), int(b)) for a, b in iv]; TRUEPTS[sidx] = np.flatnonzero(labv).tolist()
    def build(evmap, excl, k):
        labp, geop = [], []
        for sidx in range(nser):
            L, Tm = series_lab_tau(evmap[sidx], Z[sidx], INK[sidx], excl[sidx] if excl else (), k, sidx)
            if k in (0, 1):   # identity with the sealed label function
                assert np.array_equal(L, C2.series_labels(evmap[sidx], Z[sidx], INK[sidx], excl[sidx] if excl else (), k, sidx))
            w_, r_, c_ = np.nonzero(INK[sidx]); l = L[w_, r_, c_]; tt = Tm[w_, r_, c_]; labp.append(l)
            g = np.zeros((w_.size, NGEO), np.float32)
            for i in np.flatnonzero(l >= 0):
                g[i] = geo_feats(Z[sidx], w_[i], tt[i], r_[i], FGs[sidx][w_[i], r_[i], c_[i]])
            geop.append(g)
        lab = np.concatenate(labp); geo = np.concatenate(geop); return lab, geo[lab >= 0]
    labs, geos = {}, {}
    labs[0], geos[0] = build(TRUEPTS, None, 0)
    for kk in range(1, C2.K_NULL + 1):
        ev = {}
        for sidx in range(nser):
            rel = C2.relocate_events(IV[sidx], TT[sidx], np.random.default_rng(np.random.SeedSequence([C2.SEED, kk, sidx])))
            if rel is None: ev = None; break
            ev[sidx] = C2.pts_of(rel)
        if ev is None: labs[kk] = None; geos[kk] = None
        else: labs[kk], geos[kk] = build(ev, TRUEPTS, kk)
    print("labels+geo built", round(time.time() - t0, 1), flush=True)
    G_.update(labs=labs, geo=geos, sid=SID, Xc=Xc, folds=C2.fold_of(np.arange(nser)), nser=nser)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(WK) as pool:
        async_cpu = pool.map_async(_cpu_rep, range(0, C2.K_NULL + 1), chunksize=1)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cnn = [cnn_rep(k, Xp, dev) for k in range(0, C2.K_NULL + 1)]
        print("cnn done", round(time.time() - t0, 1), dev, flush=True)
        cpu = async_cpu.get()
    print("cpu done", round(time.time() - t0, 1), flush=True)
    obs = cpu[0]; obs.update({"CNN": cnn[0]["CNN"], "w_CNN": cnn[0]["w_CNN"]}); obs["scores"]["CNN"] = cnn[0]["scores"]
    nul = [dict(c, **{"CNN": n["CNN"], "w_CNN": n["w_CNN"]}) for c, n in zip(cpu[1:], cnn[1:]) if "invalid" not in c and n is not None]
    arms = ["SLOPE", "GEO", "GEO_CLIP", "CLIP_HGB", "CLIP_LIN", "CNN"]
    m = obs["mask"]; y = labs[0][m].astype(int); sid = SID[m]
    W_ = {a: obs[f"w_{a}"] for a in arms}; ok = np.all([~np.isnan(W_[a]) for a in arms], 0)
    idx = np.random.default_rng(C2.SEED).integers(0, ok.sum(), (10000, ok.sum()))
    B = {a: W_[a][ok][idx].mean(1) for a in arms}
    res = {"n_series": int(ok.sum()), "null_valid": len(nul), "arms": {}}
    for a in arms:
        nw = np.array([np.nanmean(r[f"w_{a}"]) for r in nul])
        res["arms"][a] = {"pooled": float(obs[a]), "within": float(W_[a][ok].mean()), "within_ci": C2.ci(B[a]),
                          "null_within_mean": float(nw.mean()), "null_within_p99": float(np.percentile(nw, 99)),
                          "null_pooled_mean": float(np.mean([r[a] for r in nul]))}
    def pair(a, b):
        d = W_[a][ok] - W_[b][ok]; nd = np.array([np.nanmean(r[f"w_{a}"] - r[f"w_{b}"]) for r in nul])
        return {"delta": float(d.mean()), "ci": C2.ci(B[a] - B[b]), "null_mean": float(nd.mean()), "null_p1_p99": [float(np.percentile(nd, 1)), float(np.percentile(nd, 99))],
                "series_better_worse": [int((d > 0).sum()), int((d < 0).sum())]}
    res["contrasts"] = {"GEO_CLIP-GEO (primary)": pair("GEO_CLIP", "GEO"), "CLIP_HGB-GEO": pair("CLIP_HGB", "GEO"),
                        "CLIP_HGB-CNN": pair("CLIP_HGB", "CNN"), "CNN-GEO": pair("CNN", "GEO"), "GEO-SLOPE": pair("GEO", "SLOPE"),
                        "CLIP_LIN-CNN": pair("CLIP_LIN", "CNN")}
    # slope strata (label-free cut points: tertiles of |d1|+|d2| over all labelled patches)
    sl = geos[0][:, 4]; q1, q2 = np.quantile(sl, [1 / 3, 2 / 3]); strata = {}
    for nm, qq in (("low", sl <= q1), ("mid", (sl > q1) & (sl <= q2)), ("high", sl > q2)):
        e = {"n_pos": int((y[qq] == 1).sum()), "n_neg": int((y[qq] == 0).sum())}
        for a in arms:
            if e["n_pos"] >= 20 and e["n_neg"] >= 20:
                e[a] = float(np.nanmean(within(obs["scores"][a][qq], y[qq], sid[qq], nser)))
        strata[nm] = e
    res["slope_strata_within"] = strata; res["slope_cuts"] = [float(q1), float(q2)]
    # event-level: share of (series, window, event point) occurrences whose best positive patch exceeds the
    # 95th percentile of that series' negatives
    ev_hits = {}
    for a in arms:
        s = obs["scores"][a]; hit, tot = 0, 0
        for i in range(nser):
            q = sid == i
            if not (y[q] == 1).any() or not (y[q] == 0).any(): continue
            thr = np.percentile(s[q][y[q] == 0], 95); hit += int((s[q][y[q] == 1] > thr).sum()); tot += int((y[q] == 1).sum())
        ev_hits[a] = hit / max(1, tot)
    res["pos_patch_above_neg_p95"] = ev_hits
    calib = all(abs(res["arms"][a]["null_within_mean"] - 0.5) <= 0.02 for a in ("GEO", "GEO_CLIP", "CNN")) and len(nul) >= 95
    c = res["contrasts"]["GEO_CLIP-GEO (primary)"]["ci"]
    res["ph1_repro_within_clip_lin"] = res["arms"]["CLIP_LIN"]["within"]
    repro_ok = abs(res["arms"]["CLIP_LIN"]["within"] - 0.934797928636676) <= 1e-9
    res["label"] = ("PH2_REPRODUCTION_FAIL" if not repro_ok else "PH2_PIPELINE_SUSPECT" if not calib else "PH2_CLIP_INCREMENT" if c[0] > 0.02 else
                    "PH2_CLIP_HURTS" if c[1] < -0.02 else "PH2_SLOPE_SHORTCUT_SUFFICIENT" if (-0.02 < c[0] and c[1] < 0.02) else "PH2_INCONCLUSIVE")
    res["wall_s"] = round(time.time() - t0, 1)
    (OUT / "ph2_result.json").write_text(json.dumps(res, indent=1))
    np.savez(OUT / "ph2_obs_scores.npz", y=y, sid=sid, geo=geos[0], **{f"s_{a}": obs["scores"][a] for a in arms})
    print(json.dumps(res, indent=1)); print("LABEL", res["label"])

if __name__ == "__main__":
    main()
