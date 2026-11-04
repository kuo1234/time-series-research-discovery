#!/usr/bin/env python3
"""AUDIT-2 F-only driver (protocol d1 + amendment A1).
  l0: python audit2_f.py l0 <RUN> <token_manifest.json> <rerender_root> <OUT>     (NO labels)
  l1: python audit2_f.py l1 <RUN> <token_manifest.json> <L0_OUT> <l0_manifest_sha256> <OUT> [workers]
Exit: 0 ok | 10 TECH_BLOCKED_DATA | 12 TECH_BLOCKED_PROVENANCE | 15 PIPELINE_STOP | 20-22 L1 integrity stop."""
import os, sys, json, hashlib, pathlib, time, importlib.util
MODE = sys.argv[1]
if MODE == "l1":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "2")
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import audit1_core as C1, audit2_core as C2
RUN = pathlib.Path(sys.argv[2]).resolve(); TOKMAN = json.loads(pathlib.Path(sys.argv[3]).read_text())
TOK = RUN / "mmd_tokens_w240"; SRC = RUN / "VLM4TS" / "src"
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import ec_sets
KEYS = sorted(k for k in TOKMAN if k.startswith("A3/")); assert len(KEYS) == 100, len(KEYS)
DSMAP = {f: ds for ds, f in ec_sets.members(RUN, "A3")}
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def img_path(f): return RUN / "VLM4TS" / "results" / DSMAP[f] / f / f"{f}_line_img.npy"
def values(f):
    import pandas as pd
    return pd.read_csv(ec_sets.data_dir(RUN, "A3") / f"{f}.csv")["value"].to_numpy(float)

def l0():
    import torch, torch.nn.functional as F
    torch.set_num_threads(8)
    RR = pathlib.Path(sys.argv[4]).resolve(); OUT = pathlib.Path(sys.argv[5]).resolve(); (OUT / "series").mkdir(parents=True, exist_ok=True)
    log = open(OUT / "l0.log", "w")
    def say(*a): print(*a, flush=True); print(*a, file=log, flush=True)
    def stop(code, label, **kw):
        (OUT / "l0_stop.json").write_text(json.dumps({"label": label, **kw}, indent=1, default=str)); say("STOP", label); sys.exit(code)
    os.chdir(SRC); sys.path.insert(0, str(SRC))
    import models.model_utils as mu
    from models.clip_vision import multi_scale_aggregation
    from models.model_utils import patch_scale
    MASK = patch_scale(image_size=(240, 240))
    import matplotlib, PIL, sklearn, scipy
    env = {"torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
           "matplotlib": matplotlib.__version__, "PIL": PIL.__version__, "core1_sha": sha(HERE / "audit1_core.py"),
           "core2_sha": sha(HERE / "audit2_core.py"), "driver_sha": sha(__file__)}
    say("ENV", json.dumps(env))
    bad = [k for k in KEYS if sha(TOK / f"{k}.pt") != TOKMAN[k]]
    if bad: stop(10, "TECH_BLOCKED_DATA", bad=bad)
    rr_bad = [f for f in (k.split("/")[1] for k in KEYS)
              if sha(img_path(f)) != sha(RR / "results" / DSMAP[f] / f / f"{f}_line_img.npy")]
    if rr_bad: stop(12, "TECH_BLOCKED_PROVENANCE", n=len(rr_bad), first=rr_bad[:5])
    say("P1 token sha OK 100; P2 re-render byte-identical 100")
    def member(mask):
        m = mask.T.long(); A = torch.zeros(225, m.shape[0], dtype=torch.bool)
        for r in range(m.shape[0]): A[m[r], r] = True
        return A
    def hfast(sim, A):
        inv = 1.0 / sim.double(); num = A.sum(1).double()
        den = torch.where(A.unsqueeze(0), inv.unsqueeze(1), torch.zeros((), dtype=torch.float64)).sum(-1)
        return (num / den).view(-1, 15, 15)
    def medref(Z):
        zq = F.normalize(Z, dim=-1); mem = F.normalize(torch.median(Z, dim=0).values, dim=-1)
        return 0.5 * (1.0 - zq @ mem.T).min(dim=-1).values
    man, recs = {}, []
    for sidx, k in enumerate(KEYS):
        f = k.split("/")[1]; P = torch.load(TOK / f"{k}.pt", map_location="cpu").float(); n = P.shape[0]
        imgs = np.load(img_path(f)); x = values(f); T = len(x)
        if imgs.shape[0] != n or (T - 240) // 60 + 1 != n: stop(10, "TECH_BLOCKED_DATA", reason="window_count", key=k)
        with torch.no_grad():
            L, M, Lm, Mm = multi_scale_aggregation(P, 16, MASK)
            sc = {"L": medref(L), "M": medref(M), "P": medref(P)}
            l2 = hfast(sc["L"], member(Lm)); m2 = hfast(sc["M"], member(Mm)); p2 = sc["P"].reshape(-1, 15, 15)
            fz = torch.nan_to_num((l2 + m2 + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
            mfix = F.interpolate(fz.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).numpy()
            mpon = F.interpolate(p2.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).numpy()
        ref = np.load(ec_sets.vit_score_path(RUN, "A3", f))
        pf = float(np.max(np.abs(mu.stitch_anomaly_maps(mfix, 4, 0.25) - ref["FIXED"])))
        pp = float(np.max(np.abs(mu.stitch_anomaly_maps(mpon, 4, 0.25) - ref["PONLY"])))
        if not (pf <= 1e-6 and pp <= 1e-6): stop(15, "PIPELINE_STOP", key=k, parity_fixed=pf, parity_ponly=pp)
        fg = np.stack([C2.fg_frac_F(imgs[w]) for w in range(n)]).astype(np.float32)
        fg_a1 = np.stack([C1.fg_frac(C1.ink(imgs[w])) for w in range(n)])
        p = OUT / "series" / f"{f}.npz"
        np.savez(p, fgfrac=fg, z=C2.zseries(x), m0p=sc["P"].numpy().astype(np.float32))
        man[f] = {"npz": sha(p), "token": TOKMAN[k], "image": sha(img_path(f))}
        recs.append({"series": f, "series_idx": sidx, "n": n, "T": T, "parity_fixed": pf, "parity_ponly": pp,
                     "ink_patches": int((fg > 0).sum()), "ink_patches_audit1_def": int((fg_a1 > 0).sum()),
                     "frame_row0_ink_mean": float((1.0 - imgs[:, :, 0, :].min(axis=1)).mean())})
        say(k, n, f"{pf:.1e}", f"{pp:.1e}", recs[-1]["ink_patches"])
    summ = {"env": env, "series": recs, "ink_patches_total": int(sum(r["ink_patches"] for r in recs)),
            "fgfrac_tertiles": None}
    allfg = np.concatenate([np.load(OUT / "series" / f"{r['series']}.npz")["fgfrac"].ravel() for r in recs])
    summ["fgfrac_tertiles"] = [float(q) for q in np.quantile(allfg[allfg > 0], [1 / 3, 2 / 3])]
    (OUT / "l0_summary.json").write_text(json.dumps(summ, indent=1))
    man["__summary__"] = sha(OUT / "l0_summary.json")
    (OUT / "l0_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    say("L0_MANIFEST_SHA256", sha(OUT / "l0_manifest.json")); say("L0_DONE")

# ---------------- L1 ----------------
G_ = {}
def _rep(k):
    """Replicate k (0 = observed, 1..K = null). Returns dict with AUROC per arm (and OOF scores for k=0)."""
    lab = G_["labs"][k]
    if lab is None: return {"k": k, "invalid": "not_relocatable"}
    m = lab >= 0; y = lab[m].astype(int); sid = G_["sid"][m]; out = {"k": k}
    for arm, X in (("clip", G_["Xc"]), ("pix", G_["Xp"])):
        s, info = C2.oof_scores(X[m], y, sid, G_["folds"], k, 0 if arm == "clip" else 1)
        if s is None: return {"k": k, "invalid": info}
        out[arm] = C2.auroc_w(s, y, sid); out[f"ev_{arm}"] = info["explained_var"]
        if k == 0: out[f"s_{arm}"] = s
    if k == 0: out["mask"] = m
    return out

def l1():
    L0 = pathlib.Path(sys.argv[4]).resolve(); EXP = sys.argv[5]; OUT = pathlib.Path(sys.argv[6]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
    WK = int(sys.argv[7]) if len(sys.argv) > 7 else 9
    if sha(L0 / "l0_manifest.json") != EXP: print("L1_STOP manifest"); sys.exit(20)
    man = json.loads((L0 / "l0_manifest.json").read_text())
    if sha(L0 / "l0_summary.json") != man["__summary__"]: print("L1_STOP summary"); sys.exit(21)
    summ = json.loads((L0 / "l0_summary.json").read_text())
    import pandas as pd, torch, g1_pilot_metrics as gp
    t0 = time.time(); Xc, Xp, SID, WIN, RC, FG, M0, Z, INK, TT = [], [], [], [], [], [], [], {}, {}, {}
    for sidx, k in enumerate(KEYS):
        f = k.split("/")[1]
        if sha(L0 / "series" / f"{f}.npz") != man[f]["npz"] or sha(TOK / f"{k}.pt") != man[f]["token"] or sha(img_path(f)) != man[f]["image"]:
            print("L1_STOP input sha", f); sys.exit(22)
        z = np.load(L0 / "series" / f"{f}.npz"); fg = z["fgfrac"]; ink = fg > 0; Z[sidx] = z["z"]; INK[sidx] = ink
        P = torch.load(TOK / f"{k}.pt", map_location="cpu").float().numpy(); imgs = np.load(img_path(f))
        w_, r_, c_ = np.nonzero(ink); TT[sidx] = len(z["z"])
        Xc.append(P[w_, r_ * 15 + c_].astype(np.float32))
        Xp.append(np.stack([imgs[a, :, 16 * b:16 * b + 16, 16 * c:16 * c + 16].reshape(-1) for a, b, c in zip(w_, r_, c_)]).astype(np.float32))
        SID.append(np.full(w_.size, sidx)); WIN.append(w_); RC.append(np.stack([r_, c_], 1)); FG.append(fg[w_, r_, c_]); M0.append(z["m0p"][w_, r_ * 15 + c_])
    Xc, Xp, SID, WIN, RC, FG, M0 = map(np.concatenate, (Xc, Xp, SID, WIN, RC, FG, M0))
    print("patches", Xc.shape, Xp.shape, round(time.time() - t0, 1), flush=True)
    # labels (observed) and null relocations
    data = ec_sets.data_dir(RUN, "A3"); an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    IV, TRUEPTS = {}, {}
    for sidx, k in enumerate(KEYS):
        f = k.split("/")[1]; T, iv, labv = gp.labels(data, f, an); assert T == TT[sidx]
        IV[sidx] = [(int(a), int(b)) for a, b in iv]; TRUEPTS[sidx] = np.flatnonzero(labv).tolist()
    def labels_for(evmap, excl, k):
        parts = []
        for sidx in range(len(KEYS)):
            L = C2.series_labels(evmap[sidx], Z[sidx], INK[sidx], excl[sidx] if excl else (), k, sidx)
            w_, r_, c_ = np.nonzero(INK[sidx]); parts.append(L[w_, r_, c_])
        return np.concatenate(parts)
    labs = {0: labels_for(TRUEPTS, None, 0)}; nullinfo = {}
    for kk in range(1, C2.K_NULL + 1):
        ev = {}
        for sidx in range(len(KEYS)):
            rel = C2.relocate_events(IV[sidx], TT[sidx], np.random.default_rng(np.random.SeedSequence([C2.SEED, kk, sidx])))
            if rel is None: ev = None; nullinfo[kk] = f"series{sidx}"; break
            ev[sidx] = C2.pts_of(rel)
        labs[kk] = None if ev is None else labels_for(ev, TRUEPTS, kk)
    print("labels built", round(time.time() - t0, 1), flush=True)
    lab0 = labs[0]; pos_series = len(set(SID[lab0 == 1].tolist()))
    counts = {"n_pos": int((lab0 == 1).sum()), "n_neg": int((lab0 == 0).sum()), "n_excl": int((lab0 == -1).sum()), "series_with_pos": pos_series}
    folds = C2.fold_of(np.arange(len(KEYS)))
    counts["fold_pos_neg"] = [[int(((lab0 == 1) & (folds[SID] == f)).sum()), int(((lab0 == 0) & (folds[SID] == f)).sum())] for f in range(C2.NFOLD)]
    counts["series_labelled_patches"] = np.bincount(SID[lab0 >= 0], minlength=len(KEYS)).tolist()
    print("COUNTS", json.dumps({k: v for k, v in counts.items() if k != "series_labelled_patches"}), flush=True)
    res = {"counts": counts, "null_invalid_reasons": nullinfo, "l0_manifest_sha256": EXP}
    if counts["n_pos"] < C2.MIN_POS_TOTAL or pos_series < C2.MIN_POS_SERIES:
        res["label"] = "F_NOT_EVALUABLE"; (OUT / "audit2_result.json").write_text(json.dumps(res, indent=1)); print("LABEL F_NOT_EVALUABLE"); return
    G_.update(labs=labs, sid=SID, Xc=Xc, Xp=Xp, folds=folds)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(WK) as pool:
        reps = pool.map(_rep, range(0, C2.K_NULL + 1), chunksize=1)
    print("fits done", round(time.time() - t0, 1), flush=True)
    obs = reps[0]
    if "invalid" in obs:
        res["label"] = "F_NOT_EVALUABLE"; res["reason"] = obs["invalid"]; (OUT / "audit2_result.json").write_text(json.dumps(res, indent=1)); print("LABEL F_NOT_EVALUABLE", obs["invalid"]); return
    nulls = [r for r in reps[1:] if "invalid" not in r]; n_inv = C2.K_NULL - len(nulls)
    m = obs["mask"]; y = lab0[m].astype(int); sid = SID[m]; nser = len(KEYS)
    a, b = C2.boot_auroc_pair(obs["s_clip"], obs["s_pix"], y, sid, nser)
    bm0 = C2.boot_auroc(M0[m], y, sid, nser)
    nc = np.array([r["clip"] for r in nulls]); npx = np.array([r["pix"] for r in nulls])
    res.update({
        "auroc_clip": obs["clip"], "auroc_pix": obs["pix"], "delta_F": obs["clip"] - obs["pix"],
        "ci_clip": C2.ci(a), "ci_pix": C2.ci(b), "ci_delta_F": C2.ci(a - b),
        "null_valid": len(nulls), "null_invalid": n_inv,
        "null_clip_mean": float(nc.mean()), "null_clip_p99": float(np.percentile(nc, 99)),
        "null_pix_mean": float(npx.mean()), "null_pix_p99": float(np.percentile(npx, 99)),
        "null_delta_mean": float((nc - npx).mean()), "null_delta_p1_p99": [float(np.percentile(nc - npx, 1)), float(np.percentile(nc - npx, 99))],
        "clip_above_null_p99": bool(obs["clip"] > np.percentile(nc, 99)), "pix_above_null_p99": bool(obs["pix"] > np.percentile(npx, 99)),
        "explained_var_clip": obs["ev_clip"], "explained_var_pix": obs["ev_pix"],
        "desc_m0p_auroc": C2.auroc_w(M0[m], y, sid), "desc_m0p_ci": C2.ci(bm0)})
    from sklearn.metrics import average_precision_score
    res["ap_clip"] = float(average_precision_score(y, obs["s_clip"])); res["ap_pix"] = float(average_precision_score(y, obs["s_pix"]))
    dd = (WIN[m] % 4) == 0
    res["dedup_auroc_clip"] = C2.auroc_w(obs["s_clip"][dd], y[dd], sid[dd]); res["dedup_auroc_pix"] = C2.auroc_w(obs["s_pix"][dd], y[dd], sid[dd])
    tq = summ["fgfrac_tertiles"]; fgm = FG[m]; rows = RC[m][:, 0]; strata = {}
    for ti, (lo, hi) in enumerate([(0, tq[0]), (tq[0], tq[1]), (tq[1], 1.01)]):
        for bi, (r0, r1) in enumerate([(0, 5), (5, 10), (10, 15)]):
            q = (fgm > lo) & (fgm <= hi) & (rows >= r0) & (rows < r1)
            if (y[q] == 1).sum() >= 20 and (y[q] == 0).sum() >= 20:
                strata[f"fg{ti}_row{bi}"] = {"n_pos": int((y[q] == 1).sum()), "n_neg": int((y[q] == 0).sum()),
                                             "clip": C2.auroc_w(obs["s_clip"][q], y[q], sid[q]), "pix": C2.auroc_w(obs["s_pix"][q], y[q], sid[q])}
    res["strata"] = strata
    res["label"] = C2.decide(counts["n_pos"], pos_series, res["null_clip_mean"], res["null_pix_mean"], n_inv, obs["clip"], obs["pix"], res["ci_delta_F"])
    res["wall_s"] = round(time.time() - t0, 1)
    (OUT / "audit2_result.json").write_text(json.dumps(res, indent=1))
    np.savez(OUT / "oof_scores.npz", s_clip=obs["s_clip"], s_pix=obs["s_pix"], y=y, sid=sid, win=WIN[m], rc=RC[m], fg=FG[m], m0p=M0[m])
    print(json.dumps({k: v for k, v in res.items() if k not in ("counts", "strata", "explained_var_clip", "explained_var_pix")}, indent=1))
    print("LABEL", res["label"])

if __name__ == "__main__":
    {"l0": l0, "l1": l1}[MODE]()
