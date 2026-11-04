#!/usr/bin/env python3
"""AUDIT-2 PH1 (POST-HOC, exploratory; declared in AUDIT_2_PH1_DECLARATION.md before running). Same loading, labels,
null and CV as the sealed L1 (2c1da66); adds WITHIN-SERIES AUROC (mean over series with both classes) per replicate.
Original docstring follows.
AUDIT-2 F-only driver (protocol d1 + amendment A1).
  l0: python audit2_f.py l0 <RUN> <token_manifest.json> <rerender_root> <OUT>     (NO labels)
  l1: python audit2_f.py l1 <RUN> <token_manifest.json> <L0_OUT> <l0_manifest_sha256> <OUT> [workers]
Exit: 0 ok | 10 TECH_BLOCKED_DATA | 12 TECH_BLOCKED_PROVENANCE | 15 PIPELINE_STOP | 20-22 L1 integrity stop."""
import os, sys, json, hashlib, pathlib, time, importlib.util
MODE = sys.argv[1]
if MODE in ("l1", "ph1"):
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


G_ = {}
def within_auc(s, y, sid, nser):
    v = np.full(nser, np.nan)
    for i in range(nser):
        q = sid == i
        if 0 < y[q].sum() < q.sum(): v[i] = C2.auroc_w(s[q], y[q], sid[q])
    return v
def _rep(k):
    lab = G_["labs"][k]
    if lab is None: return {"k": k, "invalid": "not_relocatable"}
    m = lab >= 0; y = lab[m].astype(int); sid = G_["sid"][m]; out = {"k": k}
    for arm, X in (("clip", G_["Xc"]), ("pix", G_["Xp"])):
        s, info = C2.oof_scores(X[m], y, sid, G_["folds"], k, 0 if arm == "clip" else 1)
        if s is None: return {"k": k, "invalid": info}
        out[arm] = C2.auroc_w(s, y, sid); out[f"w_{arm}"] = within_auc(s, y, sid, G_["nser"])
    return out

def ph1():
    L0 = pathlib.Path(sys.argv[4]).resolve(); EXP = sys.argv[5]; OUT = pathlib.Path(sys.argv[6]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
    WK = int(sys.argv[7]) if len(sys.argv) > 7 else 12
    if sha(L0 / "l0_manifest.json") != EXP: print("PH1_STOP manifest"); sys.exit(20)
    man = json.loads((L0 / "l0_manifest.json").read_text())
    import pandas as pd, torch, g1_pilot_metrics as gp
    t0 = time.time(); Xc, Xp, SID, Z, INK, TT = [], [], [], {}, {}, {}
    for sidx, k in enumerate(KEYS):
        f = k.split("/")[1]
        if sha(L0 / "series" / f"{f}.npz") != man[f]["npz"] or sha(TOK / f"{k}.pt") != man[f]["token"] or sha(img_path(f)) != man[f]["image"]:
            print("PH1_STOP input sha", f); sys.exit(22)
        z = np.load(L0 / "series" / f"{f}.npz"); ink = z["fgfrac"] > 0; Z[sidx] = z["z"]; INK[sidx] = ink; TT[sidx] = len(z["z"])
        P = torch.load(TOK / f"{k}.pt", map_location="cpu").float().numpy(); imgs = np.load(img_path(f)); w_, r_, c_ = np.nonzero(ink)
        Xc.append(P[w_, r_ * 15 + c_].astype(np.float32))
        Xp.append(np.stack([imgs[a, :, 16 * b:16 * b + 16, 16 * c:16 * c + 16].reshape(-1) for a, b, c in zip(w_, r_, c_)]).astype(np.float32))
        SID.append(np.full(w_.size, sidx))
    Xc, Xp, SID = map(np.concatenate, (Xc, Xp, SID))
    data = ec_sets.data_dir(RUN, "A3"); an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(json.loads)))
    IV, TRUEPTS = {}, {}
    for sidx, k in enumerate(KEYS):
        f = k.split("/")[1]; T, iv, labv = gp.labels(data, f, an)
        IV[sidx] = [(int(a), int(b)) for a, b in iv]; TRUEPTS[sidx] = np.flatnonzero(labv).tolist()
    def labels_for(evmap, excl, k):
        parts = []
        for sidx in range(len(KEYS)):
            L = C2.series_labels(evmap[sidx], Z[sidx], INK[sidx], excl[sidx] if excl else (), k, sidx)
            w_, r_, c_ = np.nonzero(INK[sidx]); parts.append(L[w_, r_, c_])
        return np.concatenate(parts)
    labs = {0: labels_for(TRUEPTS, None, 0)}
    for kk in range(1, C2.K_NULL + 1):
        ev = {}
        for sidx in range(len(KEYS)):
            rel = C2.relocate_events(IV[sidx], TT[sidx], np.random.default_rng(np.random.SeedSequence([C2.SEED, kk, sidx])))
            if rel is None: ev = None; break
            ev[sidx] = C2.pts_of(rel)
        labs[kk] = None if ev is None else labels_for(ev, TRUEPTS, kk)
    nser = len(KEYS); G_.update(labs=labs, sid=SID, Xc=Xc, Xp=Xp, folds=C2.fold_of(np.arange(nser)), nser=nser)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(WK) as pool:
        reps = pool.map(_rep, range(0, C2.K_NULL + 1), chunksize=1)
    obs = reps[0]; nulls = [r for r in reps[1:] if "invalid" not in r]
    wc, wp = obs["w_clip"], obs["w_pix"]; ok = ~np.isnan(wc) & ~np.isnan(wp)
    idx = np.random.default_rng(C2.SEED).integers(0, ok.sum(), (10000, ok.sum()))
    bc, bp = wc[ok][idx].mean(1), wp[ok][idx].mean(1)
    nwc = np.array([np.nanmean(r["w_clip"]) for r in nulls]); nwp = np.array([np.nanmean(r["w_pix"]) for r in nulls])
    res = {"pooled_obs": {"clip": obs["clip"], "pix": obs["pix"]},
           "pooled_null_mean": {"clip": float(np.mean([r["clip"] for r in nulls])), "pix": float(np.mean([r["pix"] for r in nulls]))},
           "within_obs": {"clip": float(wc[ok].mean()), "pix": float(wp[ok].mean()), "n_series": int(ok.sum())},
           "within_ci": {"clip": C2.ci(bc), "pix": C2.ci(bp), "delta": C2.ci(bc - bp)},
           "within_delta": float((wc[ok] - wp[ok]).mean()),
           "within_null_mean": {"clip": float(nwc.mean()), "pix": float(nwp.mean())},
           "within_null_p99": {"clip": float(np.percentile(nwc, 99)), "pix": float(np.percentile(nwp, 99))},
           "null_valid": len(nulls), "wall_s": round(time.time() - t0, 1)}
    calib = abs(res["within_null_mean"]["clip"] - 0.5) <= 0.02 and abs(res["within_null_mean"]["pix"] - 0.5) <= 0.02 and len(nulls) >= 95
    if not calib: res["label"] = "PH1_PIPELINE_SUSPECT"
    else:
        dci = res["within_ci"]["delta"]
        res["label"] = ("PH1_CLIP_MORE_DECODABLE" if dci[0] > 0 else "PH1_PIX_MORE_DECODABLE" if dci[1] < 0 else
                        "PH1_EQUIVALENT_WITHIN_0.02" if (-0.02 < dci[0] and dci[1] < 0.02) else "PH1_NOT_DISTINGUISHABLE")
    np.savez(OUT / "ph1_null_within.npz", null_within_clip=np.stack([r["w_clip"] for r in nulls]), null_within_pix=np.stack([r["w_pix"] for r in nulls]), obs_within_clip=wc, obs_within_pix=wp)
    (OUT / "ph1_result.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); print("LABEL", res["label"])

if __name__ == "__main__":
    {"ph1": ph1}[MODE]()
