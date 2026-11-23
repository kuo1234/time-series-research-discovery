"""CLP-1 scorer (CLP1_PROTOCOL.md). LABEL-FREE: never opens anomalies.csv / label files.
E-READ DEV half only (eread_split.csv split == DEV). Pass 1: one hooked frozen forward per window -> B6 = ln_post(x6)[:,1:],
F = encode_image tokens (= ln_post(x12)[:,1:]); tokens cached float32; per-benchmark Gram matrices of per-series-centred tokens.
Pass 2: closed-form Ridge Final->B6 fitted leave-one-benchmark-out (LOBO); lambda chosen by pooled LOBO normal-reconstruction R^2.
Arms (all OEWK k3 |i-j|>3, patch scale P, TOP25 row readout, MEAN stitch -- identical to E-READ `<FEAT>|OEWK|P|TOP25|MEAN`):
  B6, F, FC (per-series centred F), B6C, R (= B6C - FC W), SH (= FC W), PCA (B6C minus top-k PCs of LOBO B6C Gram, k matched to
  LOBO in-sample R^2), RP (B6C times fixed random orthonormal 896x(896-k)), CAT (concat of L2-normalised B6 and F),
  RLS (R with F taken from window (i + n//2) mod n of the same series), RPS (R with FC positions permuted by a fixed permutation).
Gates (TECH_STOP): G0 image sha == manifest; GA encode tokens == ln_post(hooked x12)[:,1:] <= 1e-4;
  GE  B6 arm vs E-READ stored B6|OEWK|P|TOP25|MEAN and F arm vs FINAL|OEWK|P|TOP25|MEAN, max|d| <= 1e-5 on every series.
Usage: python clp1_score.py <RUN> <OUT> <series_manifest.csv> <eread_split.csv> <EREAD_SCORES_DIR> [SMOKE]"""
import hashlib, json, pathlib, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
RUN, OUT, MANCSV, SPLITCSV, ESC = (pathlib.Path(a).resolve() for a in sys.argv[1:6]); SMOKE = len(sys.argv) > 6 and sys.argv[6] == "SMOKE"
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc
sys.argv = [sys.argv[0], str(RUN), str(OUT), str(OUT)]; import mm_score as ms          # chdirs to upstream src (as E-READ)
DEV = ms.DEV; BS = 25; W, STEP = 240, 60; D = 896; SEED = 20261121
LAMBDAS = np.logspace(-6, 0, 13); ARMS = ["B6", "F", "FC", "B6C", "R", "SH", "PCA", "RP", "CAT", "RLS", "RPS"]
def sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def stop(why, **kw):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "gate.json").write_text(json.dumps({"status": "TECH_STOP", "why": why, **kw}, indent=1, default=str))
    print("TECH_STOP", why, json.dumps(kw, default=str)[:800], flush=True); sys.exit(7)

def extract(model, imgs, gate):
    v = model.visual; blocks = v.transformer.resblocks; outB6, outF = [], []
    for i in range(0, imgs.shape[0], BS):
        x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + BS])).float().to(DEV); cap = {}
        hooks = [blocks[k - 1].register_forward_hook(lambda m, inp, o, k=k: cap.__setitem__(k, o[0] if isinstance(o, tuple) else o)) for k in (6, 12)]
        try: _, tok = model.encode_image(x)
        finally:
            for h in hooks: h.remove()
        gate["GA"] = max(gate["GA"], float((v.ln_post(cap[12])[:, 1:] - tok).abs().max()))
        outB6.append(v.ln_post(cap[6])[:, 1:]); outF.append(tok)
    return torch.cat(outB6), torch.cat(outF)

def oewk_p(Z):
    """E-READ `<FEAT>|OEWK|P|TOP25|MEAN`: sealed ms.pairdist + ms.ostat(k3, |i-j|>3) on patch scale, top-60-row mean, mean stitch."""
    n = Z.shape[0]; Dt = ms.pairdist(Z); sc = ms.ostat(Dt, pc.vsets(n), "k3"); del Dt
    cols = []
    for i in range(0, n, BS):
        fz = torch.nan_to_num(sc[i:i + BS].reshape(-1, 15, 15).double(), nan=0.0, posinf=0.0, neginf=0.0)
        im = F.interpolate(fz.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1); cols.append(im.topk(60, dim=1).values.mean(1))
    wv = torch.cat(cols).cpu().numpy().astype(np.float64); T = W + (n - 1) * STEP; acc = np.zeros(T); cnt = np.zeros(T)
    for i in range(n): sl = slice(i * STEP, i * STEP + W); acc[sl] += wv[i]; cnt[sl] += 1
    return acc / np.maximum(cnt, 1)

def ridge(XtX, XtY, lam):
    a = lam * np.trace(XtX) / D; return np.linalg.solve(XtX + a * np.eye(D), XtY)
def sse(W_, XtX, XtY, YtY): return float(np.trace(YtY) - 2 * np.sum(W_ * XtY) + np.sum(W_ * (XtX @ W_)))

def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv(MANCSV); S = pd.read_csv(SPLITCSV); M = M.merge(S, on=["benchmark", "series"]); M = M[M.split == "DEV"].reset_index(drop=True)
    if SMOKE: M = pd.concat([M[M.benchmark == "A3"].sort_values("series").head(2), M[M.benchmark == "NAB_Art"].head(1), M[M.benchmark == "MSL"].sort_values("n_win").head(1)]).reset_index(drop=True)
    elif (OUT / "clp1_score.claim").exists(): print("CLP1_ALREADY_RUN"); sys.exit(2)
    else: (OUT / "clp1_score.claim").write_text(time.strftime("%FT%TZ", time.gmtime()))
    bad = [f"{r.benchmark}/{r.series}" for r in M.itertuples() if sha(pc.paths(RUN, r.benchmark, r.series)["img"]) != r.img_sha]
    if bad: stop("G0_img_sha", bad=bad[:10])
    clip = ms.CLIP_AD(model_name="ViT-B-16-plus-240", device=DEV).eval(); model = clip.model
    td = OUT / "tok"; gate = {"GA": 0.0, "GE": {}}; G = {}; mus = {}; enc = 0; benches = sorted(M.benchmark.unique())
    # ---------- pass 1: forward, cache tokens, per-benchmark Grams of per-series-centred tokens ----------
    for q, r in enumerate(M.itertuples()):
        imgs = np.load(pc.paths(RUN, r.benchmark, r.series)["img"], mmap_mode="r"); n = imgs.shape[0]
        if n != r.n_win: stop("n_win", series=r.series)
        with torch.no_grad():
            b6, fz = extract(model, imgs, gate); enc += n
        if gate["GA"] > 1e-4: stop("GA", GA=gate["GA"])
        (td / r.benchmark).mkdir(parents=True, exist_ok=True)
        np.save(td / r.benchmark / f"{r.series}__B6.npy", b6.cpu().numpy()); np.save(td / r.benchmark / f"{r.series}__F.npy", fz.cpu().numpy())
        mb, mf = b6.double().mean((0, 1)), fz.double().mean((0, 1)); mus[(r.benchmark, r.series)] = (mb, mf)
        Y = (b6.double() - mb).reshape(-1, D); X = (fz.double() - mf).reshape(-1, D)
        g = G.setdefault(r.benchmark, {"XtX": 0, "XtY": 0, "YtY": 0, "N": 0})
        g["XtX"] = g["XtX"] + (X.T @ X).cpu().numpy(); g["XtY"] = g["XtY"] + (X.T @ Y).cpu().numpy(); g["YtY"] = g["YtY"] + (Y.T @ Y).cpu().numpy(); g["N"] += X.shape[0]
        print("P1", q, r.benchmark, r.series, n, round(time.time() - t0, 1), flush=True)
    tot = {k: sum(G[b][k] for b in benches) for k in ("XtX", "XtY", "YtY")}
    rest = {b: {k: tot[k] - G[b][k] for k in ("XtX", "XtY", "YtY")} for b in benches}
    # lambda: pooled LOBO normal-reconstruction R^2 (label-free); single-benchmark SMOKE falls back to in-sample
    def lobo_r2(direction):
        out = {}
        for lam in LAMBDAS:
            s_, t_ = 0.0, 0.0
            for b in benches:
                Rb = rest[b] if len(benches) > 1 else G[b]
                if direction == "F2B6": W_ = ridge(Rb["XtX"], Rb["XtY"], lam); s_ += sse(W_, G[b]["XtX"], G[b]["XtY"], G[b]["YtY"]); t_ += np.trace(G[b]["YtY"])
                else: W_ = ridge(Rb["YtY"], Rb["XtY"].T, lam); s_ += sse(W_, G[b]["YtY"], G[b]["XtY"].T, G[b]["XtX"]); t_ += np.trace(G[b]["XtX"])
            out[float(lam)] = 1 - s_ / t_
        return out
    r2_f2b6 = lobo_r2("F2B6"); r2_b62f = lobo_r2("B62F"); lam = max(r2_f2b6, key=r2_f2b6.get)
    ledger = {"lambda_grid_R2_F2B6": r2_f2b6, "lambda_grid_R2_B62F": r2_b62f, "lambda_star": lam, "per_benchmark": {}}
    Wb, Kb, Qb, Vb = {}, {}, {}, {}
    for j, b in enumerate(benches):
        Rb = rest[b] if len(benches) > 1 else G[b]
        W_ = ridge(Rb["XtX"], Rb["XtY"], lam); Wb[b] = W_
        r2_in = 1 - sse(W_, Rb["XtX"], Rb["XtY"], Rb["YtY"]) / np.trace(Rb["YtY"])
        r2_out = 1 - sse(W_, G[b]["XtX"], G[b]["XtY"], G[b]["YtY"]) / np.trace(G[b]["YtY"])
        lb = max(r2_b62f, key=r2_b62f.get); Wr = ridge(Rb["YtY"], Rb["XtY"].T, lb); r2_rev = 1 - sse(Wr, G[b]["YtY"], G[b]["XtY"].T, G[b]["XtX"]) / np.trace(G[b]["XtX"])
        ev, V = np.linalg.eigh(Rb["YtY"]); ev, V = ev[::-1], V[:, ::-1]; k = int(np.searchsorted(np.cumsum(ev) / ev.sum(), r2_in) + 1)
        Kb[b] = k; Vb[b] = V[:, :k]; Qb[b] = np.linalg.qr(np.random.default_rng([SEED, j]).standard_normal((D, D - k)))[0]
        ledger["per_benchmark"][b] = {"R2_F2B6_LOBO_insample": r2_in, "R2_F2B6_heldout_benchmark": r2_out, "R2_B62F_heldout_benchmark": r2_rev,
                                      "k_pca": k, "n_tokens": int(G[b]["N"])}
    perm = torch.from_numpy(np.random.default_rng(SEED).permutation(225)).to(DEV)
    # ---------- pass 2: arms ----------
    sd = OUT / "scores"
    for q, r in enumerate(M.itertuples()):
        b = r.benchmark; ts = time.time()
        b6 = torch.from_numpy(np.load(td / b / f"{r.series}__B6.npy")).to(DEV); fz = torch.from_numpy(np.load(td / b / f"{r.series}__F.npy")).to(DEV)
        mb, mf = mus[(b, r.series)]; n = b6.shape[0]
        Wt = torch.from_numpy(Wb[b]).to(DEV); Vt = torch.from_numpy(Vb[b].copy()).to(DEV); Qt = torch.from_numpy(Qb[b]).to(DEV)
        B6C = b6.double() - mb; FC = fz.double() - mf; SH = FC @ Wt; R = B6C - SH
        sh_idx = torch.tensor([(i + n // 2) % n for i in range(n)], device=DEV); RLS = B6C - FC[sh_idx] @ Wt; RPS = B6C - FC[:, perm] @ Wt
        Z = {"B6": b6, "F": fz, "FC": FC, "B6C": B6C, "R": R, "SH": SH, "PCA": B6C - (B6C @ Vt) @ Vt.T, "RP": B6C @ Qt,
             "CAT": torch.cat([F.normalize(b6, dim=-1), F.normalize(fz, dim=-1)], -1), "RLS": RLS, "RPS": RPS}
        with torch.no_grad(): vec = {f"CLP1|{a}": oewk_p(Z[a].float()) for a in ARMS}
        es = np.load(ESC / b / f"{r.series}.npz")
        ge = {"B6": float(np.max(np.abs(vec["CLP1|B6"] - es["B6|OEWK|P|TOP25|MEAN"]))), "F": float(np.max(np.abs(vec["CLP1|F"] - es["FINAL|OEWK|P|TOP25|MEAN"])))}
        gate["GE"][f"{b}/{r.series}"] = ge
        if max(ge.values()) > 1e-5: stop("GE_parity", series=r.series, **ge)
        if not all(np.isfinite(v).all() for v in vec.values()): stop("nonfinite", series=r.series)
        (sd / b).mkdir(parents=True, exist_ok=True); np.savez(sd / b / f"{r.series}.npz", **{k: v.astype(np.float32) for k, v in vec.items()})
        print("P2", q, b, r.series, n, round(time.time() - ts, 2), flush=True)
    sm = {str(f.relative_to(OUT)): sha(f) for f in sorted(sd.rglob("*.npz"))}; (OUT / "scores_manifest.json").write_text(json.dumps(sm, indent=0))
    (OUT / "ledger.json").write_text(json.dumps(ledger, indent=1))
    summ = {"status": "DONE", "smoke": SMOKE, "series": len(M), "hooked_forward_windows": enc, "arms": ARMS, "GA": gate["GA"],
            "GE_max": {k: max(v[k] for v in gate["GE"].values()) for k in ("B6", "F")}, "lambda_star": lam,
            "scores_manifest_sha256": sha(OUT / "scores_manifest.json"), "runner_sha256": sha(__file__), "mm_score_sha256": sha(ms.__file__),
            "peak_cuda_bytes": int(torch.cuda.max_memory_allocated()), "wall_s": round(time.time() - t0, 1)}
    (OUT / "gate.json").write_text(json.dumps({**summ, "detail": gate}, indent=1)); print("CLP1_SCORE_DONE", json.dumps(summ))
if __name__ == "__main__":
    main()
