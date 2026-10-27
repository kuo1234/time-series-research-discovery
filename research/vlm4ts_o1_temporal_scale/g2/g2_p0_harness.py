"""G2-P0 memory-fidelity harness (#20 Reviewer 6386081219). Encode-once token cache + upstream scoring functions.

Upstream 0be0fc5 functions are imported and used as-is: models.model_utils.few_shot / harmonic_aggregation /
aggregate_anomaly_map / stitch_anomaly_maps, models.clip_vision.multi_scale_aggregation / patch_scale,
evaluation_utils.align_anomaly_vector. The only re-expressed logic is the ~10-line per-batch scoring body of
vision_inference_subproc.main() (score_windows below); `mocktest` proves it is value-identical to the upstream main()
by monkeypatching a deterministic MockCLIP into the upstream subprocess module (NO CLIP forward).

modes
  mocktest <checkout> <out>                        CPU, no model: (T1) upstream main() vs harness F on mock tokens;
                                                   (T2) local stitch with ALL windows == global stitch+align;
                                                   (T3) memory-subset indexing / coordinate checks.
  run <run_dir> <out>                              GPU (needs owner authorization): encode the 237 w28 windows of each
                                                   P0 series ONCE with the real CLIP_AD, then all arms from the cache.
"""
import importlib.util, json, os, pathlib, sys, types
import numpy as np

SERIES = ["A3Benchmark-TS2", "A3Benchmark-TS4", "A3Benchmark-TS5", "A3Benchmark-TS13", "A3Benchmark-TS23"]
K, W, S, IMG, PS = 10, 28, 7, 240, 16
SEED = 20261024
ARMS = ["F", "FmK", "U12", "U25", "UX12", "UX25", "H12", "H25"]
GATE_ARMS = ["U12", "U25", "H12", "H25"]            # pre-registered VIABLE/STOP set (unchanged)
N_EXPECT, ENC_CAP, WALL_CAP = 237, 2000, 3600
CKPT_SHA = "f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840"
DRAWS = 5

def setup_upstream(checkout):
    src = pathlib.Path(checkout).resolve() / "src"
    sys.path.insert(0, str(src)); os.chdir(src)
    import torch
    import models.model_utils as mu
    import models.clip_vision as cv
    spec = importlib.util.spec_from_file_location("eu", src / "evaluation" / "evaluation_utils.py")
    eu = importlib.util.module_from_spec(spec); spec.loader.exec_module(eu)
    return torch, mu, cv, eu, src

class MockCLIP:
    """Deterministic stand-in for CLIP_AD (no network, no weights): patch tokens = fixed random projection of 16x16 pixels."""
    def __init__(self, model_name=None, device=None, image_size=(240, 240), D=32):
        import torch
        from models.clip_vision import multi_scale_aggregation
        from models.model_utils import patch_scale
        self.torch, self.msa = torch, multi_scale_aggregation
        self.device = device or torch.device("cpu"); self.mask = patch_scale(image_size=image_size)
        g = torch.Generator().manual_seed(SEED); self.P = torch.randn(3 * PS * PS, D, generator=g, dtype=torch.float32)
    def eval(self): return self
    def encode_image(self, image, patch_size, use_mask=True):
        t = self.torch; image = image.to(self.device).float()
        pt = t.nn.functional.unfold(image, kernel_size=PS, stride=PS).transpose(1, 2) @ self.P   # [B, 225, D]
        large, mid, lm, mm = self.msa(pt, patch_size, self.mask)
        return large, mid, pt.unsqueeze(2), pt.mean(dim=1, keepdim=True), lm, mm

def encode_all(model, imgs, torch, bs=20):
    out = {"large": [], "mid": [], "patch": []}; lm = mm = None
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            x = torch.from_numpy(imgs[i:i + bs]).float()
            l, m, p, _, lm, mm = model.encode_image(x, PS)
            out["large"].append(l.cpu()); out["mid"].append(m.cpu()); out["patch"].append(p.cpu())
    return {k: torch.cat(v, 0) for k, v in out.items()}, lm.cpu(), mm.cpu()

def score_windows(cache, lm, mm, mem_idx, cand_idx, torch, mu, cls="s"):
    """Same per-batch body as upstream vision_inference_subproc.main(); memory = tokens of mem_idx windows."""
    F = torch.nn.functional
    mem = {k: {cls: cache[k][mem_idx]} for k in ("large", "mid", "patch")}
    maps = []
    for i in range(0, len(cand_idx), 20):
        idx = cand_idx[i:i + 20]; b = len(idx); h = w = IMG; names = [cls] * b
        ml = mu.few_shot(mem["large"], cache["large"][idx], names); mm_ = mu.few_shot(mem["mid"], cache["mid"][idx], names)
        mp = mu.few_shot(mem["patch"], cache["patch"][idx], names)
        ml = mu.harmonic_aggregation((b, h // PS, w // PS), ml, lm); mm_ = mu.harmonic_aggregation((b, h // PS, w // PS), mm_, mm)
        mp = mp.reshape((b, h // PS, w // PS))
        sc = torch.nan_to_num((ml + mm_ + mp) / 3.0, nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(1)
        maps.append(F.interpolate(sc, size=(h, w), mode="bilinear").squeeze(1).cpu())
    return torch.cat(maps, 0).numpy()

def window_vectors(maps, mu):
    return np.array([mu.aggregate_anomaly_map(m, 0.25) for m in maps])

def local_stitch_align(vecs, cand_idx, n, T, eu):
    """Stitch ONLY candidate windows in upstream pixel space (step W_px/4 = 60), then map pixel->time exactly as
    align_anomaly_vector does (x = t*(L-1)/(covered-1)); uncovered times are NaN. With all windows it equals upstream align on [0, covered)."""
    step_px = IMG // 4; L = step_px * (n - 1) + IMG; cov = W + (n - 1) * S
    acc = np.zeros(L); cnt = np.zeros(L)
    for v, k in zip(vecs, cand_idx):
        acc[k * step_px: k * step_px + IMG] += v; cnt[k * step_px: k * step_px + IMG] += 1
    val = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
    x = np.linspace(0, L - 1, cov); lo = np.floor(x).astype(int); hi = np.minimum(lo + 1, L - 1); fr = x - lo
    out = np.full(T, np.nan)
    ok = ~np.isnan(val[lo]) & ~np.isnan(val[hi])
    out[:cov][ok] = (val[lo] * (1 - fr) + val[hi] * fr)[ok]
    return out                                            # tail beyond covered span stays NaN (kept at w240)

def arm_memory(arm, n, cand, wmax, rng):
    near = {j for c in cand for j in range(c - 3, c + 4)}
    if arm == "F": return list(range(n))
    if arm == "FmK": return [j for j in range(n) if j not in near]
    m = int(arm.lstrip("UXH"))
    if arm.startswith("UX"):                               # uniform from the SAME candidate-excluded pool family as H
        pool = [j for j in range(n) if j not in near]
        if len(pool) < m: raise RuntimeError(f"P0_TECH: UX pool {len(pool)} < m={m}")
        return sorted(rng.choice(pool, m, replace=False).tolist())
    if arm[0] == "U": return sorted(rng.choice(n, m, replace=False).tolist())
    pool = [j for j in range(n) if j not in near and wmax[j] <= np.median(wmax)]
    if len(pool) < m:
        raise RuntimeError(f"P0_TECH: H pool {len(pool)} < m={m}")
    return sorted(rng.choice(pool, m, replace=False).tolist())

def mocktest(checkout, out):
    torch, mu, cv, eu, src = setup_upstream(checkout)
    import models.vision_inference_subproc as sp
    sp.CLIP_AD = MockCLIP                                   # monkeypatch: upstream main() now uses the mock encoder
    rng = np.random.default_rng(0); n = 60; T = W + (n - 1) * S + 5
    D, f = "MOCK", "mockseries"; rd = src / ".." / "results" / D / f; rd.mkdir(parents=True, exist_ok=True)
    imgs = (rng.random((n, 3, IMG, IMG)) > 0.97).astype(np.float32)
    np.save(rd / f"{f}_line_img.npy", imgs)
    sp.main(dataset_name=D, file_name=f, window_step_ratio=4, agg_percent=0.25, no_anomaly=True, plot_types=["line"])
    up = np.load(rd / f"{f}_agg.npy")
    model = MockCLIP(); cache, lm, mm = encode_all(model, imgs, torch)
    allw = list(range(n)); maps = score_windows(cache, lm, mm, allw, allw, torch, mu, cls=f)
    ours = mu.stitch_anomaly_maps(maps, 4, 0.25)
    R = {"T1_upstream_vs_harness_max_abs": float(np.max(np.abs(up - ours))), "T1_shape": [list(up.shape), list(ours.shape)]}
    g = eu.align_anomaly_vector(ours, T, W, S, n); loc = local_stitch_align(window_vectors(maps, mu), allw, n, T, eu)
    cov = W + (n - 1) * S
    R["T2_local_all_vs_global_max_abs"] = float(np.max(np.abs(g[:cov] - loc[:cov]))); R["T2_nan_in_covered"] = int(np.isnan(loc[:cov]).sum())
    cand = [3, 10, 20]; mloc = local_stitch_align(window_vectors(maps[cand], mu), cand, n, T, eu)
    cov_t = np.where(~np.isnan(mloc))[0]; expect = sorted({t for c in cand for t in range(c * S, c * S + W)})
    R["T3_covered_times_subset_of_candidate_spans"] = bool(set(cov_t.tolist()) <= set(expect))
    R["T3_covered_share_of_spans"] = round(len(cov_t) / len(expect), 3)
    sub = score_windows(cache, lm, mm, allw[:12], cand, torch, mu, cls=f)
    R["T3_subset_memory_changes_scores"] = bool(np.max(np.abs(sub - maps[cand])) > 0)
    wmax = rng.random(n); r2 = np.random.default_rng(SEED)
    R["T3_H_pool_excludes_candidates"] = all(not any(abs(j - c) <= 3 for c in cand) for j in arm_memory("H12", n, cand, wmax, r2))
    R["T3_FmK_excludes_candidates"] = all(not any(abs(j - c) <= 3 for c in cand) for j in arm_memory("FmK", n, cand, wmax, r2))
    R["T3_UX_excludes_candidates"] = all(not any(abs(j - c) <= 3 for c in cand) for j in arm_memory("UX12", n, cand, wmax, r2))
    R["T3_UX_size"] = len(arm_memory("UX25", n, cand, wmax, r2)) == 25
    R["pass"] = R["T1_upstream_vs_harness_max_abs"] <= 1e-6 and R["T2_local_all_vs_global_max_abs"] <= 1e-9 and R["T2_nan_in_covered"] == 0 and R["T3_covered_times_subset_of_candidate_spans"] \
        and R["T3_subset_memory_changes_scores"] and R["T3_H_pool_excludes_candidates"] and R["T3_FmK_excludes_candidates"] and R["T3_UX_excludes_candidates"] and R["T3_UX_size"]
    pathlib.Path(out).mkdir(parents=True, exist_ok=True); (pathlib.Path(out) / "g2p0_mocktest.json").write_text(json.dumps(R, indent=2))
    print(json.dumps(R, indent=1)); sys.exit(0 if R["pass"] else 1)


def run(run_dir, out):
    """GPU diagnostic (owner authorization required; sealed thresholds in G2_P0_MEMORY_FIDELITY_PROTOCOL.md v2).
    Fail-fast: per-series checks BEFORE the next series is encoded; cumulative encode cap and wall cap checked before
    every series. Any failure writes the evidence so far and stops with P0_TECH_BLOCKED (no fallback, no rerun)."""
    import ast, hashlib, time, pandas as pd
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score
    t0 = time.time(); mock = os.environ.get("P0_MOCK") == "1"
    run_dir = pathlib.Path(run_dir).resolve(); out = pathlib.Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    PRCO = run_dir / "VLM4TS"; BRES = run_dir / "g1_pilot" / "VLM4TS_B" / "results" / "YAHOOA3"; CACHE = run_dir / "g2_p0_cache"
    V = {"encoder": "MockCLIP (SMOKE ONLY - never evidence)" if mock else "CLIP_AD ViT-B-16-plus-240 laion400m_e31 (real)",
         "encodes": 0, "fallback": "none", "series_checks": [], "arms": {}}
    def stop(reason, FD=None, HY=None):
        V["verdict"] = "P0_TECH_BLOCKED"; V["stop_reason"] = reason; V["wall_s"] = round(time.time() - t0, 1)
        if FD is not None: pd.DataFrame(FD).round(5).to_csv(out / "g2p0_fidelity.csv", index=False)
        if HY is not None: pd.DataFrame(HY).round(5).to_csv(out / "g2p0_hybrid.csv", index=False)
        (out / "g2p0_verdict.json").write_text(json.dumps(V, indent=2)); print(json.dumps(V, indent=1)); sys.exit(3)
    if CACHE.exists(): stop("cache dir exists; fresh run required")
    torch, mu, cv, eu, src = setup_upstream(PRCO)
    # ---- preflight before ANY encode ----
    pre = []
    for f in SERIES:
        ip = BRES / f / f"{f}_line_img.npy"; ap = BRES / f / f"{f}_agg.npy"
        if not ip.exists() or not ap.exists(): stop(f"missing G1 image/score for {f}")
        n = np.load(ip, mmap_mode="r").shape[0]
        if n != N_EXPECT: stop(f"{f}: {n} windows != {N_EXPECT}")
        pre.append({"series": f, "windows": n, "img_sha256": hashlib.sha256(ip.read_bytes()).hexdigest()})
    V["preflight"] = pre
    if mock:
        model = MockCLIP()
    else:
        from open_clip import pretrained as op
        ck = op.download_pretrained(op.get_pretrained_cfg("ViT-B-16-plus-240", "laion400m_e31"))
        h = hashlib.sha256(open(ck, "rb").read()).hexdigest(); V["checkpoint_sha256"] = h
        if h != CKPT_SHA: stop(f"checkpoint sha {h}")
        if not torch.cuda.is_available(): stop("CUDA not available")
        model = cv.CLIP_AD(model_name="ViT-B-16-plus-240", device=torch.device("cuda")); model.eval()
    CACHE.mkdir()
    data = PRCO / "data" / "raw"; an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(ast.literal_eval)))
    fid, hyb = [], []
    for si, f in enumerate(SERIES):
        if V["encodes"] + N_EXPECT > ENC_CAP: stop("cumulative encode cap would be exceeded", fid, hyb)
        if time.time() - t0 > WALL_CAP: stop("wall cap exceeded", fid, hyb)
        ts = pd.read_csv(data / f"{f}.csv")["timestamp"].tolist(); T = len(ts)
        lab = np.zeros(T, bool)
        for s_, e_ in an[f]:
            lab[int(np.searchsorted(ts, s_, side="left")): int(np.searchsorted(ts, e_, side="right"))] = True
        imgs = np.load(BRES / f / f"{f}_line_img.npy"); n = imgs.shape[0]
        cache, lm, mm = encode_all(model, imgs, torch); V["encodes"] += n
        torch.save({"cache": cache, "lm": lm, "mm": mm}, CACHE / f"{f}.pt")           # private, never committed
        allw = list(range(n)); mapsF = score_windows(cache, lm, mm, allw, allw, torch, mu, cls=f)
        st = mu.stitch_anomaly_maps(mapsF, 4, 0.25); up = np.load(BRES / f / f"{f}_agg.npy")
        chk = {"series": f, "encodes_cum": V["encodes"], "shape_ok": st.shape == up.shape, "finite": bool(np.isfinite(st).all())}
        chk["max_abs_vs_G1"] = float(np.max(np.abs(eu.align_anomaly_vector(st, T, W, S, n) - eu.align_anomaly_vector(up, T, W, S, n)))) if chk["shape_ok"] else None
        chk["pass"] = bool(chk["shape_ok"] and chk["finite"] and chk["max_abs_vs_G1"] is not None and chk["max_abs_vs_G1"] <= 1e-4)
        V["series_checks"].append(chk)
        if not chk["pass"] and mock and os.environ.get("P0_MOCK_SKIP_PARITY") == "1":
            chk["parity_bypassed_SMOKE_ONLY"] = True           # only reachable with MockCLIP; exercises the remaining code path
        elif not chk["pass"]:
            stop(f"cache parity failed on {f}", fid, hyb)      # fail fast: the next series is NOT encoded
        nA = (T - 240) // 60 + 1; sA = eu.align_anomaly_vector(np.load(PRCO / "results" / "YAHOOA3" / f / f"{f}_agg.npy"), T, 240, 60, nA)
        wmax = np.array([sA[k * S: k * S + W].max() for k in range(n)])
        cand = []
        for k in np.argsort(-wmax, kind="stable"):
            if all(abs(int(k) - c) >= 4 for c in cand): cand.append(int(k))
            if len(cand) == K: break
        cand = sorted(cand); vF = window_vectors(mapsF[cand], mu); M1A = average_precision_score(lab, sA)
        def hybrid(vecs):
            loc = local_stitch_align(vecs, cand, n, T, eu); m = ~np.isnan(loc); h = sA.copy()
            if m.any() and loc[m].std() > 0:
                h[m] = (loc[m] - loc[m].mean()) / loc[m].std() * sA[m].std() + sA[m].mean()
            return average_precision_score(lab, h)
        hF = hybrid(vF)
        for arm in ARMS:
            for d in range(1 if arm in ("F", "FmK") else DRAWS):
                rng = np.random.default_rng(SEED + 1000 * si + d)
                mem = arm_memory(arm, n, cand, wmax, rng)
                v = vF if arm == "F" else window_vectors(score_windows(cache, lm, mm, mem, cand, torch, mu, cls=f), mu)
                if not np.isfinite(v).all(): stop(f"non-finite scores {f}/{arm}", fid, hyb)
                rho = [spearmanr(a, b)[0] for a, b in zip(v, vF)]
                fid.append({"series": f, "arm": arm, "draw": d, "m": len(mem), "spearman_median": float(np.median(rho)),
                            "argmax_agree": float(np.mean([abs(int(np.argmax(a)) - int(np.argmax(b))) <= 9 for a, b in zip(v, vF)])),
                            "std_ratio_median": float(np.median([a.std() / b.std() for a, b in zip(v, vF)])),
                            "mean_diff_median": float(np.median([a.mean() - b.mean() for a, b in zip(v, vF)]))})
                hyb.append({"series": f, "arm": arm, "draw": d, "M1_A": M1A, "M1_hybrid": hybrid(v), "M1_hybrid_F": hF,
                            "memory_windows": len(mem), "deploy_encodes_fine": (n if arm in ("F", "FmK") else len(mem)) + K})
    V["wall_s"] = round(time.time() - t0, 1)
    if V["wall_s"] > WALL_CAP: stop("wall cap exceeded", fid, hyb)
    FD = pd.DataFrame(fid); HY = pd.DataFrame(hyb)
    fa = FD.groupby("arm")[["spearman_median", "argmax_agree", "std_ratio_median", "mean_diff_median"]].mean().round(4)
    ps = HY.groupby(["arm", "series"])[["M1_A", "M1_hybrid", "M1_hybrid_F", "deploy_encodes_fine"]].mean()
    hs = ps.groupby("arm").mean().round(4); hs["gain"] = hs.M1_hybrid - hs.M1_A; gF = float(hs.loc["F", "gain"])
    V["gain_F_local"] = round(gF, 4)
    for a in ARMS:
        V["arms"][a] = {**fa.loc[a].to_dict(), **hs.loc[a].to_dict()}
        if a != "F":
            V["arms"][a]["FAITHFUL"] = bool(fa.loc[a, "spearman_median"] >= 0.90 and fa.loc[a, "argmax_agree"] >= 0.80)
            V["arms"][a]["RETAINS"] = bool(gF > 0 and hs.loc[a, "gain"] >= 0.5 * gF)
    hu = {}
    for m in (12, 25):                                    # H vs UX: same m, draws, K, images; exploratory only (n=5)
        d = (ps.loc[f"H{m}"].M1_hybrid - ps.loc[f"UX{m}"].M1_hybrid)
        hu[f"H{m}_minus_UX{m}"] = {"per_series": d.round(4).to_dict(), "mean": round(float(d.mean()), 4), "series_positive": int((d > 0).sum()),
                                     "H_BETTER_THAN_UX": bool(d.mean() > 0 and (d > 0).sum() >= 4)}
    V["H_vs_UX"] = hu
    V["FmK_minus_F_gain"] = round(float(hs.loc["FmK", "gain"] - gF), 4)
    if gF <= 0: V["verdict"] = "P0_INCONCLUSIVE"
    else: V["verdict"] = "P0_APPROX_VIABLE" if any(V["arms"][a]["RETAINS"] for a in GATE_ARMS) else "P0_APPROX_STOP"
    if mock: V["verdict"] = "MOCK_SMOKE_ONLY:" + V["verdict"]
    FD.round(5).to_csv(out / "g2p0_fidelity.csv", index=False); HY.round(5).to_csv(out / "g2p0_hybrid.csv", index=False)
    pd.DataFrame(V["series_checks"]).to_csv(out / "g2p0_cache_parity.csv", index=False)
    (out / "g2p0_verdict.json").write_text(json.dumps(V, indent=2)); print(json.dumps(V, indent=1))

if __name__ == "__main__":
    if sys.argv[1] == "mocktest":
        mocktest(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
