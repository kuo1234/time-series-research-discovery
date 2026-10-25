"""G2-FC pilot: focus+context rendering for local refinement (protocol: G2_FC_PILOT_PROTOCOL.md).

Question: does a candidate view that keeps ~240 points of context while magnifying the central 28 points (focus+context)
keep w28's local localization on Yahoo A3 point anomalies WITHOUT w28's harm on NAB long events?
Two refinement views on the SAME K=10 coarse top-K candidates and the SAME m=12 memory positions (paired):
  PL : plain w28 view (upstream rendering, 28 points over 240 px)          = sparse-memory w28 refinement
  FC : focus+context view: points [7k-106, 7k+28+106) rendered with x-warp
       left context -> px [0,60), focus (28 pts) -> px [60,180], right context -> px (180,240]; xlim fixed (0,240)
Everything else (y-limits (0,1) after upstream detrend+min-max, line style, encoder, patch scoring, map aggregation) is the
upstream/P0 code path. Encoder/scoring functions are imported from the sealed P0 harness (SHA checked).
Modes:
  prepare <RUN> <OUT>   CPU only, no encodes: plain-renderer parity vs saved upstream G1 images for every window used,
                        FC geometry checks, one NAB example PNG. Exit 3 on any failure.
  run <RUN> <OUT>       GPU pilot (owner authorization required). FC_MOCK=1 -> MockCLIP smoke (never evidence).
"""
import ast, hashlib, importlib.util, json, os, pathlib, sys, time
from io import BytesIO
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
P0_FILE, P0_SHA = HERE / "g2_p0_harness.py", "8f66b96a61401f72873ece58b63a60d43d9d708db486e01f974b7dcbd54e0954"
A3 = [f"A3Benchmark-TS{k}" for k in [2, 4, 5, 13, 23, 29, 31, 39, 42, 47, 50, 53, 59, 61, 63, 66, 71, 73, 88, 89]]
NAB = {"artificialWithAnomaly": ["art_daily_flatmiddle", "art_daily_jumpsdown", "art_daily_jumpsup", "art_daily_nojump",
                                 "art_increase_spike_density", "art_load_balancer_spikes"],
       "realAdExchange": ["exchange-2_cpc_results", "exchange-2_cpm_results", "exchange-3_cpc_results",
                          "exchange-3_cpm_results", "exchange-4_cpm_results"]}
SERIES = [("YAHOOA3", f) for f in A3] + [(d, f) for d, fs in NAB.items() for f in fs]
K, W, S, M, CTX = 10, 28, 7, 12, 106
FOCUS = (60.0, 180.0)
SEED = 20261024
ENC_PER_SERIES, ENC_CAP, WALL_CAP = 2 * (K + M), 2000, 3600
PLOT = ("-", 1, "*", 0.1, "black", (0, 1))           # upstream CLI plot_params with standardization y_scale (0, 1)
ALPHAS = [0.1, 0.01, 0.001]
EXAMPLE = ("artificialWithAnomaly", "art_daily_jumpsup")   # public NAB series only; never render Yahoo data to artifacts

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

# ---------------- rendering (replicates upstream draw_image 'line' path; xlim only for FC) ----------------
def render(xs, ys, xlim=None):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    import torchvision.transforms as transforms
    ls, lw, mk, ms, col, ysc = PLOT
    plt.figure(figsize=(240 / 100, 240 / 100), dpi=100)
    plt.plot(np.asarray(xs, float), np.asarray(ys, float), linestyle=ls, linewidth=lw, marker=mk, markersize=ms, color=col)
    plt.ylim(ysc)
    plt.xticks([]); plt.yticks([])
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    plt.margins(0, 0)
    if xlim is not None: plt.xlim(xlim)
    buf = BytesIO(); plt.savefig(buf, format="png", pad_inches=0); plt.close(); buf.seek(0)
    return transforms.ToTensor()(Image.open(buf).convert("RGB")).cpu().numpy(), buf.getvalue()

def plain_view(x, k):
    idx = np.arange(k * S, k * S + W); return render(idx, x[idx])

def fc_geometry(T, k):
    """indices rendered and their warped x positions (pixel units on a 0..240 axis)."""
    f0, f1 = k * S, k * S + W - 1
    lo, hi = max(0, f0 - CTX), min(T - 1, f1 + CTX)
    left = np.arange(lo, f0); foc = np.arange(f0, f1 + 1); right = np.arange(f1 + 1, hi + 1)
    xl = FOCUS[0] * (left - lo) / max(len(left), 1)
    xf = FOCUS[0] + (foc - f0) * (FOCUS[1] - FOCUS[0]) / (W - 1)
    xr = FOCUS[1] + (240.0 - FOCUS[1]) * (right - f1) / max(len(right), 1)
    return np.concatenate([left, foc, right]), np.concatenate([xl, xf, xr])

def fc_view(x, T, k):
    idx, xp = fc_geometry(T, k); return render(xp, x[idx], xlim=(0, 240))

def cols_plain():
    return np.arange(W) * 239.0 / (W - 1)                 # column of each of the 28 window points (first->0, last->239)

def cols_fc():
    return (FOCUS[0] + np.arange(W) * (FOCUS[1] - FOCUS[0]) / (W - 1)) * 239.0 / 240.0

# ---------------- selection, merge, metrics ----------------
def candidates(sA, nB):
    wmax = np.array([sA[k * S: k * S + W].max() for k in range(nB)]); cand = []
    for k in np.argsort(-wmax, kind="stable"):
        if all(abs(int(k) - c) >= 4 for c in cand): cand.append(int(k))
        if len(cand) == K: break
    return sorted(cand)

def memory_positions(nB, cand):
    rng = np.random.default_rng(SEED)
    near = {j for c in cand for j in range(c - 3, c + 4)}
    pool = [j for j in range(nB) if j not in near]
    if len(pool) < M: raise RuntimeError("memory pool too small")
    return sorted(rng.choice(pool, M, replace=False).tolist())

def hybrid(sA, cand, vals, mode):
    """vals: [K, 28] fine values for the candidate spans (disjoint). moment-match over all refined points (P0/P1 rule)."""
    h = sA.copy(); m = np.zeros(len(sA), bool); v = np.full(len(sA), np.nan)
    for c, vv in zip(cand, vals): v[c * S: c * S + W] = vv; m[c * S: c * S + W] = True
    sd = v[m].std()
    mv = (v[m] - v[m].mean()) / sd * sA[m].std() + sA[m].mean() if sd > 0 else sA[m]
    h[m] = mv if mode == "replace" else np.maximum(sA[m], mv)
    return h

def event_auc(s, iv, lab):
    import pandas as pd
    out = []
    for a, b in iv:
        l = b - a + 1; em = s[a:b + 1].max()
        rm = pd.Series(s).rolling(l).max().to_numpy(); bad = pd.Series(lab.astype(float)).rolling(l).max().to_numpy()
        ok = (~np.isnan(rm)) & (bad == 0)
        out.append(float(((rm[ok] < em).sum() + 0.5 * (rm[ok] == em).sum()) / ok.sum()) if ok.sum() else np.nan)
    return out

def series_inputs(RUN, d, f, eu, prep):
    import pandas as pd
    PRCO = RUN / "VLM4TS"; data = PRCO / "data" / "raw"
    df = pd.read_csv(data / f"{f}.csv"); ts = df["timestamp"].tolist(); T = len(ts)
    x = prep(df["value"].tolist())
    an = pd.read_csv(data / "anomalies.csv"); an = dict(zip(an["signal"], an["events"].apply(ast.literal_eval)))
    iv = [(int(np.searchsorted(ts, s_, side="left")), int(np.searchsorted(ts, e_, side="right") - 1)) for s_, e_ in an[f]]
    lab = np.zeros(T, bool)
    for a, b in iv: lab[a:b + 1] = True
    nA, nB = (T - 240) // 60 + 1, (T - W) // S + 1
    sA = eu.align_anomaly_vector(np.load(PRCO / "results" / d / f / f"{f}_agg.npy"), T, 240, 60, nA)
    broot = RUN / ("g1_pilot" if d == "YAHOOA3" else "g1_nab") / "VLM4TS_B" / "results" / d / f
    return dict(T=T, x=x, iv=iv, lab=lab, sA=sA, nB=nB, img_path=broot / f"{f}_line_img.npy")

def build_views(si, cand, mem, check_parity=True):
    up = np.load(si["img_path"], mmap_mode="r")
    if up.shape[0] != si["nB"]: raise RuntimeError(f"upstream windows {up.shape[0]} != nB {si['nB']}")
    idx = cand + mem; pl, fc, worst = [], [], 0.0
    for k in idx:
        a, _ = plain_view(si["x"], k); pl.append(a)
        if check_parity: worst = max(worst, float(np.abs(a - up[k]).max()))
        b, _ = fc_view(si["x"], si["T"], k); fc.append(b)
    return np.stack(pl).astype(np.float32), np.stack(fc).astype(np.float32), worst

def geometry_checks(T):
    R = {}
    idx, xp = fc_geometry(T, 50)
    R["monotone_x"] = bool(np.all(np.diff(xp) > 0)); R["range"] = [float(xp.min()), float(xp.max())]
    foc = (idx >= 50 * S) & (idx < 50 * S + W); R["focus_px"] = [float(xp[foc].min()), float(xp[foc].max())]
    R["points_visible"] = int(len(idx))
    i0, x0 = fc_geometry(T, 0); R["edge_k0_min_x"] = float(x0.min())
    R["cols_fc_range"] = [float(cols_fc().min()), float(cols_fc().max())]
    R["pass"] = bool(R["monotone_x"] and abs(R["focus_px"][0] - 60) < 1e-9 and abs(R["focus_px"][1] - 180) < 1e-9 and R["edge_k0_min_x"] >= 60)
    return R

def setup(RUN):
    if hashlib.sha256(P0_FILE.read_bytes()).hexdigest() != P0_SHA: raise RuntimeError("P0 harness sha mismatch")
    p0 = load(P0_FILE, "p0")
    torch, mu, cv, eu, src = p0.setup_upstream(RUN / "VLM4TS")
    prep = load(src / "preprocessing" / "preprocess.py", "uprep").preprocess_time_series
    return p0, torch, mu, cv, eu, prep

# ---------------- modes ----------------
def prepare(RUN, OUT):
    RUN, OUT = pathlib.Path(RUN).resolve(), pathlib.Path(OUT).resolve(); OUT.mkdir(parents=True, exist_ok=True)
    p0, torch, mu, cv, eu, prep = setup(RUN)
    rows, ok = [], True
    for d, f in SERIES:
        si = series_inputs(RUN, d, f, eu, prep); cand = candidates(si["sA"], si["nB"]); mem = memory_positions(si["nB"], cand)
        _, _, worst = build_views(si, cand, mem)
        g = geometry_checks(si["T"])
        rows.append({"dataset": d, "series": f, "T": si["T"], "nB": si["nB"], "plain_parity_max_abs": worst, "geometry_pass": g["pass"],
                     "fc_points_visible": g["points_visible"]})
        ok &= (worst == 0.0) and g["pass"]
        if (d, f) == EXAMPLE:
            (OUT / "example_plain.png").write_bytes(plain_view(si["x"], cand[0])[1]); (OUT / "example_fc.png").write_bytes(fc_view(si["x"], si["T"], cand[0])[1])
            json.dump({"series": f, "candidate_window": cand[0], "geometry": g}, open(OUT / "example_meta.json", "w"), indent=1)
    R = {"series": rows, "all_pass": bool(ok), "encodes": 0}
    (OUT / "fc_prepare.json").write_text(json.dumps(R, indent=1)); print(json.dumps({"all_pass": R["all_pass"], "max_parity": max(r["plain_parity_max_abs"] for r in rows)}))
    if not ok: sys.exit(3)

def run(RUN, OUT):
    import pandas as pd
    from sklearn.metrics import average_precision_score
    t0 = time.time(); mock = os.environ.get("FC_MOCK") == "1"
    RUN, OUT = pathlib.Path(RUN).resolve(), pathlib.Path(OUT).resolve()
    if OUT.exists() and any(OUT.iterdir()): print("output dir not empty"); sys.exit(3)
    OUT.mkdir(parents=True, exist_ok=True)
    V = {"encoder": "MockCLIP (SMOKE ONLY - never evidence)" if mock else "CLIP_AD ViT-B-16-plus-240 laion400m_e31 (real)",
         "encodes": 0, "fallback": "none", "series_checks": []}
    rows, evs, wins = [], [], []
    def stop(reason):
        V["verdict"] = "FC_TECH_BLOCKED"; V["stop_reason"] = reason; V["wall_s"] = round(time.time() - t0, 1)
        pd.DataFrame(rows).to_csv(OUT / "fc_series_arm.csv", index=False); (OUT / "fc_verdict.json").write_text(json.dumps(V, indent=1))
        print(json.dumps(V, indent=1)); sys.exit(3)
    try:
        p0, torch, mu, cv, eu, prep = setup(RUN)
    except Exception as e:
        stop(f"setup: {e}")
    sys.path.insert(0, str(RUN / "orion_eval")); from orion.evaluation import contextual as oc
    if mock: model = p0.MockCLIP()
    else:
        from open_clip import pretrained as op
        ck = op.download_pretrained(op.get_pretrained_cfg("ViT-B-16-plus-240", "laion400m_e31"))
        h = hashlib.sha256(open(ck, "rb").read()).hexdigest(); V["checkpoint_sha256"] = h
        if h != p0.CKPT_SHA: stop(f"checkpoint sha {h}")
        if not torch.cuda.is_available(): stop("CUDA not available")
        model = cv.CLIP_AD(model_name="ViT-B-16-plus-240", device=torch.device("cuda")); model.eval()
    cp, cf = cols_plain(), cols_fc()
    for d, f in SERIES:
        if V["encodes"] + ENC_PER_SERIES > ENC_CAP: stop("encode cap would be exceeded")
        if time.time() - t0 > WALL_CAP: stop("wall cap exceeded")
        si = series_inputs(RUN, d, f, eu, prep); cand = candidates(si["sA"], si["nB"]); mem = memory_positions(si["nB"], cand)
        pl, fc, worst = build_views(si, cand, mem)
        chk = {"series": f, "plain_parity_max_abs": worst}
        if worst != 0.0: V["series_checks"].append(chk); stop(f"plain render parity failed for {f}: {worst}")
        ci, mi = list(range(K)), list(range(K, K + M)); vals = {}
        for name, imgs, cols in (("PL", pl, cp), ("FC", fc, cf)):
            cache, lm, mm = p0.encode_all(model, imgs, torch); V["encodes"] += len(imgs)
            maps = p0.score_windows(cache, lm, mm, mi, ci, torch, mu, cls=f); vec = p0.window_vectors(maps, mu)
            if not np.isfinite(vec).all(): stop(f"non-finite scores {name} {f}")
            vals[name] = np.array([np.interp(cols, np.arange(240), v) for v in vec])
        chk.update({"encodes_cum": V["encodes"], "pass": True}); V["series_checks"].append(chk)
        arms = {"C": si["sA"]}
        for name in ("PL", "FC"):
            arms[name] = hybrid(si["sA"], cand, vals[name], "replace"); arms[name + "_MAX"] = hybrid(si["sA"], cand, vals[name], "max")
        T, iv, lab = si["T"], si["iv"], si["lab"]
        for arm, sc in arms.items():
            r = {"dataset": d, "series": f, "arm": arm, "T": T, "events": len(iv), "M1": average_precision_score(lab, sc),
                 "M2": average_precision_score(lab, eu.compute_detection_intervals(sc, ALPHAS[0], smoothing=True)[2])}
            for a in ALPHAS:
                det = eu.compute_detection_intervals(sc, a, smoothing=True)[0]
                _, ofp, ofn, otp = oc.contextual_confusion_matrix(iv, [tuple(z) for z in det], start=0, end=T - 1, weighted=False)
                r[f"otp_{a}"], r[f"ofp_{a}"], r[f"ofn_{a}"] = int(otp), int(ofp), int(ofn)
            rows.append(r)
            for i, e in enumerate(event_auc(sc, iv, lab)): evs.append({"dataset": d, "series": f, "arm": arm, "event": i, "event_auc": e})
        for j, c in enumerate(cand):                       # window-level diagnostic: refined values vs coarse on event points
            sp = np.arange(c * S, c * S + W); ev = lab[sp]
            if not ev.any(): continue
            for name in ("PL", "FC"):
                wins.append({"dataset": d, "series": f, "cand": c, "view": name, "position": "inside" if ev.all() else "boundary",
                             "delta_on_event_pts": float((arms[name][sp] - si["sA"][sp])[ev].mean())})
    R, E, Wd = pd.DataFrame(rows), pd.DataFrame(evs), pd.DataFrame(wins)
    R.round(6).to_csv(OUT / "fc_series_arm.csv", index=False); E.round(6).to_csv(OUT / "fc_event_auc.csv", index=False); Wd.round(6).to_csv(OUT / "fc_windows.csv", index=False)
    pd.DataFrame(V["series_checks"]).to_csv(OUT / "fc_render_parity.csv", index=False)
    # ---- pre-registered decision (G2_FC_PILOT_PROTOCOL.md section 4) ----
    A3E = E[E.dataset == "YAHOOA3"]; NE = E[E.dataset != "YAHOOA3"]; NR = R[R.dataset != "YAHOOA3"]; AR = R[R.dataset == "YAHOOA3"]
    top1 = {a: float((A3E[A3E.arm == a].event_auc >= 0.99).mean()) for a in arms}
    nab_m1 = {a: float(NR[NR.arm == a].M1.mean()) for a in arms}; nab_ev = {a: float(NE[NE.arm == a].event_auc.mean()) for a in arms}
    S_ = {"A3_top1_share_k0": top1, "A3_M1": {a: float(AR[AR.arm == a].M1.mean()) for a in arms},
          "A3_M2": {a: float(AR[AR.arm == a].M2.mean()) for a in arms}, "NAB_M1": nab_m1,
          "NAB_M2": {a: float(NR[NR.arm == a].M2.mean()) for a in arms}, "NAB_event_auc": nab_ev,
          "per_dataset": {dd: {a: {"M1": float(R[(R.dataset == dd) & (R.arm == a)].M1.mean()), "M2": float(R[(R.dataset == dd) & (R.arm == a)].M2.mean()),
                                   "event_auc": float(E[(E.dataset == dd) & (E.arm == a)].event_auc.mean())} for a in arms} for dd in ["YAHOOA3", *NAB]}}
    pl_gain = top1["PL"] - top1["C"]
    crit = {"A_localization": bool(pl_gain > 0 and top1["FC"] - top1["C"] >= 0.5 * pl_gain),
            "N1_nab_noninferior": bool(nab_m1["FC"] - nab_m1["C"] >= -0.02 and nab_ev["FC"] - nab_ev["C"] >= -0.02),
            "N2_context_helps": bool(nab_m1["FC"] > nab_m1["PL"])}
    V.update({"summary": S_, "criteria": crit, "wall_s": round(time.time() - t0, 1)})
    V["verdict"] = "FC_PILOT_PASS" if all(crit.values()) else "FC_PILOT_STOP"
    if mock: V["verdict"] = "MOCK_SMOKE_ONLY:" + V["verdict"]
    (OUT / "fc_verdict.json").write_text(json.dumps(V, indent=1)); print(json.dumps({"verdict": V["verdict"], "criteria": crit, "encodes": V["encodes"]}))

if __name__ == "__main__":
    {"prepare": prepare, "run": run}[sys.argv[1]](sys.argv[2], sys.argv[3])
