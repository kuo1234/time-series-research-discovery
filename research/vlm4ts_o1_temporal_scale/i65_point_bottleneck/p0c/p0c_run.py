"""Issue #65 P0-C (CPU, synthetic only, no model). See P0C_DECLARATION.md (frozen before running).
C1: renderer separability of a 1-point spike vs slope-matched normal structures (upstream draw_image).
C2: point-spread of the upstream readout operators for an ideal patch detector.
Usage: python p0c_run.py <VLM4TS_checkout> <manifest.json> <declaration.md> <out_dir> [workers]
"""
import ast, hashlib, json, os, sys, time, importlib.util, pathlib
from multiprocessing import Pool
import numpy as np

UP = pathlib.Path(sys.argv[1]).resolve(); MAN = pathlib.Path(sys.argv[2]); DEC = pathlib.Path(sys.argv[3])
OUT = pathlib.Path(sys.argv[4]); OUT.mkdir(parents=True, exist_ok=True); (OUT / "_tmp").mkdir(exist_ok=True);  # pre-create: upstream draw_image makedirs races under Pool (run-1 FileExistsError)
NW = int(sys.argv[5]) if len(sys.argv) > 5 else 8
SRC = UP / "src"; SEED = 20261107
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def load(name, rel):
    sys.path.insert(0, str(SRC)); spec = importlib.util.spec_from_file_location(name, SRC / rel)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def upstream():
    import matplotlib; matplotlib.use("Agg")
    pre_txt = (SRC / "preprocessing/preprocess.py").read_text()
    node = [n for n in ast.parse(pre_txt).body if isinstance(n, ast.FunctionDef) and n.name == "preprocess_time_series"][0]
    ns = {}; exec("import numpy as np\nfrom scipy.signal import detrend\n" + ast.get_source_segment(pre_txt, node), ns)
    di = load("draw_image_up", "preprocessing/draw_image.py")
    return ns["preprocess_time_series"], di.draw_image

PREP = DRAW = None
def render(xn, s, w):
    global PREP, DRAW
    if DRAW is None: PREP, DRAW = upstream()
    img, _ = DRAW("p0c", str(OUT / "_tmp"), xn[s:s + w], np.arange(s, s + w), None, True, False, (240, 240), 100,
                  ("-", 1, "*", 0.1, "black", (0, 1)), "line")
    return 1.0 - img.mean(0)                                         # ink [240, 240]

def gen(rng, fam, h, T=1680, n_norm=14, gap=30):
    t = np.arange(T); phi = rng.uniform(0, 2 * np.pi)
    base = np.sin(2 * np.pi * t / 24) + 0.3 * np.sin(2 * np.pi * t / 168 + phi)
    noise = lambda: rng.normal(0, 0.1, T)
    L = {"PULSE2": 2, "PULSE3": 3, "EDGE": 20}[fam]
    t0 = int(rng.integers(300, T - 300)); occ = [t0]; pos = []
    while len(pos) < n_norm:
        p = int(rng.integers(5, T - 25))
        if all(abs(p - q) >= gap for q in occ): pos.append(p); occ.append(p)
    struct = np.zeros(T)
    for p in pos: struct[p:p + L] += h
    ev = np.zeros(T); ev[t0] = h
    tw = np.zeros(T); tw[t0:t0 + L] = h
    n1, n2 = noise(), noise()
    return t0, base + struct + ev + n1, base + struct + tw + n1, base + struct + ev + n2

def region(t0, s, w):                                              # pixel cols for points t0-1..t0+3, expanded to patches
    xs = [(tt - s) / (w - 1) * 239 for tt in (t0 - 1, t0 + 3)]
    a, b = int(np.floor(xs[0])), int(np.ceil(xs[1])); a, b = max(0, a), min(239, b)
    return (a // 16) * 16, (b // 16) * 16 + 16

def c1_job(args):
    fam, h, k = args
    global PREP, DRAW
    if PREP is None: PREP, DRAW = upstream()
    rng = np.random.default_rng([SEED, ("PULSE2", "PULSE3", "EDGE").index(fam), int(h * 10), k])
    t0, xe, xt, xs_ = gen(rng, fam, h)
    out = []
    ne, nt, ns = PREP(xe), PREP(xt), PREP(xs_)
    for w in (240, 60, 28):
        st = w // 4; n = (1680 - w) // st + 1
        i = int(np.clip(round((t0 - w / 2) / st), 0, n - 1)); s = i * st
        Ie, It, Is = render(ne, s, w), render(nt, s, w), render(ns, s, w)
        a, b = region(t0, s, w)
        dN = float(np.abs(Ie - It)[:, a:b].sum()); dS = float(np.abs(Ie - Is)[:, a:b].sum())
        diffp = 0
        for pc in range(a // 16, b // 16):
            for pr in range(15):
                blk = np.abs(Ie - It)[pr * 16:(pr + 1) * 16, pc * 16:(pc + 1) * 16]
                diffp += int((blk > 1 / 255).any())
        out.append(dict(fam=fam, h=h, k=k, w=w, t0=t0, D_N=dN, D_sigma=dS, CNR=dN / max(dS, 1e-12), n_diff=diffp,
                        region_patch_cols=(b - a) // 16))
    return out

# ---------------- C2 -----------------
def c2_setup():
    import torch
    mu = load("model_utils_up", "models/model_utils.py"); ev = load("evaluation_utils_up", "evaluation/evaluation_utils.py")
    txt = (SRC / "models/model_utils.py").read_text()
    node = [n for n in ast.parse(txt).body if isinstance(n, ast.FunctionDef) and n.name == "harmonic_aggregation"][0]
    seg = ast.get_source_segment(txt, node); assert seg.count("torch.isin(idx+1, mask_patch)") == 1
    exec(compile(seg.replace("torch.isin(idx+1, mask_patch)", "torch.isin(idx, mask_patch)").replace(
        "def harmonic_aggregation", "def harmonic_fixed"), "hf", "exec"), mu.__dict__)
    ps = mu.patch_scale(image_size=(240, 240))
    Lm = ps.make_mask(kernel_size=48, patch_size=16, stride_size=16).squeeze(0)   # [9, 169]
    Mm = ps.make_mask(kernel_size=32, patch_size=16, stride_size=16).squeeze(0)   # [4, 196]
    return torch, mu, ev, Lm, Mm

def member(torch, mask):
    m = mask.T.long(); A = torch.zeros(225, m.shape[0], dtype=torch.bool)
    for r in range(m.shape[0]): A[m[r], r] = True
    return A

def harmonic_fast(torch, sim, A):
    inv = 1.0 / sim.double(); num = A.sum(1).double()
    den = torch.where(A.unsqueeze(0), inv.unsqueeze(1), torch.zeros((), dtype=torch.float64)).sum(-1)
    return (num / den).view(-1, 15, 15)

def pooled(torch, P, mask, mode):                                  # P [b,225] -> [b, R]
    idx = mask.long()                                               # [L, R]
    g = P[:, idx]                                                   # [b, L, R]
    return g.mean(1) if mode == "MEAN" else (g.max(1).values)       # OR on {b, b+a} == max

def main():
    t_start = time.time()
    man = json.load(open(MAN)); chk = {}
    for f in man["files"]:
        p = UP / f["upstream_path"]; chk[f["upstream_path"]] = p.exists() and sha(p) == f["sha256"]
    assert all(chk.values()), chk
    res = {"engineering_fix": "run-1 aborted in C1 with FileExistsError (upstream draw_image check-then-makedirs race under multiprocessing); fix = pre-create OUT/_tmp; no design change", "declaration_sha256": sha(DEC), "upstream_commit": man["commit"], "upstream_sha_ok": chk,
           "env": {}, "seed": SEED}
    import matplotlib, PIL, scipy
    res["env"] = {"python": sys.version.split()[0], "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                  "Pillow": PIL.__version__, "scipy": scipy.__version__}
    # ---- C1
    jobs = [(f, h, k) for f in ("PULSE2", "PULSE3", "EDGE") for h in (3.0, 1.0) for k in range(200)]
    with Pool(NW) as pool: rows = [r for rr in pool.map(c1_job, jobs, chunksize=8) for r in rr]
    import pandas as pd
    c1 = pd.DataFrame(rows); c1.to_csv(OUT / "c1_pairs.csv", index=False)
    def lab(cnr, nd):
        return "RENDER_COLLAPSED" if cnr <= 1.0 else ("RENDER_SEPARATES" if (cnr >= 3.0 and nd >= 1) else "RENDER_WEAK")
    g = c1.groupby(["fam", "h", "w"]).agg(n=("CNR", "size"), CNR_med=("CNR", "median"), CNR_p10=("CNR", lambda x: x.quantile(.1)),
                                          CNR_p90=("CNR", lambda x: x.quantile(.9)), frac_CNR_le1=("CNR", lambda x: (x <= 1).mean()),
                                          n_diff_med=("n_diff", "median"), D_N_med=("D_N", "median"), D_sigma_med=("D_sigma", "median")).reset_index()
    g["label"] = [lab(a, b) for a, b in zip(g.CNR_med, g.n_diff_med)]
    g.to_csv(OUT / "c1_summary.csv", index=False)
    prim = g[(g.fam == "PULSE2") & (g.h == 3.0) & (g.w == 240)].iloc[0]
    res["C1_primary"] = {"cell": "PULSE2,h=3,w=240", "CNR_med": float(prim.CNR_med), "n_diff_med": float(prim.n_diff_med), "label": prim.label}
    # ---- C2
    torch, mu, ev, Lm, Mm = c2_setup(); AL, AM = member(torch, Lm), member(torch, Mm)
    rng = np.random.default_rng(SEED + 2); g_ok = []
    for _ in range(3):                                              # harmonic_fast vs upstream-fixed gate
        sL = torch.from_numpy(rng.uniform(0.05, 0.3, (2, 169))); sM = torch.from_numpy(rng.uniform(0.05, 0.3, (2, 196)))
        g_ok.append(float((harmonic_fast(torch, sL, AL) - mu.harmonic_fixed((2, 15, 15), sL, Lm)).abs().max()))
        g_ok.append(float((harmonic_fast(torch, sM, AM) - mu.harmonic_fixed((2, 15, 15), sM, Mm)).abs().max()))
    res["C2_harmonic_gate_maxabs"] = max(g_ok)
    if max(g_ok) > 1e-9: res["C2"] = "TECH_FAIL"; json.dump(res, open(OUT / "p0c_result.json", "w"), indent=1); return
    PREP, DRAW = upstream(); import torch.nn.functional as F
    T, w, st = 1680, 240, 60; n = (T - w) // st + 1; b0, a0 = 0.1, 0.1
    ts = np.linspace(600, 1079, 96).round().astype(int)              # phases relative to the 16-pt patch grid ~uniform
    recs = []; prof = {}
    for t in ts:
        r2 = np.random.default_rng([SEED, 7, int(t)]); tt = np.arange(T)
        x = np.sin(2 * np.pi * tt / 24) + 0.3 * np.sin(2 * np.pi * tt / 168) + r2.normal(0, 0.1, T); x[t] += 3.0
        xn = PREP(x); maps = {}
        Pm = np.full((n, 225), b0)
        for i in range(n):
            s = i * st
            if not (s <= t < s + w): continue
            ink = render(xn, s, w); ink[:2, :] = 0; ink[-2:, :] = 0; ink[:, :2] = 0; ink[:, -2:] = 0
            xc = [int(round((tq - s) / (w - 1) * 239)) for tq in (t - 1, t, t + 1) if s <= tq < s + w]
            cols = sorted({c // 16 for c in xc}); rows = sorted({r // 16 for c in xc for r in np.where(ink[:, c] > 0.2)[0]})
            for pc in cols:
                for pr in rows: Pm[i, pr * 15 + pc] = b0 + a0
        P = torch.from_numpy(Pm)
        outs = {}
        p2 = P.view(-1, 15, 15)
        outs["P_ONLY"] = p2
        for mode in ("OR", "MEAN"):
            l2 = harmonic_fast(torch, pooled(torch, P, Lm, mode), AL); m2 = harmonic_fast(torch, pooled(torch, P, Mm, mode), AM)
            outs[f"FUSED_{mode}"] = torch.nan_to_num((l2 + m2 + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
            outs[f"L_ONLY_{mode}"] = l2; outs[f"M_ONLY_{mode}"] = m2
        for k, fz in outs.items():
            up = F.interpolate(fz.unsqueeze(1).float(), size=(240, 240), mode="bilinear").squeeze(1).numpy()
            vec = mu.stitch_anomaly_maps(up, 4, 0.25); al = ev.align_anomaly_vector(vec, T, w, st, n)
            base = mu.stitch_anomaly_maps(np.full_like(up, b0), 4, 0.25)
            base = ev.align_anomaly_vector(base, T, w, st, n)
            r = al - base; pk = int(np.argmax(r)); half = 0.5 * r[pk]
            lo = pk
            while lo > 0 and r[lo - 1] > half: lo -= 1
            hi = pk
            while hi < T - 1 and r[hi + 1] > half: hi += 1
            recs.append(dict(t=int(t), phase=int(t % 16), arm=k, peak=float(r[pk]), offset=pk - int(t), fwhm=hi - lo + 1,
                             n_above_half=int((r > half).sum()), support=int((r > 1e-6).sum())))
            prof.setdefault(k, []).append(r[t - 120:t + 121])
    c2 = pd.DataFrame(recs); c2.to_csv(OUT / "c2_psf.csv", index=False)
    s2 = c2.groupby("arm").agg(fwhm_med=("fwhm", "median"), fwhm_p10=("fwhm", lambda x: x.quantile(.1)), fwhm_p90=("fwhm", lambda x: x.quantile(.9)),
                               offset_med=("offset", "median"), offset_absmax=("offset", lambda x: x.abs().max()),
                               support_med=("support", "median"), peak_med=("peak", "median")).reset_index()
    s2.to_csv(OUT / "c2_summary.csv", index=False)
    np.savez_compressed(OUT / "c2_profiles.npz", **{k: np.array(v) for k, v in prof.items()})
    fo, fm, po = [float(s2.set_index("arm").loc[a, "fwhm_med"]) for a in ("FUSED_OR", "FUSED_MEAN", "P_ONLY")]
    lab2 = ("READOUT_BROADENS_BEYOND_TOLERANCE" if (fo >= 24 and fm >= 24 and po < min(fo, fm)) else
            "READOUT_WITHIN_TOLERANCE" if (fo <= 12 and fm <= 12) else "READOUT_INTERMEDIATE")
    res["C2_primary"] = {"FUSED_OR_fwhm_med": fo, "FUSED_MEAN_fwhm_med": fm, "P_ONLY_fwhm_med": po, "label": lab2,
                         "A3_vus_win_median": 24}
    res["wall_s"] = round(time.time() - t_start, 1)
    json.dump(res, open(OUT / "p0c_result.json", "w"), indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("C1_primary", "C2_primary", "C2_harmonic_gate_maxabs", "wall_s")}, default=str))

if __name__ == "__main__":
    main()
