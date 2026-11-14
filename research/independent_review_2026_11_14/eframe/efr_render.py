"""E-FRAME renderer (EFRAME_PROTOCOL.md). LABEL-FREE. Re-renders every PAPER11 w240/s60 window with the upstream
draw_image code path and two frame variants:
  NOFRAME      axes spines hidden (the only change)
  NOFRAME_PAD  axes spines hidden and y-limits (-0.03, 1.03) instead of (0, 1)
Gate R0 (every series): the unmodified code path reproduces the cached production image of window 0 (max|d| <= 1e-6).
Gate R1 (once, synthetic flat windows): with the frame removed a flat 0.5 window has ink only on the data line (rows 110-130),
  while the production path has ink from row 0 (the frame).
Usage: python efr_render.py <RUN> <OUT> <manifest.csv> [SMOKE]"""
import json, os, pathlib, sys, time
import numpy as np, pandas as pd
RUN, OUT, MANCSV = (pathlib.Path(a).resolve() for a in sys.argv[1:4]); SMOKE = len(sys.argv) > 4
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import p11_common as pc, mm_common as mc
W, S = 240, 60; PP = ('-', 1, '*', 0.1, 'black'); _D = {}
def _mod():
    if not _D:
        import matplotlib; matplotlib.use("Agg")
        sys.path.insert(0, str(RUN / "VLM4TS" / "src")); import preprocessing.draw_image as di
        _D["di"] = di; _D["xt"] = di.plt.xticks
    return _D["di"]
def draw(v, start, variant):
    di = _mod(); orig = _D["xt"]
    if variant == "PROD": di.plt.xticks = orig; ys = (0, 1)
    else:
        def patched(*a, **k):
            r = orig(*a, **k)
            for sp in di.plt.gca().spines.values(): sp.set_visible(False)
            return r
        di.plt.xticks = patched; ys = (0, 1) if variant == "NOFRAME" else (-0.03, 1.03)
    try: img, _ = di.draw_image("x", str(OUT / "_tmp"), v[start:start + W], np.arange(start, start + W), None, True, False, (240, 240), 100, PP + (ys,), 'line')
    finally: di.plt.xticks = orig
    return np.asarray(img)
def one(args):
    b, f, n = args; p = pc.paths(RUN, b, f); x = pd.read_csv(p["data"] / f"{f}.csv")["value"].to_numpy(float); v = mc.preprocess(x)
    assert pc.nwin(len(v)) == n, (b, f)
    ref = np.load(p["img"], mmap_mode="r"); g0 = float(np.max(np.abs(np.asarray(ref[0], dtype=np.float64) - draw(v, 0, "PROD"))))
    out = {}
    for var in ("NOFRAME", "NOFRAME_PAD"):
        d = OUT / "img" / var / b; d.mkdir(parents=True, exist_ok=True)
        imgs = np.stack([np.rint(draw(v, i * S, var) * 255).astype(np.uint8) for i in range(n)]); np.save(d / f"{f}.npy", imgs)
        nw = np.any(imgs < 255, axis=1); out[var] = float(nw.mean())
    return b, f, n, g0, out
if __name__ == "__main__":
    import multiprocessing as mp
    M = pd.read_csv(MANCSV); (OUT / "_tmp").mkdir(parents=True, exist_ok=True)
    if SMOKE: M = pd.concat([M[M.benchmark == b].sort_values("series").head(2) for b in ("A3", "NAB_Art", "A1")])
    probe = {}
    for var in ("PROD", "NOFRAME", "NOFRAME_PAD"):
        for nm, val in (("flat0.5", 0.5), ("flat0.0", 0.0), ("flat1.0", 1.0)):
            im = draw(np.full(W, val), 0, var); nw = np.any(np.rint(im * 255).astype(np.uint8) < 255, axis=0)
            rows = np.flatnonzero(nw.any(1)); probe[f"{var}|{nm}"] = {"n_ink_rows": int(rows.size), "ink_row_min": int(rows.min()), "ink_row_max": int(rows.max()), "ink_px": int(nw.sum())}
    print("PROBE", json.dumps(probe), flush=True)
    # R1: with the frame removed, a flat mid-level window has ink only on the data line (rows 110-130), i.e. no frame rows.
    if any(probe[f"{v}|flat0.5"]["ink_row_min"] < 110 or probe[f"{v}|flat0.5"]["ink_row_max"] > 130 for v in ("NOFRAME", "NOFRAME_PAD")) \
       or probe["PROD|flat0.5"]["ink_row_min"] != 0: print("TECH_STOP R1 frame check"); sys.exit(7)
    t0 = time.time()
    with mp.get_context("spawn").Pool(18) as pool: res = pool.map(one, [(r.benchmark, r.series, int(r.n_win)) for r in M.itertuples()], chunksize=2)
    g0 = max(r[3] for r in res); summ = {"series": len(res), "windows": int(sum(r[2] for r in res)), "R0_max": g0, "probe": probe,
            "ink_fraction_mean": {v: float(np.mean([r[4][v] for r in res])) for v in ("NOFRAME", "NOFRAME_PAD")}, "wall_s": round(time.time() - t0, 1)}
    (OUT / "render_gate.json").write_text(json.dumps(summ, indent=1)); print("EFR_RENDER_DONE", json.dumps({k: v for k, v in summ.items() if k != "probe"}))
    if g0 > 1e-6: print("TECH_STOP R0 production render parity"); sys.exit(7)
