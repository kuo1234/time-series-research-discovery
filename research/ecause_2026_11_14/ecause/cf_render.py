"""E-CAUSE renderer (ECAUSE_PROTOCOL.md). LABEL-FREE w.r.t. scoring (labels are generated here but only written to the
series file; nothing downstream of the encoder reads them before cf_metrics). Renders the UNIQUE images of each base:
clean query units, the query units touched by each class's events, and the reference-bank units, for configs
  A  240 points at 1 px/pt (production geometry)        A2 same, windows offset by 30 points
  C  60 points at 1 px/pt drawn at their place inside the 240-point frame (rest of the canvas blank): context only shortened
  U  60 points at 1 px/pt, then magnified x4 along time (nearest neighbour): a patch spans 4 points but no pixel information is added
  AS A with four views per point sharing one sub-patch phase
  B  60 points at 4 px/pt (tile)                         D  240 points at 4 px/pt on a 240x960 canvas
Gate R0: this renderer == upstream draw_image (pixel-identical) on A- and B-type windows; R==G==B for every image; config C is\npixel-identical to the same columns of the full window when path simplification is off (default-mode differences are bounded).
Usage: python cf_render.py <RUN> <OUT> <DEV|CONFIRM|SMOKE>"""
import json, os, pathlib, sys, time
from io import BytesIO
import numpy as np
RUN, OUT = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(); SET = sys.argv[3]
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import cf_common as cc
def draw(vals, x0, xlim=None, width=240):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from PIL import Image
    plt.figure(figsize=(width / 100, 2.4), dpi=100)
    plt.plot(np.arange(x0, x0 + len(vals), dtype=float), np.asarray(vals, dtype=float), linestyle="-", linewidth=1, marker="*", markersize=0.1, color="black")
    plt.ylim((0, 1)); plt.xticks([]); plt.yticks([]); plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0); plt.margins(0, 0)
    if xlim is not None: plt.xlim(xlim)
    buf = BytesIO(); plt.savefig(buf, format="png", pad_inches=0); plt.close(); buf.seek(0)
    im = np.asarray(Image.open(buf).convert("RGB")); assert im.shape == (240, width, 3), im.shape
    assert np.array_equal(im[..., 0], im[..., 1]) and np.array_equal(im[..., 0], im[..., 2]); return im[..., 0].copy()
def unit_image(v, cfg, start, k):
    a, b = cc.span(cfg, start, k)
    if cfg == "C": return draw(v[a:b], a, xlim=(start, start + 239))
    if cfg == "U": return np.repeat(draw(v[a:b], a, width=60), 4, axis=1)          # 1 px/pt canvas, nearest-neighbour x4 in time only
    return draw(v[a:b], a, width=960 if cfg == "D" else 240)
def one(args):
    fam, seed = args; vr, vt, meta = cc.base(fam, seed); starts, signs = cc.event_starts(fam, seed)
    d = OUT / "img" / SET; d.mkdir(parents=True, exist_ok=True); arrays, index = {}, {"classes": {}, "bank": {}}
    series = {"ref": vr, "clean": vt}; labels = {}; clip = {}
    for c in cc.CLASSES: series[c], labels[c], clip[c] = cc.inject(vt, c, starts, signs)
    L = {c: int(c[3:].split("_")[0]) for c in cc.CLASSES}
    for cfg in cc.CONFIGS:
        qu = cc.query_units(cfg); imgs = [unit_image(vt, cfg, s, k) for s, k in qu]; cmap = {"clean": list(range(len(qu)))}
        for c in cc.CLASSES:
            row = []
            for ui, (s, k) in enumerate(qu):
                a, b = cc.span(cfg, s, k)
                if any(a < e + L[c] and e < b for e in starts): row.append(len(imgs)); imgs.append(unit_image(series[c], cfg, s, k))
                else: row.append(ui)
            cmap[c] = row
        arrays[f"q_{cfg}"] = np.stack(imgs); index["classes"][cfg] = cmap
        if cfg not in ("A2", "AS"):
            arrays[f"b_{cfg}"] = np.stack([unit_image(vr, cfg, s, k) for s, k in cc.bank_units(cfg)])
        if cfg == "B": arrays["bd_B"] = np.stack([unit_image(vr, cfg, s, k) for s, k in cc.bank_units(cfg, dense=True)])
    np.savez(d / f"{fam}_{seed}.npz", **arrays)
    np.savez(d / f"{fam}_{seed}_series.npz", **{f"v_{k}": v for k, v in series.items()}, **{f"y_{k}": v for k, v in labels.items()}, starts=np.asarray(starts), signs=np.asarray(signs))
    (d / f"{fam}_{seed}_index.json").write_text(json.dumps({"index": index, "meta": meta, "clipped": clip, "n_images": {k: int(v.shape[0]) for k, v in arrays.items()}}))
    return fam, seed, {k: int(v.shape[0]) for k, v in arrays.items()}, meta["clean_test_clipped"], max(clip.values())
if __name__ == "__main__":
    import multiprocessing as mp
    seeds = {"DEV": cc.DEV_SEEDS, "CONFIRM": cc.CONFIRM_SEEDS, "SMOKE": (8001,)}[SET]; OUT.mkdir(parents=True, exist_ok=True)
    # gate R0 against upstream draw_image
    sys.path.insert(0, str(RUN / "VLM4TS" / "src")); import matplotlib; matplotlib.use("Agg"); from preprocessing.draw_image import draw_image
    vr, vt, _ = cc.base("MSEAS", 8001); g = {}
    for nm, (a, n) in {"A": (120, 240), "B": (300, 60)}.items():
        up, _ = draw_image("x", str(OUT / "_tmp"), vt[a:a + n], np.arange(a, a + n), None, True, False, (240, 240), 100, ("-", 1, "*", 0.1, "black", (0, 1)), "line")
        g[nm] = int(np.abs(np.rint(np.asarray(up) * 255).astype(int)[0] - draw(vt[a:a + n], a).astype(int)).max())
    # config C geometry: with matplotlib path simplification off the 60-point segment is pixel-identical to the same columns of
    # the full window; with the (upstream-default) simplification on, only sub-pixel antialiasing differences may remain.
    with matplotlib.rc_context({"path.simplify": False}):
        g["C_geometry_px_diff_simplify_off"] = max(int((draw(vt[120:360], 120)[:, 60 * k + 4:60 * k + 56] != unit_image(vt, "C", 120, k)[:, 60 * k + 4:60 * k + 56]).sum()) for k in range(4))
    dm, dx, cols = [], [], []
    for k in range(4):
        imA = draw(vt[120:360], 120).astype(int); imC = unit_image(vt, "C", 120, k).astype(int); sl = slice(60 * k + 4, 60 * k + 56); ink = imA[:, sl] < 255
        d = np.abs(imA[:, sl] - imC[:, sl]); dm.append(float(d[ink].mean())); dx.append(int(d.max())); cc_ = np.flatnonzero((imC[3:237, 2:238] < 255).any(0)) + 2; cols.append([int(cc_.min()), int(cc_.max())])
    g["C_default_mean_abs_diff_over_ink"] = max(dm); g["C_default_max_abs_diff"] = max(dx); g["C_ink_cols"] = cols
    print("RENDER_GATE", json.dumps(g), flush=True)
    if g["A"] != 0 or g["B"] != 0 or g["C_geometry_px_diff_simplify_off"] != 0 or g["C_default_mean_abs_diff_over_ink"] > 2.0 or g["C_default_max_abs_diff"] > 40 \
       or any(c[0] < 60 * k - 1 and k > 0 or c[1] > 60 * k + 62 for k, c in enumerate(cols)): print("TECH_STOP render gate"); sys.exit(7)
    t0 = time.time()
    with mp.get_context("spawn").Pool(18) as pool: res = pool.map(one, cc.base_ids(seeds), chunksize=1)
    summ = {"set": SET, "bases": len(res), "images": {k: int(sum(r[2][k] for r in res)) for k in res[0][2]}, "clean_test_clipped_max": max(r[3] for r in res),
            "event_clipped_max": max(r[4] for r in res), "gate": g, "wall_s": round(time.time() - t0, 1)}
    (OUT / f"render_{SET}.json").write_text(json.dumps(summ, indent=1)); print("CF_RENDER_DONE", json.dumps(summ))
