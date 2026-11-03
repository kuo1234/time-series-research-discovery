"""Run from a directory containing v/ (ZLHe0/VLM4TS checkout @ 0be0fc5) and ectx/mm_gen_ref.py
(= research/vlm4ts_o1_temporal_scale/mm/mm1/mm_gen.py @ main 04b9d86). Design-time check for E-CTX v1 section 2.2.
E-CTX model-free geometry check (CPU, synthetic, no model, no labels). Uses upstream VLM4TS 0be0fc5 draw_image
unchanged; torch/torchvision are stubbed with an exact ToTensor equivalent (uint8 RGB -> float32/255, CHW)."""
import sys, types, json, numpy as np, matplotlib; matplotlib.use("Agg")
from scipy.signal import detrend
tv = types.ModuleType("torchvision"); tr = types.ModuleType("torchvision.transforms")
class ToTensor:
    def __call__(self, im):
        a = np.asarray(im, dtype=np.uint8).astype(np.float32) / 255.0
        o = types.SimpleNamespace(); arr = np.transpose(a, (2, 0, 1)).copy()
        o.shape = arr.shape; o.cpu = lambda: types.SimpleNamespace(numpy=lambda: arr); return o
tr.ToTensor = ToTensor; tv.transforms = tr
_t = types.ModuleType("torch"); _t.Tensor = type("Tensor", (), {})
sys.modules.update({"torch": _t, "torchvision": tv, "torchvision.transforms": tr})
sys.path.insert(0, "v/src"); from preprocessing.draw_image import draw_image
sys.path.insert(0, "ectx"); import mm_gen_ref as G
W, S, PS = 240, 60, 16; BASE = 20261103
def render(y01): return draw_image("x", ".", y01, np.arange(W), plot_params=('-', 1, '*', 2, 'black', (0, 1)))[0]
res = {"footprint_cols": {}, "nonadjacent": {}, "empty": {}, "fg_patches_per_window": [], "clip_frac": 0.0,
       "determinism_maxdiff": 0.0}
rows = []
for bi, bg in enumerate(G.BGS[:7]):
    for s in range(2):
        g = np.random.default_rng([BASE, bi, s]); x, seas, P = G.background(bg, g)
        tvec = np.arange(len(x)); co = np.polyfit(tvec, x, 1)          # clean linear trend (== scipy detrend 'linear')
        assert np.allclose(x - np.polyval(co, tvec), detrend(x), atol=1e-9)
        xd = x - np.polyval(co, tvec); sd = xd.std(); lo, hi = xd.min() - 3.5 * sd, xd.max() + 4.5 * sd
        f = lambda v: (v - np.polyval(co, tvec) - lo) / (hi - lo)
        ar = x if seas is None else (x - seas) / 0.3; phi = 0.97 if seas is None else 0.8; amp = 1.0 if seas is None else 0.3
        for wi in (6,):
            a0 = wi * S; clean = render(f(x)[a0:a0 + W])
            res["determinism_maxdiff"] = max(res["determinism_maxdiff"], float(np.abs(render(f(x)[a0:a0 + W]) - clean).max()))
            blk = clean.reshape(3, 15, PS, 15, PS); fg = (blk < 1.0).any(axis=(0, 2, 4)); res["fg_patches_per_window"].append(int(fg.sum()))
            for k in range(15):
                c = a0 + 8 + 16 * k; a, b = c - 4, c + 3
                for typ in ("SPIKE", "LEVEL", "NOISE", "PHASE", "BENIGN"):
                    y = x.copy(); ge = np.random.default_rng([BASE, bi, s, wi, k, len(typ)])
                    if typ == "SPIKE": y[c] += 4 * sd
                    elif typ == "LEVEL": y[a:b + 1] += 2 * sd
                    elif typ == "NOISE": y[a:b + 1] += np.clip(ge.normal(0, 1.5 * sd, 8), -3 * sd, 3 * sd)
                    elif typ == "PHASE": y[a:b + 1] = (x[a:b + 1] - 2 * seas[a:b + 1]) if seas is not None else 2 * x[a:b + 1].mean() - x[a:b + 1]
                    else:
                        z = ar.copy(); prev = ar[a - 1]; e = ge.standard_normal(8) * np.sqrt(1 - phi ** 2)
                        for i, t in enumerate(range(a, b + 1)): prev = phi * prev + e[i]; z[t] = prev
                        gap = z[b] - ar[b]; z[a:b + 1] -= np.linspace(0, gap, 8) * np.linspace(0, 1, 8)  # soft rejoin
                        y = x + amp * (z - ar)
                    yy = f(y); res["clip_frac"] = max(res["clip_frac"], float(((yy < 0) | (yy > 1)).mean()))
                    img = render(yy[a0:a0 + W]); d = np.abs(img - clean).reshape(3, 15, PS, 15, PS).max(axis=(0, 2, 4)) > 0
                    cols = sorted(set(np.nonzero(d)[1].tolist()))
                    rows.append({"bg": bg, "s": s, "k": k, "typ": typ, "cols": cols, "ncols": len(cols),
                                 "rel": [cc - k for cc in cols], "changed_patches": int(d.sum())})
import collections
for typ in ("SPIKE", "LEVEL", "NOISE", "PHASE", "BENIGN"):
    R = [r for r in rows if r["typ"] == typ]
    res["footprint_cols"][typ] = dict(collections.Counter(r["ncols"] for r in R))
    res["nonadjacent"][typ] = sum(any(abs(v) > 1 for v in r["rel"]) for r in R)
    res["empty"][typ] = sum(r["ncols"] == 0 for r in R)
    res.setdefault("rel_offsets", {})[typ] = dict(collections.Counter(v for r in R for v in r["rel"]))
    res.setdefault("changed_patches_median", {})[typ] = float(np.median([r["changed_patches"] for r in R]))
res["n_cf"] = len(rows); res["fg_patches_median"] = float(np.median(res["fg_patches_per_window"])); res["fg_patches_minmax"] = [min(res["fg_patches_per_window"]), max(res["fg_patches_per_window"])]
del res["fg_patches_per_window"]
json.dump(res, open("ectx/geom_check_result.json", "w"), indent=1); print(json.dumps(res, indent=0)[:2500])
