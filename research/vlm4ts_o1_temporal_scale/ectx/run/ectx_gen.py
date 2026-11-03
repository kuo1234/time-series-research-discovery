"""E-CTX-0 v1 image generator + structural gates (CPU; synthetic only; no model; no labels).
Design: research/vlm4ts_o1_temporal_scale/ectx/E_CTX_PREREG.md (v1, 48be20b) sections 2.1, 2.2, 2.5, 2.7.
- 7 backgrounds x 4 seeds = 28 source series (mm_gen.py backgrounds, rng key [20261103, bg_index, seed]).
- Frozen clean-derived transform per series: linear trend (a, b) from the clean series, lo = min - 3.5 SD,
  hi = max + 4.5 SD of the clean detrended series; y = (x' - (a + b t) - lo) / (hi - lo); upstream draw_image
  (VLM4TS 0be0fc5, imported unchanged from RUN/VLM4TS/src) with y_scale = (0, 1).
- Per series: 25 clean memory windows (w240/s60), base window = 6, SHAM = base re-rendered,
  15 positions x 5 edits (SPIKE, LEVEL, NOISE, PHASE, BENIGN) = 75 counterfactuals.
Writes OUT/series/<bg>_s<seed>.npz (uint8 images, exact: uint8/255 == draw_image float output, checked) and
OUT/gen_manifest.json. Exit codes: 5 = STOP (invalid share above threshold), 6 = gate failure.
Usage: python ectx_gen.py <RUN> <OUT>"""
import sys, json, pathlib, collections, numpy as np
RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve()
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(RUN / "VLM4TS" / "src")); sys.path.insert(0, str(HERE))
from scipy.signal import detrend
from preprocessing.draw_image import draw_image
import mm_gen as G
W, S, PS, NWIN, BASEWIN = 240, 60, 16, 25, 6
BASE = 20261103; NSEED = 4; TYPES = ("SPIKE", "LEVEL", "NOISE", "PHASE", "BENIGN")

def render(y01):
    return draw_image("x", ".", y01, np.arange(W), plot_params=('-', 1, '*', 2, 'black', (0, 1)))[0].astype(np.float32)

def to_u8(img):
    u = np.rint(img * 255.0).astype(np.uint8)
    back = u.astype(np.float32) / np.float32(255.0)
    return u, float(np.abs(back - img).max())

def patch_diff(img, ref):          # [225] bool: any pixel differs inside the 16x16x3 block (row-major patch index)
    return (np.abs(img - ref).reshape(3, 15, PS, 15, PS).max(axis=(0, 2, 4)) > 0).reshape(-1)

def fg_mask(img):                  # [225] bool: block contains any non-white pixel
    return (img.reshape(3, 15, PS, 15, PS) < 1.0).any(axis=(0, 2, 4)).reshape(-1)

def edit(typ, x, seas, sd, ar, phi, amp, c, ge):
    a, b = c - 4, c + 3; y = x.copy()
    if typ == "SPIKE": y[c] += 4 * sd
    elif typ == "LEVEL": y[a:b + 1] += 2 * sd
    elif typ == "NOISE": y[a:b + 1] += np.clip(ge.normal(0, 1.5 * sd, 8), -3 * sd, 3 * sd)
    elif typ == "PHASE":
        y[a:b + 1] = (x[a:b + 1] - 2 * seas[a:b + 1]) if seas is not None else 2 * x[a:b + 1].mean() - x[a:b + 1]
    else:                          # BENIGN_RESAMPLE: same phase; AR component redrawn, quadratic-weight rejoin
        z = ar.copy(); prev = ar[a - 1]; e = ge.standard_normal(8) * np.sqrt(1 - phi ** 2)
        for i, t in enumerate(range(a, b + 1)): prev = phi * prev + e[i]; z[t] = prev
        gap = z[b] - ar[b]; z[a:b + 1] -= np.linspace(0, gap, 8) * np.linspace(0, 1, 8)
        y = x + amp * (z - ar)
    return y

def main():
    (OUT / "series").mkdir(parents=True, exist_ok=True)
    man = {"design": "E_CTX_PREREG v1 @ 48be20b", "series": [], "u8_roundtrip_maxdiff": 0.0, "sham_maxdiff": 0.0,
           "clip_frac_max": 0.0, "detrend_coef_maxdiff": 0.0}
    cells = collections.defaultdict(lambda: [0, 0]); fp = collections.defaultdict(collections.Counter)
    for bi, bg in enumerate(G.BGS):
        for s in range(NSEED):
            x, seas, P = G.background(bg, np.random.default_rng([BASE, bi, s])); tv = np.arange(len(x))
            co = np.polyfit(tv, x, 1); xd = x - np.polyval(co, tv)
            man["detrend_coef_maxdiff"] = max(man["detrend_coef_maxdiff"], float(np.abs(xd - detrend(x)).max()))
            sd = xd.std(); lo, hi = xd.min() - 3.5 * sd, xd.max() + 4.5 * sd
            f = lambda v: (v - np.polyval(co, tv) - lo) / (hi - lo)
            ar = x if seas is None else (x - seas) / 0.3; phi = 0.97 if seas is None else 0.8; amp = 1.0 if seas is None else 0.3
            y0 = f(x); mem, memf, fg = [], [], []
            for j in range(NWIN):
                im = render(y0[j * S:j * S + W]); u, dmax = to_u8(im); mem.append(u); memf.append(im); fg.append(fg_mask(im))
                man["u8_roundtrip_maxdiff"] = max(man["u8_roundtrip_maxdiff"], dmax)
            a0 = BASEWIN * S; base = memf[BASEWIN]
            sham = render(y0[a0:a0 + W]); man["sham_maxdiff"] = max(man["sham_maxdiff"], float(np.abs(sham - base).max()))
            cf, ck, ct, cval, cid, cl1, cfp = [], [], [], [], [], [], []
            for k in range(15):
                c = a0 + 8 + 16 * k
                for ti, typ in enumerate(TYPES):
                    ge = np.random.default_rng([BASE, bi, s, BASEWIN, k, len(typ)])
                    yy = f(edit(typ, x, seas, sd, ar, phi, amp, c, ge))
                    clipf = float(((yy < 0) | (yy > 1)).mean()); man["clip_frac_max"] = max(man["clip_frac_max"], clipf)
                    im = render(yy[a0:a0 + W]); u, dmax = to_u8(im)
                    man["u8_roundtrip_maxdiff"] = max(man["u8_roundtrip_maxdiff"], dmax)
                    ch = patch_diff(im, base); cols = sorted(set((np.nonzero(ch)[0] % 15).tolist()))
                    if clipf > 0: why = "CLIPPED"
                    elif not cols: why = "NULL_EDIT"
                    elif cols != [k]: why = "WIDE_FOOTPRINT"
                    else: why = "VALID"
                    cells[(bg, typ)][0] += 1; cells[(bg, typ)][1] += why != "VALID"; fp[typ][why] += 1
                    cf.append(u); ck.append(k); ct.append(ti); cval.append(why == "VALID"); cid.append(~ch)
                    cl1.append(float(np.abs(im - base).sum())); cfp.append(len(cols))
            name = f"{bg}_s{s}"
            np.savez_compressed(OUT / "series" / f"{name}.npz", mem=np.stack(mem), sham=to_u8(sham)[0], cf=np.stack(cf),
                                cf_k=np.array(ck), cf_type=np.array(ct), cf_valid=np.array(cval), cf_identical=np.stack(cid),
                                cf_l1=np.array(cl1), cf_ncols=np.array(cfp), fg=np.stack(fg), bg_index=bi, seed=s)
            man["series"].append({"name": name, "bg": bg, "seed": s, "P": P, "sd": float(sd),
                                  "fg_base": int(fg[BASEWIN].sum()), "n_valid_cf": int(sum(cval))})
            print("SERIES", name, int(sum(cval)), flush=True)
    n = sum(v[0] for v in cells.values()); bad = sum(v[1] for v in cells.values())
    man["footprint_outcomes"] = {t: dict(fp[t]) for t in TYPES}
    man["invalid_total"] = [bad, n]; man["invalid_max_cell"] = max(v[1] / v[0] for v in cells.values())
    man["fg_base_median"] = float(np.median([r["fg_base"] for r in man["series"]]))
    gates = {"G_REND_sham_bit_identical": man["sham_maxdiff"] == 0.0, "u8_exact": man["u8_roundtrip_maxdiff"] == 0.0,
             "detrend_equal": man["detrend_coef_maxdiff"] <= 1e-9}
    stop = bad / n > 0.05 or man["invalid_max_cell"] > 0.20
    man["gates"] = gates; man["stop_invalid_rule"] = stop
    (OUT / "gen_manifest.json").write_text(json.dumps(man, indent=1))
    print("GATES", gates, "INVALID", bad, n, "MAXCELL", man["invalid_max_cell"], flush=True)
    if not all(gates.values()): sys.exit(6)
    if stop: sys.exit(5)

if __name__ == "__main__":
    main()
