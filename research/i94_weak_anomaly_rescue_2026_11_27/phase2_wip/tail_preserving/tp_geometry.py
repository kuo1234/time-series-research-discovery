"""tp_geometry.py -- encode-free pixel-budget analysis of tail-preserving maps (track tail_preserve).  Usage: python tp_geometry.py out.csv [n_render_bases]
For every (base, weak, strong, pos, normaliser) with the mapping FITTED ON THE COEXISTING SERIES:
  weak_px          max |clip z(WS) - clip z(S)| on the weak span x240 : pixels the weak event adds (S = same series without weak, same fit)
  weak_px_render   same measured on the rasterised 240x240 window image (count of pixels with |dI|>64), best-covering view
  strong_excess_px height by which the strong event sticks out of the normal band (z-range of event-free points) in px; <=0 -> not distinguishable
  strong_sat_frac  fraction of strong-span points at/over a canvas edge (clipped: shape destroyed)
  strong_px        max |clip z(WS) - clip z(W)| on the strong span x240 (strong displacement vs the series without it, same fit)
  normal_band_px   (q97.5-q2.5) of z over points >=240 from every event, x240  (how much canvas the normal regime occupies)
  drift_px         mean |clip z(WS) - clip z(N0 own fit)| over points >=240 from every event, x240 (coordinate drift of the normal regime caused by the events)
  band_shrink      normal_band_px(with events) / normal_band_px(N0 own fit)   (resolution loss of normal regime; 1 = none)

import sys, time
import numpy as np
import multiprocessing as mp
sys.path.insert(0, ".")
import i94_fixture as fx, i94_pipeline as pl, tp_norms as tn

WEAK = ["SPIKE4_a0.4", "BUMP16_a0.5", "SHIFT32_a0.4", "VAR64_a0.06"]
STRONG = ["SPIKE4_a5", "BUMP64_a3", "SHIFT128_a3", "BUMP64_a0.8", "SPIKE4_a0.8", "SHIFT128_a8", "SHIFT128_a1"]
POS = ["FAR", "SAME"]
NORMS = ["OWN", "D1_SAFE", "ASINH_a0.25", "ASINH_a0.5", "ASINH_a1", "ASINH_a2", "PWL_b1_r0.125", "PWL_b2_r0.125", "PWL_b2_r0.25",
         "CLIPMAD_k3", "CLIPMAD_k6", "ASINHFIX_a0.5_U20"]


def best_view(span):
    c = (span[0] + span[1]) / 2
    cand = fx.views_full(span) or fx.views_any(span)
    return min(cand, key=lambda k: abs(fx.STARTS[k] + 120 - c))


def px_changed(za, zb, span):
    k = best_view(span); s = fx.STARTS[k]
    ia, ib = pl.draw(np.clip(za[s:s + 240], -1, 2), s), pl.draw(np.clip(zb[s:s + 240], -1, 2), s)
    return int((np.abs(ia.astype(int) - ib.astype(int)) > 64).sum())


def far_mask(T, spans, d=240):
    m = np.ones(T, bool)
    for a, b in spans:
        m[max(0, a - d):b + d] = False
    return m


def one_base(args):
    base, nr = args
    rows = []
    N0 = base.x0
    for nn in NORMS:
        nz0 = tn.make(nn)
        z0 = np.clip(nz0(N0), 0, 1)
        q0 = np.quantile(z0, [0.025, 0.975]); band0 = (q0[1] - q0[0]) * 240
        for w in WEAK:
            W = fx.build(base, "W", weak=w); sw = [(e["start"], e["end"]) for e in W["labels"]["events"]][0]
            for sname in STRONG:
                for pos in POS:
                    B = fx.build(base, "WS", weak=w, strong=sname, pos=pos)
                    S = fx.build(base, "S", strong=sname, pos=pos)
                    ss = [(e["start"], e["end"]) for e in B["labels"]["events"] if e["cls"] == "strong"][0]
                    nz = tn.make(nn); p = nz.fit(B["x"])
                    z = nz.apply(B["x"], p); z_s = nz.apply(S["x"], p); z_w = nz.apply(W["x"], p)
                    cz, cs, cw = np.clip(z, 0, 1), np.clip(z_s, 0, 1), np.clip(z_w, 0, 1)
                    fm = far_mask(len(z), [sw, ss])
                    qb = np.quantile(cz[fm], [0.025, 0.975]); band = (qb[1] - qb[0]) * 240
                    med = float(np.median(cz[fm]))
                    exc = float(max(np.abs(cz[ss[0]:ss[1]] - med).max() * 240 - band / 2, -240))
                    zs = z[ss[0]:ss[1]]
                    r = dict(base=base.name, gen=base.gen, ph=base.ph, weak=w, strong=sname, pos=pos, norm=nn,
                             kappa=fx.range_b(B["x"]) / base.rb,
                             weak_px=float(np.abs(cz - cs)[sw[0]:sw[1]].max() * 240),
                             strong_px=float(np.abs(cz - cw)[ss[0]:ss[1]].max() * 240),
                             strong_excess_px=exc, strong_sat_frac=float(((zs <= 0) | (zs >= 1)).mean()),
                             normal_band_px=float(band), band_shrink=float(band / band0),
                             drift_px=float(np.abs(cz - z0)[fm].mean() * 240), param_mode=p["mode"] if "mode" in p else "")
                    if base.idx < nr:
                        r["weak_px_render"] = px_changed(z, z_s, sw)
                        r["strong_px_render"] = px_changed(z, z_w, ss)
                    rows.append(r)
    return rows


if __name__ == "__main__":
    import pandas as pd
    nr = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    Bs = fx.bases("DEV")
    t0 = time.time()
    with mp.get_context("spawn").Pool(12) as pool:
        res = pool.map(one_base, [(b, nr) for b in Bs], chunksize=1)
    df = pd.DataFrame([r for rr in res for r in rr]); df.to_csv(sys.argv[1], index=False)
    print(df.shape, round(time.time() - t0, 1))
