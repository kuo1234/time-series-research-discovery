"""i94_geometry.py -- encode-free numeric geometry of the fixture designs (pixel heights of weak events on the 240 px canvas, strong-event
cropping, compression kappa) under pluggable normalisers.  Used to PICK designs (fixture_design.md); never calls CLIP.
Usage: python i94_geometry.py <out.csv> [n_render_bases]"""
import sys, itertools, time
import numpy as np
import multiprocessing as mp
sys.path.insert(0, ".")
import i94_fixture as fx, i94_pipeline as pl

WEAK_GRID = ["SPIKE4_a0.15", "SPIKE4_a0.25", "SPIKE4_a0.4", "BUMP16_a0.2", "BUMP16_a0.3", "BUMP16_a0.5", "BUMP32_a0.2", "BUMP32_a0.3",
             "BUMP32_a0.5", "SHIFT32_a0.15", "SHIFT32_a0.25", "SHIFT32_a0.4", "VAR64_a0.03", "VAR64_a0.06", "VAR64_a0.1"]
STRONG_GRID = [f"{k}_a{a}" for k, As in (("SPIKE4", (0.5, 0.8, 2, 5, 12)), ("BUMP64", (0.8, 1, 3, 8)), ("BUMP128", (1, 3, 8)),
                                          ("SHIFT64", (1, 3, 8)), ("SHIFT128", (1, 3, 8))) for a in As]
NORMS = ("OWN", "D1_SAFE", "FULLFIX")


def mk_norm(name, ref):
    return {"OWN": pl.Own, "D1_SAFE": pl.D1Safe}[name]() if name != "FULLFIX" else pl.FullFix(ref)


def best_view(span):
    c = (span[0] + span[1]) / 2
    cand = fx.views_full(span) or fx.views_any(span)
    return min(cand, key=lambda k: abs(fx.STARTS[k] + 120 - c))


def px_changed(z_a, z_b, span, render):
    k = best_view(span)
    s = fx.STARTS[k]
    ia, ib = render(np.clip(z_a[s:s + 240], -1, 2), s), render(np.clip(z_b[s:s + 240], -1, 2), s)
    return int((np.abs(ia.astype(int) - ib.astype(int)) > 64).sum())


def one_base(args):
    base, do_render = args
    rows = []
    for w in WEAK_GRID:
        W = fx.build(base, "W", weak=w)
        sw = W["labels"]["events"][0]; wspan = (sw["start"], sw["end"])
        for sname in [None] + STRONG_GRID:
            if sname is None:
                X, wo_strong = W["x"], None
                sspan = None
            else:
                B = fx.build(base, "WS", weak=w, strong=sname, pos="FAR")
                X = B["x"]
                ss = [e for e in B["labels"]["events"] if e["cls"] == "strong"][0]; sspan = (ss["start"], ss["end"])
                wo_strong = W["x"]
            # series without the weak event (strong kept): same strong placement
            X_nw = fx.build(base, "S", strong=sname, pos="FAR")["x"] if sname else base.x0
            for nn in NORMS:
                nz = mk_norm(nn, W["x"])
                p = nz.fit(X)
                z = nz.apply(X, p); z_nw = nz.apply(X_nw, p)
                cz, cnw = np.clip(z, 0, 1), np.clip(z_nw, 0, 1)
                dev = np.abs(cz - cnw)[wspan[0]:wspan[1]] * 240
                r = {"base": base.name, "gen": base.gen, "weak": w, "strong": sname or "NONE", "norm": nn,
                     "kappa": fx.range_b(X) / base.rb, "weak_px": float(dev.max()), "weak_vis_frac": float((dev >= 1).mean()),
                     "weak_clipped_frac": float(((z[wspan[0]:wspan[1]] < 0) | (z[wspan[0]:wspan[1]] > 1)).mean())}
                if sspan:
                    z_ns = nz.apply(wo_strong, p)             # series without strong, same mapping
                    outside = (z[sspan[0]:sspan[1]] < 0) | (z[sspan[0]:sspan[1]] > 1)
                    ds = np.abs(np.clip(z, 0, 1) - np.clip(z_ns, 0, 1))[sspan[0]:sspan[1]] * 240
                    r.update({"strong_crop_frac": float(outside.mean()), "strong_px": float(ds.max()), "strong_vis_frac": float((ds >= 1).mean())})
                if do_render:
                    r["weak_px_changed"] = px_changed(z, z_nw, wspan, pl.draw)
                    if sspan:
                        r["strong_px_changed"] = px_changed(z, z_ns, sspan, pl.draw)
                rows.append(r)
    return rows


if __name__ == "__main__":
    out = sys.argv[1]
    nr = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    import pandas as pd
    B = fx.bases("DEV")
    jobs = [(b, i < nr) for i, b in enumerate(B)]            # render-based px on the first nr bases (interleaved generators)
    t0 = time.time()
    with mp.get_context("spawn").Pool(12) as pool:
        res = pool.map(one_base, jobs, chunksize=1)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(out, index=False)
    print(df.shape, round(time.time() - t0, 1))
