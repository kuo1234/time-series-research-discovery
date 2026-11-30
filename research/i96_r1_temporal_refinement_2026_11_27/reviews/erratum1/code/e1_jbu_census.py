"""Erratum 1 (P0-C, JBU): trigger-rate census of the clamp / all-zero-token boundary of stageD_jbu.jbu, WITHOUT any encode.

The JBU weights depend only on the raw-canvas guides (stageD_jbu.guides(zw)), never on the CLIP tokens, so the exact float32
weights of every fine cell of every Stage D window can be reconstructed offline:
  * zw  : DEV  -> fx.bases("DEV") x fx.conditions(base, fx.WEAK_CORE, STRONG, fx.POS_CORE), windows at core.STARTS60
                  (identical to stageD_jbu.render_fx, minus pl.draw)
          real -> stageC_real.registry(), Own + windows at stageC_real.starts_of(T)  (identical to stageC_real.render, minus pl.draw)
  * arms: JBU1D_P (g1,h1,0.05), JBU2D_P (g2,h2,0.25), JBU2D_SHUF_P (g2 of zw[perm], h2 unshuffled, 0.25), perm=(i+7)%n
  * the ORIGINAL jbu() is called verbatim with one-hot tokens P[n,r,j,d]=delta_jd, so its output IS the effective weight
    matrix: out.sum(-1) = effective weight sum, out==0 everywhere = all-zero token.  The denominator is recomputed with
    the same float32 ops (and in float64 log-space for the 'true' value).
Outputs (outdir): windows_<split>_<device>.csv.gz, cells_<split>_<device>_clamped.csv.gz, and execution metadata."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import e1_jbu_fix as fix  # noqa: F401  (puts the original code dir on sys.path)
import i96_core as core
from i96_core import pl
import stageD_jbu as sd

ARMS = {"JBU1D_P": ("1", 0.05), "JBU2D_P": ("2", 0.25), "JBU2D_SHUF_P": ("2s", 0.25)}
EPS = 1e-12


def arm_guides(zw):
    g1, h1, g2, h2 = sd.guides(zw)
    perm = [(i + 7) % len(zw) for i in range(len(zw))]
    _, _, g2s, _ = sd.guides(zw[perm])
    return {"JBU1D_P": (g1, h1), "JBU2D_P": (g2, h2), "JBU2D_SHUF_P": (g2s, h2)}


def denom_f32(g, h, sigma_r, device="cpu", radius=2, sigma_s=16.0):
    """verbatim float32 ops of stageD_jbu.jbu up to the denominator -> (w [n,R,60,15], denom [n,R,60])"""
    pc = torch.as_tensor(core.tile_centres(), device=device, dtype=torch.float32)
    qj = torch.as_tensor(core.coarse_centres(), device=device, dtype=torch.float32)
    ws = torch.exp(-(pc[:, None] - qj[None, :]) ** 2 / (2 * sigma_s ** 2))
    near = (pc[:, None] - qj[None, :]).abs() <= 16 * radius + 8
    ws = ws * near
    g = torch.as_tensor(g, device=device, dtype=torch.float32)
    h = torch.as_tensor(h, device=device, dtype=torch.float32)
    if g.dim() == 2:
        g, h = g[:, None], h[:, None]
    wr = torch.exp(-(g[..., :, None] - h[..., None, :]) ** 2 / (2 * sigma_r ** 2))
    w = ws[None, None] * wr
    return w, w.sum(-1)


def logw_f64(g, h, sigma_r, radius=2, sigma_s=16.0):
    """float64 log-weights [n,R,60,15] (-inf outside radius)"""
    pc, qj = core.tile_centres(), core.coarse_centres()
    lws = -(pc[:, None] - qj[None, :]) ** 2 / (2 * sigma_s ** 2)
    lws = np.where(np.abs(pc[:, None] - qj[None, :]) <= 16 * radius + 8, lws, -np.inf)
    g, h = np.asarray(g, float), np.asarray(h, float)
    if g.ndim == 2:
        g, h = g[:, None], h[:, None]
    return lws[None, None] + (-(g[..., :, None] - h[..., None, :]) ** 2 / (2 * sigma_r ** 2))


def onehot_jbu(g, h, sigma_r, n, device="cpu"):
    """ORIGINAL sd.jbu with one-hot tokens -> effective weights [n,15,60,15]"""
    P = torch.eye(15, device=device, dtype=torch.float32)[None, None].expand(n, 15, 15, 15).contiguous()
    return sd.jbu(P, g, h, sigma_r)


def census_unit(zw, device="cpu"):
    """-> per-window records (list of dicts, one per window x arm), clamped-column records"""
    n = len(zw)
    recs, cells = [], []
    for arm, (g, h) in arm_guides(zw).items():
        sig = ARMS[arm][1]
        w32, d32 = denom_f32(g, h, sig, device)
        out = onehot_jbu(g, h, sig, n, device)                                     # [n,15,60,15]
        effsum = out.double().sum(-1)                                              # [n,15,60]
        zero = (out == 0).all(-1)
        nonfin = ~torch.isfinite(out).all(-1)
        d32 = d32.expand(n, 15, 60).double()
        lw = logw_f64(g, h, sig)
        m = lw.max(-1, keepdims=True)
        lse = (m[..., 0] + np.log(np.exp(lw - m).sum(-1)))                         # log denom (float64, exact-ish)
        lse = np.broadcast_to(lse, (n, 15, 60))
        p64 = np.exp(lw - m) / np.exp(lw - m).sum(-1, keepdims=True)               # true normalized weights
        p64 = np.broadcast_to(p64, (n, 15, 60, 15))
        clamp = (d32 < EPS).cpu().numpy()
        d32n = d32.cpu().numpy()
        w32n = w32.double().expand(n, 15, 60, 15).cpu().numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            p32 = w32n / d32n[..., None]                                           # direction of the clamped output
        derr = np.where((d32n > 0)[..., None], np.abs(p32 - p64), np.nan).max(-1)  # [n,15,60]
        # stable fix vs true weights
        pst = fix.jbu_weights_stable(g, h, sig, device=device).expand(n, 15, 60, 15).double().cpu().numpy()
        serr = np.abs(pst - p64).max(-1)
        dev_sum = (effsum - 1).abs().cpu().numpy() > 1e-6
        zero, nonfin = zero.cpu().numpy(), nonfin.cpu().numpy()
        for i in range(n):
            c = clamp[i]
            recs.append({"arm": arm, "win": i, "n_cells": 900, "n_clamp": int(c.sum()), "n_zero": int(zero[i].sum()),
                         "n_sum_ne1": int(dev_sum[i].sum()), "n_nonfinite": int(nonfin[i].sum()),
                         "n_lt_1e-24": int((d32n[i] < 1e-24).sum()), "n_denormal": int(((d32n[i] < 1.1754944e-38) & (d32n[i] > 0)).sum()),
                         "min_denom32": float(d32n[i].min()), "min_log10_denom64": float(lse[i].min() / np.log(10)),
                         "max_direrr_clamped_nonzero": float(np.nanmax(np.where(c & ~zero[i], derr[i], np.nan))) if (c & ~zero[i]).any() else np.nan,
                         "max_err_stable_vs_f64": float(serr[i].max())})
            if c.any():
                rows_c = np.nonzero(c)
                for r_, col in sorted(set(zip(*rows_c)), key=lambda t: (t[1], t[0])):
                    if ARMS[arm][0] == "1" and r_ != 0:
                        continue                                                   # 1D: identical for all 15 rows
                    cells.append({"arm": arm, "win": i, "row": int(r_) if ARMS[arm][0] != "1" else -1, "col": int(col),
                                  "denom32": float(d32n[i, r_, col]), "log10_denom64": float(lse[i, r_, col] / np.log(10)),
                                  "zero_token": bool(zero[i, r_, col]), "eff_wsum": float(effsum[i, r_, col]),
                                  "g": float(np.asarray(g)[i, col] if np.asarray(g).ndim == 2 else np.asarray(g)[i, r_, col]),
                                  "direrr": float(derr[i, r_, col])})
    return recs, cells


# ------------------------------------------------------------------------------------------------ unit generators
def dev_job(base_idx):
    fx = sd.fx
    base = fx.bases("DEV")[base_idx]
    cases = fx.conditions(base, fx.WEAK_CORE, sd.STRONG, fx.POS_CORE)
    out = []
    for cond, v in cases.items():
        z = pl.Own()(np.asarray(v["x"], float))
        zw = np.stack([z[s:s + core.WIN] for s in core.STARTS60])
        out.append((base.name, cond, zw, list(core.STARTS60)))
    return out


def real_job(job):
    import stageC_real as sc
    bench, s, d = job
    x = sc.load_values(d, s)
    z = pl.Own()(x)
    st_ = sc.starts_of(len(x))
    zw = np.stack([z[a:a + core.WIN] for a in st_])
    return bench, s, zw, st_


def _init():
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    torch.set_num_threads(1)


def main():
    ap = ArgumentParser()
    ap.add_argument("split", choices=["DEV", "REAL"])
    ap.add_argument("outdir", type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--real-summary", type=Path, default=Path.home() / "i96_r1/stageD_real/run_summary.json")
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    tag = f"{a.split}_{a.device.split(':')[0]}"
    W, C, meta = [], [], {}
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        if a.split == "DEV":
            nb = len(sd.fx.bases("DEV"))
            it = (u for us in pool.imap(dev_job, range(nb)) for u in us)
            units = (("DEV", b, c, zw, st_) for b, c, zw, st_ in it)
        else:
            import stageC_real as sc
            reg = sc.registry()
            names = [r[1] for r in reg]
            ref = sorted(json.loads(a.real_summary.read_text())["items"])
            meta = {"n_registry": len(names), "n_stageD_real": len(ref), "same_set": sorted(names) == ref,
                    "only_registry": sorted(set(names) - set(ref)), "only_stageD": sorted(set(ref) - set(names))}
            assert meta["same_set"], meta
            print(meta, flush=True)
            units = ((b, s, "", zw, st_) for b, s, zw, st_ in pool.imap(real_job, reg, chunksize=2))
        for k, (bench, unit, cond, zw, st_) in enumerate(units):
            assert np.isfinite(zw).all(), unit
            recs, cells = census_unit(zw, a.device)
            info = {"bench": bench, "unit": unit, "cond": cond, "kind_c": cond.split("|")[0] if cond else "",
                    "n_win": len(zw)}
            if cond:
                p = cond.split("|")
                info.update({"weak": p[1] if p[0] in ("W", "WS") else "", "strong": (p[2] if p[0] == "WS" else p[1]) if p[0] in ("S", "WS") else "",
                             "pos": p[-1] if p[0] in ("S", "WS") else ""})
            for r in recs:
                W.append({**info, "start": st_[r["win"]], **r})
            for c in cells:
                C.append({**info, "start": st_[c["win"]], "t0": st_[c["win"]] + 4 * c["col"], **c})
            if k % 200 == 0:
                print(k, bench, unit, cond, flush=True)
    W, C = pd.DataFrame(W), pd.DataFrame(C)
    W.to_csv(a.outdir / f"windows_{tag}.csv.gz", index=False, compression="gzip")
    C.to_csv(a.outdir / f"cells_{tag}_clamped.csv.gz", index=False, compression="gzip")
    (a.outdir / f"meta_{tag}.json").write_text(json.dumps({**meta, "device": a.device, "torch": torch.__version__,
                                                            "n_window_rows": len(W), "n_clamped_cells": len(C)}, indent=2))
    print(W.groupby(["bench", "arm"])[["n_cells", "n_clamp", "n_zero", "n_sum_ne1", "n_nonfinite"]].sum(), flush=True)


if __name__ == "__main__":
    main()
