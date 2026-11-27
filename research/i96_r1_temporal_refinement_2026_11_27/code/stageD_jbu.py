"""Stage D: training-free raw-guided feature upsampling controls (literature C1-C3), 1 CLIP encode per window.

Fine cell (row r, fine column c, centre 4c+1.5 px) <- convex combination of the coarse tokens (r, j), |j - j_c| <= 2:
    w(c, j) = exp(-(p_c - q_j)^2 / (2 * 16^2)) * exp(-(g(r, c) - h(r, j))^2 / (2 * sigma_r^2))
JBU1D : g = mean canvas value of the 4 points of fine column c, h = mean over the 16 points of coarse column j (row-independent),
        sigma_r = 0.05 canvas units
JBU2D : g / h = fraction of those points whose canvas value falls in token row band r (where the line is), sigma_r = 0.25
JBU2D_SHUF : JBU2D with the guide taken from another window of the same series (alignment control)
SMOOTH_P   : BASE_P stitched scores smoothed by a 1-D Gaussian (sigma 4 points) -- score-level control (C2)
All kernel widths are fixed a priori (no label is used to choose them).  Since every refined token is a convex combination of
coarse tokens, this family cannot create sub-patch evidence; it tests whether re-weighting alone helps."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

import i96_core as core
from i96_core import pl
import i94_fixture as fx

STRONG = ("SPIKE4_a5", "BUMP64_a3", "SHIFT128_a3")
SHUF = [(i + 7) % 21 for i in range(21)]
ROW_LO = 1.0 - (np.arange(15) + 1) / 15.0
ROW_HI = 1.0 - np.arange(15) / 15.0


def guides(zw):
    """zw [n,240] -> (g1 [n,60], h1 [n,15], g2 [n,15,60], h2 [n,15,15])"""
    g1 = zw.reshape(-1, 60, 4).mean(-1)
    h1 = zw.reshape(-1, 15, 16).mean(-1)
    inrow = (zw[:, None, :] >= ROW_LO[None, :, None]) & (zw[:, None, :] <= ROW_HI[None, :, None])      # [n,15,240]
    g2 = inrow.reshape(len(zw), 15, 60, 4).mean(-1)
    h2 = inrow.reshape(len(zw), 15, 15, 16).mean(-1)
    return g1, h1, g2, h2


def jbu(P, g, h, sigma_r, radius=2, sigma_s=16.0):
    """P [n,15,15,D] tokens; g [n,R|1,60], h [n,R|1,15] guides -> [n,15,60,D] (convex combinations of coarse tokens)."""
    dev = P.device
    pc = torch.as_tensor(core.tile_centres(), device=dev, dtype=torch.float32)
    qj = torch.as_tensor(core.coarse_centres(), device=dev, dtype=torch.float32)
    ws = torch.exp(-(pc[:, None] - qj[None, :]) ** 2 / (2 * sigma_s ** 2))                             # [60,15]
    near = (pc[:, None] - qj[None, :]).abs() <= 16 * radius + 8
    ws = ws * near
    g = torch.as_tensor(g, device=dev, dtype=torch.float32)
    h = torch.as_tensor(h, device=dev, dtype=torch.float32)
    if g.dim() == 2:
        g, h = g[:, None], h[:, None]
    wr = torch.exp(-(g[..., :, None] - h[..., None, :]) ** 2 / (2 * sigma_r ** 2))                       # [n,R,60,15]
    w = ws[None, None] * wr
    w = w / w.sum(-1, keepdim=True).clamp_min(1e-12)
    w = w.expand(P.shape[0], 15, 60, 15)
    return torch.einsum("nrcj,nrjd->nrcd", w, P.float())


@torch.no_grad()
def score_windows(enc, zw, imgs, starts):
    P = enc.tokens(imgs)[12]
    tc = core.tile_centres()
    g1, h1, g2, h2 = guides(zw)
    out = {"BASE_P_D": core.score_grid(P, core.coarse_centres(), starts)}
    out["JBU1D_P"] = core.score_grid(jbu(P, g1, h1, 0.05), tc, starts)
    out["JBU2D_P"] = core.score_grid(jbu(P, g2, h2, 0.25), tc, starts)
    perm = [(i + 7) % len(zw) for i in range(len(zw))]
    _, _, g2s, _ = guides(zw[perm])
    out["JBU2D_SHUF_P"] = core.score_grid(jbu(P, g2s, h2, 0.25), tc, starts)
    out["SMOOTH_P"] = gaussian_filter1d(out["BASE_P_D"], 4.0, mode="nearest")
    for k, v in out.items():
        assert np.isfinite(v).all(), k
    return out


def render_fx(job):
    cond, x = job
    z = pl.Own()(np.asarray(x, float))
    zw = np.stack([z[s:s + core.WIN] for s in core.STARTS60])
    return cond, zw, np.stack([pl.draw(w, s) for w, s in zip(zw, core.STARTS60)])


def main():
    ap = ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--real", action="store_true", help="score the Stage C real series instead of the DEV fixture")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    (a.output / "scores").mkdir(parents=True, exist_ok=True)
    (a.output / "meta").mkdir(exist_ok=True)
    journal = a.output / "run_summary.json"
    files = [Path(__file__).resolve(), Path(core.__file__)] + sorted((core.HERE / "vendor_i94").glob("*.py"))
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    run = json.loads(journal.read_text()) if journal.exists() else {"code_sha256": code, "items": {}}
    if run["code_sha256"] != code:
        raise SystemExit("code changed")
    enc = core.Encoder(a.weights, device="cuda", bs=64)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        if a.real:
            import stageC_real as sc
            jobs = [j for j in sc.registry() if j[1] not in run["items"]]
            for bench, s, d, T, zw, imgs in pool.imap(sc.render, jobs, chunksize=1):
                res = score_windows(enc, zw, imgs, sc.starts_of(T))
                p = a.output / "scores" / f"{s}.npz"
                np.savez_compressed(p, **res)
                run["items"][s] = {"bench": bench, "dir": d, "T": T, "Tc": 60 * (len(imgs) - 1) + 240, "n_win": len(imgs),
                                   "scores_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                run["series"] = run["items"]                                  # eval_real.py reads "series"
                journal.write_text(json.dumps(run, indent=2))
        else:
            for base in fx.bases("DEV"):
                if base.name in run["items"]:
                    continue
                t0 = time.time()
                cases = fx.conditions(base, fx.WEAK_CORE, STRONG, fx.POS_CORE)
                res = {}
                for cond, zw, imgs in pool.imap(render_fx, [(c, v["x"]) for c, v in cases.items()], chunksize=2):
                    for arm, v in score_windows(enc, zw, imgs, core.STARTS60).items():
                        res[f"{arm}|{cond}"] = v
                (a.output / "meta" / f"{base.name}.json").write_text(json.dumps({c: {"labels": v["labels"], "meta": v["meta"]} for c, v in cases.items()}))
                p = a.output / "scores" / f"{base.name}.npz"
                np.savez_compressed(p, **res)
                run["items"][base.name] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "seconds": round(time.time() - t0, 1)}
                journal.write_text(json.dumps(run, indent=2))
                print(base.name, run["items"][base.name], flush=True)


if __name__ == "__main__":
    main()
