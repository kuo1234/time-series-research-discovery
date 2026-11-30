"""Stage C: limited real-data check on already-exposed Yahoo A3/A4 and NAB (exploratory, NOT a blind holdout).

Contract (upstream ViT4TS): whole-series linear detrend + min-max (OWN), window 240 / stride 60, scored prefix
Tc = 60*(n_win-1)+240 (unscored tail disclosed), transductive OEWK (window-disjoint references from the same series).
Decoders were trained only on synthetic normal series (i96_train_data.py); no real series, no label is used for training.
Labels are read only by the evaluator (eval_real.py)."""
from __future__ import annotations

import ast
import hashlib
import json
import multiprocessing as mp
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import i96_core as core
from i96_core import pl
import i96_student as st

R = Path.home() / "vlm4ts_phase_r"
SOURCES = {
    "A3": (R / "VLM4TS/data/raw", "A3Benchmark-TS"),
    "A4": (R / "e_confirm/data/raw", "A4Benchmark-TS"),
    "NAB": None,
}
NAB_DIRS = (R / "VLM4TS/data/raw", R / "e_confirm/data/raw")


def registry():
    out = []
    for bench in ("A3", "A4"):
        d, pre = SOURCES[bench]
        for p in sorted(d.glob(f"{pre}*.csv"), key=lambda p: int(p.stem.split("TS")[1])):
            out.append((bench, p.stem, str(d)))
    for d in NAB_DIRS:
        signals = set(pd.read_csv(d / "anomalies.csv")["signal"])          # names only (no events read here)
        for p in sorted(d.glob("*.csv")):
            if p.stem not in signals or p.stem.startswith(("A3Benchmark", "A4Benchmark", "YAHOO", "X_")):
                continue
            out.append(("NAB", p.stem, str(d)))
    return out


def load_values(d, s):
    return pd.read_csv(Path(d) / f"{s}.csv", usecols=["value"])["value"].to_numpy(float)


def load_events(d, s):
    """LABELLED (evaluation only): closed [i, j] index intervals -> half-open [i, j+1)."""
    ts = pd.read_csv(Path(d) / f"{s}.csv", usecols=["timestamp"])["timestamp"].to_numpy()
    an = pd.read_csv(Path(d) / "anomalies.csv")
    ev = dict(zip(an["signal"], an["events"]))[s]
    ev = ast.literal_eval(ev) if isinstance(ev, str) else ev
    out = []
    for a, b in ev:
        i = int(np.searchsorted(ts, a, side="left"))
        j = int(np.searchsorted(ts, b, side="right") - 1)
        out.append((i, max(i, j) + 1))
    return out


def starts_of(T):
    return list(range(0, T - core.WIN + 1, core.STEP))


def render(job):
    bench, s, d = job
    x = load_values(d, s)
    z = pl.Own()(x)
    st_ = starts_of(len(x))
    zw = np.stack([z[a:a + core.WIN] for a in st_])
    return bench, s, d, len(x), zw, np.stack([pl.draw(w, a) for w, a in zip(zw, st_)])


@torch.no_grad()
def score_series(enc, light, models, zw, imgs, with_tiles):
    n = len(imgs)
    starts = starts_of(60 * (n - 1) + 240)
    out = {}
    P = enc.tokens(imgs)[12]
    a = light.arms(P.reshape(n, 225, -1).cpu(), None, which=("OEWK",))
    out["BASE_LMP"] = a["OEWK"]
    cc, tc = core.coarse_centres(), core.tile_centres()
    out["BASE_P"] = core.score_grid(P, cc, starts)
    cf = st.coarse_fine(P)
    out["TINT_P"] = core.score_grid(cf, tc, starts)
    g = st.guide_features(zw).to(cf.device)
    nrm = lambda t: F.normalize(t, dim=-1)
    for v, m in models.items():
        Rf = torch.cat([m(cf[i:i + 64], g[i:i + 64]) for i in range(0, n, 64)])
        out[f"STU_{v}_P"] = core.score_grid(Rf, tc, starts)
        out[f"JSTU_{v}_P"] = core.score_grid(torch.cat([nrm(cf), nrm(Rf)], -1), tc, starts)
        del Rf
    if with_tiles:
        tiles = np.stack([t for im in imgs for t in core.tiles_of(im)])
        Gt = core.assemble_tiles(enc.tokens(tiles)[12], n)
        out["TILE_P"] = core.score_grid(Gt, tc, starts)
        out["JOINT_P"] = core.score_grid(torch.cat([nrm(cf), nrm(Gt)], -1), tc, starts)
    for k, v in out.items():
        v = np.asarray(v, float)
        assert v.shape == (60 * (n - 1) + 240,) and np.isfinite(v).all(), k
        out[k] = v
    return out


def main():
    ap = ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("models", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--variants", nargs="+", default=["FULL", "GUIDE", "COARSE"])
    ap.add_argument("--benches", nargs="+", default=["A3", "A4", "NAB"])
    ap.add_argument("--no-tiles", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-code-change", default="", help="reason; recorded in run_summary code_history")
    a = ap.parse_args()
    (a.output / "scores").mkdir(parents=True, exist_ok=True)
    journal = a.output / "run_summary.json"
    files = [Path(__file__).resolve(), Path(core.__file__), Path(st.__file__)] + sorted((core.HERE / "vendor_i94").glob("*.py"))
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    mods = {v: hashlib.sha256((a.models / f"refiner_{v}.pt").read_bytes()).hexdigest() for v in a.variants}
    run = json.loads(journal.read_text()) if journal.exists() else {"series": {}, "code_sha256": code, "model_sha256": mods,
                                                                       "tiles": not a.no_tiles}
    if run["model_sha256"] != mods:
        raise SystemExit("model changed since the existing score store was written")
    if run["code_sha256"] != code:
        if not a.allow_code_change:
            raise SystemExit("code changed since the existing score store was written (see --allow-code-change)")
        run.setdefault("code_history", []).append({"code_sha256": run["code_sha256"], "n_series": len(run["series"]),
                                                    "note": a.allow_code_change})
        run["code_sha256"] = code
    enc = core.Encoder(a.weights, device="cuda", bs=64)
    light = pl.ViT4TSScorer(a.src, a.weights, device="cpu", nthreads=8)
    models = {v: st.load_refiner(a.models / f"refiner_{v}.pt", v.split("_")[0]) for v in a.variants}
    jobs = [j for j in registry() if j[0] in a.benches and j[1] not in run["series"]]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for bench, s, d, T, zw, imgs in pool.imap(render, jobs, chunksize=1):
            t0, n0 = time.time(), enc.n_images
            res = score_series(enc, light, models, zw, imgs, not a.no_tiles)
            path = a.output / "scores" / f"{s}.npz"
            np.savez_compressed(path, **res)
            raw = (Path(d) / f"{s}.csv").read_bytes()
            run["series"][s] = {"bench": bench, "dir": d, "T": T, "Tc": 60 * (len(imgs) - 1) + 240, "n_win": len(imgs),
                                "raw_sha256": hashlib.sha256(raw).hexdigest(), "scores_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                "images": enc.n_images - n0, "seconds": round(time.time() - t0, 1)}
            journal.write_text(json.dumps(run, indent=2))
            print(bench, s, run["series"][s]["n_win"], run["series"][s]["seconds"], flush=True)


if __name__ == "__main__":
    main()
