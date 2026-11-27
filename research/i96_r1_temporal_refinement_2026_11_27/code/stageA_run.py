"""Stage A (0 training): does real high-temporal-resolution CLIP evidence exist on the #94 coexistence fixture, and can
training-free resampling recover it?  Scores every arm on identical OWN canvases; writes one NPZ + meta JSON per base."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import i96_core as core
from i96_core import pl

import i94_fixture as fx  # noqa: E402  (vendored, on sys.path via i96_core)

STRONG = ("SPIKE4_a5", "BUMP64_a3", "SHIFT128_a3")
STARTS15 = list(range(0, core.T - core.WIN + 1, 15))           # 81 views; every 4th is a stride-60 view
IDX60 = [STARTS15.index(s) for s in core.STARTS60]
ARMS = ("BASE_LMP", "M0_LMP", "BASE_P", "TINT_P", "SHIFT15_P", "R5S8_P", "R5S4_P", "TILE_P", "JOINT_P", "ZFUSE")


def render(job):
    cond, x = job
    z = pl.Own()(np.asarray(x, float))
    return cond, np.stack([pl.draw(z[s:s + core.WIN], s) for s in STARTS15])


def score_condition(enc, light, imgs81):
    torch = enc.torch
    out = {}
    P81 = enc.tokens(imgs81)[12]                                  # [81,15,15,D]
    P21 = P81[IDX60]
    imgs21 = imgs81[IDX60]
    a = light.arms(P21.reshape(21, 225, -1).cpu(), None, which=("M0", "OEWK"))
    out["BASE_LMP"], out["M0_LMP"] = a["OEWK"], a["M0"]
    cc = core.coarse_centres()
    out["BASE_P"] = core.score_grid(P21, cc, core.STARTS60)
    Gi = core.interp_cols(P21, cc, core.tile_centres())
    out["TINT_P"] = core.score_grid(Gi, core.tile_centres(), core.STARTS60)
    out["SHIFT15_P"] = core.score_grid(P81, cc, STARTS15)
    for s, name in ((8, "R5S8_P"), (4, "R5S4_P")):
        G = enc.tokens(imgs21, stride_w=s)[12]
        out[name] = core.score_grid(G, core.coarse_centres(G.shape[2], s), core.STARTS60)
        del G
    tiles = np.stack([t for im in imgs21 for t in core.tiles_of(im)])
    Gt = core.assemble_tiles(enc.tokens(tiles)[12], 21)
    out["TILE_P"] = core.score_grid(Gt, core.tile_centres(), core.STARTS60)
    F = torch.nn.functional
    Gj = torch.cat([F.normalize(Gi, dim=-1), F.normalize(Gt, dim=-1)], -1)
    out["JOINT_P"] = core.score_grid(Gj, core.tile_centres(), core.STARTS60)
    out["ZFUSE"] = 0.5 * (core.robust_z(out["BASE_LMP"]) + core.robust_z(out["TILE_P"]))
    for k, v in out.items():
        v = np.asarray(v, float)
        assert v.shape == (core.T,) and np.isfinite(v).all(), k
        out[k] = v
    return out


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("src", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--n-per-gen", type=int)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--bases", nargs="*")
    args = ap.parse_args()
    (args.output / "scores").mkdir(parents=True, exist_ok=True)
    (args.output / "meta").mkdir(exist_ok=True)
    journal = args.output / "run_summary.json"
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__).resolve(), Path(core.__file__)] + sorted((core.HERE / "vendor_i94").glob("*.py"))}
    run = json.loads(journal.read_text()) if journal.exists() else {"bases": {}, "code_sha256": code, "arms": ARMS,
                                                                       "strong": STRONG, "weak": fx.WEAK_CORE, "pos": fx.POS_CORE}
    if run["code_sha256"] != code:
        raise SystemExit("code changed since the existing score store was written")
    enc = core.Encoder(args.weights, device="cuda", bs=64)
    light = pl.ViT4TSScorer(args.src, args.weights, device="cpu", nthreads=8)
    run["versions"] = enc.versions
    bases = fx.bases("DEV", n_per_gen=args.n_per_gen)
    if args.bases:
        bases = [b for b in bases if b.name in args.bases]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for base in bases:
            path = args.output / "scores" / f"{base.name}.npz"
            if base.name in run["bases"] and path.exists():
                continue
            t0, n0 = time.time(), enc.n_images
            cases = fx.conditions(base, fx.WEAK_CORE, STRONG, fx.POS_CORE)
            res = {}
            for cond, imgs81 in pool.imap(render, [(c, v["x"]) for c, v in cases.items()], chunksize=2):
                for arm, v in score_condition(enc, light, imgs81).items():
                    res[f"{arm}|{cond}"] = v
            meta = {c: {"labels": v["labels"], "meta": v["meta"]} for c, v in cases.items()}
            (args.output / "meta" / f"{base.name}.json").write_text(json.dumps(meta))
            tmp = path.with_suffix(".pending.npz")
            np.savez_compressed(tmp, **res)
            tmp.replace(path)
            run["bases"][base.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "n_cond": len(cases),
                                       "images": enc.n_images - n0, "seconds": round(time.time() - t0, 1)}
            run["t_encode"] = round(enc.t_encode, 1)
            journal.write_text(json.dumps(run, indent=2))
            print(base.name, run["bases"][base.name], flush=True)


if __name__ == "__main__":
    main()
