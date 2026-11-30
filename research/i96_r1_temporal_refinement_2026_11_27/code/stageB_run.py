"""Stage B: score the #94 DEV fixture with trained refinement decoders (1 CLIP encode per window, as BASE)."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import time
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import i96_core as core
from i96_core import pl
import i94_fixture as fx
import i96_student as st

STRONG = ("SPIKE4_a5", "BUMP64_a3", "SHIFT128_a3")
SHUF = [(i + 7) % 21 for i in range(21)]


def render(job):
    cond, x = job
    z = pl.Own()(np.asarray(x, float))
    zw = np.stack([z[s:s + core.WIN] for s in core.STARTS60])
    return cond, zw, np.stack([pl.draw(w, s) for w, s in zip(zw, core.STARTS60)])


@torch.no_grad()
def score_condition(enc, models, zw, imgs, timing):
    out = {}
    P = enc.tokens(imgs)[12]
    cf = st.coarse_fine(P)
    tc = core.tile_centres()
    g = st.guide_features(zw).to(cf.device)
    nrm = lambda a: F.normalize(a, dim=-1)
    for v, m in models.items():
        t0 = time.time()
        R = m(cf, g)
        torch.cuda.synchronize()
        timing[v] = timing.get(v, 0.0) + time.time() - t0
        out[f"STU_{v}_P"] = core.score_grid(R, tc, core.STARTS60)
        out[f"JSTU_{v}_P"] = core.score_grid(torch.cat([nrm(cf), nrm(R)], -1), tc, core.STARTS60)
        if v.split("_")[0] == "FULL":
            for tag, gg in (("MIS8", st.guide_features(zw, shift=8)), ("SHUF", st.guide_features(zw[SHUF]))):
                Rp = m(cf, gg.to(cf.device))
                out[f"STU_{v}_{tag}_P"] = core.score_grid(Rp, tc, core.STARTS60)
                out[f"JSTU_{v}_{tag}_P"] = core.score_grid(torch.cat([nrm(cf), nrm(Rp)], -1), tc, core.STARTS60)
    for k, v in out.items():
        assert v.shape == (core.T,) and np.isfinite(v).all(), k
    return out


def main():
    ap = ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("models", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--variants", nargs="+", default=list(st.VARIANTS), help="model file stems, e.g. FULL or FULL_AUG")
    ap.add_argument("--n-per-gen", type=int)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    (a.output / "scores").mkdir(parents=True, exist_ok=True)
    (a.output / "meta").mkdir(exist_ok=True)
    journal = a.output / "run_summary.json"
    files = [Path(__file__).resolve(), Path(core.__file__), Path(st.__file__)] + sorted((core.HERE / "vendor_i94").glob("*.py"))
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    mods = {v: hashlib.sha256((a.models / f"refiner_{v}.pt").read_bytes()).hexdigest() for v in a.variants}
    run = json.loads(journal.read_text()) if journal.exists() else {"bases": {}, "code_sha256": code, "model_sha256": mods}
    if run["code_sha256"] != code or run["model_sha256"] != mods:
        raise SystemExit("code/model changed since the existing score store was written")
    enc = core.Encoder(a.weights, device="cuda", bs=64)
    models = {v: st.load_refiner(a.models / f"refiner_{v}.pt", v.split("_")[0]) for v in a.variants}
    timing = {}
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for base in fx.bases("DEV", n_per_gen=a.n_per_gen):
            path = a.output / "scores" / f"{base.name}.npz"
            if base.name in run["bases"] and path.exists():
                continue
            t0 = time.time()
            cases = fx.conditions(base, fx.WEAK_CORE, STRONG, fx.POS_CORE)
            res = {}
            for cond, zw, imgs in pool.imap(render, [(c, v["x"]) for c, v in cases.items()], chunksize=2):
                for arm, v in score_condition(enc, models, zw, imgs, timing).items():
                    res[f"{arm}|{cond}"] = v
            meta = {c: {"labels": v["labels"], "meta": v["meta"]} for c, v in cases.items()}
            (a.output / "meta" / f"{base.name}.json").write_text(json.dumps(meta))
            tmp = path.with_suffix(".pending.npz")
            np.savez_compressed(tmp, **res)
            tmp.replace(path)
            run["bases"][base.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "seconds": round(time.time() - t0, 1)}
            run["decoder_seconds"] = {k: round(v, 2) for k, v in timing.items()}
            run["encode_seconds"], run["images"] = round(enc.t_encode, 1), enc.n_images
            journal.write_text(json.dumps(run, indent=2))
            print(base.name, run["bases"][base.name], flush=True)


if __name__ == "__main__":
    main()
