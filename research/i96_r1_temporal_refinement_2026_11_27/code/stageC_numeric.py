"""Stage C numeric baselines (0 encode): #95 p2x_numeric self-join scores on the same real series, truncated to the
ViT4TS scored prefix Tc (same data assumption: the whole series is available offline, as for the ViT4TS normaliser)."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

import i96_core  # noqa: F401
import p2x_numeric as pn
from stageC_real import load_values, registry, starts_of


def _job(args):
    bench, s, d, out = args
    x = load_values(d, s)
    y = pn.prep(x)
    T = len(y)
    Tc = starts_of(T)[-1] + 240
    sc = {f"knn1_m{m}": pn.knn_profile(y, m, 1) for m in pn.MS}
    sc["knn_ens"] = np.max([pn.robust_z(sc[f"knn1_m{m}"]) for m in pn.MS], axis=0)
    sc["diff1"] = pn.diff1(y)
    res = {f"NUM_{k}": np.asarray(v[:Tc], float) for k, v in sc.items() if k in ("knn1_m4", "knn1_m16", "knn_ens", "diff1")}
    p = out / "scores" / f"{s}.npz"
    np.savez_compressed(p, **res)
    return s, {"bench": bench, "dir": d, "T": T, "Tc": Tc, "scores_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def main():
    ap = ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    (a.out / "scores").mkdir(parents=True, exist_ok=True)
    jobs = [(b, s, d, a.out) for b, s, d in registry()]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        series = dict(pool.imap_unordered(_job, jobs))
    (a.out / "run_summary.json").write_text(json.dumps({"series": series, "p2x_numeric_sha256": hashlib.sha256(Path(pn.__file__).read_bytes()).hexdigest()}, indent=2))
    print(len(series))


if __name__ == "__main__":
    main()
