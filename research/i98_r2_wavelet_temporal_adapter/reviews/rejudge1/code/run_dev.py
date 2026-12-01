"""Independent DEV run: SA BASE_LMP/BASE_P sealed scores + raw series rebuilt with main vendor_i94 fixture.
usage: python run_dev.py <vendor_dir> <stageA_dir> <out_dir>"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import indep as ip  # noqa: E402

BR = ("HAAR", "DIL", "FIR", "RICKER", "MORLET_E", "HAAR_E", "DIFF1")
FAR = 0.01


def score_base(args):
    vendor, sa, out, name = args
    sys.path.insert(0, vendor)
    import i94_fixture as fx
    gen, seed = name.split("_")
    base = [b for b in fx.bases("DEV") if b.gen == gen and b.seed == int(seed)][0]
    C = fx.conditions(base)
    z = np.load(Path(sa) / "scores" / f"{name}.npz")
    meta = json.loads((Path(sa) / "meta" / f"{name}.json").read_text())
    S = {}
    for cond in meta:
        x = np.asarray(C[cond]["x"], float)
        assert C[cond]["labels"] == meta[cond]["labels"]
        lmp, p = z[f"BASE_LMP|{cond}"], z[f"BASE_P|{cond}"]
        b = ip.branch_scores(x)
        S[f"BASE_LMP|{cond}"], S[f"BASE_P|{cond}"] = lmp, p
        for k in BR:
            S[f"{k}|{cond}"] = b[k]
            S[f"LMP_{k}|{cond}"] = ip.fuse(lmp, b[k])
    np.savez_compressed(Path(out) / "scores" / f"{name}.npz", **S)
    return name


def eval_base(args):
    vendor, sa, out, name, thr = args
    sys.path.insert(0, vendor)
    import i94_eval as ev
    z = np.load(Path(out) / "scores" / f"{name}.npz")
    meta = json.loads((Path(sa) / "meta" / f"{name}.json").read_text())
    rows = []
    for key in z.files:
        arm, cond = key.split("|", 1)
        r = ev.evaluate(z[key], meta[cond]["labels"], thresholds={FAR: thr[arm]}, far=(FAR,))
        r = {k: v for k, v in r.items() if isinstance(v, (int, float))}
        p = cond.split("|")
        rows.append(dict(base=name, arm=arm, cond=cond, kind=("N" if cond in ("N0", "N1") else "BEN" if cond.startswith("BEN") else p[0]),
                         weak=meta[cond]["meta"].get("weak"), strong=meta[cond]["meta"].get("strong"), pos=meta[cond]["meta"].get("pos"), **r))
    return rows


def main():
    vendor, sa, out = sys.argv[1:4]
    (Path(out) / "scores").mkdir(parents=True, exist_ok=True)
    names = sorted(p.stem for p in (Path(sa) / "scores").glob("*.npz"))
    ctx = mp.get_context("spawn")
    with ctx.Pool(12) as pool:
        list(pool.imap_unordered(score_base, [(vendor, sa, out, n) for n in names]))
    sys.path.insert(0, vendor)
    import i94_eval as ev
    normals = {}
    for n in names:
        z = np.load(Path(out) / "scores" / f"{n}.npz")
        for k in z.files:
            arm, cond = k.split("|", 1)
            if cond in ("N0", "N1"):
                normals.setdefault(arm, {}).setdefault(n, []).append(z[k])
    jobs = []
    for n in names:
        thr = {arm: ev.calibrate_threshold([v for b, vs in per.items() if b != n for v in vs], FAR)["tau"] for arm, per in normals.items()}
        jobs.append((vendor, sa, out, n, thr))
    with ctx.Pool(12) as pool:
        rows = [r for rs in pool.imap_unordered(eval_base, jobs) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "eval_dev.csv.gz", index=False, compression="gzip")
    print(df.shape)


if __name__ == "__main__":
    main()
