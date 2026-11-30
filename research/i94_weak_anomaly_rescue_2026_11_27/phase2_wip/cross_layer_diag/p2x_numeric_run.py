"""p2x_numeric_run.py <split DEV|SMOKE> <out_dir> [pos=CORE|LITE]: numeric baselines on all fixture conditions (0 encodes)."""
import sys, json, os, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import i94_fixture as fx, p2x_numeric as nm
import multiprocessing as mp

def work(a):
    split, bi, out, pos = a
    base = fx.bases(split)[bi]
    P = fx.POS_CORE if pos == "CORE" else fx.POS_LITE
    C = fx.conditions(base, fx.WEAK_CORE, fx.STRONG_CORE, P)
    bn = f"{base.gen}_{base.seed}"
    store, meta = {}, {}
    for cn, c in C.items():
        for k, v in nm.all_scores(c["x"]).items():
            store[f"num:{k}|{cn}"] = v
        meta[cn] = {"labels": c["labels"], "meta": c["meta"]}
    np.savez_compressed(Path(out) / "scores" / f"{bn}.npz", **store)
    (Path(out) / "meta" / f"{bn}.json").write_text(json.dumps(meta))
    return bn, len(C)

if __name__ == "__main__":
    split, out, pos = sys.argv[1], Path(sys.argv[2]), (sys.argv[3] if len(sys.argv) > 3 else "CORE")
    (out / "scores").mkdir(parents=True, exist_ok=True); (out / "meta").mkdir(exist_ok=True)
    n = len(fx.bases(split)); t = time.time()
    with mp.get_context("spawn").Pool(12) as p:
        res = p.map(work, [(split, i, str(out), pos) for i in range(n)])
    print(len(res), sum(r[1] for r in res), round(time.time() - t, 1))
