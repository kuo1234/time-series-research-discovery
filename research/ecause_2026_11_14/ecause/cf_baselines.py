"""E-CAUSE numeric baselines (ECAUSE_PROTOCOL.md). CPU. LABEL-FREE (reads v_* arrays only).
  DIFF            |v[t] - v[t-1]| on the test segment
  NK<m>R / NK<m>Z numeric subsequence kNN against the SAME reference segment: every length-m test subsequence (stride 1) ->
                  Euclidean distance to its 3rd nearest reference subsequence (R raw values; Z each subsequence z-normalised,
                  std floor 1e-3); a point's score = mean over the subsequences covering it.  m in {4, 16, 60}.
All vectors are cut to the scored interior. Usage: python cf_baselines.py <OUT> <DEV|CONFIRM|SMOKE>"""
import pathlib, sys
from multiprocessing import Pool
import numpy as np
OUT = pathlib.Path(sys.argv[1]).resolve(); SET = sys.argv[2]
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import cf_common as cc
def subs(x, m, z):
    S = np.lib.stride_tricks.sliding_window_view(x, m).astype(np.float64)
    if z: S = (S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, keepdims=True), 1e-3)
    return S
def numknn(ref, test, m, z):
    Rf, Q = subs(ref, m, z), subs(test, m, z); d2 = (Q ** 2).sum(1)[:, None] + (Rf ** 2).sum(1)[None] - 2.0 * Q @ Rf.T
    d = np.sqrt(np.maximum(np.partition(d2, 2, axis=1)[:, 2], 0.0)); acc = np.zeros(len(test)); cnt = np.zeros(len(test))
    for j in range(m): acc[j:j + len(d)] += d; cnt[j:j + len(d)] += 1
    return acc / cnt
def one(args):
    fam, seed = args; Z = np.load(OUT / "img" / SET / f"{fam}_{seed}_series.npz"); ref = Z["v_ref"]; sd = OUT / "baselines" / SET; sd.mkdir(parents=True, exist_ok=True)
    for c in cc.CLASSES:
        v = Z[f"v_{c}"]; out = {"DIFF": np.abs(np.diff(v, prepend=v[0]))}
        for m in (4, 16, 60):
            out[f"NK{m}R"] = numknn(ref, v, m, False); out[f"NK{m}Z"] = numknn(ref, v, m, True)
        np.savez(sd / f"{fam}_{seed}_{c}.npz", **{k: a[cc.INT0:cc.INT1].astype(np.float32) for k, a in out.items()})
    return fam, seed
if __name__ == "__main__":
    seeds = {"DEV": cc.DEV_SEEDS, "CONFIRM": cc.CONFIRM_SEEDS, "SMOKE": (8001,)}[SET]
    with Pool(15) as p: res = p.map(one, cc.base_ids(seeds), chunksize=1)
    print("CF_BASELINES_DONE", SET, len(res))
