"""P0-C Addendum 2 (post-hoc, declared in P0C_ADDENDUM_2.md). VUS-PR ceiling of an ideal patch detector through the
upstream readout; same series/strokes as Addendum 1. Usage: python p0c_addendum2.py <VLM4TS> <manifest> <addendum2.md> <out> [workers]"""
import hashlib, json, sys, time, importlib.util, pathlib
from multiprocessing import Pool
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
UP2, MAN2, ADD2, OUT2 = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4])
NW2 = int(sys.argv[5]) if len(sys.argv) > 5 else 8
sys.argv = [sys.argv[0], UP2, MAN2, str(HERE / "P0C_ADDENDUM_1.md"), str(OUT2)]
spec = importlib.util.spec_from_file_location("a1", HERE / "p0c_addendum1.py"); A1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(A1)
R = A1.R; WIN = 24
def _strokes(k): return A1.strokes(k)   # engineering fix: functions of a dynamically loaded module are not picklable

def main():
    t0 = time.time(); sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
    import TSB_AD; from TSB_AD.evaluation.basic_metrics import generate_curve
    tsb = pathlib.Path(TSB_AD.__file__).parent
    with Pool(NW2) as pool: S = pool.map(_strokes, range(A1.NSER))
    torch, mu, ev, Lm, Mm = R.c2_setup(); AL, AM = R.member(torch, Lm), R.member(torch, Mm)
    def member_orig(mask):
        m = mask.T.long(); A = torch.zeros(225, m.shape[0], dtype=torch.bool)
        for r in range(m.shape[0]):
            for v in m[r].tolist():
                if v - 1 >= 0: A[v - 1, r] = True
        return A
    OL, OM = member_orig(Lm), member_orig(Mm)
    import torch.nn.functional as F
    recs = []; T = A1.T
    for k, evs, st_map in S:
        lab = np.zeros(T); lab[evs] = 1
        for s_ in A1.SS:
            rr = np.random.default_rng([A1.SEED, 17, k, int(s_ * 1000)])
            d = A1.B0 + (rr.normal(0, s_, T) if s_ > 0 else np.zeros(T)); d[evs] += A1.A0
            dl = A1.B0 + (rr.normal(0, s_, T) if s_ > 0 else np.zeros(T)); dl[evs] += A1.A0; dl[np.minimum(np.array(evs) + 1, T - 1)] += A1.A0
            for nm, sc in (("DELTA", d), ("DIFFLIKE", dl)):
                recs.append(dict(series=k, w=0, s=s_, arm=nm, VUS=float(generate_curve(lab, sc, WIN, "opt", 250)[7])))
            for w in A1.WS:
                st = w // 4; n = (T - w) // st + 1
                rng = np.random.default_rng([A1.SEED, 13, k, w, int(s_ * 1000)])          # identical draws to Addendum 1
                P = np.full((n, 225), A1.B0) + (rng.normal(0, s_, (n, 225)) if s_ > 0 else 0)
                for i, idx in st_map[w].items(): P[i, idx] += A1.A0
                P = np.clip(P, 1e-3, None); Pt = torch.from_numpy(P); p2 = Pt.view(-1, 15, 15)
                arms = {"P_ONLY": p2}
                for mode in ("OR", "MEAN"):
                    pl, pm = R.pooled(torch, Pt, Lm, mode), R.pooled(torch, Pt, Mm, mode)
                    arms[f"FUSED_{mode}"] = torch.nan_to_num((R.harmonic_fast(torch, pl, AL) + R.harmonic_fast(torch, pm, AM) + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
                    arms[f"FUSED_ORIG_{mode}"] = torch.nan_to_num((R.harmonic_fast(torch, pl, OL) + R.harmonic_fast(torch, pm, OM) + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
                for a, fz in arms.items():
                    up = F.interpolate(fz.unsqueeze(1).float(), size=(240, 240), mode="bilinear").squeeze(1).numpy()
                    al = ev.align_anomaly_vector(mu.stitch_anomaly_maps(up, 4, 0.25), T, w, st, n)
                    recs.append(dict(series=k, w=w, s=s_, arm=a, VUS=float(generate_curve(lab, al, WIN, "opt", 250)[7])))
    import pandas as pd
    V = pd.DataFrame(recs); V.to_csv(OUT2 / "a3_vus.csv", index=False)
    sv = V.groupby(["arm", "w", "s"]).VUS.agg(["mean", "median", "min", "max"]).reset_index(); sv.to_csv(OUT2 / "a3_vus_summary.csv", index=False)
    res = {"addendum2_sha256": sha(ADD2), "script_sha256": sha(__file__), "tsb_metrics_sha256": sha(tsb / "evaluation/metrics.py"),
           "tsb_basic_metrics_sha256": sha(tsb / "evaluation/basic_metrics.py"), "win": WIN, "wall_s": round(time.time() - t0, 1),
           "A3_committed_VUS_means_elayer_A": {"A0_FIXED": 0.440, "PONLY": 0.495, "DIFF": 0.903}}
    json.dump(res, open(OUT2 / "addendum2_result.json", "w"), indent=1); print(json.dumps(res))
    print(sv[sv.s == 0.01].pivot_table(index="arm", columns="w", values="mean").round(3).to_string())

if __name__ == "__main__":
    main()
