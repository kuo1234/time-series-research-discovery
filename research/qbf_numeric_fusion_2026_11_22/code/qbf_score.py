"""Q-BF score stage (FUSION_PROTOCOL.md section 4.1). LABEL-FREE, 0 CLIP, no kNN: reads the sha-verified sealed Q-B
score npz, aligns A16_RAW / A240_RAW ONCE to length T, forms MIX = 0.5 Q(s16) + 0.5 Q(s240), and writes
OUT/scores/<bench>/<series>.npz = all original Q-B keys (unchanged, pre-align) + MIX (+ Q16 / Q240 controls), length T.
TECH_STOP (exit 7) if any sha differs from Gate 0, any vector is non-finite / wrong length, or MIX is not bit-identical
to the Gate 0 MIX hash.  SMOKE: 3 NAB series, MIX NOT written (controls only).
Usage: python qbf_score.py <RUN> <QB_SCORES> <manifest> <split> <gate0_per_series.csv> <OUT> <FULL|SMOKE>"""
import hashlib, json, os, pathlib, resource, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import get_context
import numpy as np, pandas as pd
RUN, QBS, MANCSV, SPLITCSV, G0, OUT = (pathlib.Path(a).resolve() for a in sys.argv[1:7]); MODE = sys.argv[7]
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import p11_common as pc, qbf_common as qc
NY = ["NAB_Art", "NAB_AdEx", "NAB_AWS", "NAB_Traffic", "NAB_Tweets", "MSL", "SMAP"]


def sha_arr(v):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(v, np.float64)).tobytes()).hexdigest()


def one(args):
    b, f, g0 = args
    sys.path.insert(0, str(RUN / "e_confirm_scripts")); import g1_pilot_metrics as gp
    eu = gp.load(RUN / "VLM4TS" / "src" / "evaluation" / "evaluation_utils.py", "eu")
    t0 = time.process_time()
    x = pd.read_csv(pc.paths(RUN, b, f)["data"] / f"{f}.csv")["value"].to_numpy(float); T = len(x)
    qp = QBS / b / f"{f}.npz"
    if pc.sha(qp) != g0["qb_npz_sha"]: raise qc.TechStop(f"{b}/{f}: Q-B npz sha differs from Gate 0")
    z = np.load(qp); fa = qc.fused_arms(eu, z, T)
    if sha_arr(fa["MIX"]) != g0["mix_sha"]: raise qc.TechStop(f"{b}/{f}: MIX not bit-identical to Gate 0")
    vec = {k: z[k] for k in z.files}; new = ("MIX", "Q16", "Q240") if MODE == "FULL" else ("Q16", "Q240")
    for k in new:
        v = fa[k]; assert v.shape == (T,) and np.isfinite(v).all() and v.min() > 0 and v.max() < 1, (b, f, k); vec[k] = v
    (OUT / "scores" / b).mkdir(parents=True, exist_ok=True); np.savez(OUT / "scores" / b / f"{f}.npz", **vec)
    return dict(benchmark=b, series=f, T=T, cpu_s=time.process_time() - t0, mix_sha=sha_arr(fa["MIX"]) if MODE == "FULL" else "")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv(MANCSV).merge(pd.read_csv(SPLITCSV), on=["benchmark", "series"]); M = M[(M.split == "DEV") & M.benchmark.isin(NY)]
    G = pd.read_csv(G0).set_index(["benchmark", "series"])
    jobs = [(r.benchmark, r.series, G.loc[(r.benchmark, r.series)].to_dict()) for r in M.itertuples()]
    assert len(jobs) == 65, len(jobs)
    if MODE == "SMOKE": jobs = [j for j in jobs if j[0] in ("NAB_Art", "NAB_AdEx")][:3]
    t0 = time.time()
    try:
        with get_context("spawn").Pool(16) as p: rows = p.map(one, jobs, chunksize=1)
    except qc.TechStop as e:
        json.dump({"status": "TECH_STOP", "reason": str(e)}, open(OUT / "gate.json", "w")); print("TECH_STOP", e); sys.exit(7)
    D = pd.DataFrame(rows); D.to_csv(OUT / "qbf_score_timing.csv", index=False)
    g = {"status": "DONE", "smoke": MODE == "SMOKE", "series": len(rows), "wall_s": round(time.time() - t0, 2), "cpu_s_sum": float(D.cpu_s.sum()),
         "parent_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "children_peak_rss_mb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024,
         "qbf_common_sha256": pc.sha(HERE / "qbf_common.py"), "runner_sha256": pc.sha(__file__)}
    if MODE == "FULL":
        g["mix_sha_manifest_sha"] = hashlib.sha256("\n".join(f"{a}/{b},{c}" for a, b, c in D[["benchmark", "series", "mix_sha"]].itertuples(index=False)).encode()).hexdigest()
    json.dump(g, open(OUT / "gate.json", "w"), indent=1); print("QBF_SCORE_DONE", json.dumps(g))


if __name__ == "__main__":
    main()
