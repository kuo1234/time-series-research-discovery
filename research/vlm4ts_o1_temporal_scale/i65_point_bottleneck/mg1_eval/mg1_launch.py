"""M-G1 launch wrapper (MG1_PROTOCOL_v1_AMENDMENT_1; length spec corrected by AMENDMENT_2). Runs BEFORE any GT read; leaves the sealed mg1_eval.py unchanged.
Pre-label (A1-1, A1-2): SHA of every sealed input vs constants below; label-free completeness of the 145 vectors and the committed
MM-D reference table. Any failure -> TECH_STOP, mg1_eval.py is never started (no claim file, no label read).
Then runs mg1_eval.py once. Post-run (A1-3): completeness of mg1 outputs per arm; failure -> M-G1 result marked INVALID (kept, not rerun).
Usage: python mg1_launch.py <RUN> <OUT>   (cwd = directory holding the sealed files)"""
import hashlib, json, pathlib, subprocess, sys, time
import numpy as np, pandas as pd
SEALED = {"mg1_eval.py": "5feaef9ce757eb7004485d08007c3fd4fb2ffdb12ba83c66a407c91e1b29ec0e",
          "mmd_metrics.py": "eeac8b6f2b21b7c1d997f45511b9c11b47524a9d7c595d716d11ef6c3732058a",
          "mmd_per_series_arm.csv": "c9a438cd204240030bc30372df2b7104dec4133b5c18ed6b53b12d295a47a94d",
          "mg0_vectors_manifest.json": "b719d5ba528eddd84c60c918ec5d62181531cd5985080787f90f6c80b3ada291",
          "mg0_per_series.csv": "5000b172b5c03a0854a0654d69e3ba72d55a2effb93ee472a6cd709a5f33e5d3",
          "MG1_PROTOCOL_v1.md": "8394bb5d4feca85f0bce0dbd1f5ce026a3ec5c7f8a753e1dd13af81e50958ebe",
          "ec_per_series.csv": "75963812219d6e50eb7d1550c14ab94550c8aafcc384654c83fbabf57ce33bc4"}
ARMS = ["cos", "C", "Wcos", "WxS", "Wxms", "WcosR64"]; BASE = ["DIFF", "MP", "SubPCA", "POLY", "CHRONOS"]
NALL = {"A3": 100, "NABDEV": 11, "NABU": 34}; NLAB = {"A3": 100, "NABDEV": 11, "NABU": 33}; W, S = 240, 60
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def main():
    RUN, OUT = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(); HERE = pathlib.Path.cwd().resolve()
    OUT.mkdir(parents=True, exist_ok=True); rep = {"stage": "pre_label", "checks": {}, "t0": time.strftime("%FT%TZ", time.gmtime())}
    def fail(stage, why, **kw):
        rep.update(stage=stage, status="MG1_RESULT_INVALID" if stage == "post_run" else "TECH_STOP", why=why, **kw)
        json.dump(rep, open(OUT / "mg1_integrity.json", "w"), indent=1, default=str); print(rep["status"], why, flush=True); sys.exit(4)
    # A1-1 source SHA
    got = {k: sha(HERE / k) if (HERE / k).exists() else None for k in SEALED}; rep["checks"]["sha"] = got
    bad = {k: [got[k], v] for k, v in SEALED.items() if got[k] != v}
    if bad: fail("pre_label", "sealed_input_sha", bad=bad)
    if (RUN / "mg1.claim").exists(): fail("pre_label", "claim_exists")
    # A1-2a vectors: 145 files, sha, exactly six arms, finite, length == n windows from committed T
    vman = json.load(open(HERE / "mg0_vectors_manifest.json")); vdir = RUN / "mg0_20261107" / "vectors"
    T = pd.read_csv(HERE / "ec_per_series.csv").drop_duplicates(["group", "series"]).set_index(["group", "series"])["T"]
    cnt = {G: sum(k.startswith(G + "/") for k in vman) for G in NALL}; probs = []
    if cnt != NALL or len(vman) != 145: fail("pre_label", "vector_counts", got=cnt)
    for k, h in sorted(vman.items()):
        G, f = k.split("/", 1); p = vdir / G / f"{f}.npz"
        if not p.exists() or sha(p) != h: probs.append([k, "sha"]); continue
        z = np.load(p)
        if sorted(z.files) != sorted(ARMS): probs.append([k, "arms", z.files]); continue
        if (G, f) not in T.index: probs.append([k, "no_T"]); continue
        Tn = int(T[(G, f)]); n = int((Tn - W) / S) + 1; L = (n - 1) * S + W          # A2: stitched point-level length (mm_score.fuse)
        if not (0 <= Tn - L < S): probs.append([k, "stitch_vs_T", L, Tn]); continue  # align_anomaly_vector pads the < S tail to T
        for a in ARMS:
            v = z[a]
            if v.ndim != 1 or len(v) != L or not np.isfinite(v).all(): probs.append([k, a, v.shape, L])
    rep["checks"]["vectors"] = {"n": len(vman), "problems": probs}
    if probs: fail("pre_label", "vector_completeness", problems=probs[:30])
    # A1-2b committed MM-D reference table: unique keys, exact series set, labeled counts per arm
    R = pd.read_csv(HERE / "mmd_per_series_arm.csv"); dup = int(R.duplicated(["group", "series", "arm"]).sum())
    keys = set(map(tuple, R[["group", "series"]].drop_duplicates().to_numpy())); vk = {tuple(k.split("/", 1)) for k in vman}
    lab = {a: R[(R.arm == a) & R.labeled].groupby("group").series.nunique().to_dict() for a in ["AP_k3_ovl", "M0"] + BASE}
    rep["checks"]["mmd_ref"] = {"dup_keys": dup, "series_set_equal": keys == vk, "labeled_counts": lab}
    if dup or keys != vk or any(v != NLAB for v in lab.values()): fail("pre_label", "mmd_reference_completeness")
    rep["checks"]["record_only_sha"] = {p.name: sha(p) for p in (RUN / "e_confirm_scripts").glob("*.py") if p.name in ("ec_sets.py", "g1_pilot_metrics.py")}
    rep["stage"] = "pre_label_pass"; json.dump(rep, open(OUT / "mg1_integrity.json", "w"), indent=1, default=str); print("PRE_LABEL_INTEGRITY_PASS", flush=True)
    # run the sealed evaluator once
    r = subprocess.run([sys.executable, str(HERE / "mg1_eval.py"), str(RUN), str(OUT), str(HERE / "mmd_metrics.py"), str(HERE / "mmd_per_series_arm.csv"),
                        str(HERE / "mg0_vectors_manifest.json"), str(HERE / "mg0_per_series.csv")])
    rep["mg1_eval_returncode"] = r.returncode
    if r.returncode != 0: fail("mg1_eval", "mg1_eval_nonzero_or_techstop", rc=r.returncode)
    # A1-3 post-run completeness of outputs (unique keys; every arm 11/33/100 labeled; finite; parity sets exact)
    P = pd.read_csv(OUT / "mg1_per_series_arm.csv"); M = pd.read_csv(OUT / "mg1_per_series_main.csv")
    d1, d2 = int(P.duplicated(["group", "series", "arm"]).sum()), int(M.duplicated(["group", "series", "arm"]).sum())
    labc = {a: P[(P.arm == a) & P.labeled].groupby("group").series.nunique().to_dict() for a in ARMS + BASE}
    allc = {a: P[P.arm == a].groupby("group").series.nunique().to_dict() for a in ARMS}
    fin = bool(np.isfinite(P[P.labeled & P.arm.isin(ARMS)][["VUS", "M1", "M2"]].to_numpy()).all())
    par = json.load(open(OUT / "mg1_parity.json"))
    rep["checks"]["post"] = {"dup_arm": d1, "dup_main": d2, "labeled_counts": labc, "all_counts": allc, "finite": fin,
                             "parity_n": {k: v["n"] for k, v in par.items()}}
    ok = (d1 == 0 and d2 == 0 and fin and all(labc[a] == NLAB for a in ARMS + BASE) and all(allc[a] == NALL for a in ARMS)
          and all(v["n"] == 144 for v in par.values()))
    if not ok: fail("post_run", "output_completeness")
    rep["stage"] = "post_run_pass"; rep["status"] = "VALID"; json.dump(rep, open(OUT / "mg1_integrity.json", "w"), indent=1, default=str)
    print("MG1_INTEGRITY_VALID", flush=True)
if __name__ == "__main__":
    main()
