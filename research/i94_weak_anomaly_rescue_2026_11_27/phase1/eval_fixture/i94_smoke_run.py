"""i94_smoke_run.py -- SMOKE scoring of the i94 fixture (kuo).  6 SMOKE bases x core conditions x {OWN: M0_ORIG,M0,OEWK ; D1_SAFE: M0,OEWK ;
FULLFIX oracle (WS only): M0,OEWK}.  Writes per-base score NPZ (+ manifest), label/meta JSON, run_summary.json.  Label-free scorer.
Usage: python i94_smoke_run.py <VLM4TS/src> <weights.pt> <out_dir> [n_bases]"""
import hashlib, json, sys, time, os
from pathlib import Path
import numpy as np
import multiprocessing as mp
sys.path.insert(0, ".")
import i94_fixture as fx, i94_pipeline as pl

SRC, WEIGHTS, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
NB = int(sys.argv[4]) if len(sys.argv) > 4 else 6
TIER = sys.argv[5] if len(sys.argv) > 5 else "core"      # core | extra | final | final2
# 'extra' = N1 + design-selection variants (W-only amplitude ladder, extra S-only designs); used to FINALISE the design table
W_VARIANTS = ("SPIKE4_a0.25", "BUMP16_a0.5", "BUMP16_a0.8", "BUMP32_a0.3", "BUMP32_a0.5", "BUMP32_a0.8", "SHIFT32_a0.4", "SHIFT32_a0.6",
              "SHIFT32_a1", "VAR64_a0.1", "VAR64_a0.15")
S_VARIANTS = ("SPIKE4_a0.5", "BUMP64_a0.8", "BUMP64_a1.5", "SHIFT64_a1", "SHIFT128_a1", "SHIFT128_a8", "BUMP128_a1.5")


def _norm(spec):
    kind, ref = spec
    return {"OWN": pl.Own, "D1_SAFE": pl.D1Safe}[kind]() if kind != "FULLFIX" else pl.FullFix(ref)


def render_job(a):
    key, x, spec = a
    return key, pl.render_series(x, _norm(spec))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scores").mkdir(exist_ok=True); (OUT / "meta").mkdir(exist_ok=True)
    t0 = time.time()
    sc = pl.ViT4TSScorer(SRC, WEIGHTS, device=os.environ.get("I94_DEVICE", "cuda"))
    B = fx.bases("SMOKE")[:NB]
    pool = mp.get_context("spawn").Pool(10)
    timing, manifest = {}, {}
    for base in B:
        tb = time.time()
        if TIER == "core":
            C = fx.conditions(base, fx.WEAK_CORE, fx.STRONG_CORE, fx.POS_CORE)
        elif TIER == "final2":     # BUMP64_a0.8 NEAR (WS + S-only) completing the final core design
            C = {f"S|BUMP64_a0.8|NEAR": fx.build(base, "S", strong="BUMP64_a0.8", pos="NEAR")}
            for w in fx.WEAK_CORE:
                C[f"W|{w}"] = fx.build(base, "W", weak=w)          # needed as FULLFIX oracle reference (re-scored; identical to earlier runs)
                C[f"WS|{w}|BUMP64_a0.8|NEAR"] = fx.build(base, "WS", weak=w, strong="BUMP64_a0.8", pos="NEAR")
        elif TIER == "final":      # conditions of the FINAL core design not covered by the first core run (weak amplitudes were re-selected)
            C = {}
            for w in ("BUMP16_a0.5", "SHIFT32_a0.4"):
                C[f"W|{w}"] = fx.build(base, "W", weak=w)
                for sname in fx.STRONG_CORE:
                    for p_ in fx.POS_CORE:
                        C[f"WS|{w}|{sname}|{p_}"] = fx.build(base, "WS", weak=w, strong=sname, pos=p_)
            for w in fx.WEAK_CORE:
                C[f"W|{w}"] = fx.build(base, "W", weak=w)
                for p_ in ("SAME", "FAR"):
                    C[f"WS|{w}|BUMP64_a0.8|{p_}"] = fx.build(base, "WS", weak=w, strong="BUMP64_a0.8", pos=p_)
        else:
            C = {"N1": fx.build(base, "N1")}
            for w in W_VARIANTS:
                C[f"W|{w}"] = fx.build(base, "W", weak=w)
            for sname in S_VARIANTS:
                for p_ in ("SAME", "FAR"):
                    C[f"S|{sname}|{p_}"] = fx.build(base, "S", strong=sname, pos=p_)
        jobs = []
        for name, c in C.items():
            jobs.append((f"OWN|{name}", c["x"], ("OWN", None)))
            if TIER in ("core", "final", "final2") or name.startswith(("S|", "N")):
                jobs.append((f"D1_SAFE|{name}", c["x"], ("D1_SAFE", None)))
            ref = fx.oracle_ref(name)
            if ref and TIER in ("core", "final", "final2"):
                jobs.append((f"FULLFIX|{name}", c["x"], ("FULLFIX", C[ref]["x"])))
        imgs = dict(pool.map(render_job, jobs, chunksize=4))
        t_render = time.time() - tb
        out = {}
        for key, im in imgs.items():
            arms = ("M0_ORIG", "M0", "OEWK") if (key.startswith("OWN|") and TIER in ("core", "final", "final2")) else ("M0", "OEWK")
            r = sc.score_images(im, None, arms)
            for a, v in r.items():
                out[f"{key}#{a}"] = v
        p = OUT / "scores" / f"{base.name}.npz"
        np.savez(p, **out)
        manifest[p.name] = sha(p)
        meta = {name: {"labels": c["labels"], "meta": c["meta"]} for name, c in C.items()}
        (OUT / "meta" / f"{base.name}.json").write_text(json.dumps(meta, default=float))
        timing[base.name] = {"n_series": len(jobs), "render_s": round(t_render, 1), "wall_s": round(time.time() - tb, 1)}
        print(base.name, timing[base.name], dict(sc.stats), flush=True)
    if TIER == "extra":
        (OUT / "run_summary.json").write_text(json.dumps({"split": "SMOKE", "tier": TIER, "n_bases": len(B), "stats": sc.stats, "versions": sc.versions,
                                                         "timing": timing, "scores_manifest": manifest, "wall_s": round(time.time() - t0, 1)}, indent=1, default=str))
        print("I94_SMOKE_EXTRA_DONE", sc.stats, flush=True)
        return
    if TIER in ("final", "final2"):
        (OUT / "run_summary.json").write_text(json.dumps({"split": "SMOKE", "tier": TIER, "n_bases": len(B), "stats": sc.stats, "versions": sc.versions,
                                                         "timing": timing, "scores_manifest": manifest, "wall_s": round(time.time() - t0, 1)}, indent=1, default=str))
        print("I94_SMOKE_FINAL_DONE", sc.stats, flush=True)
        return
    chk = {"gates": pl.gates(sc, fx.build(B[0], "W", weak="SPIKE4_a0.4")["x"], tmp_dir=str(OUT / "_gate_tmp")),
           "memory_eligibility": pl.check_memory_eligibility(sc), "stitch_projection": pl.check_stitch_projection(sc)}
    summ = {"split": "SMOKE", "n_bases": len(B), "stats": sc.stats, "versions": sc.versions, "timing": timing, "scores_manifest": manifest,
            "wall_s": round(time.time() - t0, 1), "checks": chk,
            "code_sha256": {f: sha(Path(f)) for f in ("i94_pipeline.py", "i94_fixture.py", "i94_eval.py", "i94_smoke_run.py")},
            "weak_core": fx.WEAK_CORE, "strong_core": fx.STRONG_CORE, "pos": fx.POS_CORE}
    (OUT / "run_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print("I94_SMOKE_DONE", summ["wall_s"], summ["stats"], flush=True)


if __name__ == "__main__":
    main()
