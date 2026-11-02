"""Shared label-free ViT4TS memory scorer for P1 (synthetic) and P3 (UCR/WSD holdout).
Imports the sealed MM-1 mm_score.py UNCHANGED (vit_tokens, multi_scale_aggregation, medref, pairdist, ostat, fuse, member).
Arms (one token cache per series, w240/s60, ViT-B-16-plus-240, FIXED harmonic):
  M0 (upstream median over all windows = FIXED); AP_<q>_self (j != i), AP_<q>_ovl (|i-j| > 3), q in {k1, k3, med}.
Immutable policy: n_windows >= 10 (so |V_i^ovl| >= 3); otherwise the series is excluded from ALL arms (listed).
Gate before any target series: M0 on Yahoo A3 TS2/TS4 vs saved E-ALIGN FIXED <= 1e-6 (MM-1 gate G2).
Claim file RUN/<tag>.claim makes the run one-shot. Encode cap asserted before the first target encode.
Usage: python mmx_score.py <RUN> <RESULTS_DIR> <JOBS_JSON> <OUT> <CAP> <TAG>   (absolute paths)"""
import sys, json, time, pathlib, hashlib
RUN_, RES_, JOBS_, OUT_, CAP_, TAG_ = sys.argv[1:7]
sys.argv = [sys.argv[0], RUN_, OUT_, OUT_]                 # mm_score parses argv[1:4] and chdirs to RUN/VLM4TS/src
import numpy as np, torch
import mm_score as ms
RUN = ms.RUN; OUT = pathlib.Path(OUT_); RES = pathlib.Path(RES_); CAP = int(CAP_); OVL = 3
ARMS = ["M0"] + [f"AP_{q}_{e}" for q in ("k1", "k3", "med") for e in ("self", "ovl")]

def arms_for(P):
    n = P.shape[0]; L, M, Lm, Mm = ms.multi_scale_aggregation(P, 16, ms.MASK); Z = {"L": L, "M": M, "P": P}
    ids = list(range(n)); slf = [[j for j in ids if j != i] for i in ids]; ovl = [[j for j in ids if abs(i - j) > OVL] for i in ids]
    assert min(len(v) for v in ovl) >= 3
    sc = {a: {} for a in ARMS}
    for s in ("L", "M", "P"):
        sc["M0"][s] = ms.medref(Z[s], [ids] * n); Dt = ms.pairdist(Z[s])
        for q in ("k1", "k3", "med"):
            sc[f"AP_{q}_self"][s] = ms.ostat(Dt, slf, q); sc[f"AP_{q}_ovl"][s] = ms.ostat(Dt, ovl, q)
        del Dt; torch.cuda.empty_cache()
    Am = {"L": ms.member(Lm), "M": ms.member(Mm)}
    return {a: ms.fuse(v, Am) for a, v in sc.items()}

def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); sd = OUT / "scores"; sd.mkdir(exist_ok=True)
    claim = RUN / f"{TAG_}.claim"
    if claim.exists(): print("ALREADY_RUN", claim); sys.exit(2)
    jobs = json.loads(pathlib.Path(JOBS_).read_text()); scope, excl = [], []
    for ds, f in jobs:
        p = RES / ds / f / f"{f}_line_img.npy"; n = int(np.load(p, mmap_mode="r").shape[0])
        (scope if n >= 10 else excl).append((ds, f, n))
    total = sum(s[2] for s in scope)
    (OUT / "scope.json").write_text(json.dumps({"n_series": len(scope), "encodes": total, "cap": CAP, "excluded": excl,
                                               "series": [dict(dataset=a, series=b, windows=c) for a, b, c in scope]}, indent=1))
    print("SCOPE", len(scope), total, "excluded", len(excl), flush=True)
    if total > CAP: print("CAP_STOP", total); sys.exit(4)
    claim.write_text(time.strftime("%FT%TZ", time.gmtime()))
    clip = ms.CLIP_AD(model_name="ViT-B-16-plus-240", device=ms.DEV).eval(); gate = {}
    with torch.no_grad():
        for f in ("A3Benchmark-TS2", "A3Benchmark-TS4"):
            imgs = np.load(RUN / "VLM4TS" / "results" / "YAHOOA3" / f / f"{f}_line_img.npy", mmap_mode="r")
            P = ms.vit_tokens(clip.model, imgs); a = arms_for(P)
            ref = np.load(RUN / "e_align_20261027" / "scores" / "A3_w240" / f"{f}.npz")["FIXED"]
            gate[f] = float(np.max(np.abs(a["M0"] - ref)))
    ok = all(v <= 1e-6 for v in gate.values()); (OUT / "gate.json").write_text(json.dumps({"pass": ok, "M0_vs_FIXED": gate}, indent=1))
    print("GATE", ok, gate, flush=True)
    if not ok: sys.exit(7)
    info, enc = {}, 0
    for ds, f, n in scope:
        imgs = np.load(RES / ds / f / f"{f}_line_img.npy", mmap_mode="r"); assert imgs.shape[0] == n
        if enc + n > CAP: print("CAP_STOP_MIDRUN"); sys.exit(4)
        torch.cuda.reset_peak_memory_stats(); ts = time.time()
        with torch.no_grad():
            P = ms.vit_tokens(clip.model, imgs); torch.cuda.synchronize(); te = time.time() - ts; enc += n
            ta = time.time(); a = arms_for(P); torch.cuda.synchronize(); tarm = time.time() - ta
        (sd / ds).mkdir(exist_ok=True); np.savez(sd / ds / f"{f}.npz", **{k: v.astype(np.float32) for k, v in a.items()})
        info[f"{ds}/{f}"] = dict(windows=n, encode_s=round(te, 3), arms_s=round(tarm, 3), peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1))
        del P; torch.cuda.empty_cache()
    (OUT / "info.json").write_text(json.dumps(info, indent=1))
    man = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sd.rglob("*.npz"))}
    (OUT / "scores_manifest.json").write_text(json.dumps(man, indent=0))
    print("SCORE_DONE", len(info), "encodes", enc, "wall", round(time.time() - t0, 1), flush=True)

if __name__ == "__main__":
    main()
