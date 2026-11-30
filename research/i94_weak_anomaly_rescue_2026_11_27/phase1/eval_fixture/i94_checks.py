"""i94_checks.py -- run on kuo: gates R0/G1/G2/G3, M0/OEWK independent-numpy parity, stitch time-projection, ORIG-vs-FIXED, and parity of the
new pipeline against sealed R3 archive vectors (AR2_202611260001: stage-1 CPU and stage-2 GPU archives).
Usage: python i94_checks.py <VLM4TS/src> <weights.pt> <out.json>"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
import i94_pipeline as pl, i94_fixture as fx
import r3_common as rc

SRC, W, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sc = pl.ViT4TSScorer(SRC, W, device="cuda")
rep = {"versions": sc.versions}
b = fx.bases("SMOKE")[0]
rep["gates_i94_fixture_series"] = pl.gates(sc, fx.build(b, "W", weak="SPIKE4_a0.4")["x"])
rep["memory_eligibility"] = pl.check_memory_eligibility(sc)
rep["stitch_projection"] = pl.check_stitch_projection(sc)

# ---- parity with sealed R3 archives
g, seed = "AR2", 202611260001
C2, _ = rc.conditions(g, seed, 2)
C1, _ = rc.conditions(g, seed, 1)
S1 = np.load(f"arc1/scores/{g}_{seed}.npz"); S2 = np.load(f"arc2/scores/{g}_{seed}.npz")
par = {}
def norm_of(mode, ref):
    return {"OWN": pl.Own(), "D1": pl.D1Archive(), "FULLFIX": pl.FullFix(ref) if ref is not None else None,
            "DTFIX": pl.DtFix(ref) if ref is not None else None}[mode]
def compare(tag, cond, C, S, key, bank_cond):
    x, mode, ref = C[cond]
    nz = norm_of(mode, ref)
    bank = C[bank_cond][0]
    bnz = pl.Own() if mode in ("OWN", "FULLFIX", "DTFIX") else pl.D1Archive()
    imgs = pl.render_series(x, nz)
    bimgs = pl.render_series(bank, bnz)
    out = sc.score_images(imgs, bimgs, which=("M0", "OEWK", "REF"))
    par[tag] = {a: float(np.abs(out[a] - S[f"{key}#{a}"]).max()) for a in ("M0", "OEWK", "REF")}
    par[tag]["spearman_OEWK"] = float(pl._spearman(out["OEWK"], S[f"{key}#OEWK"]))
for cond in ("W_SPIKE4|OWN", "WS_SPIKE4_r16_FAR|OWN", "WS_REV16_r16_NEAR|OWN", "WS_SPIKE4_r16_FAR|D1", "W_SPIKE4|D1"):
    compare("stage2_GPU:" + cond, cond, C2, S2, cond, "BANK_OWN" if cond.endswith("OWN") else "BANK_D1")
for cond in ("W_SPIKE4", "WS_SPIKE4_r16_FAR", "FULLFIX_SPIKE4_r16_FAR", "DTFIX_SPIKE4_r16_FAR"):
    compare("stage1_CPU:" + cond, cond, C1, S1, cond, "BANK_OWN")
rep["r3_parity_max_abs_diff"] = par
rep["scorer_stats"] = sc.stats
json.dump(rep, open(OUT, "w"), indent=1, default=str)
print(json.dumps(rep, indent=1, default=str))
