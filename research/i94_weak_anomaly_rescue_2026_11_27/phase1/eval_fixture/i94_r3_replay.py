"""i94_r3_replay.py -- replay the sealed R3 archives through i94_eval and compare with the committed per-base CSVs.
Usage: python i94_r3_replay.py <r3_root>   (r3_root has arc1/ arc2/ (extracted tars), result/, reviews/; r3_common.py importable)
Checks: (1) every NPZ sha256 == run_summary.scores_manifest, (2) key sets, (3) tie-aware masked weak AP / ER / strong-guard AP
recomputed with i94_eval == committed CSV values (6 significant digits), (4) per-cell bootstrap dAP CI reproduced."""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import i94_eval as ev
import r3_common as rc

ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path("../r3").resolve()
rep = {"digest": {}, "ap": {}, "er": {}, "cells": {}}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

# (1) digests
for stage, arc, summ in ((1, "arc1", "result/run_summary_stage1_localCPU.json"), (2, "arc2", "result/run_summary_stage2_kuoGB10.json")):
    man = json.load(open(ROOT / summ))["scores_manifest"]
    files = sorted((ROOT / arc / "scores").glob("*.npz"))
    bad = [f.name for f in files if man.get(f.name) != sha(f)]
    rep["digest"][f"stage{stage}"] = {"n_npz": len(files), "n_manifest": len(man), "mismatch": bad, "missing": sorted(set(man) - {f.name for f in files})}

def load(arc, g, s):
    return np.load(ROOT / arc / "scores" / f"{g}_{s}.npz"), json.loads((ROOT / arc / "meta" / f"{g}_{s}.json").read_text())

def fl(x):
    return float(x)

def cmp(csv_val, new):
    # committed CSV stores f"{v:.6g}"
    return abs(float(f"{new:.6g}") - float(csv_val)) == 0.0

# (3) stage 1
rows1 = list(csv.DictReader(open(ROOT / "result/per_base_stage1.csv")))
n = bad = 0; maxd = 0.0; ern = erbad = 0; erd = 0.0
for r in rows1:
    g, s = r["gen"], int(r["seed"])
    S, meta = load("arc1", g, s)
    wt, rr, d, arm = r["wtype"], int(r["r"]), r["d"], r["arm"]
    span = rc.weak_span(wt, meta["t_w"]); ts = meta["t_s"][d]; sspan = (ts - 2, ts + 2)
    neg = ev.r3_neg_mask(rc.T, span, sspan)
    for c, key in (("W", f"W_{wt}"), ("WS", f"WS_{wt}_r{rr}_{d}"), ("FULLFIX", f"FULLFIX_{wt}_r{rr}_{d}"), ("DTFIX", f"DTFIX_{wt}_r{rr}_{d}")):
        k = f"{key}#{arm}"
        if k not in S.files or r.get(f"AP_{c}", "") == "":
            continue
        v = S[k]
        ap = ev.r3_masked_weak_ap(v, span, sspan)
        n += 1; maxd = max(maxd, abs(ap - float(r[f"AP_{c}"])))
        bad += (not cmp(r[f"AP_{c}"], ap))
        e = ev.er_r3(v, span, neg)
        ern += 1; erd = max(erd, abs(e - float(r[f"ER_{c}"]))); erbad += (not cmp(r[f"ER_{c}"], e))
rep["ap"]["stage1"] = {"n": n, "mismatch_6sig": bad, "max_abs_diff_vs_csv": maxd}
rep["er"]["stage1"] = {"n": ern, "mismatch_6sig": erbad, "max_abs_diff_vs_csv": erd}

# (3b) stage 2: AP_WS_OWN / AP_WS_D / AP_W_OWN / AP_W_D and strong guard APs_*
rows2 = list(csv.DictReader(open(ROOT / "result/per_base_stage2.csv")))
n = bad = 0; maxd = 0.0
cache = {}
for r in rows2:
    g, s = r["gen"], int(r["seed"])
    if (g, s) not in cache:
        cache = {(g, s): load("arc2", g, s)}
    S, meta = cache[(g, s)]
    D, arm, wt, rr, d = r["D"], r["arm"], r["wtype"], int(r["r"]), r["d"]
    if wt == "STRONG":
        tsf = meta["t_s"]["FAR"]; sspan = (tsf - 2, tsf + 2)
        wspan = rc.weak_span("SPIKE4", meta["t_w"])   # R3 excluded the SPIKE4-width band +-8 / +-16 from negs (weak REV16 band is a superset only in size)
        negs = np.ones(rc.T, bool)
        negs[max(0, sspan[0] - 16):sspan[1] + 16] = False
        negs[meta["t_w"] - 8 - 16:meta["t_w"] + 8 + 16] = False
        for col, key in (("APs_S_OWN", f"S_r{rr}|OWN#{arm}"), ("APs_S_D", f"S_r{rr}|{D}#{arm}")):
            v = S[key]; pos = v[sspan[0]:sspan[1]]
            y = np.concatenate([np.ones(len(pos)), np.zeros(int(negs.sum()))])
            ap = ev.ap_tieaware(y, np.concatenate([pos, v[negs]]))
            n += 1; maxd = max(maxd, abs(ap - float(r[col]))); bad += (not cmp(r[col], ap))
        continue
    span = rc.weak_span(wt, meta["t_w"]); ts = meta["t_s"][d]; sspan = (ts - 2, ts + 2)
    for col, key in (("AP_W_OWN", f"W_{wt}|OWN#{arm}"), ("AP_W_D", f"W_{wt}|{D}#{arm}"),
                     ("AP_WS_OWN", f"WS_{wt}_r{rr}_{d}|OWN#{arm}"), ("AP_WS_D", f"WS_{wt}_r{rr}_{d}|{D}#{arm}")):
        ap = ev.r3_masked_weak_ap(S[key], span, sspan)
        n += 1; maxd = max(maxd, abs(ap - float(r[col]))); bad += (not cmp(r[col], ap))
rep["ap"]["stage2"] = {"n": n, "mismatch_6sig": bad, "max_abs_diff_vs_csv": maxd}

# (4) bootstrap cells: dAP lo/hi (stage 1, OEWK SPIKE4 FAR r=16 and all cells)
cells = list(csv.DictReader(open(ROOT / "result/cells_stage1.csv")))
nc = badc = 0; mx = 0.0
for c in cells:
    R = [r for r in rows1 if r["arm"] == c["arm"] and r["wtype"] == c["wtype"] and r["d"] == c["d"] and int(r["r"]) == int(c["r"])]
    dl = [float(x["AP_WS"]) - float(x["AP_W"]) for x in R]
    m, lo, hi = ev.boot_mean_ci(dl)
    nc += 1
    for a, b in ((m, c["dAP"]), (lo, c["dAP_lo95"]), (hi, c["dAP_hi95"])):
        mx = max(mx, abs(a - float(b)))
rep["cells"]["stage1_dAP"] = {"n_cells": nc, "max_abs_diff_vs_csv": mx, "note": "inputs are the 6-sig CSV values, so ~1e-6 rounding is expected"}
print(json.dumps(rep, indent=1))
json.dump(rep, open("i94_r3_replay_report.json", "w"), indent=1)
