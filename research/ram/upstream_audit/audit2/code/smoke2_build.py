#!/usr/bin/env python3
"""Build a SYNTHETIC fake RUN for the AUDIT-2 end-to-end smoke (100 fake A3 series; random tokens; real upstream render).
usage: python smoke2_build.py <workdir> <real_RUN>   (copies only upstream src and helper scripts from the real RUN)"""
import os, sys, shutil, subprocess, json, hashlib, pathlib
import numpy as np, pandas as pd
W = pathlib.Path(sys.argv[1]).resolve(); REAL = pathlib.Path(sys.argv[2]); S = W / "smoke2"; shutil.rmtree(S, ignore_errors=True)
RUN = S / "RUN"
for p in ["VLM4TS/data/raw", "e_confirm_scripts", "mmd_tokens_w240/A3", "e_align_20261027/scores/A3_w240"]: (RUN / p).mkdir(parents=True)
shutil.copytree(REAL / "VLM4TS/src", RUN / "VLM4TS/src")
for f in ["ec_sets.py", "g1_pilot_metrics.py"]: shutil.copy(REAL / "e_confirm_scripts" / f, RUN / "e_confirm_scripts" / f)
rng = np.random.default_rng(7); d = RUN / "VLM4TS/data/raw"; names, ev = [], []
for i in range(100):
    f = f"A3Benchmark-TS{i + 1}"; T = 600; t = np.arange(T)
    x = np.sin(2 * np.pi * t / rng.integers(40, 120)) + 0.05 * rng.standard_normal(T)
    sp = sorted(rng.choice(np.arange(20, T - 20), 6, replace=False).tolist())
    for s in sp: x[s] += rng.choice([-1, 1]) * rng.uniform(1.5, 3.0)
    pd.DataFrame({"timestamp": t, "value": x}).to_csv(d / f"{f}.csv", index=False); names.append(f); ev.append(json.dumps([[int(s), int(s)] for s in sp]))
pd.DataFrame([["YAHOOA3", str(names)], ["artificialWithAnomaly", "[]"], ["realAdExchange", "[]"]]).to_csv(d / "datasets_multivariate.csv", header=False, index=False)
pd.DataFrame({"signal": names, "events": ev}).to_csv(d / "anomalies.csv", index=False)
def render(base):
    r = subprocess.run([sys.executable, "preprocess.py", "--dataset_name", "YAHOOA3", "--data_dir", str(base / "data/raw") + "/", "--results_base_dir", str(base / "results") + "/"],
                       cwd=base / "src/preprocessing", capture_output=True, text=True); print("render", base.name, r.returncode, r.stderr[-200:])
render(RUN / "VLM4TS")
RR = S / "rr"; (RR / "data").mkdir(parents=True); shutil.copytree(RUN / "VLM4TS/src", RR / "src"); shutil.copytree(RUN / "VLM4TS/data/raw", RR / "data/raw")
(RR / "data/raw/anomalies.csv").unlink(); render(RR)
sys.path.insert(0, str(RUN / "VLM4TS/src")); os.chdir(RUN / "VLM4TS/src")
import torch, torch.nn.functional as F
import models.model_utils as mu
from models.clip_vision import multi_scale_aggregation
from models.model_utils import patch_scale
MASK = patch_scale(image_size=(240, 240)); man = {}
def member(mask):
    m = mask.T.long(); A = torch.zeros(225, m.shape[0], dtype=torch.bool)
    for r in range(m.shape[0]): A[m[r], r] = True
    return A
def hf(sim, A):
    inv = 1.0 / sim.double(); num = A.sum(1).double(); den = torch.where(A.unsqueeze(0), inv.unsqueeze(1), torch.zeros((), dtype=torch.float64)).sum(-1); return (num / den).view(-1, 15, 15)
def medref(Z):
    zq = F.normalize(Z, dim=-1); mem = F.normalize(torch.median(Z, dim=0).values, dim=-1)
    return torch.stack([0.5 * (1.0 - zq[i] @ mem.T).min(dim=1).values for i in range(Z.shape[0])])
for i, f in enumerate(names):
    n = np.load(RUN / "VLM4TS/results/YAHOOA3" / f / f"{f}_line_img.npy").shape[0]
    P = torch.randn(n, 225, 896, generator=torch.Generator().manual_seed(i)); P[:, :, :8] += 3.0
    tp = RUN / "mmd_tokens_w240/A3" / f"{f}.pt"; torch.save(P, tp); man[f"A3/{f}"] = hashlib.sha256(tp.read_bytes()).hexdigest()
    L, M, Lm, Mm = multi_scale_aggregation(P, 16, MASK); sc = {"L": medref(L), "M": medref(M), "P": medref(P)}
    p2 = sc["P"].reshape(-1, 15, 15)
    fz = torch.nan_to_num((hf(sc["L"], member(Lm)) + hf(sc["M"], member(Mm)) + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
    up = lambda m_: F.interpolate(m_.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).numpy()
    np.savez(RUN / "e_align_20261027/scores/A3_w240" / f"{f}.npz", FIXED=mu.stitch_anomaly_maps(up(fz), 4, 0.25), PONLY=mu.stitch_anomaly_maps(up(p2), 4, 0.25))
json.dump(man, open(S / "token_manifest.json", "w"), indent=1); print("built", len(man))
