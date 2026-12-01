"""Score E1/E2 (exposed, development) and H1/H2 (held-out confirmation) with the FROZEN P2 checkpoints and the P1 checkpoints
(P2_PROTOCOL §6).  Run on kuo AFTER the P2 checkpoints are hashed and committed.
usage: python p2_score.py <p2_runs> <p1_runs> <heldout_dir> <out_dir>
Writes <name>.npz per model (keys '<set>|<base>|<cond>::P' / '::LMP'), baselines.npz (BASE_LMP, BASE_P, NUM_knn1_m4, GO_MORLET, GO_STFT),
labels.json, score_ledger.json."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import adapter as ad
import guides as G
import numeric_controls as nc
import p2_lib as L
import p2x_numeric as pn
import score_pilot as sp
from i96_core import pl


def h_cases(hd):
    plan = json.loads((hd / "plan.json").read_text())["cases"]
    import p2_heldout as ph
    raw = {(c["set"], c["base"], c["cond"]): c for c in ph.h1_cases() + ph.h2_cases()}
    B = np.load(hd / "base_scores.npz")
    out = []
    for p in plan:
        c = raw[(p["set"], p["base"], p["cond"])]
        assert ph.raw_sha(c["x"]) == p["raw_sha256"]
        key = f"{p['set']}|{p['base']}|{p['cond']}"
        out.append(dict(set=p["set"], base=p["base"], cond=p["cond"], x=c["x"], labels=p["labels"],
                        tok=lambda f=hd / p["token_file"]: np.load(f), sealed=(B[key + "::BASE_LMP"], B[key + "::BASE_P"])))
    return out


def models(p2_runs, p1_runs, dev):
    out = {}
    for arm, (obj, gp, kind) in L.ARMS.items():
        for s in range(3):
            m = ad.Adapter(din=(G.GUIDE_DIM[kind] if kind else 4 * G.SUB)).to(dev)
            m.load_state_dict(torch.load(p2_runs / f"{arm}_s{s}.pt", map_location=dev))
            out[f"{arm}_s{s}"] = (m.eval(), gp, kind)
    for arm in ("NONE", "MOR", "STFT"):
        for s in range(3):
            out[f"P1{arm}_s{s}"] = (sp.load_model(p1_runs / f"{arm}_s{s}.pt", arm, dev), False, sp.ARM_GUIDE[arm])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("p2_runs", type=Path)
    ap.add_argument("p1_runs", type=Path)
    ap.add_argument("heldout", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    light = pl.ViT4TSScorer(sp.UPSTREAM, sp.WEIGHTS, device="cpu", nthreads=16)
    cases = sp.e1_cases() + sp.e2_cases() + h_cases(a.heldout)
    M = models(a.p2_runs, a.p1_runs, dev)
    labels = {f"{c['set']}|{c['base']}|{c['cond']}": c["labels"] for c in cases}
    (a.out / "labels.json").write_text(json.dumps(labels))
    base, S, num_parity = {}, {}, []
    t0, t_lmp, n_lmp = time.time(), 0.0, 0
    for ci, c in enumerate(cases):
        key = f"{c['set']}|{c['base']}|{c['cond']}"
        if c["set"] in ("E1", "E2"):
            blmp, bp, num_sealed = sp.sealed(c)
        else:
            (blmp, bp), num_sealed = c["sealed"], None
        num = pn.knn_profile(pn.prep(c["x"]), 4, 1)
        if num_sealed is not None:
            num_parity.append(float(np.abs(num - num_sealed).max()))
        z = pl.Own()(c["x"])
        base[key + "::BASE_LMP"], base[key + "::BASE_P"], base[key + "::NUM_knn1_m4"] = blmp, bp, num
        for g in ("MORLET", "STFT"):
            base[key + f"::GO_{g}"] = nc.knn_profile(G.guide_only_features(z, g))
        xt = torch.from_numpy(c["tok"]()).float().to(dev).reshape(21, 225, 896)
        guides = {g: ad.tok_guide(torch.as_tensor(G.series_guide(z, g)).to(dev)) for g in ("MORLET", "STFT")}
        zero = ad.tok_guide(torch.zeros(21, 15, 4 * G.SUB, device=dev))
        for name, (m, gp, kind) in M.items():
            with torch.no_grad():
                d = m.delta(xt, guides[kind] if kind else zero)
                if gp:
                    d = L.centre_views(d)
                xp = xt + d
                s_p = ad.p_scores(xp).cpu().numpy()
            tl = time.time()
            s_l = np.asarray(light.arms(xp.cpu(), None, which=("OEWK",))["OEWK"], float)
            t_lmp += time.time() - tl
            n_lmp += 1
            S.setdefault(name, {})[key + "::P"] = s_p
            S[name][key + "::LMP"] = s_l
        if ci % 10 == 0:
            print(ci, len(cases), key, round(time.time() - t0, 1), flush=True)
    np.savez_compressed(a.out / "baselines.npz", **base)
    for name, d in S.items():
        np.savez_compressed(a.out / f"{name}.npz", **d)
    led = dict(n_series=len(cases), n_models=len(M), lmp_cpu_seconds=t_lmp, lmp_calls=n_lmp, wall_seconds=time.time() - t0,
               num_parity_max_abs_e1=max(num_parity) if num_parity else None, torch=torch.__version__,
               files={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(a.out.glob("*.npz"))})
    (a.out / "score_ledger.json").write_text(json.dumps(led, indent=1))
    print({k: v for k, v in led.items() if k != "files"})


if __name__ == "__main__":
    main()
