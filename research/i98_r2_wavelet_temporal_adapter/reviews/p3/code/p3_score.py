"""Score H3 with the frozen P3 candidates (P3_PROTOCOL §4-§6).  Run on kuo AFTER selection.json + checkpoints are committed and H3 is built.
usage: python p3_score.py <selection.json> <h3_dir> <out_dir>
Models: C1 = R4@a_R4, C2 = A4@a_A4, R4@1 (R4F), A4@1 (A4F), BASE; readouts LMP and P3 (lmp_torch, float64).
Writes out/scores/<name>_s<seed>.npz, out/scores/baselines.npz (BASE_LMP, NUM_knn1_m4, GO_STFT, SPEC_CENT), out/labels.json, ledger."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import adapter as ad
import freq_controls as fc
import guides as G
import lmp_torch as LT
import numeric_controls as nc
import p2_lib as L
import p2x_numeric as pn
import p3_heldout as h3
from i96_core import pl

DEV = "cuda"
HOME = Path.home()
CK = {"A4": HOME / "i98_adapter" / "p2" / "runs", "R4": HOME / "i98_adapter" / "p3" / "runs"}


def main():
    sel, hd, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]), Path(sys.argv[3])
    (out / "scores").mkdir(parents=True, exist_ok=True)
    plan = json.loads((hd / "plan.json").read_text())["cases"]
    raw = {(c["set"], c["base"], c["cond"]): c for c in h3.all_cases()}
    a_r4, a_a4 = sel["candidates"]["R4"]["chosen_alpha"], sel["candidates"]["A4"]["chosen_alpha"]
    jobs = {"BASE": (None, None, 0.0)}
    for cand, alpha, name in (("R4", a_r4, "C1"), ("A4", a_a4, "C2"), ("R4", 1.0, "R4F"), ("A4", 1.0, "A4F")):
        jobs[name] = (cand, CK[cand], alpha)
    models = {}
    for cand in ("A4", "R4"):
        for s in range(3):
            m = ad.Adapter(din=4 * G.SUB).to(DEV)
            m.load_state_dict(torch.load(CK[cand] / f"{cand}_s{s}.pt", map_location=DEV))
            models[(cand, s)] = m.eval()
    zero = ad.tok_guide(torch.zeros(21, 15, 4 * G.SUB, device=DEV))
    labels, base, S = {}, {}, {}
    t0 = time.time()
    for ci, p in enumerate(plan):
        c = raw[(p["set"], p["base"], p["cond"])]
        assert h3.p2h.raw_sha(c["x"]) == p["raw_sha256"]
        key = f"{p['set']}|{p['base']}|{p['cond']}"
        labels[key] = p["labels"]
        tok = np.load(hd / p["token_file"])
        assert hashlib.sha256((hd / p["token_file"]).read_bytes()).hexdigest() == p["token_sha256"]
        xt = torch.from_numpy(tok).float().to(DEV).reshape(21, 225, 896)
        for name, (cand, _, alpha) in jobs.items():
            for s in ([0] if cand is None else range(3)):
                with torch.no_grad():
                    xp = xt if cand is None else xt + alpha * L.centre_views(models[(cand, s)].delta(xt, zero))
                    m = LT.scale_maps(xp.double())
                    S.setdefault(f"{name}_s{s}", {})[f"{key}::LMP"] = LT.readout(xp.double(), maps=m).cpu().numpy()
                    S[f"{name}_s{s}"][f"{key}::P3"] = LT.readout(xp.double(), LT.READOUTS["P3"], maps=m).cpu().numpy()
        base[key + "::BASE_LMP"] = S["BASE_s0"][key + "::LMP"]
        base[key + "::NUM_knn1_m4"] = pn.knn_profile(pn.prep(c["x"]), 4, 1)
        base[key + "::SPEC_CENT"] = fc.spec_centroid(c["x"])
        base[key + "::GO_STFT"] = nc.knn_profile(G.guide_only_features(pl.Own()(c["x"]), "STFT"))
        if ci % 20 == 0:
            print(ci, len(plan), key, round(time.time() - t0, 1), flush=True)
    B0 = np.load(hd / "base_scores.npz")
    parity = max(float(np.abs(B0[k] - base[k]).max()) for k in B0.files)
    (out / "labels.json").write_text(json.dumps(labels))
    np.savez_compressed(out / "scores" / "baselines.npz", **base)
    for name, d in S.items():
        np.savez_compressed(out / "scores" / f"{name}.npz", **d)
    led = dict(n_series=len(plan), jobs={k: [v[0], v[2]] for k, v in jobs.items()}, wall_seconds=time.time() - t0, base_lmp_parity_vs_build=parity,
               files={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((out / "scores").glob("*.npz"))},
               labels_sha256=hashlib.sha256((out / "labels.json").read_bytes()).hexdigest())
    (out / "score_ledger.json").write_text(json.dumps(led, indent=1))
    print({k: v for k, v in led.items() if k != "files"})


if __name__ == "__main__":
    main()
