"""P3 phase A: readout decomposition on EXISTING checkpoints and caches (0 encode, 0 training).  Run on kuo (GPU).
usage: python p3_readout_diag.py <out_dir>
Token sets: VAL (P1 val events + val normals, train generators), E1, E2 (exposed), H1, H2 (P2 held-out, now exposed: development only).
Models (token transforms): BASE (frozen tokens), P1NONE s0-2 (=A1), P2 A2/A3/A4 s0-2, A4 residual-scaled x + a*delta (a = 0.25, 0.5, 0.75).
Readouts through the parity-tested lmp_torch path: LMP, L, M, P3 (single scales through the same fuse/upsample/top-k/stitch).
Writes scores/<model>_s<seed>.npz with keys '<set>|<base>|<cond>::<readout>', baselines.npz (BASE_LMP via lmp_torch, NUM_knn1_m4,
GO_STFT, SPEC_CENT), labels.json."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import adapter as ad
import guides as G
import lmp_torch as LT
import numeric_controls as nc
import p2_lib as L2
import p2_score as ps
import p2x_numeric as pn
import score_pilot as sp
import train as p1
import freq_controls as fc
from i96_core import pl

DEV = "cuda"
HOME = Path.home()
P2RUNS = HOME / "i98_adapter" / "p2" / "runs"
P1RUNS = HOME / "i98_adapter" / "pilot" / "runs"
HELD = HOME / "i98_adapter" / "p2" / "heldout"
ALPHAS = (0.25, 0.5, 0.75)


def val_cases():
    meta = json.loads((p1.DATA / "events_meta.json").read_text())
    vmeta = [m for m in meta if m["split"] == "val"]
    va = p1.load_events("val", "cpu")
    out = []
    for i, m in enumerate(vmeta):
        out.append(dict(set="VAL", base=f"V{m['event_id']}", cond=f"{m['family']}", z=va.z[i], x=None, labels=m["labels"],
                        tok=lambda i=i: va.tok[i].float().numpy()))
    vn = p1.load_normals("val", "cpu")
    for i, nm in enumerate(vn.names):
        out.append(dict(set="VAL", base=f"N{nm}", cond="N0", z=vn.z[i], x=None, labels={"T": 1440, "kind": "normal", "events": []},
                        tok=lambda i=i: vn.tok[i].float().numpy()))
    return out


def models():
    M = {"BASE_s0": (None, 1.0)}
    for s in range(3):
        m = ad.Adapter(din=4 * G.SUB).to(DEV)
        m.load_state_dict(torch.load(P1RUNS / f"NONE_s{s}.pt", map_location=DEV))
        M[f"P1NONE_s{s}"] = ((m.eval(), False), 1.0)
        for arm in ("A2", "A3", "A4"):
            m = ad.Adapter(din=4 * G.SUB).to(DEV)
            m.load_state_dict(torch.load(P2RUNS / f"{arm}_s{s}.pt", map_location=DEV))
            gp = L2.ARMS[arm][1]
            M[f"{arm}_s{s}"] = ((m.eval(), gp), 1.0)
            if arm == "A4":
                for a in ALPHAS:
                    M[f"A4a{int(a * 100):02d}_s{s}"] = ((m, gp), a)
    return M


def main():
    out = Path(sys.argv[1])
    (out / "scores").mkdir(parents=True, exist_ok=True)
    cases = val_cases() + sp.e1_cases() + sp.e2_cases() + ps.h_cases(HELD)
    M = models()
    zero = ad.tok_guide(torch.zeros(21, 15, 4 * G.SUB, device=DEV))
    labels, base, S = {}, {}, {}
    t0 = time.time()
    for ci, c in enumerate(cases):
        key = f"{c['set']}|{c['base']}|{c['cond']}"
        assert key not in labels, key
        labels[key] = c["labels"]
        z = c["z"] if c.get("z") is not None else pl.Own()(c["x"])
        xt = torch.from_numpy(c["tok"]()).float().to(DEV).reshape(21, 225, 896)
        for name, (mg, a) in M.items():
            with torch.no_grad():
                if mg is None:
                    xp = xt
                else:
                    m, gp = mg
                    d = m.delta(xt, zero)
                    d = L2.centre_views(d) if gp else d
                    xp = xt + a * d
                R = LT.all_readouts(xp.double())
            for ro, v in R.items():
                S.setdefault(name, {})[f"{key}::{ro}"] = v.cpu().numpy()
        base[key + "::BASE_LMP"] = S["BASE_s0"][key + "::LMP"]
        if c["x"] is not None:
            base[key + "::NUM_knn1_m4"] = pn.knn_profile(pn.prep(c["x"]), 4, 1)
            base[key + "::SPEC_CENT"] = fc.spec_centroid(c["x"])
        else:          # VAL: raw x not kept in the P1 cache -> controls on the OWN series z (affine image of detrended x)
            base[key + "::NUM_knn1_m4"] = pn.knn_profile(pn.prep(z), 4, 1)
            base[key + "::SPEC_CENT"] = fc.spec_centroid(z)
        base[key + "::GO_STFT"] = nc.knn_profile(G.guide_only_features(z, "STFT"))
        if ci % 20 == 0:
            print(ci, len(cases), key, round(time.time() - t0, 1), flush=True)
    (out / "labels.json").write_text(json.dumps(labels))
    np.savez_compressed(out / "scores" / "baselines.npz", **base)
    for name, d in S.items():
        np.savez_compressed(out / "scores" / f"{name}.npz", **d)
    (out / "diag_ledger.json").write_text(json.dumps(dict(n_series=len(cases), n_models=len(M), wall_seconds=time.time() - t0)))
    print("DONE", time.time() - t0)


if __name__ == "__main__":
    main()
