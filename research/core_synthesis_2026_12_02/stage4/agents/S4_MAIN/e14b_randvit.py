"""E14b (fix of E14 after S4_REVIEW R1): fully random-initialised ViT-B-16-plus-240 control.
E14 bug: only modules with public reset_parameters() were re-initialised; open_clip Attention keeps in_proj_weight/bias
(Q/K/V) as raw Parameters initialised in the private _reset_parameters() -> they stayed pretrained.
Fix: re-initialise every submodule (reset_parameters() and _reset_parameters()), class/positional embeddings ~ N(0, w^-0.5);
then VERIFY that every parameter on the token path differs from the pretrained value (report any unchanged tensor).
Two seeds (202712070601, 202712070602); cache key includes seed and code version.  Same E12 list / OEWK-P / readout / R.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
from e4_axis_debias import knn_cross  # noqa: E402
from e8_pw_design import pw  # noqa: E402

R = 400
HERE = Path(__file__).resolve().parent
VERSION = "e14b-v1"
SEEDS = (202712070601, 202712070602)
_ENC = {}


def rand_vit(seed):
    if seed in _ENC:
        return _ENC[seed]
    import torch
    import s2_fork_encoder as fe
    enc = fe.ForkEncoder(lab.WEIGHTS, device="mps", bs=64)
    v = enc.visual
    before = {n: p.detach().clone().cpu() for n, p in v.named_parameters()}
    torch.manual_seed(seed)
    with torch.no_grad():
        for m in v.modules():
            if m is v:
                continue
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()
            if hasattr(m, "_reset_parameters"):
                m._reset_parameters()
        w = v.class_embedding.shape[-1]
        v.class_embedding.copy_(torch.randn_like(v.class_embedding) * w ** -0.5)
        v.positional_embedding.copy_(torch.randn_like(v.positional_embedding) * w ** -0.5)
    enc._pos = {}
    unchanged = []
    for n, p in v.named_parameters():
        b = before[n]
        if torch.equal(b, p.detach().cpu()):
            # bias vectors legitimately re-initialised to the same constant (e.g. zeros / ones for LayerNorm) are allowed
            const = float(b.flatten()[0])
            if not torch.all(b == const):
                unchanged.append(n)
    rep = {"seed": seed, "n_params": len(before), "unchanged_nonconstant": unchanged}
    (HERE / f"e14b_reset_check_{seed}.json").write_text(json.dumps(rep, indent=1))
    print("reset check", rep["seed"], "unchanged non-constant tensors:", unchanged[:10], flush=True)
    _ENC[seed] = enc
    return enc


def rv_tokens(imgs, seed):
    key = hashlib.sha256(np.ascontiguousarray(imgs).view(np.uint8)).hexdigest()[:24]
    f = lab.CACHE / f"rv12_{VERSION}_{seed}_{key}.npy"
    if f.exists():
        return np.load(f)
    import torch
    t0 = time.perf_counter()
    out = rand_vit(seed).tokens(imgs, layers=(12,))[12].detach().float().cpu().numpy().reshape(len(imgs), 225, -1).astype(np.float16)
    torch.mps.synchronize()
    np.save(f, out)
    with open(lab.LEDGER, "a") as fh:
        fh.write(json.dumps({"agent": "S4_MAIN", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             "purpose": f"E14b fully random ViT control seed {seed}", "n_forward": int(len(imgs)),
                             "gpu_seconds": round(time.perf_counter() - t0, 3), "device": "mps",
                             "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
                             "inputs_sha256": key[:16], "status": "ok"}) + "\n")
    return out


def main():
    lst = pd.read_csv(HERE / "e12_list.csv")
    base = pd.read_csv(HERE / "e12_deva_ucr.csv").set_index("series")
    rows = []
    for _, r in lst.iterrows():
        nm = r["name"]
        if nm not in base.index:
            continue
        x, y, tr = lab.load_tsbad(nm)
        T = len(x)
        z = lab.own(x)
        st = lab.starts_of(T, 240, 60)
        imgs = np.stack([lab.draw(z[a:a + 240]) for a in st]).astype(np.uint8)
        n = len(st)
        ref = np.arange(n) if n <= R else np.unique(np.linspace(0, n - 1, R).round().astype(int))
        ex = lab.overlap_excl(st, 240)[:, ref]
        row = {"series": nm, "group": r["group_id"], "T": T}
        for a in ("X12", "PW12"):
            for k in ("VUS_PR", "AUC_PR", "top1"):
                row[f"{a}|{k}"] = base.loc[nm, f"{a}|{k}"]
        for seed in SEEDS:
            rv = rv_tokens(imgs, seed).astype(np.float32)
            for a, F_ in ((f"RV{seed % 10}", rv), (f"RV{seed % 10}_PW", pw(rv, .1))):
                g_ = knn_cross(F_, F_[ref], ex, k=3)
                sc = lab.readout(g_, st, T, 240)
                for k, v in lab.metrics(sc, y).items():
                    row[f"{a}|{k}"] = v
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k == "series"}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(HERE / "e14b_randvit.csv", index=False)


if __name__ == "__main__":
    main()
