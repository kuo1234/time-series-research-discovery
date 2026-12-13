"""E14 (exploratory, DEV-A UCR list of E12, 76 series / 18 groups): what does pretrained CLIP contribute once the token
geometry is normalised?  Same OEWK-P cross matching / readout / R<=400 refs / overlap exclusion for every arm.
  X12, PW12         pretrained CLIP layer 12 raw / per-position-centred + ZCA (cached from E12)
  PIX, PIX_PW       raw 16x16 pixel patches (256-d, line = positive mass) raw / PW
  RV12, RV12_PW     randomly initialised ViT-B-16-plus-240 (same architecture, torch seed 202712060601), layer 12
Random ViT: every Linear/Conv/LayerNorm reset_parameters(); class/positional embedding ~ N(0, width^-0.5) as open_clip init.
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
from e2_repr import pix_tokens  # noqa: E402
from e4_axis_debias import knn_cross  # noqa: E402
from e8_pw_design import pw  # noqa: E402

R = 400
HERE = Path(__file__).resolve().parent
_RV = None


def rand_vit():
    global _RV
    if _RV is None:
        import torch
        import s2_fork_encoder as fe
        enc = fe.ForkEncoder(lab.WEIGHTS, device="mps", bs=64)
        torch.manual_seed(202712060601)
        v = enc.visual
        for m in v.modules():
            if hasattr(m, "reset_parameters") and m is not v:
                m.reset_parameters()
        w = v.class_embedding.shape[-1]
        with torch.no_grad():
            v.class_embedding.copy_(torch.randn_like(v.class_embedding) * w ** -0.5)
            v.positional_embedding.copy_(torch.randn_like(v.positional_embedding) * w ** -0.5)
        enc._pos = {}
        _RV = enc
    return _RV


def rv_tokens(imgs):
    key = hashlib.sha256(np.ascontiguousarray(imgs).view(np.uint8)).hexdigest()[:24]
    f = lab.CACHE / f"rv12_{key}.npy"
    if f.exists():
        return np.load(f)
    import torch
    t0 = time.perf_counter()
    out = rand_vit().tokens(imgs, layers=(12,))[12].detach().float().cpu().numpy().reshape(len(imgs), 225, -1).astype(np.float16)
    torch.mps.synchronize()
    np.save(f, out)
    with open(lab.LEDGER, "a") as fh:
        fh.write(json.dumps({"agent": "S4_MAIN", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "purpose": "E14 random-init ViT control",
                             "n_forward": int(len(imgs)), "gpu_seconds": round(time.perf_counter() - t0, 3), "device": "mps",
                             "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16], "inputs_sha256": key[:16], "status": "ok"}) + "\n")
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
        px = pix_tokens(imgs)
        rv = rv_tokens(imgs).astype(np.float32)
        for a, F_ in (("PIX", px), ("PIX_PW", pw(px, .1)), ("RV12", rv), ("RV12_PW", pw(rv, .1))):
            g_ = knn_cross(F_, F_[ref], ex, k=3)
            sc = lab.readout(g_, st, T, 240)
            for k, v in lab.metrics(sc, y).items():
                row[f"{a}|{k}"] = v
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if "VUS" in k or k == "series"}), flush=True)
        rows.append(row)
        pd.DataFrame(rows).to_csv(HERE / "e14_controls.csv", index=False)


if __name__ == "__main__":
    main()
