"""Issue #91 R3 runner (PROTOCOL.md). Render -> dedupe -> encode (frozen CLIP, CPU) -> score M0 / OEWK / REF -> stitched vectors.
LABEL-FREE: never reads event positions (meta is written for r3_metrics.py only).
Usage: python r3_run.py <smoke|1|2> <VLM4TS_src_dir> <weights.pt> <out_dir>"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r3_common as rc  # noqa: E402

STAGE, SRC, WEIGHTS, OUT = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(), Path(sys.argv[4]).resolve()
WEIGHTS_SHA = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
OVL = 3
BS = 32
NTHREADS = 8
DEVICE = os.environ.get("R3_DEVICE", "cpu")   # Amendment A1: "cuda" on kuo for Stage 2; tokens are moved to CPU for scoring


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- render (worker side)
def render_base(args):
    gen, seed, stage, out_dir = args
    t0 = time.time()
    C, meta = rc.conditions(gen, seed, stage)
    uniq, index, keys = [], {}, {}
    for name, (x, mode, ref) in C.items():
        ids = []
        for im in rc.render(x, mode, ref):
            k = hashlib.sha1(im.tobytes()).hexdigest()
            if k not in keys:
                keys[k] = len(uniq)
                uniq.append(im)
            ids.append(keys[k])
        index[name] = {"ids": ids, "mode": mode}
    p = Path(out_dir) / "img" / f"{gen}_{seed}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, imgs=np.stack(uniq))
    (Path(out_dir) / "img" / f"{gen}_{seed}.json").write_text(json.dumps({"index": index}))
    mp_ = Path(out_dir) / "meta" / f"{gen}_{seed}.json"
    mp_.parent.mkdir(parents=True, exist_ok=True)
    mp_.write_text(json.dumps(meta))
    return gen, seed, len(uniq), sum(len(v["ids"]) for v in index.values()), round(time.time() - t0, 1)


# ---------------------------------------------------------------- model + scoring (main side)
def setup():
    import torch
    torch.set_num_threads(NTHREADS)
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(SRC))
    import open_clip
    import models.model_utils as mu
    from models.clip_vision import multi_scale_aggregation
    from models.model_utils import patch_scale
    import ast
    text = (SRC / "models" / "model_utils.py").read_text()
    node = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "harmonic_aggregation"][0]
    seg = ast.get_source_segment(text, node)
    assert seg.count("torch.isin(idx+1, mask_patch)") == 1
    exec(compile(seg.replace("torch.isin(idx+1, mask_patch)", "torch.isin(idx, mask_patch)")
                 .replace("def harmonic_aggregation", "def harmonic_fixed"), "hf", "exec"), mu.__dict__)
    assert sha(WEIGHTS) == WEIGHTS_SHA
    vision_cfg = {"output_tokens": True, "width": 896, "image_size": 240, "layers": 12, "patch_size": 16}
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-16-plus-240", pretrained=str(WEIGHTS), vision_cfg=vision_cfg)
    model.eval()
    model.to(DEVICE)
    return torch, mu, multi_scale_aggregation, patch_scale(image_size=(240, 240)), model


def make_scorer(torch, mu, msa, MASK):
    import torch.nn.functional as F

    def member(mask):
        m = mask.T.long()
        A = torch.zeros(225, m.shape[0], dtype=torch.bool)
        for r in range(m.shape[0]):
            A[m[r], r] = True
        return A

    def harmonic_fast(sim, A):
        inv = 1.0 / sim.double()
        num = A.sum(1).double()
        den = torch.where(A.unsqueeze(0), inv.unsqueeze(1), torch.zeros((), dtype=torch.float64)).sum(-1)
        return (num / den).view(-1, 15, 15)

    def medref(Z, sets, memZ=None):
        zq = F.normalize(Z, dim=-1)
        out, cache = [], {}
        for i, S in enumerate(sets):
            key = tuple(S)
            if key not in cache:
                src = Z[list(S)] if memZ is None else memZ
                cache[key] = F.normalize(torch.median(src, dim=0).values, dim=-1)
            out.append(0.5 * (1.0 - zq[i] @ cache[key].T).min(dim=1).values)
        return torch.stack(out)

    def pairdist(Z):
        z = F.normalize(Z, dim=-1)
        n, N, Dm = z.shape
        flat = z.reshape(n * N, Dm)
        return torch.stack([0.5 * (1.0 - (z[i] @ flat.T).view(N, n, N).max(dim=2).values) for i in range(n)])

    def ostat(Dt, allowed, k):
        out = []
        for i, S in enumerate(allowed):
            v = Dt[i][:, list(S)]
            out.append(torch.kthvalue(v, min(k, v.shape[1]), dim=1).values)
        return torch.stack(out)

    def fuse(sc, Am):
        n = sc["P"].shape[0]
        maps = []
        for i in range(0, n, 25):
            l2 = harmonic_fast(sc["L"][i:i + 25], Am["L"])
            m2 = harmonic_fast(sc["M"][i:i + 25], Am["M"])
            p2 = sc["P"][i:i + 25].reshape(-1, 15, 15)
            fz = torch.nan_to_num((l2 + m2 + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
            maps.append(F.interpolate(fz.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).numpy())
        return mu.stitch_anomaly_maps(np.concatenate(maps, 0), 4, 0.25)

    def scales(P):
        L, M, Lm, Mm = msa(P, 16, MASK)
        return {"L": L, "M": M, "P": P}, {"L": member(Lm), "M": member(Mm)}

    def arms(P, bankP):
        Z, Am = scales(P)
        Zb, _ = scales(bankP)
        n = P.shape[0]
        ids = list(range(n))
        V = [[j for j in ids if abs(i - j) > OVL] for i in ids]
        sc = {"M0": {}, "OEWK": {}, "REF": {}}
        for s in ("L", "M", "P"):
            sc["M0"][s] = medref(Z[s], [ids] * n)
            sc["REF"][s] = medref(Z[s], [ids] * n, memZ=Zb[s])
            Dt = pairdist(Z[s])
            sc["OEWK"][s] = ostat(Dt, V, 3)
            del Dt
        return {a: np.asarray(fuse(v, Am), dtype=np.float64) for a, v in sc.items()}

    return arms, harmonic_fast, member, scales, fuse


def encode(torch, model, imgs_u8):
    out = []
    with torch.inference_mode():
        for i in range(0, len(imgs_u8), BS):
            x = torch.from_numpy(np.ascontiguousarray(imgs_u8[i:i + BS])).float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
            out.append(model.encode_image(x.to(DEVICE))[1].float().cpu())
    return torch.cat(out)


def gates(torch, mu, msa, MASK, model, arms_fn, harmonic_fast, member, scales, fuse):
    import matplotlib
    matplotlib.use("Agg")
    from preprocessing.draw_image import draw_image
    g = {"R0": {}}
    tmp = OUT / "_tmp"
    for gen in rc.GENERATORS:
        x = rc.base_series(gen, rc.SMOKE_SEED)
        z = rc.norm_windows(x, "OWN")[7]
        up, _ = draw_image("x", str(tmp), z, np.arange(420, 660), None, True, False, (240, 240), 100, rc.PLOT, "line")
        g["R0"][gen] = int(np.abs(np.rint(np.asarray(up) * 255).astype(int)[0] - rc.draw(z, 420).astype(int)).max())
    C, _ = rc.conditions("AR2", rc.SMOKE_SEED, 1)
    imgs = np.stack(rc.render(C["W_SPIKE4"][0], "OWN"))
    bank = np.stack(rc.render(C["BANK_OWN"][0], "OWN"))
    P = encode(torch, model, imgs)
    Pb = encode(torch, model, bank)
    Z, Am = scales(P)
    L, M, Lm, Mm = msa(P, 16, MASK)
    n = P.shape[0]
    mem = {k: {"s": t} for k, t in (("L", L), ("M", M), ("P", P.unsqueeze(2)))}
    ml = mu.few_shot(mem["L"], L, ["s"] * n)
    mm = mu.few_shot(mem["M"], M, ["s"] * n)
    mp_ = mu.few_shot(mem["P"], P, ["s"] * n)
    hw = (n, 15, 15)
    hl, hm = mu.harmonic_fixed(hw, ml, Lm), mu.harmonic_fixed(hw, mm, Mm)
    g["G1"] = max(float((hl - harmonic_fast(ml, member(Lm))).abs().max()), float((hm - harmonic_fast(mm, member(Mm))).abs().max()))
    import torch.nn.functional as F
    fz = torch.nan_to_num((hl + hm + mp_.view(n, 15, 15)) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
    up_vec = mu.stitch_anomaly_maps(F.interpolate(fz.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).numpy(), 4, 0.25)
    a = arms_fn(P, Pb)
    g["G2"] = float(np.max(np.abs(a["M0"] - up_vec)))
    g["G3"] = bool(all(np.isfinite(v).all() and v.shape == (rc.T,) for v in a.values()))
    ok = all(v == 0 for v in g["R0"].values()) and g["G1"] <= 1e-9 and g["G2"] <= 1e-6 and g["G3"]
    return ok, g


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch, mu, msa, MASK, model = setup()
    arms_fn, harmonic_fast, member, scales, fuse = make_scorer(torch, mu, msa, MASK)
    ok, g = gates(torch, mu, msa, MASK, model, arms_fn, harmonic_fast, member, scales, fuse)
    print("GATES", ok, json.dumps(g), flush=True)
    if not ok:
        (OUT / "gate.json").write_text(json.dumps({"status": "TECH_STOP", **g}, indent=1))
        sys.exit(7)
    if STAGE == "smoke":
        bases = [("AR2", rc.SMOKE_SEED)]
        stage = 1
    else:
        stage = int(STAGE)
        bases = [(gname, s) for gname in rc.GENERATORS for s in rc.BASE_SEEDS]
        if stage == 2:
            lab = json.loads((OUT.parent / "stage1" / "labels_stage1.json").read_text())
            if not lab.get("stage2_trigger"):
                print("STAGE2_NOT_TRIGGERED", flush=True)
                sys.exit(3)
        claim = OUT / "stage.claim"
        if claim.exists():
            print("ALREADY_RUN", flush=True)
            sys.exit(2)
        claim.write_text(time.strftime("%FT%TZ", time.gmtime()))
    import multiprocessing as mp
    tr = time.time()
    with mp.get_context("spawn").Pool(8) as pool:
        res = pool.map(render_base, [(gname, s, stage, str(OUT)) for gname, s in bases], chunksize=1)
    t_render = time.time() - tr
    print("RENDER_DONE", len(res), "unique", sum(r[2] for r in res), "total", sum(r[3] for r in res), round(t_render, 1), flush=True)
    sd = OUT / "scores"
    sd.mkdir(exist_ok=True)
    timing = {}
    n_enc = 0
    for gname, s in bases:
        tb = time.time()
        imgs = np.load(OUT / "img" / f"{gname}_{s}.npz")["imgs"]
        index = json.loads((OUT / "img" / f"{gname}_{s}.json").read_text())["index"]
        P_all = encode(torch, model, imgs)
        n_enc += len(imgs)
        te = time.time() - tb
        out = {}
        for name, v in index.items():
            if name.startswith("BANK_"):
                continue
            mode = v["mode"]
            bank = index["BANK_" + ("OWN" if mode in ("OWN", "FULLFIX", "DTFIX") else mode)]["ids"]
            a = arms_fn(P_all[v["ids"]], P_all[bank])
            for arm, vec in a.items():
                assert np.isfinite(vec).all() and vec.shape == (rc.T,)
                out[f"{name}#{arm}"] = vec
        np.savez(sd / f"{gname}_{s}.npz", **out)
        timing[f"{gname}_{s}"] = {"unique_images": int(len(imgs)), "encode_s": round(te, 1), "score_s": round(time.time() - tb - te, 1)}
        print(gname, s, timing[f"{gname}_{s}"], round(time.time() - t0, 1), flush=True)
    man = {p.name: sha(p) for p in sorted(sd.glob("*.npz"))}
    summ = {"stage": STAGE, "gates": g, "n_bases": len(bases), "encodes": n_enc, "render_s": round(t_render, 1),
            "wall_s": round(time.time() - t0, 1), "timing": timing, "scores_manifest": man,
            "runner_sha256": sha(Path(__file__)), "common_sha256": sha(HERE / "r3_common.py"), "weights_sha256": WEIGHTS_SHA,
            "torch_threads": NTHREADS, "device": DEVICE}
    (OUT / "run_summary.json").write_text(json.dumps(summ, indent=1))
    print("R3_RUN_DONE", STAGE, n_enc, round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
