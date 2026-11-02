"""E-ENC encoder-swap arms (E_ENC_PROTOCOL.md section 3). The ViT4TS pipeline is held fixed and only the source of the
15x15 patch tokens changes:
  RVIT  open_clip ViT-B-16-plus-240, same vision_cfg, RANDOM init (torch.manual_seed(20261029)), no pretrained weights
  PIX   raw 16x16x3 pixel patches of the SAME rendered image (768-d), row-major like ViT tokens
  RAWV  raw values of the same window (upstream preprocess_time_series: detrend + global min-max), patch column c =
        values [16c, 16c+16) of the 240-point window; every row of column c carries that 16-d segment
Downstream, identical to the FIXED arm: L/M tokens = upstream clip_vision.multi_scale_aggregation (3x3 / 2x2 mean
pooling of patch tokens), per-position median memory over all windows of the series (cached once; Amendment 3 of
E-EXPAND, bit-identical), upstream few_shot (min cosine), harmonic aggregation with isin(idx) (FIXED), (L+M+P)/3,
nan_to_num, bilinear 240x240, upstream stitch_anomaly_maps(4, 0.25).
Harness gate HARNESS: the same code with CLIP tokens must reproduce the saved FIXED scores (max|d| <= 1e-6).
Usage: python ee_arms.py <RUN> <OUT> <group> [HARNESS]
"""
import ast, json, os, pathlib, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, pandas as pd, torch, torch.nn.functional as F

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve(); G = sys.argv[3]
HARNESS = len(sys.argv) > 4 and sys.argv[4] == "HARNESS"
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import ex_sets
SRC = RUN / "VLM4TS" / "src"; os.chdir(SRC); sys.path.insert(0, str(SRC))
import models.model_utils as mu
from models.clip_vision import CLIP_AD, multi_scale_aggregation
from models.model_utils import patch_scale
from preprocessing.preprocess import preprocess_time_series
import open_clip

_text = (SRC / "models" / "model_utils.py").read_text()
_node = [n for n in ast.parse(_text).body if isinstance(n, ast.FunctionDef) and n.name == "harmonic_aggregation"][0]
_seg = ast.get_source_segment(_text, _node)
assert _seg.count("torch.isin(idx+1, mask_patch)") == 1
exec(compile(_seg.replace("torch.isin(idx+1, mask_patch)", "torch.isin(idx, mask_patch)").replace("def harmonic_aggregation", "def harmonic_fixed"), "hf", "exec"), mu.__dict__)
harmonic_fixed = mu.__dict__["harmonic_fixed"]
DEV = torch.device("cuda"); MASK = patch_scale(image_size=(240, 240)); BS = 25; SEED = 20261029
VCFG = {"output_tokens": True, "width": 896, "image_size": 240, "layers": 12, "patch_size": 16}

def pipeline(P, f):
    """P: [n, 225, D] patch tokens on DEV -> stitched FIXED-style score vector (window space)."""
    L, M, Lm, Mm = multi_scale_aggregation(P, 16, MASK); P = P.unsqueeze(2); n = P.shape[0]
    memL, memM, memP = ({f: torch.median(t, dim=0).values.unsqueeze(0)} for t in (L, M, P))
    maps = []
    for i in range(0, n, BS):
        Lb, Mb, Pb = L[i:i + BS], M[i:i + BS], P[i:i + BS]; b = Lb.shape[0]; hw = (b, 15, 15)
        ml = mu.few_shot(memL, Lb, [f] * b); mm = mu.few_shot(memM, Mb, [f] * b); mp = mu.few_shot(memP, Pb, [f] * b)
        l2 = harmonic_fixed(hw, ml, Lm).to(DEV); m2 = harmonic_fixed(hw, mm, Mm).to(DEV); mp2 = mp.reshape(hw).to(DEV)
        fused = torch.nan_to_num((l2 + m2 + mp2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
        maps.append(F.interpolate(fused.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy())
    return mu.stitch_anomaly_maps(np.concatenate(maps, 0), 4, 0.25)

def vit_tokens(model, imgs):
    out = []
    with torch.no_grad():
        for i in range(0, imgs.shape[0], BS):
            x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + BS])).float().to(DEV)
            _, t = model.encode_image(x); out.append(t)
    return torch.cat(out)

def pix_tokens(imgs):
    x = torch.from_numpy(np.ascontiguousarray(imgs)).float()                  # [n,3,240,240]
    n = x.shape[0]
    return x.reshape(n, 3, 15, 16, 15, 16).permute(0, 2, 4, 1, 3, 5).reshape(n, 225, 768).to(DEV)

def rawv_tokens(v, n):
    w = np.stack([v[i * 60:i * 60 + 240] for i in range(n)])                     # [n,240]
    seg = torch.from_numpy(w.reshape(n, 15, 16)).float()                          # [n,15 cols,16]
    return seg.unsqueeze(1).expand(n, 15, 15, 16).reshape(n, 225, 16).contiguous().to(DEV)

def main():
    t0 = time.time(); torch.manual_seed(SEED)
    rvit, _, _ = open_clip.create_model_and_transforms("ViT-B-16-plus-240", pretrained=None, vision_cfg=VCFG)
    rvit = rvit.to(DEV).eval()
    clip = CLIP_AD(model_name="ViT-B-16-plus-240", device=DEV).eval() if HARNESS else None
    if HARNESS:
        jobs = [("YAHOOA3", f) for f in ("A3Benchmark-TS2", "A3Benchmark-TS4")]
        ref = lambda f: np.load(RUN / "e_align_20261027" / "scores" / "A3_w240" / f"{f}.npz")["FIXED"]
    else:
        jobs = ex_sets.members(RUN, G)
    d = OUT / "arms" / G; d.mkdir(parents=True, exist_ok=True); rec = {}
    for ds, f in jobs:
        rd = (RUN / "VLM4TS" / "results" / ds / f) if HARNESS else ex_sets.render_dir(RUN, G, ds, f)
        imgs = np.load(rd / f"{f}_line_img.npy", mmap_mode="r"); n = imgs.shape[0]
        data = RUN / "VLM4TS" / "data" / "raw" if HARNESS else ex_sets.data_dir(RUN, G)
        v = preprocess_time_series(pd.read_csv(data / f"{f}.csv")["value"].tolist()); T = len(v)
        assert n == int((T - 240) / 60) + 1, (f, n, T)
        with torch.no_grad():
            if HARNESS:
                c = pipeline(vit_tokens(clip.model, imgs), f); r = ref(f)
                rec[f] = {"clip_vs_saved_FIXED_max_abs": float(np.max(np.abs(c - r))) if c.shape == r.shape else float("inf")}
                print(f, rec[f], flush=True); continue
            out = {"RVIT": pipeline(vit_tokens(rvit, imgs), f), "PIX": pipeline(pix_tokens(imgs), f), "RAWV": pipeline(rawv_tokens(v, n), f)}
        np.savez(d / f"{f}.npz", **out); rec[f] = {"windows": n}; print(f, n, round(time.time() - t0, 1), flush=True)
        torch.cuda.empty_cache()
    ok = all(r.get("clip_vs_saved_FIXED_max_abs", 0) <= 1e-6 for r in rec.values())
    (OUT / f"arms_{'HARNESS' if HARNESS else G}.json").write_text(json.dumps({"group": G, "harness": HARNESS, "pass": ok, "wall_s": round(time.time() - t0, 1), "series": rec}, indent=1))
    print("ARMS", G, "HARNESS" if HARNESS else "", "pass" if ok else "FAIL", round(time.time() - t0, 1))
    sys.exit(0 if ok else 7)

if __name__ == "__main__":
    main()
