"""SYN-1 GPU scorer (SYN1_PROTOCOL.md section 3). Encoders: CLIP (FIXED), RVIT, PIX -- token functions and downstream
pipeline copied from e_enc/ee_arms.py; the ONLY change is an optional memory-token argument:
  memory a (transductive, = E-ENC): per-position median over all windows of the evaluated series itself
  memory b (normal-only): per-position median over all windows of the disjoint same-generator segment <c>_s<ss>_MEM
Gate MEMGATE (before any SYN series): on Yahoo A3 TS2/TS4 (DEV) the CLIP path must reproduce the saved E-ALIGN FIXED
scores (max|d| <= 1e-6) and pipeline(P, f, mem=P) must equal pipeline(P, f) exactly (max|d| == 0).
Usage: python syn1_score.py <RUN> <SYN_ROOT> <OUT>
"""
import ast, json, os, pathlib, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, pandas as pd, torch, torch.nn.functional as F

RUN = pathlib.Path(sys.argv[1]).resolve(); SYN = pathlib.Path(sys.argv[2]).resolve(); OUT = pathlib.Path(sys.argv[3]).resolve()
SRC = RUN / "VLM4TS" / "src"; os.chdir(SRC); sys.path.insert(0, str(SRC))
import models.model_utils as mu
from models.clip_vision import CLIP_AD, multi_scale_aggregation
from models.model_utils import patch_scale
import open_clip

_text = (SRC / "models" / "model_utils.py").read_text()
_node = [n for n in ast.parse(_text).body if isinstance(n, ast.FunctionDef) and n.name == "harmonic_aggregation"][0]
_seg = ast.get_source_segment(_text, _node)
assert _seg.count("torch.isin(idx+1, mask_patch)") == 1
exec(compile(_seg.replace("torch.isin(idx+1, mask_patch)", "torch.isin(idx, mask_patch)").replace("def harmonic_aggregation", "def harmonic_fixed"), "hf", "exec"), mu.__dict__)
harmonic_fixed = mu.__dict__["harmonic_fixed"]
DEV = torch.device("cuda"); MASK = patch_scale(image_size=(240, 240)); BS = 25; SEED = 20261029
VCFG = {"output_tokens": True, "width": 896, "image_size": 240, "layers": 12, "patch_size": 16}

def pipeline(P, f, mem=None):
    L, M, Lm, Mm = multi_scale_aggregation(P, 16, MASK); P = P.unsqueeze(2); n = P.shape[0]
    if mem is None:
        memL, memM, memP = ({f: torch.median(t, dim=0).values.unsqueeze(0)} for t in (L, M, P))
    else:
        mL, mM, _, _ = multi_scale_aggregation(mem, 16, MASK)
        memL, memM, memP = ({f: torch.median(t, dim=0).values.unsqueeze(0)} for t in (mL, mM, mem.unsqueeze(2)))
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
    x = torch.from_numpy(np.ascontiguousarray(imgs)).float(); n = x.shape[0]
    return x.reshape(n, 3, 15, 16, 15, 16).permute(0, 2, 4, 1, 3, 5).reshape(n, 225, 768).to(DEV)

def main():
    t0 = time.time(); torch.manual_seed(SEED)
    rvit, _, _ = open_clip.create_model_and_transforms("ViT-B-16-plus-240", pretrained=None, vision_cfg=VCFG); rvit = rvit.to(DEV).eval()
    clip = CLIP_AD(model_name="ViT-B-16-plus-240", device=DEV).eval()
    gate = {}
    with torch.no_grad():
        for f in ("A3Benchmark-TS2", "A3Benchmark-TS4"):
            imgs = np.load(RUN / "VLM4TS" / "results" / "YAHOOA3" / f / f"{f}_line_img.npy", mmap_mode="r")
            P = vit_tokens(clip.model, imgs); a = pipeline(P, f); b = pipeline(P, f, mem=P)
            r = np.load(RUN / "e_align_20261027" / "scores" / "A3_w240" / f"{f}.npz")["FIXED"]
            gate[f] = {"clip_vs_saved_FIXED": float(np.max(np.abs(a - r))), "mem_self_vs_default": float(np.max(np.abs(a - b)))}
    ok = all(v["clip_vs_saved_FIXED"] <= 1e-6 and v["mem_self_vs_default"] == 0.0 for v in gate.values())
    (OUT).mkdir(parents=True, exist_ok=True); (OUT / "memgate.json").write_text(json.dumps({"pass": ok, "series": gate}, indent=1))
    print("MEMGATE", ok, gate, flush=True)
    if not ok: sys.exit(7)
    m = pd.read_csv(SYN / "data" / "raw" / "datasets_multivariate.csv", header=None, names=["d", "files"])
    d_out = OUT / "scores"; d_out.mkdir(parents=True, exist_ok=True); rec = {}
    for r in m.itertuples():
        ds = r.d.strip(); files = list(ast.literal_eval(r.files)); rd = SYN / "VLM4TS" / "results" / ds
        for memf in [x for x in files if x.endswith("_MEM")]:
            stem = memf[:-4]; group = [x for x in files if x.startswith(stem + "_") and not x.endswith("_MEM")]
            with torch.no_grad():
                mimg = np.load(rd / memf / f"{memf}_line_img.npy", mmap_mode="r")
                MT = {"FIXED": vit_tokens(clip.model, mimg), "RVIT": vit_tokens(rvit, mimg), "PIX": pix_tokens(mimg)}
                for f in group:
                    imgs = np.load(rd / f / f"{f}_line_img.npy", mmap_mode="r")
                    TK = {"FIXED": vit_tokens(clip.model, imgs), "RVIT": vit_tokens(rvit, imgs), "PIX": pix_tokens(imgs)}
                    out = {}
                    for a, P in TK.items():
                        out[f"{a}_a"] = pipeline(P, f); out[f"{a}_b"] = pipeline(P, f, mem=MT[a])
                    np.savez(d_out / f"{f}.npz", **out); rec[f] = {"windows": int(imgs.shape[0])}
                del MT; torch.cuda.empty_cache()
            print(stem, len(group), round(time.time() - t0, 1), flush=True)
    (OUT / "score_SYN.json").write_text(json.dumps({"pass": True, "n": len(rec), "wall_s": round(time.time() - t0, 1), "series": rec}, indent=1))
    print("SCORE_SYN", len(rec), round(time.time() - t0, 1))

if __name__ == "__main__":
    main()
