"""E-EXPAND ViT4TS scorer (E_EXPAND_PROTOCOL.md; code path identical to e_confirm/ec_score.py). Same code path as e_align_stage1_score.py:
one encoder pass per window, ORIG / FIXED / PONLY from the SAME tokens; upstream modules imported unmodified from
RUN/VLM4TS/src (0be0fc5); FIXED = single textual change isin(idx+1)->isin(idx) in harmonic_aggregation, asserted once.
Sets: PARITY = A3 TS2/TS4 Phase R images, reference = Phase R _agg.npy (gate <= 1e-4);
      P / X = images rendered by upstream preprocess.py in the E-EXPAND checkout CO (groups from ex_sets.py).
Usage: python ex_score.py <RUN> <CO> <OUT> <set>
"""
import ast, hashlib, json, os, pathlib, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, torch, torch.nn.functional as F

RUN = pathlib.Path(sys.argv[1]).resolve(); CO = pathlib.Path(sys.argv[2]).resolve()
OUT = pathlib.Path(sys.argv[3]).resolve(); SET = sys.argv[4]
SRC = RUN / "VLM4TS" / "src"
os.chdir(SRC); sys.path.insert(0, str(SRC))
import models.model_utils as mu
from models.clip_vision import CLIP_AD

HERE = pathlib.Path(__file__).resolve().parent

def jobs():
    if SET == "PARITY":
        return [("YAHOOA3", f, RUN / "VLM4TS" / "results" / "YAHOOA3") for f in ("A3Benchmark-TS2", "A3Benchmark-TS4")]
    sys.path.insert(0, str(HERE)); import ex_sets
    if SET == "EQUIV":  # Amendment 3: rescore P series with the cached path; compare with saved uncached P scores
        m = ex_sets.members(RUN, "P"); pick = [m[0], m[100], m[180]] + sorted(m, key=lambda x: -len(open(ex_sets.data_dir(RUN, "P") / f"{x[1]}.csv").readlines()))[:2]
        return [(d, f, CO / "results" / d) for d, f in pick]
    return [(d, f, CO / "results" / d) for d, f in ex_sets.members(RUN, SET)]

def provenance():
    out = {}
    for name, src in (("run", SRC), ("co", CO / "src")):
        b = (src / "models" / "model_utils.py").read_bytes()
        out[f"model_utils_git_blob_{name}"] = hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
    ck = sorted(pathlib.Path.home().glob(".cache/huggingface/hub/models--timm--vit_base_patch16_plus_clip_240.laion400m_e31/snapshots/*/open_clip_model.safetensors"))
    out["checkpoint_sha256"] = hashlib.sha256(ck[0].read_bytes()).hexdigest() if ck else None
    return out

CACHED = os.environ.get("EX_CACHED_MEDIAN", "1") == "1"   # Amendment 3 (default on); EQUIV verifies identity
EXP_BLOB = "1c2468d7da8c4ea33fc9da62b9f8bc4108f153e8"
EXP_CK = "f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840"

_text = (SRC / "models" / "model_utils.py").read_text()
_node = [n for n in ast.parse(_text).body if isinstance(n, ast.FunctionDef) and n.name == "harmonic_aggregation"][0]
_seg = ast.get_source_segment(_text, _node)
assert _seg.count("torch.isin(idx+1, mask_patch)") == 1, "upstream harmonic_aggregation text changed"
exec(compile(_seg.replace("torch.isin(idx+1, mask_patch)", "torch.isin(idx, mask_patch)")
             .replace("def harmonic_aggregation", "def harmonic_fixed"), "harmonic_fixed", "exec"), mu.__dict__)
harmonic_fixed = mu.__dict__["harmonic_fixed"]

def score(model, imgs, f, device, bs=25, patch=16):
    n = imgs.shape[0]; Ls, Ms, Ps = [], [], []
    with torch.no_grad():
        for i in range(0, n, bs):
            x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + bs])).float().to(device)
            L, M, P, _, Lm, Mm = model.encode_image(x, patch)
            Ls.append(L); Ms.append(M); Ps.append(P)
        L, M, P = torch.cat(Ls), torch.cat(Ms), torch.cat(Ps)
        if CACHED:  # Amendment 3: upstream few_shot recomputes torch.median(memory, 0) once per query window (O(n^2));
            # the per-position median is computed ONCE here and passed as a 1-element memory, whose median is itself.
            memL, memM, memP = ({f: torch.median(t, dim=0).values.unsqueeze(0)} for t in (L, M, P))
        else:
            memL, memM, memP = {f: L}, {f: M}, {f: P}
        maps = {"ORIG": [], "FIXED": [], "PONLY": []}
        for i in range(0, n, bs):
            Lb, Mb, Pb = L[i:i + bs], M[i:i + bs], P[i:i + bs]; b = Lb.shape[0]; hw = (b, 240 // patch, 240 // patch)
            ml = mu.few_shot(memL, Lb, [f] * b); mm = mu.few_shot(memM, Mb, [f] * b); mp = mu.few_shot(memP, Pb, [f] * b)
            mp2 = mp.reshape(hw).to(device)
            for v, h in (("ORIG", mu.harmonic_aggregation), ("FIXED", harmonic_fixed)):
                l2 = h(hw, ml, Lm).to(device); m2 = h(hw, mm, Mm).to(device)
                fused = torch.nan_to_num((l2 + m2 + mp2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
                maps[v].append(F.interpolate(fused.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy())
            maps["PONLY"].append(F.interpolate(mp2.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy())
    return {v: mu.stitch_anomaly_maps(np.concatenate(m, 0), 4, 0.25) for v, m in maps.items()}, n

def main():
    t0 = time.time(); prov = provenance()
    if prov["model_utils_git_blob_run"] != EXP_BLOB or prov["model_utils_git_blob_co"] != EXP_BLOB or prov["checkpoint_sha256"] != EXP_CK:
        print("PROVENANCE_FAIL", prov); sys.exit(6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIP_AD(model_name="ViT-B-16-plus-240", device=device); model.eval()
    (OUT / "scores" / SET).mkdir(parents=True, exist_ok=True)
    par, enc, ok = {}, 0, True
    for d, f, root in jobs():
        img = root / f / f"{f}_line_img.npy"
        if not img.exists():
            par[f] = {"status": "MISSING_INPUT"}; ok = False; continue
        vec, n = score(model, np.load(img, mmap_mode="r"), f, device); enc += n
        np.savez(OUT / "scores" / SET / f"{f}.npz", **vec)
        rec = {"dataset": d, "windows": n, "fixed_vs_orig_max_abs": float(np.max(np.abs(vec["FIXED"] - vec["ORIG"])))}
        if SET == "EQUIV":
            ref = np.load(OUT.parent / "out" / "scores" / "P" / f"{f}.npz")
            rec["cached_vs_uncached_max_abs"] = {v: float(np.max(np.abs(vec[v] - ref[v]))) for v in vec}
            ok &= all(x <= 1e-6 for x in rec["cached_vs_uncached_max_abs"].values())
        if SET == "PARITY":
            r = np.load(root / f / f"{f}_agg.npy")
            rec["orig_vs_ref_max_abs"] = float(np.max(np.abs(vec["ORIG"] - r))) if r.shape == vec["ORIG"].shape else float("inf")
            ok &= rec["orig_vs_ref_max_abs"] <= 1e-4
        par[f] = rec; print(f, rec, flush=True)
    summ = {"set": SET, "provenance": prov, "device": str(device), "encodes": enc, "wall_s": round(time.time() - t0, 1),
            "pass": bool(ok), "torch": torch.__version__, "series": par}
    (OUT / f"score_{SET}.json").write_text(json.dumps(summ, indent=1))
    print("SUMMARY", json.dumps({k: v for k, v in summ.items() if k != "series"}))
    sys.exit(0 if ok else 7)

if __name__ == "__main__":
    main()
