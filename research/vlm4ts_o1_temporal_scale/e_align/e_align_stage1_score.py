"""E-ALIGN Stage 1 scorer (pre-registered in E_ALIGN_PROTOCOL.md). One encoder pass per window, three
aggregation arms from the SAME tokens:
  ORIG  = upstream VLM4TS@0be0fc5 Stage 1 exactly (harmonic_aggregation with isin(idx+1) on a 0-based board)
  FIXED = identical except harmonic_aggregation uses isin(idx, ...)  (single-token textual change, asserted)
  PONLY = Patch branch only (no Large/Mid), i.e. the paper's 'no multi-scale pooling' analogue
Inputs are the already-rendered window tensors `<f>_line_img.npy` saved by the original runs (byte-identical images).
Memory = upstream per-position median over ALL windows of the series (unchanged). Stitching, alignment untouched.
Parity gate: ORIG stitched vector vs the original run's `<f>_agg.npy`, max|d| <= 1e-4 for EVERY series, else exit 7
(A4 has no prior run; it relies on the parity of the identical code path on A3/NAB/w28).
Usage: python e_align_stage1_score.py <RUN> <OUT> <set>   set in {A3_w240, NAB_w240, A3P20_w28, A4_w240}
Writes OUT/scores/<set>/<f>.npz (private, stays on host) and OUT/parity_<set>.json (derived only).
"""
import ast, hashlib, json, os, pathlib, sys, time
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np, torch, torch.nn.functional as F

RUN = pathlib.Path(sys.argv[1]).resolve(); OUT = pathlib.Path(sys.argv[2]).resolve(); SET = sys.argv[3]
SRC = RUN / "VLM4TS" / "src"
os.chdir(SRC); sys.path.insert(0, str(SRC))
import models.model_utils as mu
from models.clip_vision import CLIP_AD

PILOT = [f"A3Benchmark-TS{k}" for k in [2, 4, 5, 13, 23, 29, 31, 39, 42, 47, 50, 53, 59, 61, 63, 66, 71, 73, 88, 89]]
NAB = {"artificialWithAnomaly": ["art_daily_flatmiddle", "art_daily_jumpsdown", "art_daily_jumpsup", "art_daily_nojump",
                                 "art_increase_spike_density", "art_load_balancer_spikes"],
       "realAdExchange": ["exchange-2_cpc_results", "exchange-2_cpm_results", "exchange-3_cpc_results",
                          "exchange-3_cpm_results", "exchange-4_cpm_results"]}

def jobs():
    if SET == "A3_w240":
        return [("YAHOOA3", f"A3Benchmark-TS{k}", RUN / "VLM4TS" / "results" / "YAHOOA3") for k in range(1, 101)]
    if SET == "NAB_w240":
        return [(d, f, RUN / "VLM4TS" / "results" / d) for d, fs in NAB.items() for f in fs]
    if SET == "A3P20_w28":
        return [("YAHOOA3", f, RUN / "g1_pilot" / "VLM4TS_B" / "results" / "YAHOOA3") for f in PILOT]
    if SET == "A4_w240":
        return [("YAHOOA4", f"A4Benchmark-TS{k}", RUN / "e_align_a4" / "results" / "YAHOOA4") for k in range(1, 101)]
    raise SystemExit(f"unknown set {SET}")

def provenance():
    src = (SRC / "models" / "model_utils.py").read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(src) + src).hexdigest()
    ck = sorted(pathlib.Path.home().glob(".cache/huggingface/hub/models--timm--vit_base_patch16_plus_clip_240.laion400m_e31/snapshots/*/open_clip_model.safetensors"))
    ck_sha = hashlib.sha256(ck[0].read_bytes()).hexdigest() if ck else None
    return {"model_utils_git_blob": blob, "model_utils_expected": "1c2468d7da8c4ea33fc9da62b9f8bc4108f153e8",
            "checkpoint_sha256": ck_sha, "checkpoint_expected": "f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840"}

# FIXED harmonic aggregation: exact upstream source with one token changed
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
    if prov["model_utils_git_blob"] != prov["model_utils_expected"] or prov["checkpoint_sha256"] != prov["checkpoint_expected"]:
        print("PROVENANCE_FAIL", prov); sys.exit(6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIP_AD(model_name="ViT-B-16-plus-240", device=device); model.eval()
    (OUT / "scores" / SET).mkdir(parents=True, exist_ok=True)
    par, enc = {}, 0
    for d, f, root in jobs():
        img = root / f / f"{f}_line_img.npy"; ref = root / f / f"{f}_agg.npy"
        if not img.exists():
            par[f] = {"status": "MISSING_INPUT"}; continue
        vec, n = score(model, np.load(img, mmap_mode="r"), f, device); enc += n
        np.savez(OUT / "scores" / SET / f"{f}.npz", **vec)
        rec = {"dataset": d, "windows": n}
        if ref.exists():
            r = np.load(ref); rec["orig_vs_ref_max_abs"] = float(np.max(np.abs(vec["ORIG"] - r))) if r.shape == vec["ORIG"].shape else float("inf")
        else:
            rec["orig_vs_ref_max_abs"] = None
        rec["fixed_vs_orig_max_abs"] = float(np.max(np.abs(vec["FIXED"] - vec["ORIG"])))
        par[f] = rec; print(f, rec, flush=True)
    mx = [v.get("orig_vs_ref_max_abs") for v in par.values()]
    # A4 has no prior-run reference: its parity rests on the A3/NAB/w28 parity of the identical code path.
    ok = all((x is not None or SET == "A4_w240") and (x is None or x <= 1e-4) for x in mx) and \
        all(v.get("status") != "MISSING_INPUT" for v in par.values())
    summ = {"set": SET, "provenance": prov, "device": str(device), "encodes": enc, "wall_s": round(time.time() - t0, 1),
            "parity_pass": bool(ok), "parity_max": float(max([x for x in mx if x is not None], default=float("nan"))),
            "torch": torch.__version__, "series": par}
    (OUT / f"parity_{SET}.json").write_text(json.dumps(summ, indent=1))
    print("SUMMARY", json.dumps({k: v for k, v in summ.items() if k != "series"}))
    sys.exit(0 if ok else 7)

if __name__ == "__main__":
    main()
