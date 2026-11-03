"""E-LAYER Stage A scorer (E_LAYER_PREREG.md sections 1, 2, 4). Label-free.
Imports the sealed MM-1 mm_score.py UNCHANGED (CLIP_AD, multi_scale_aggregation, medref, member, fuse, MASK), as in
mm2_real.py / mmx_score.py. One forward per window image (same batching as ms.vit_tokens). Hooks capture B6 / B9 =
residual stream after resblocks[5] / [8] (patch tokens). Each arm then runs the identical upstream M0 pipeline
(L/M pooling, median memory over all windows, FIXED harmonic fusion, stitching).
Gate: A0 stitched vector vs saved E-CONFIRM/E-ALIGN FIXED, max |d| <= 1e-6 for EVERY series, checked before that
series' B6/B9 are written. Caps: forwards <= CAP, wall <= 1800 s, peak VRAM <= 16 GB. Claim RUN/<TAG>.claim.
Modes: smoke (first A3 series, 4 windows, shapes only, no claim, no files) | run.
Usage: python elayer_score.py <RUN> <OUT> <CAP> <TAG> <smoke|run>"""
import sys, json, time, pathlib, hashlib
RUN_, OUT_, CAP_, TAG_, MODE = sys.argv[1:6]
sys.argv = [sys.argv[0], RUN_, OUT_, OUT_]
import numpy as np, torch
import mm_score as ms
RUN = ms.RUN; OUT = pathlib.Path(OUT_); CAP = int(CAP_); DEV = ms.DEV; BS = ms.BS
sys.path.insert(0, str(RUN / "e_confirm_scripts")); import ec_sets
GROUPS = ("A3", "NABDEV"); WALL, VRAM = 1800.0, 16e9

def img_path(ds, f):
    return RUN / "VLM4TS" / "results" / ds / f / f"{f}_line_img.npy"

class Enc:
    def __init__(self):
        self.clip = ms.CLIP_AD(model_name="ViT-B-16-plus-240", device=DEV).eval(); v = self.clip.model.visual
        assert v.transformer.batch_first and len(v.transformer.resblocks) == 12
        self.h = {}; self.n = 0
        v.transformer.resblocks[5].register_forward_hook(lambda m, i, o: self.h.__setitem__("B6", o[:, 1:, :]))
        v.transformer.resblocks[8].register_forward_hook(lambda m, i, o: self.h.__setitem__("B9", o[:, 1:, :]))
    def __call__(self, imgs):                       # identical to ms.vit_tokens for A0
        out = {"A0": [], "B6": [], "B9": []}
        with torch.no_grad():
            for i in range(0, imgs.shape[0], BS):
                x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + BS])).float().to(DEV); _, t = self.clip.model.encode_image(x)
                self.n += x.shape[0]; out["A0"].append(t); out["B6"].append(self.h["B6"].float()); out["B9"].append(self.h["B9"].float())
        return {k: torch.cat(v) for k, v in out.items()}

def m0(Z):                                          # upstream M0 pipeline on token tensor Z [n,225,D]
    n = Z.shape[0]; L, M, Lm, Mm = ms.multi_scale_aggregation(Z, 16, ms.MASK); S = {"L": L, "M": M, "P": Z}
    with torch.no_grad():
        sc = {s: ms.medref(S[s], [list(range(n))] * n) for s in ("L", "M", "P")}
        return ms.fuse(sc, {"L": ms.member(Lm), "M": ms.member(Mm)})

def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(G, ds, f) for G in GROUPS for ds, f in ec_sets.members(RUN, G)]
    planned = sum(int(np.load(img_path(ds, f), mmap_mode="r").shape[0]) for G, ds, f in jobs)
    enc = Enc()
    if MODE == "smoke":
        G, ds, f = jobs[0]; r = enc(np.load(img_path(ds, f), mmap_mode="r")[:4])
        print("SMOKE", len(jobs), "series", "planned", planned, {k: tuple(v.shape) for k, v in r.items()}, flush=True); return
    claim = RUN / f"{TAG_}.claim"
    if claim.exists(): print("ALREADY_RUN", claim); sys.exit(2)
    if planned > CAP: print("CAP_STOP planned", planned); sys.exit(4)
    claim.write_text(time.strftime("%FT%TZ", time.gmtime()))
    sd = OUT / "scores"; info = {"planned": planned, "series": {}}; gate = {}
    for G, ds, f in jobs:
        imgs = np.load(img_path(ds, f), mmap_mode="r"); (sd / G).mkdir(parents=True, exist_ok=True)
        torch.cuda.reset_peak_memory_stats(); ts = time.time(); R = enc(imgs)
        a0 = m0(R["A0"]); ref = np.load(ec_sets.vit_score_path(RUN, G, f))["FIXED"]; d = float(np.max(np.abs(a0 - ref)))
        gate[f"{G}/{f}"] = d
        if d > 1e-6: print("GATE_A0_FAIL", G, f, d); (OUT / "gate.json").write_text(json.dumps(gate, indent=1)); sys.exit(7)
        arms = {"A0": a0, "B6": m0(R["B6"]), "B9": m0(R["B9"])}
        np.savez(sd / G / f"{f}.npz", **arms)
        pk = int(torch.cuda.max_memory_allocated()); info["series"][f"{G}/{f}"] = {"windows": int(imgs.shape[0]), "sec": round(time.time() - ts, 2), "peak_vram": pk}
        if pk > VRAM or time.time() - t0 > WALL: print("RESOURCE_CAP_STOP"); info["stop"] = "RESOURCE_CAP"; break
    (OUT / "gate.json").write_text(json.dumps({"pass": all(v <= 1e-6 for v in gate.values()), "n": len(gate), "max": max(gate.values()), "series": gate}, indent=1))
    man = {str(p.relative_to(OUT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sd.rglob("*.npz"))}
    (OUT / "scores_manifest.json").write_text(json.dumps(man, indent=0))
    info.update(forwards=enc.n, wall_s=round(time.time() - t0, 1)); (OUT / "score_info.json").write_text(json.dumps(info, indent=1))
    print("DONE forwards", enc.n, "wall", info["wall_s"], "gate_max", max(gate.values()), flush=True)
    if info.get("stop"): sys.exit(9)

if __name__ == "__main__":
    main()
