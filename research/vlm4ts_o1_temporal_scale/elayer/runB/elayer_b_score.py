"""E-LAYER Stage B scorer (E_LAYER_PREREG.md section 3). Label-free. Same token and M0 pipeline as the sealed Stage A
elayer_score.py (mm_score.py imported unchanged). Arms: A0, B6 (carried), B9 (descriptive), and PONLY (descriptive:
A0 tokens, P scale only, as E-CONFIRM PONLY).
Gate before any Stage B series: on Yahoo A3 TS2/TS4, A0 vs saved FIXED and PONLY vs saved PONLY, max abs. diff
<= 1e-6. Windows per series must equal (T-240)//60+1 from the frozen audit. Caps: forwards <= CAP, wall <= 1800 s.
Claim file RUN/<TAG>.claim.
Usage: python elayer_b_score.py <RUN> <E_DIR> <AUDIT_JSON> <OUT> <CAP> <TAG>"""
import sys, json, time, pathlib, hashlib
RUN_, E_, AUD_, OUT_, CAP_, TAG_ = sys.argv[1:7]
sys.argv = [sys.argv[0], RUN_, OUT_, OUT_]
import numpy as np, torch, torch.nn.functional as F
import mm_score as ms
RUN = ms.RUN; E = pathlib.Path(E_); OUT = pathlib.Path(OUT_); CAP = int(CAP_); DEV = ms.DEV; BS = ms.BS; WALL = 1800.0

class Enc:
    def __init__(self):
        self.clip = ms.CLIP_AD(model_name="ViT-B-16-plus-240", device=DEV).eval(); v = self.clip.model.visual
        assert v.transformer.batch_first and len(v.transformer.resblocks) == 12
        self.h = {}; self.n = 0
        v.transformer.resblocks[5].register_forward_hook(lambda m, i, o: self.h.__setitem__("B6", o[:, 1:, :]))
        v.transformer.resblocks[8].register_forward_hook(lambda m, i, o: self.h.__setitem__("B9", o[:, 1:, :]))
    def __call__(self, imgs):
        out = {"A0": [], "B6": [], "B9": []}
        with torch.no_grad():
            for i in range(0, imgs.shape[0], BS):
                x = torch.from_numpy(np.ascontiguousarray(imgs[i:i + BS])).float().to(DEV); _, t = self.clip.model.encode_image(x)
                self.n += x.shape[0]; out["A0"].append(t); out["B6"].append(self.h["B6"].float()); out["B9"].append(self.h["B9"].float())
        return {k: torch.cat(v) for k, v in out.items()}

def m0(Z):
    n = Z.shape[0]; L, M, Lm, Mm = ms.multi_scale_aggregation(Z, 16, ms.MASK); S = {"L": L, "M": M, "P": Z}
    with torch.no_grad():
        sc = {s: ms.medref(S[s], [list(range(n))] * n) for s in ("L", "M", "P")}
        return ms.fuse(sc, {"L": ms.member(Lm), "M": ms.member(Mm)})

def ponly(Z):
    n = Z.shape[0]
    with torch.no_grad():
        sP = ms.medref(Z, [list(range(n))] * n); maps = []
        for i in range(0, n, BS):
            p2 = sP[i:i + BS].reshape(-1, 15, 15)
            maps.append(F.interpolate(p2.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy())
    return ms.mu.stitch_anomaly_maps(np.concatenate(maps, 0), 4, 0.25)

def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); aud = json.loads(pathlib.Path(AUD_).read_text())
    el = [r for r in aud["candidates"] if r["status"] == "ELIGIBLE"]
    planned = sum(r["windows"] for r in el) + 50
    claim = RUN / f"{TAG_}.claim"
    if claim.exists(): print("ALREADY_RUN", claim); sys.exit(2)
    if planned > CAP: print("CAP_STOP planned", planned); sys.exit(4)
    claim.write_text(time.strftime("%FT%TZ", time.gmtime())); enc = Enc(); gate = {}
    for f in ("A3Benchmark-TS2", "A3Benchmark-TS4"):
        imgs = np.load(RUN / "VLM4TS" / "results" / "YAHOOA3" / f / f"{f}_line_img.npy", mmap_mode="r"); R = enc(imgs)
        ref = np.load(RUN / "e_align_20261027" / "scores" / "A3_w240" / f"{f}.npz")
        gate[f] = {"A0_vs_FIXED": float(np.max(np.abs(m0(R["A0"]) - ref["FIXED"])))}
        if "PONLY" in ref.files: gate[f]["PONLY_vs_PONLY"] = float(np.max(np.abs(ponly(R["A0"]) - ref["PONLY"])))
    ok = all(v <= 1e-6 for g in gate.values() for v in g.values()); (OUT / "gate.json").write_text(json.dumps({"pass": ok, "gate": gate}, indent=1))
    print("GATE", ok, gate, flush=True)
    if not ok: sys.exit(7)
    sd = OUT / "scores"; sd.mkdir(exist_ok=True); info = {"planned": planned, "series": {}}
    for r in el:
        g = f"ELB_{r['source']}"; p = E / "VLM4TS" / "results" / g / r["name"] / f"{r['name']}_line_img.npy"
        imgs = np.load(p, mmap_mode="r")
        if imgs.shape[0] != r["windows"]: print("WINDOW_MISMATCH", r["name"], imgs.shape[0], r["windows"]); sys.exit(5)
        if enc.n + imgs.shape[0] > CAP: print("CAP_STOP_MIDRUN"); sys.exit(4)
        ts = time.time(); R = enc(imgs)
        np.savez(sd / f"{r['name']}.npz", A0=m0(R["A0"]), B6=m0(R["B6"]), B9=m0(R["B9"]), PONLY=ponly(R["A0"]))
        info["series"][r["name"]] = {"windows": int(imgs.shape[0]), "sec": round(time.time() - ts, 2), "peak_vram": int(torch.cuda.max_memory_allocated())}
        if time.time() - t0 > WALL: print("RESOURCE_CAP_STOP"); info["stop"] = "WALL"; break
    man = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sd.glob("*.npz"))}
    (OUT / "scores_manifest.json").write_text(json.dumps(man, indent=0))
    info.update(forwards=enc.n, wall_s=round(time.time() - t0, 1)); (OUT / "score_info.json").write_text(json.dumps(info, indent=1))
    print("DONE forwards", enc.n, "wall", info["wall_s"], flush=True)
    if info.get("stop"): sys.exit(9)

if __name__ == "__main__":
    main()
