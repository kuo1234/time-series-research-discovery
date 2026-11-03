"""E-CTX-0 v1 GPU scorer (synthetic only; no labels). Design: E_CTX_PREREG.md v1 (48be20b) sections 2.3, 2.4, 2.7, 2.8.
Imports the sealed MM-1 mm_score.py UNCHANGED (CLIP_AD, vit_tokens, multi_scale_aggregation, medref, member,
harmonic_fast, fuse, MASK) as in mmx_score.py.
Representations from ONE forward per image (hooks): A0 = upstream encode_image patch tokens; C0 = conv1 output
(pre-attention patch embedding); B6 / B9 = residual stream after resblocks[5] / resblocks[8] (patch tokens only).
Per series and representation: memory = coordinate-wise median of the 25 clean windows' tokens (upstream M0 form);
s(z) = 0.5 * min_r (1 - cos(z, m_r)) (P scale); D = 1 - cos(z_base, z_cf) per patch; L2 = ||z_base - z_cf||.
A0 only, descriptive: full L/M/P harmonic-fused 240x240 map -> time score = 0.25-quantile over rows.
Gates: G-A0 (M0 on A3 TS2/TS4 vs saved E-ALIGN FIXED <= 1e-6), G-C0 (C0 max |diff| <= 1e-6 on admissible
patches). Caps: forwards <= CAP, wall <= 1800 s, peak VRAM <= 8 GB. Claim file RUN/ectx0_v1.claim (one-shot).
Modes: smoke (4 images of the first series, shapes only, no metrics, no claim) | run.
Usage: python ectx_score.py <RUN> <GEN_DIR> <OUT> <CAP> <smoke|run>   (absolute paths)"""
import sys, json, time, pathlib
RUN_, GEN_, OUT_, CAP_, MODE = sys.argv[1:6]
sys.argv = [sys.argv[0], RUN_, OUT_, OUT_]          # mm_score parses argv[1:4] and chdirs to RUN/VLM4TS/src
import numpy as np, torch, torch.nn.functional as F
import mm_score as ms
RUN = ms.RUN; GEN = pathlib.Path(GEN_); OUT = pathlib.Path(OUT_); CAP = int(CAP_); DEV = ms.DEV; BS = 25
WALL, VRAM = 1800.0, 8e9

class Enc:
    def __init__(self):
        self.clip = ms.CLIP_AD(model_name="ViT-B-16-plus-240", device=DEV).eval(); v = self.clip.model.visual
        assert v.transformer.batch_first and len(v.transformer.resblocks) == 12
        self.h = {}; self.n = 0
        v.conv1.register_forward_hook(lambda m, i, o: self.h.__setitem__("C0", o.flatten(2).transpose(1, 2)))
        v.transformer.resblocks[5].register_forward_hook(lambda m, i, o: self.h.__setitem__("B6", o[:, 1:, :]))
        v.transformer.resblocks[8].register_forward_hook(lambda m, i, o: self.h.__setitem__("B9", o[:, 1:, :]))
    def __call__(self, u8):                         # u8 [n,3,240,240] -> dict rep -> [n,225,D] float32 on DEV
        out = {k: [] for k in ("A0", "C0", "B6", "B9")}
        with torch.no_grad():
            for i in range(0, u8.shape[0], BS):
                x = torch.from_numpy(np.ascontiguousarray(u8[i:i + BS])).to(DEV).float().div(255)
                _, t = self.clip.model.encode_image(x); self.n += x.shape[0]
                assert t.shape[1:] == (225, 896) and self.h["C0"].shape[1] == 225 and self.h["B6"].shape[1] == 225
                out["A0"].append(t.float()); [out[k].append(self.h[k].float()) for k in ("C0", "B6", "B9")]
        return {k: torch.cat(v) for k, v in out.items()}

def pscore(Z, mem):                                 # Z [n,N,D]; mem [N,D] normalised -> [n,N]
    return 0.5 * (1.0 - F.normalize(Z, dim=-1) @ mem.T).min(dim=-1).values

def fused_time(P, memP):                            # A0 only: P [n,225,D] all images; memP [25,225,D] clean memory
    L, M, Lm, Mm = ms.multi_scale_aggregation(P, 16, ms.MASK); Lr, Mr, _, _ = ms.multi_scale_aggregation(memP, 16, ms.MASK)
    sc = {}
    for s, Z, R in (("L", L, Lr), ("M", M, Mr), ("P", P, memP)):
        sc[s] = pscore(Z, F.normalize(torch.median(R, dim=0).values, dim=-1))
    Am = {"L": ms.member(Lm), "M": ms.member(Mm)}; out = []
    for i in range(0, P.shape[0], BS):
        l2 = ms.harmonic_fast(sc["L"][i:i + BS], Am["L"]); m2 = ms.harmonic_fast(sc["M"][i:i + BS], Am["M"])
        p2 = sc["P"][i:i + BS].reshape(-1, 15, 15).double()
        fz = torch.nan_to_num((l2 + m2 + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0).float()
        mp = F.interpolate(fz.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1)
        out.append(torch.quantile(mp, 0.25, dim=1).cpu().numpy())
    return np.concatenate(out)                      # [n, 240]

def gate_a0(enc):
    res = {}
    for f in ("A3Benchmark-TS2", "A3Benchmark-TS4"):
        imgs = np.load(RUN / "VLM4TS" / "results" / "YAHOOA3" / f / f"{f}_line_img.npy", mmap_mode="r")
        with torch.no_grad():
            P = ms.vit_tokens(enc.clip.model, imgs); enc.n += imgs.shape[0]
            n = P.shape[0]; L, M, Lm, Mm = ms.multi_scale_aggregation(P, 16, ms.MASK); Z = {"L": L, "M": M, "P": P}
            sc = {s: ms.medref(Z[s], [list(range(n))] * n) for s in ("L", "M", "P")}
            a = ms.fuse(sc, {"L": ms.member(Lm), "M": ms.member(Mm)})
        ref = np.load(RUN / "e_align_20261027" / "scores" / "A3_w240" / f"{f}.npz")["FIXED"]
        res[f] = float(np.max(np.abs(a - ref)))
    return res

def main():
    t0 = time.time(); OUT.mkdir(parents=True, exist_ok=True); man = json.loads((GEN / "gen_manifest.json").read_text())
    names = [r["name"] for r in man["series"]]; assert len(names) == 28
    files = [GEN / "series" / f"{nm}.npz" for nm in names]
    planned = sum(int(np.load(p)["fg"].shape[0]) + 1 + int(np.load(p)["cf_k"].shape[0]) for p in files)
    enc = Enc()
    if MODE == "smoke":
        d = np.load(files[0]); r = enc(d["cf"][:4])
        print("SMOKE shapes", {k: tuple(v.shape) for k, v in r.items()}, "planned_forwards", planned, flush=True); return
    claim = RUN / "ectx0_v1.claim"
    if claim.exists(): print("ALREADY_RUN", claim); sys.exit(2)
    if planned + 60 > CAP: print("CAP_STOP planned", planned); sys.exit(4)
    claim.write_text(time.strftime("%FT%TZ", time.gmtime()))
    g = gate_a0(enc); ok = all(v <= 1e-6 for v in g.values())
    (OUT / "gate_a0.json").write_text(json.dumps({"pass": ok, "M0_vs_FIXED": g, "forwards": enc.n}, indent=1))
    print("GATE_A0", ok, g, flush=True)
    if not ok: sys.exit(7)
    sd = OUT / "scores"; sd.mkdir(exist_ok=True); info = {"series": {}, "c0_max_admissible": 0.0}
    for nm, p in zip(names, files):
        d = np.load(p); n_mem, n_cf = d["mem"].shape[0], d["cf"].shape[0]
        if enc.n + n_mem + 1 + n_cf > CAP: print("CAP_STOP_MIDRUN", enc.n); sys.exit(4)
        torch.cuda.reset_peak_memory_stats(); ts = time.time()
        allimg = np.concatenate([d["mem"], d["sham"][None], d["cf"]]); R = enc(allimg)
        ident = torch.from_numpy(d["cf_identical"]).to(DEV)                       # [75,225] admissible patches
        rec = {}
        for rep, Z in R.items():
            Zm, Zs, Zc = Z[:n_mem], Z[n_mem], Z[n_mem + 1:]; zb = Zm[6]
            mem = F.normalize(torch.median(Zm, dim=0).values, dim=-1)
            rec[f"{rep}_s_mem"] = pscore(Zm, mem); rec[f"{rep}_s_sham"] = pscore(Zs[None], mem)[0]
            rec[f"{rep}_s_cf"] = pscore(Zc, mem)
            rec[f"{rep}_D_cf"] = 1.0 - F.cosine_similarity(Zc, zb[None].expand_as(Zc), dim=-1)
            rec[f"{rep}_D_sham"] = 1.0 - F.cosine_similarity(Zs, zb, dim=-1)
            rec[f"{rep}_L2_cf"] = (Zc - zb[None]).norm(dim=-1)
            if rep == "C0":
                m = float(((Zc - zb[None]).abs().max(dim=-1).values * ident).max())
                info["c0_max_admissible"] = max(info["c0_max_admissible"], m)
        tt = fused_time(R["A0"], R["A0"][:n_mem]); rec["A0_t_mem"] = tt[:n_mem]; rec["A0_t_sham"] = tt[n_mem]
        rec["A0_t_cf"] = tt[n_mem + 1:]
        np.savez_compressed(sd / f"{nm}.npz", **{k: (v.detach().cpu().numpy() if torch.is_tensor(v) else v) for k, v in rec.items()})
        torch.cuda.synchronize(); pk = torch.cuda.max_memory_allocated()
        info["series"][nm] = {"sec": round(time.time() - ts, 2), "peak_vram_bytes": int(pk)}
        print("SCORED", nm, round(time.time() - ts, 1), pk, flush=True)
        if pk > VRAM or time.time() - t0 > WALL: print("RESOURCE_CAP_STOP"); info["stop"] = "RESOURCE_CAP"; break
    info.update(forwards=enc.n, wall_s=round(time.time() - t0, 1), gate_c0_pass=info["c0_max_admissible"] <= 1e-6)
    (OUT / "score_info.json").write_text(json.dumps(info, indent=1)); print("DONE", info["forwards"], info["wall_s"], info["gate_c0_pass"])
    if not info["gate_c0_pass"]: sys.exit(8)
    if info.get("stop"): sys.exit(9)

if __name__ == "__main__":
    main()
