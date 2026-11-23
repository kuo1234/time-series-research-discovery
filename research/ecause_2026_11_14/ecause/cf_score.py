"""E-CAUSE GPU scorer (ECAUSE_PROTOCOL.md). LABEL-FREE: reads images and index files only (never the *_series.npz labels).
For each base: encode every unique image once (frozen ViT-B-16-plus-240; FINAL = ln_post(x12)[:,1:], B6 = ln_post(x6)[:,1:];
240x960 canvases repeat the native 15x15 positional grid four times along time), score every unique query image against the
anomaly-free reference bank of the same config, then stitch per class and view count.
Token pools (stride 1 on the 15 x gw grid): P 1x1, M 2x2, L 3x3 (upstream scales), H2 1x2, H4 1x4 (time-only pooling).
Memory rules on the reference bank:  FIXED = position-wise median over bank images (per geometry group for config C), query token
  -> nearest median token;  OEWK = per bank image the best-matching token, then the 3rd smallest distance over bank images.
Readouts: P | LMP = (harm(L)+harm(M)+P)/3 | H2 = harm(H2) | H4 = harm(H4); bilinear to 240 x 16*gw; mean of the top 60 rows per
pixel column; pixel columns -> points; overlap mean over the units of the view set (V4 = all units, V1 = non-overlapping units).
Arm key: <CFG>|<FEAT>|<MEM>|<RO>|V<1|4>  (+ B_DB = config B with the dense 189-tile bank; ORIG = A|FINAL|FIXED|LMP|V4 with the
upstream isin(idx+1) harmonic indexing).
Gates: GF custom forward == open_clip tokens at 240x240 (<=1e-4); GP pooled L/M tokens == upstream multi_scale_aggregation (<=1e-5);
       GH harmonic back-projection == sealed harmonic_fast (<=1e-9).
Usage: python cf_score.py <RUN> <OUT> <DEV|CONFIRM|SMOKE>"""
import json, pathlib, sys, time
import numpy as np, torch, torch.nn.functional as F
RUN, OUT = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(); SET = sys.argv[3]
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import cf_common as cc
sys.argv = [sys.argv[0], str(RUN), str(OUT), str(OUT)]; import mm_score as ms
DEV = ms.DEV; FEATS = ("FINAL", "B6"); MEMS = ("FIXED", "OEWK"); POOLS = {"P": (1, 1), "M": (2, 2), "L": (3, 3), "H2": (1, 2), "H4": (1, 4)}
# scored subsets (cost control, fixed here): B6 tokens only for A and B; config D and the dense B bank only FINAL with P and H4.
PLAN = {"A": (("FINAL", "B6"), ("P", "M", "L", "H2", "H4")), "A2": (("FINAL",), ("P", "M", "L")), "AS": (("FINAL",), ("P", "M", "L")), "C": (("FINAL",), ("P", "M", "L", "H2", "H4")),
        "U": (("FINAL",), ("P", "M", "L", "H2", "H4")), "B": (("FINAL", "B6"), ("P", "M", "L", "H2", "H4")), "D": (("FINAL",), ("P",)), "B_DB": (("FINAL",), ("P",))}
clip = ms.CLIP_AD(model_name="ViT-B-16-plus-240", device=DEV).eval(); vis = clip.model.visual
def fwd(x):
    h = vis.conv1(x); B, D, gh, gw = h.shape; h = h.reshape(B, D, gh * gw).permute(0, 2, 1)
    h = torch.cat([vis.class_embedding.to(h.dtype).reshape(1, 1, D).expand(B, 1, D), h], 1)
    pe = vis.positional_embedding.to(h.dtype); g = pe[1:].reshape(15, 15, D)
    gp = g if gw == 15 else g.repeat(1, gw // 15, 1)          # 240x960 canvas: native positional grid repeated along time (PXD-1 'WIDE_tile')
    h = h + torch.cat([pe[:1], gp.reshape(-1, D)], 0); h = vis.patch_dropout(h); h = vis.ln_pre(h); x6 = None
    for i, blk in enumerate(vis.transformer.resblocks):
        h = blk(h)
        if i == 5: x6 = h
    return {"FINAL": vis.ln_post(h)[:, 1:], "B6": vis.ln_post(x6)[:, 1:]}
def encode(imgs_u8):
    bs = 128 if imgs_u8.shape[-1] == 240 else 24; out = {k: [] for k in FEATS}
    for i in range(0, imgs_u8.shape[0], bs):
        x = torch.from_numpy(np.ascontiguousarray(imgs_u8[i:i + bs])).to(DEV).float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
        t = fwd(x)
        for k in FEATS: out[k].append(t[k])
    return {k: torch.cat(v) for k, v in out.items()}
_PC = {}
def pool_index(gw, kh, kw):
    if (gw, kh, kw) not in _PC:
        idx = torch.arange(15 * gw, dtype=torch.float32).reshape(1, 1, 15, gw); u = F.unfold(idx, kernel_size=(kh, kw), stride=1)[0].long()   # [kh*kw, R]
        A = torch.zeros(15 * gw, u.shape[1], dtype=torch.bool); A[u, torch.arange(u.shape[1])[None].expand_as(u)] = True
        _PC[(gw, kh, kw)] = (u.T.contiguous().to(DEV), A.to(DEV))
    return _PC[(gw, kh, kw)]
def pooled(tok, gw, kh, kw):
    if kh == kw == 1: return tok.float()
    u, _ = pool_index(gw, kh, kw); out = []
    for i in range(0, tok.shape[0], 16): out.append(tok[i:i + 16].float()[:, u, :].mean(2))
    return torch.cat(out)
def harm(d, A):                      # d [n,R] distances of pooled tokens -> [n, cells] harmonic mean over covering pooled tokens
    inv = 1.0 / d.double(); num = A.sum(1).double(); den = (inv @ A.double().T); return num / den
def d_fixed(q, bank, groups):
    med = torch.cat([F.normalize(torch.median(bank[g], dim=0).values, dim=-1) for g in groups]); out = []
    for i in range(0, q.shape[0], 64): out.append(0.5 * (1.0 - (F.normalize(q[i:i + 64], dim=-1) @ med.T).max(-1).values))
    return torch.cat(out)
def d_oewk(q, bank):
    zb = F.normalize(bank, dim=-1); m, Rb, D = zb.shape; flat = zb.reshape(m * Rb, D).T.contiguous(); out = []; step = max(1, int(2.0e8 // (q.shape[1] * m * Rb)))
    for i in range(0, q.shape[0], step):
        s = (F.normalize(q[i:i + step], dim=-1) @ flat).view(-1, q.shape[1], m, Rb).max(-1).values
        out.append(0.5 * (1.0 - s.topk(3, dim=-1).values[..., 2]))
    return torch.cat(out)
def colscores(qt, bt, gw, groups, plan, orig=False):
    """qt/bt: dict feat -> tokens [n, 15*gw, D]. Returns {'<FEAT>|<MEM>|<RO>': [n, 16*gw] float32 pixel-column scores}."""
    res = {}; feats, pools = PLAN[plan]
    for fk in feats:
        dist = {m: {} for m in MEMS}
        for pn in pools:
            kh, kw = POOLS[pn]; q = pooled(qt[fk], gw, kh, kw); b = pooled(bt[fk], gw, kh, kw)
            dist["FIXED"][pn] = d_fixed(q, b, groups); dist["OEWK"][pn] = d_oewk(q, b); del q, b
        for mk in MEMS:
            cell = {"P": dist[mk]["P"].double()}
            for pn in pools:
                if pn != "P": cell[pn] = harm(dist[mk][pn], pool_index(gw, *POOLS[pn])[1])
            maps = {"P": cell["P"]}
            if "L" in cell: maps["LMP"] = (cell["L"] + cell["M"] + cell["P"]) / 3.0
            for pn in ("H2", "H4"):
                if pn in cell: maps[pn] = cell[pn]
            if orig and fk == "FINAL" and mk == "FIXED":
                def om(pn): A = pool_index(gw, *POOLS[pn])[1]; B = torch.zeros_like(A); B[:-1] = A[1:]; return harm(dist[mk][pn], B)
                maps["ORIG"] = (om("L") + om("M") + cell["P"]) / 3.0
            for rn, mp in maps.items():
                mp = torch.nan_to_num(mp, nan=0.0, posinf=0.0, neginf=0.0).view(-1, 1, 15, gw); cols = []
                for i in range(0, mp.shape[0], 256):
                    up = F.interpolate(mp[i:i + 256], size=(240, 16 * gw), mode="bilinear").squeeze(1); cols.append(up.topk(60, dim=1).values.mean(1).float().cpu().numpy())
                res[f"{fk}|{mk}|{rn}"] = np.concatenate(cols)
    return res
def unit_points(cfg, colvec, k):
    if cfg in ("B", "U"): return colvec.reshape(60, 4).mean(1)
    if cfg == "D": return colvec.reshape(240, 4).mean(1)
    if cfg == "C": return colvec[60 * k:60 * k + 60]
    return colvec
def stitch(cfg, cols, rows, v1):
    acc = np.zeros(cc.TEST_LEN); cnt = np.zeros(cc.TEST_LEN)
    for (s, k), ii in zip(cc.query_units(cfg), rows):
        if v1 and not cc.in_v1(cfg, s): continue
        a, b = cc.span(cfg, s, k); acc[a:b] += unit_points(cfg, cols[ii], k); cnt[a:b] += 1
    assert cnt[cc.INT0:cc.INT1].min() >= 1 and (v1 or cfg == "A2" or cnt[cc.INT0:cc.INT1].min() == 4) and (not v1 or cnt[cc.INT0:cc.INT1].max() == 1), (cfg, v1, cnt[cc.INT0:cc.INT1].min(), cnt[cc.INT0:cc.INT1].max())
    return (acc[cc.INT0:cc.INT1] / cnt[cc.INT0:cc.INT1]).astype(np.float32)
def gates():
    g = {}; x = torch.rand(4, 3, 240, 240, device=DEV); ref = clip.model.encode_image(x)[1]; g["GF"] = float((fwd(x)["FINAL"] - ref).abs().max())
    L, M, Lm, Mm = ms.multi_scale_aggregation(ref, 16, ms.MASK); g["GP"] = max(float((pooled(ref, 15, 3, 3) - L).abs().max()), float((pooled(ref, 15, 2, 2) - M).abs().max()))
    d = torch.rand(4, L.shape[1], device=DEV) + 0.1; g["GH"] = float((harm(d, pool_index(15, 3, 3)[1]).view(-1, 15, 15) - ms.harmonic_fast(d, ms.member(Lm))).abs().max())
    h = {}; hook = vis.transformer.resblocks[5].register_forward_hook(lambda m, i, o: h.__setitem__("x", o)); clip.model.encode_image(x); hook.remove()
    g["GB6"] = float((fwd(x)["B6"] - vis.ln_post(h["x"])[:, 1:]).abs().max()); return g
def main():
    t0 = time.time(); seeds = {"DEV": cc.DEV_SEEDS, "CONFIRM": cc.CONFIRM_SEEDS, "SMOKE": (8001,)}[SET]; sd = OUT / "scores" / SET; sd.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        g = gates(); print("GATES", json.dumps(g), flush=True)
        if g["GF"] > 1e-4 or g["GP"] > 1e-5 or g["GH"] > 1e-9 or g["GB6"] > 1e-4: print("TECH_STOP gates"); sys.exit(7)
        enc = 0
        for fam, seed in cc.base_ids(seeds):
            ts = time.time(); d = OUT / "img" / SET; Z = np.load(d / f"{fam}_{seed}.npz"); idx = json.loads((d / f"{fam}_{seed}_index.json").read_text())["index"]["classes"]
            out = {c: {} for c in cc.CLASSES}; bankA = None
            for cfg in cc.CONFIGS:
                gw = 60 if cfg == "D" else 15; qt = encode(Z[f"q_{cfg}"]); enc += Z[f"q_{cfg}"].shape[0]
                if cfg in ("A2", "AS"): bt = bankA
                else: bt = encode(Z[f"b_{cfg}"]); enc += Z[f"b_{cfg}"].shape[0]
                if cfg == "A": bankA = bt
                nb = bt["FINAL"].shape[0]; groups = [torch.arange(k, nb, 4, device=DEV) for k in range(4)] if cfg == "C" else [torch.arange(nb, device=DEV)]
                sets = [("", colscores(qt, bt, gw, groups, cfg, orig=(cfg == "A")))]
                if cfg == "B":
                    bd = encode(Z["bd_B"]); enc += Z["bd_B"].shape[0]; sets.append(("_DB", colscores(qt, bd, gw, [torch.arange(bd["FINAL"].shape[0], device=DEV)], "B_DB"))); del bd
                for suffix, cs in sets:
                    for key, cols in cs.items():
                        for c in cc.CLASSES:
                            if key.endswith("|ORIG"): out[c]["ORIG"] = stitch(cfg, cols, idx[cfg][c], False); continue
                            for v1 in (False, True): out[c][f"{cfg}{suffix}|{key}|V{1 if v1 else 4}"] = stitch(cfg, cols, idx[cfg][c], v1)
                del qt
                if cfg not in ("A",): del bt
                torch.cuda.empty_cache()
            for c in cc.CLASSES:
                assert all(np.isfinite(v).all() for v in out[c].values()); np.savez(sd / f"{fam}_{seed}_{c}.npz", **out[c])
            print(fam, seed, "arms", len(out[cc.CLASSES[0]]), round(time.time() - ts, 1), flush=True)
    summ = {"status": "DONE", "set": SET, "bases": len(cc.base_ids(seeds)), "encoded_images": enc, "arms_per_class": len(out[cc.CLASSES[0]]), "gates": g,
            "peak_cuda_bytes": int(torch.cuda.max_memory_allocated()), "wall_s": round(time.time() - t0, 1)}
    (OUT / f"score_{SET}.json").write_text(json.dumps(summ, indent=1)); print("CF_SCORE_DONE", json.dumps(summ))
if __name__ == "__main__":
    main()
