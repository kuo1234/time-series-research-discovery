"""TN-1 ADDENDUM A (paired + interior negatives; POST-HOC, declared in TN1_ADDENDUM_A.md). Based on the sealed tn1_run.py.
TN-1 information ladder (TN1_PROTOCOL.md). Synthetic fixture only (E-CAUSE cf_common, seeds 9001-9005). No real labels.
Stage A (per base): render, frozen CLIP CPU forward with hooks, token selection, normal-only reference kNN scores, probe features.
Stage B: supervised linear probes (oracle information upper bound) + kNN AUROC + pre-registered decision.
Usage: python tn1_run.py <VLM4TS_SRC> <WEIGHTS> <OUT> <SMOKE|FULL>"""
import json, os, pathlib, sys, time
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
SRC, WTS, OUT = (pathlib.Path(a).resolve() for a in sys.argv[1:4]); MODE = sys.argv[4]
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); import cf_common as cc
SEEDS = (9001,) if MODE == "SMOKE" else (9001, 9002, 9003, 9004, 9005)
AMPX = (0.5, 1.0, 2.0, 4.0); CLASSES = list(cc.CLASSES) + [f"SPKA_{a}" for a in AMPX]
TARGET = ["SPK1_LO", "SPK1_HI", "SPK4_LO", "SPK4_HI", "STK4", "REV4"] + [f"SPKA_{a}" for a in AMPX]
LEVELS = ["NUM", "PIX", "B0", "B3", "B6", "B9", "F"]; KNN_LEVELS = LEVELS + ["FC", "B6C"]; NEG_CAP = 400; SEED = 20261121
QSTARTS = list(range(0, cc.TEST_LEN - 240 + 1, 60)); BSTARTS = list(range(0, cc.REF_LEN - 240 + 1, 60))

def draw(vals, x0):                                   # E-CAUSE cf_render.draw (pixel-identical to upstream draw_image)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from io import BytesIO; from PIL import Image
    plt.figure(figsize=(2.4, 2.4), dpi=100)
    plt.plot(np.arange(x0, x0 + len(vals), dtype=float), np.asarray(vals, dtype=float), linestyle="-", linewidth=1, marker="*", markersize=0.1, color="black")
    plt.ylim((0, 1)); plt.xticks([]); plt.yticks([]); plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0); plt.margins(0, 0)
    buf = BytesIO(); plt.savefig(buf, format="png", pad_inches=0); plt.close(); buf.seek(0)
    im = np.asarray(Image.open(buf).convert("RGB")); assert im.shape == (240, 240, 3); assert np.array_equal(im[..., 0], im[..., 2]); return im[..., 0].copy()

def inject(vt, cls, starts, signs):
    if not cls.startswith("SPKA_"): return cc.inject(vt, cls, starts, signs)
    v = vt.copy(); lab = np.zeros(cc.TEST_LEN, np.uint8); a = float(cls.split("_")[1]) / 240.0
    for s, sg in zip(starts, signs): v[s] += sg * a; lab[s] = 1
    return np.clip(v, 0, 1), lab, 0

def render_base(args):
    fam, seed = args; vr, vt, meta = cc.base(fam, seed); starts, signs = cc.event_starts(fam, seed)
    bank = np.stack([draw(vr[s:s + 240], s) for s in BSTARTS]); clean = np.stack([draw(vt[s:s + 240], s) for s in QSTARTS])
    cls = {}
    for c in CLASSES:
        v, lab, nclip = inject(vt, c, starts, signs); L = 1 if c.startswith("SPKA_") else int(c[3:].split("_")[0])
        wins = [qi for qi, s in enumerate(QSTARTS) if any(s < e + L and e < s + 240 for e in starts)]
        cls[c] = dict(v=v, wins=wins, imgs=np.stack([draw(v[QSTARTS[qi]:QSTARTS[qi] + 240], QSTARTS[qi]) for qi in wins]), nclip=nclip)
    return fam, seed, vr, vt, bank, clean, cls

def encode(model, imgs, bs=32):
    import torch
    v = model.visual; blocks = v.transformer.resblocks; out = {k: [] for k in ("B0", "B3", "B6", "B9", "F")}
    for i in range(0, len(imgs), bs):
        x = torch.from_numpy(np.repeat(imgs[i:i + bs, None].astype(np.float32) / 255.0, 3, axis=1)); cap = {}
        hs = [blocks[0].register_forward_pre_hook(lambda m, inp: cap.__setitem__(0, inp[0]))]
        hs += [blocks[k - 1].register_forward_hook(lambda m, inp, o, k=k: cap.__setitem__(k, o[0] if isinstance(o, tuple) else o)) for k in (3, 6, 9)]
        with torch.no_grad():
            _, tok = model.encode_image(x)
            for h in hs: h.remove()
            for k, L in (("B0", 0), ("B3", 3), ("B6", 6), ("B9", 9)): out[k].append(v.ln_post(cap[L])[:, 1:].numpy().astype(np.float32))
            out["F"].append(tok.numpy().astype(np.float32))
    return {k: np.concatenate(t) for k, t in out.items()}

def pix_tokens(imgs):                                 # [n,240,240] -> [n,225,256] ink
    ink = 1.0 - imgs.astype(np.float32) / 255.0; n = len(imgs)
    return ink.reshape(n, 15, 16, 15, 16).transpose(0, 1, 3, 2, 4).reshape(n, 225, 256)
def num_tokens(v, starts):                            # [n,225,16]: row-replicated 16-pt column spans
    a = np.stack([np.stack([v[s + 16 * c: s + 16 * c + 16] for c in range(15)]) for s in starts]); return np.repeat(a[:, None], 15, axis=1).reshape(len(starts), 225, 16)

def knn_cos(Q, B):                                    # Q [m,d], B [nw,225,d] -> k3 of per-window 0.5*(1-max cos)
    def nz(x): n = np.linalg.norm(x, axis=-1, keepdims=True); return np.where(n > 0, x / np.maximum(n, 1e-12), 0.0)
    q = nz(Q); b = nz(B).reshape(-1, B.shape[-1]); S = (q @ b.T).reshape(len(Q), B.shape[0], B.shape[1]).max(2)
    d = 0.5 * (1 - S); d.sort(1); return d[:, 2]
def knn_euc(Q, B):
    Bf = B[:, :15, :] if B.shape[1] == 225 else B     # row 0 holds the 15 unique column spans (rows replicate)
    d = np.sqrt(((Q[:, None, None, :] - Bf[None]) ** 2).sum(-1)).min(2); d.sort(1); return d[:, 2]

def stage_a(model, res, gate):
    fam, seed, vr, vt, bank, clean, cls = res
    allimgs = [bank, clean] + [cls[c]["imgs"] for c in CLASSES]; sizes = [len(x) for x in allimgs]; E = encode(model, np.concatenate(allimgs))
    off = np.cumsum([0] + sizes); sl = lambda i: slice(off[i], off[i + 1])
    lv = {"PIX": pix_tokens(np.concatenate(allimgs))}; lv.update(E)
    gate["B0_shape"] = list(E["B0"].shape[1:]); 
    bankF = {k: lv[k][sl(0)] for k in ("PIX", "B0", "B3", "B6", "B9", "F")}; mu = {k: bankF[k].mean(0) for k in ("F", "B6")}
    bankF["FC"] = bankF["F"] - mu["F"]; bankF["B6C"] = bankF["B6"] - mu["B6"]; bankF["NUM"] = num_tokens(vr, BSTARTS)
    def feats(i, v, starts):
        d = {k: lv[k][sl(i)] for k in ("PIX", "B0", "B3", "B6", "B9", "F")}; d["FC"] = d["F"] - mu["F"]; d["B6C"] = d["B6"] - mu["B6"]; d["NUM"] = num_tokens(v, starts); return d
    cf = feats(1, vt, QSTARTS); inkmask = (clean < 255).reshape(len(clean), 15, 16, 15, 16).any((2, 4)).reshape(len(clean), 225)
    negidx = np.argwhere(inkmask); out = {"neg": {}, "pos": {}, "render": {}}
    def score_block(F_, idx):
        r = {}
        for k in KNN_LEVELS:
            Q = F_[k][idx[:, 0], idx[:, 1]]
            r["knn_" + k] = (knn_euc(Q, bankF[k]) if k == "NUM" else knn_cos(Q, bankF[k])).astype(np.float32)
        for k in LEVELS: r["x_" + k] = F_[k][idx[:, 0], idx[:, 1]].astype(np.float16)
        return r
    out["neg"] = score_block(cf, negidx)
    rr, cc_ = negidx[:, 1] // 15, negidx[:, 1] % 15; inner = (rr > 0) & (rr < 14) & (cc_ > 0) & (cc_ < 14)
    out["ineg"] = score_block(cf, negidx[inner]); out["pneg"] = {}
    for j, c in enumerate(CLASSES):
        wins = cls[c]["wins"]; A = cls[c]["imgs"]; Cimg = clean[wins]
        diff = (A != Cimg); vis = diff.reshape(len(wins), -1).any(1); out["render"][c] = dict(pairs=int(len(wins)), visible=int(vis.sum()), changed_px_mean=float(diff.reshape(len(wins), -1).sum(1).mean()), nclip=int(cls[c]["nclip"]))
        tokmask = diff.reshape(len(wins), 15, 16, 15, 16).any((2, 4)).reshape(len(wins), 225); idx = np.argwhere(tokmask)
        if len(idx) == 0: out["pos"][c] = None; continue
        out["pos"][c] = score_block(feats(2 + j, cls[c]["v"], [QSTARTS[w] for w in wins]), idx)
        out["pneg"][c] = score_block(cf, np.stack([np.asarray(wins)[idx[:, 0]], idx[:, 1]], 1))
    return out

def stage_b(per_base):
    from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import GroupKFold; from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(SEED); res = {}
    keepI = [rng.choice(len(o["ineg"]["knn_F"]), size=min(NEG_CAP, len(o["ineg"]["knn_F"])), replace=False) for o in per_base]
    for c in CLASSES:
        P = [(b, o["pos"][c], o["pneg"][c]) for b, o in enumerate(per_base) if o["pos"][c] is not None]
        if not P: continue
        npos = sum(len(p["knn_F"]) for _, p, _ in P); res[c] = {"A1_knn": {}, "A2_knn": {}, "A1_probe": {}, "A2_probe": {}, "n_pos": int(npos)}
        for k in KNN_LEVELS:
            sp = np.concatenate([p["knn_" + k] for _, p, _ in P]); sn1 = np.concatenate([q["knn_" + k] for _, _, q in P])
            sn2 = np.concatenate([o["ineg"]["knn_" + k] for o in per_base])
            res[c]["A1_knn"][k] = float(roc_auc_score(np.r_[np.ones(len(sp)), np.zeros(len(sn1))], np.r_[sp, sn1]))
            res[c]["A2_knn"][k] = float(roc_auc_score(np.r_[np.ones(len(sp)), np.zeros(len(sn2))], np.r_[sp, sn2]))
        if len(P) < 5: continue
        for tag in ("A1", "A2"):
            for k in LEVELS:
                Xp = [p["x_" + k] for _, p, _ in P]; gp_ = [np.full(len(p["knn_F"]), b) for b, p, _ in P]
                if tag == "A1": Xn = [q["x_" + k] for _, _, q in P]; gn = [np.full(len(q["knn_F"]), b) for b, _, q in P]
                else: Xn = [o["ineg"]["x_" + k][keepI[b]] for b, o in enumerate(per_base)]; gn = [np.full(len(keepI[b]), b) for b in range(len(per_base))]
                X = np.concatenate(Xp + Xn).astype(np.float32); y = np.r_[np.ones(sum(len(x) for x in Xp)), np.zeros(sum(len(x) for x in Xn))]; g = np.concatenate(gp_ + gn)
                oof = np.zeros(len(y))
                for tr, te in GroupKFold(5).split(X, y, g):
                    sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit(sc.transform(X[tr]), y[tr])
                    oof[te] = clf.decision_function(sc.transform(X[te]))
                res[c][tag + "_probe"][k] = float(roc_auc_score(y, oof))
    return res

def main():
    import torch, open_clip, multiprocessing as mp
    torch.set_num_threads(14); OUT.mkdir(parents=True, exist_ok=True); t0 = time.time(); gate = {}
    sys.path.insert(0, str(SRC)); from preprocessing.draw_image import draw_image
    vr, vt, _ = cc.base("MSEAS", 9001); up, _ = draw_image("x", str(OUT / "_tmp"), vt[120:360], np.arange(120, 360), None, True, False, (240, 240), 100, ("-", 1, "*", 0.1, "black", (0, 1)), "line")
    gate["render_vs_upstream_max_abs"] = int(np.abs(np.rint(np.asarray(up) * 255).astype(int)[0] - draw(vt[120:360], 120).astype(int)).max())
    if gate["render_vs_upstream_max_abs"] != 0: print("TECH_STOP render", gate); sys.exit(7)
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-16-plus-240", pretrained=str(WTS), vision_cfg={"output_tokens": True, "width": 896, "image_size": 240, "layers": 12, "patch_size": 16})
    model.eval(); per_base = []
    with mp.get_context("spawn").Pool(5) as pool:
        for res in pool.imap(render_base, cc.base_ids(SEEDS)):
            per_base.append(stage_a(model, res, gate)); print("A", res[0], res[1], round(time.time() - t0, 1), flush=True)
    gate["n_bases"] = len(per_base); gate["neg_tokens_per_base"] = [int(len(o["neg"]["knn_F"])) for o in per_base]
    if MODE == "SMOKE":
        gate["pos_tokens_base0"] = {c: (None if v is None else int(len(v["knn_F"]))) for c, v in per_base[0]["pos"].items()}
        (OUT / "smoke_gate.json").write_text(json.dumps(gate, indent=1)); print("TN1_SMOKE_DONE", json.dumps(gate)[:1500]); return
    r = {"addendum_A": stage_b(per_base), "gate": gate, "wall_s": round(time.time() - t0, 1)}
    (OUT / "tn1_addA_results.json").write_text(json.dumps(r, indent=1)); print("TN1_ADDA_DONE", r["wall_s"])
if __name__ == "__main__":
    main()
