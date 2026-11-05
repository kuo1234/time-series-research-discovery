"""Bold test 2: vision-native temporal super-resolution by input-gradient saliency.
target_i = sum_p s_p * stopgrad(s_p / max s)   (P, M, L scales; memory tokens of other windows detached)
g_i(c) = sum_rows |d target_i / d img * (img - 1)|  (grad x input relative to white background -> stroke pixels only)
Readouts per time t:  SAL = stitched g;  COARSE = upstream map;  SALxC = COARSE * g/mean(g) per window."""
import numpy as np, torch, sys, time
src = open('exp_point/exp.py').read().split('# ---------------- run')[0]
src = src.replace("rng = np.random.default_rng(7)", "rng = np.random.default_rng(int(sys.argv[2]))")
src = src.replace("LAYERS = [3, 6, 10]", "LAYERS = [6, 11]")
exec(src)
LAYER = sys.argv[3] if len(sys.argv) > 3 else 'B7'

def feats(x):   # x (B,3,240,240) -> tokens with graph
    vis(x)
    return cap[6][:, 1:, :] if LAYER == 'B7' else vis.ln_post(cap[11][:, 1:, :])

def mem_score(Fi, Mlist):   # Fi (PP,D) grad; Mlist list of (QQ,D) detached -> (PP,)
    Fi = torch.nn.functional.normalize(Fi, dim=-1)
    d = torch.stack([1 - (Fi @ torch.nn.functional.normalize(M, dim=-1).T).max(-1).values for M in Mlist])
    return d.median(0).values

def pooled(F, k):
    g = F.view(-1, 15, 15, F.shape[-1]).permute(0, 3, 1, 2)
    return torch.nn.functional.avg_pool2d(g, k, 1).flatten(2).transpose(1, 2)

def window_scores_and_saliency(imgs):
    X = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float()
    with torch.no_grad():
        Fm = torch.cat([feats(X[b:b+25]).clone() for b in range(0, len(X), 25)])
    Mm = {1: Fm, 2: pooled(Fm, 2), 3: pooled(Fm, 3)}
    N = len(X); coarse = np.zeros((N, 240)); sal = np.zeros((N, 240))
    for b in range(0, N, 8):
        xb = X[b:b+8].clone().requires_grad_(True)
        F = feats(xb); tot = 0; maps_b = []
        for k, idx in enumerate(range(b, min(b+8, N))):
            others = [j for j in range(N) if j != idx]
            parts = []
            for kk in (1, 2, 3):
                Fi = F[k] if kk == 1 else pooled(F[k:k+1], kk)[0]
                s = mem_score(Fi, [Mm[kk][j] for j in others])
                tot = tot + (s * (s / s.max()).detach()).sum()
                parts.append(s.detach() if kk == 1 else harmonic(s.detach()[None], kk)[0])
            m = torch.stack(parts).mean(0).view(1, 1, 15, 15)
            m = torch.nn.functional.interpolate(m, size=(240, 240), mode='bilinear', align_corners=False)[0, 0]
            coarse[idx] = m.topk(60, dim=0).values.mean(0).numpy()
        tot.backward()
        gx = (xb.grad * (xb.detach() - 1)).abs().sum(1).sum(1)        # (B, 240) per column
        sal[b:b+len(xb)] = gx.numpy()
    return coarse, sal

NS = int(sys.argv[1])
series = [("point",)+make_point(rng) for _ in range(NS)] + [("ctx",)+make_ctx(rng) for _ in range(NS)]
out = {"COARSE": [], "SAL": [], "SALxC": []}; t0 = time.time()
for si, (fam, x, lab, mag) in enumerate(series):
    xn = prep(x)
    imgs = [np.stack([line_img(xn[i*S:i*S+W])]*3, -1) for i in range(NW)]
    c, g = window_scores_and_saliency(imgs)
    gn = g/(g.mean(1, keepdims=True)+1e-12)
    out["COARSE"].append(stitch(c)); out["SAL"].append(stitch(g)); out["SALxC"].append(stitch(c*gn))
    print(si, fam, f"{time.time()-t0:.0f}s", flush=True)
np.savez_compressed(f"exp_point/scores4_{LAYER}_seed{sys.argv[2]}.npz", fam=np.array([s[0] for s in series]),
    X=np.stack([s[1] for s in series]), LAB=np.stack([s[2] for s in series]), MAG=np.stack([s[3] for s in series]),
    **{k: np.stack(v) for k, v in out.items()})
print("done", time.time()-t0)
