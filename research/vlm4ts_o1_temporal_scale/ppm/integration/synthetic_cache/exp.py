"""Minimal synthetic experiment: why does a ViT4TS-style frozen-CLIP screener miss
single-point anomalies, and which cheap change fixes it without hurting
contextual (slope-hard) anomalies?  Synthetic data only; no Yahoo data touched."""
import numpy as np, torch, open_clip, pywt, time, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import detrend
from scipy.ndimage import median_filter
torch.set_num_threads(14)
rng = np.random.default_rng(7)
T, W, S = 1680, 240, 60
NW = (T - W) // S + 1   # 25

# ---------------- synthetic A3-like series ----------------
def base_series(r):
    t = np.arange(T)
    A24, A168 = r.uniform(4, 12), r.uniform(2, 8)
    ph = r.uniform(0, 2*np.pi, 2)
    seas = A24*np.sin(2*np.pi*t/24+ph[0]) + A168*np.sin(2*np.pi*t/168+ph[1])
    return t, seas, r.uniform(-0.01, 0.01)*t*A24, A24, ph

def make_point(r):
    t, seas, trend, A24, ph = base_series(r)
    x = seas + trend + r.normal(0, 1, T)
    lab = np.zeros(T, int); mag = np.zeros(T)
    pos = r.choice(np.arange(10, T-10), r.integers(3, 9), replace=False)
    for p in pos:
        k = r.choice([3, 4, 6, 10]); x[p] += r.choice([-1, 1])*k
        lab[p] = 1; mag[p] = k
    return x, lab, mag

def make_ctx(r):
    t, seas, trend, A24, ph = base_series(r)
    x = seas + trend
    lab = np.zeros(T, int); mag = np.zeros(T)
    starts = r.choice(np.arange(60, T-120, 200), r.integers(2, 4), replace=False)
    for s0 in starts:
        L = int(r.integers(36, 73)); seg = slice(s0, s0+L); kind = int(r.integers(0, 3))
        tt = np.arange(s0, s0+L)
        day = A24*np.sin(2*np.pi*tt/24+ph[0])
        if kind == 0:   x[seg] -= 0.8*day                                  # amplitude damping
        elif kind == 1: x[seg] += -day + A24*np.sin(2*np.pi*tt/12+ph[0])   # frequency doubling
        else:           x[seg] -= 2*day                                    # phase flip
        lab[seg] = 1; mag[seg] = kind + 1
    x = x + r.normal(0, 1, T)
    return x, lab, mag

# ---------------- preprocessing (upstream: detrend + global min-max) ----------
def prep(x):
    y = detrend(x); return (y - y.min())/(y.max() - y.min())

def resid_z(x):
    y = detrend(x); yp = np.pad(y, 4, mode="edge")
    nb = np.stack([yp[4+o:4+o+len(y)] for o in (-4, -3, -2, -1, 1, 2, 3, 4)])
    r = y - np.median(nb, 0)          # leave-one-out neighbour median (never exactly 0)
    mad = np.median(np.abs(r - np.median(r)))*1.4826 + 1e-9
    return r/mad

# ---------------- rendering ----------------
fig = plt.figure(figsize=(2.4, 2.4), dpi=100); ax = fig.add_axes([0, 0, 1, 1])
def line_img(seg, lw=1.0):
    ax.cla(); ax.set_axis_off(); ax.set_xlim(0, W-1); ax.set_ylim(0, 1)
    ax.plot(np.arange(len(seg)), seg, '-', lw=lw, marker='*', ms=0.1, color='black')
    fig.canvas.draw(); a = np.asarray(fig.canvas.buffer_rgba())[..., 0].astype(np.float32)/255
    return a.copy()   # (240,240) gray, 1 = white

def reprs(x):
    xn = prep(x)
    rz = resid_z(x); rn = np.clip(rz, -10, 10)/20 + 0.5
    d = np.diff(xn, prepend=xn[0]); dz = d/(np.median(np.abs(d))*1.4826+1e-9); dn = np.clip(dz, -10, 10)/20 + 0.5
    cw, _ = pywt.cwt(detrend(x), np.geomspace(1, 32, 24), 'mexh')
    cw = np.abs(cw); cw = np.clip(cw/np.percentile(cw, 99.5), 0, 1)
    out = {k: [] for k in ["LINE", "THICK", "RESID", "RGB", "CWT"]}
    for i in range(NW):
        sl = slice(i*S, i*S+W)
        g = line_img(xn[sl]); out["LINE"].append(np.stack([g]*3, -1))
        out["THICK"].append(np.stack([line_img(xn[sl], 3.0)]*3, -1))
        gr = line_img(rn[sl]); out["RESID"].append(np.stack([gr]*3, -1))
        out["RGB"].append(np.stack([g, gr, line_img(dn[sl])], -1))
        c = 1 - np.repeat(cw[:, sl], 10, axis=0)          # 24 scales x10 rows = 240 rows
        out["CWT"].append(np.stack([c]*3, -1).astype(np.float32))
    return out

# ---------------- CLIP token extraction (no CLIP mean/std, like upstream) ------
model, _, _ = open_clip.create_model_and_transforms('ViT-B-16-plus-240', pretrained='weights/vitb16p240.bin')
model.eval(); vis = model.visual
LAYERS = [3, 6, 10]          # 10 = penultimate block (upstream readout)
cap = {}
for li in LAYERS:
    vis.transformer.resblocks[li].register_forward_hook(lambda m, i, o, li=li: cap.__setitem__(li, o))
@torch.no_grad()
def tokens(imgs):
    x = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float()
    res = {li: [] for li in LAYERS}
    for b in range(0, len(x), 32):
        vis(x[b:b+32])
        for li in LAYERS: res[li].append(cap[li][:, 1:, :].clone())
    return {li: torch.cat(v) for li, v in res.items()}            # (NW,225,D)

# ---------------- ViT4TS-style scoring ----------------
def pool(F, k):
    g = F.view(F.shape[0], 15, 15, -1).permute(0, 3, 1, 2)
    return torch.nn.functional.avg_pool2d(g, k, 1).flatten(2).transpose(1, 2)

def allpairs(F):   # median over j!=i of min-patch cosine distance
    Fn = torch.nn.functional.normalize(F, dim=-1); N = F.shape[0]
    out = torch.empty(N, F.shape[1])
    for i in range(N):
        sim = torch.einsum('pd,jqd->jpq', Fn[i], Fn)
        d = 1 - sim.max(-1).values
        d = torch.cat([d[:i], d[i+1:]]); out[i] = d.median(0).values
    return out

def harmonic(sc, k):
    n = 16 - k; N = sc.shape[0]; inv = torch.zeros(N, 15, 15); cnt = torch.zeros(15, 15)
    s = sc.view(N, n, n)
    for a in range(k):
        for b in range(k):
            inv[:, a:a+n, b:b+n] += 1/(s+1e-8); cnt[a:a+n, b:b+n] += 1
    return (cnt/inv).flatten(1)

def window_maps(F, scales=("P", "M", "L")):
    maps = []
    if "P" in scales: maps.append(allpairs(F))
    if "M" in scales: maps.append(harmonic(allpairs(pool(F, 2)), 2))
    if "L" in scales: maps.append(harmonic(allpairs(pool(F, 3)), 3))
    m = torch.stack(maps).mean(0).view(-1, 1, 15, 15)
    m = torch.nn.functional.interpolate(m, size=(240, 240), mode='bilinear', align_corners=False)[:, 0]
    return m.topk(60, dim=1).values.mean(1).numpy()     # (NW,240) per-column top-25% rows

def stitch(V):
    acc = np.zeros(T); c = np.zeros(T)
    for i in range(NW):
        acc[i*S:i*S+W] += V[i]; c[i*S:i*S+W] += 1
    return acc/np.maximum(c, 1)

def shift_imgs(imgs, s):
    out = []
    for im in imgs:
        z = np.ones_like(im); z[:, :W-s] = im[:, s:]; out.append(z)   # column c shows time c+s
    return out

# ---------------- run ----------------
NS = int(sys.argv[1]) if len(sys.argv) > 1 else 24
series = [("point",)+make_point(rng) for _ in range(NS)] + [("ctx",)+make_ctx(rng) for _ in range(NS)]
scores = {}; t0 = time.time()
for si, (fam, x, lab, mag) in enumerate(series):
    R = reprs(x); sc = {}
    for name, imgs in R.items():
        tk = tokens(imgs)
        V0 = window_maps(tk[10]); sc[name] = stitch(V0)
        if name == "LINE":
            sc["LINE_L3"] = stitch(window_maps(tk[3])); sc["LINE_L6"] = stitch(window_maps(tk[6]))
            sc["LINE_Ponly"] = stitch(window_maps(tk[10], ("P",)))
            acc = [sc["LINE"]]
            for s in (4, 8, 12):
                Vs = window_maps(tokens(shift_imgs(imgs, s))[10])
                Vb = V0.copy(); Vb[:, s:] = Vs[:, :W-s]
                acc.append(stitch(Vb))
            sc["LINE_SHIFT"] = np.mean(acc, 0)
    scores[si] = sc
    print(f"{si} {fam} {time.time()-t0:.0f}s", flush=True)

np.savez_compressed("exp_point/scores.npz",
    fam=np.array([s[0] for s in series]), X=np.stack([s[1] for s in series]),
    LAB=np.stack([s[2] for s in series]), MAG=np.stack([s[3] for s in series]),
    **{k: np.stack([scores[i][k] for i in range(len(series))]) for k in scores[0]})
print("done", time.time()-t0)
