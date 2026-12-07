"""S4_MAIN mini-lab: fast local (MPS) prototyping of ViT4TS variants on a handful of exposed DEV series.

Not the official harness (that is stage4/harness, S4_BENCH). Used only to triage hypotheses quickly; anything promising
is re-implemented / re-run in the official harness.  Renderer = vendored upstream-parity `draw` (i94_pipeline); encoder =
vendored ForkEncoder (open_clip ViT-B-16-plus-240, upstream contract: grayscale replicated, no CLIP mean/std).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Remote/other-host override (defaults = original local MPS setup): S4LAB_SP, S4LAB_DEVICE, S4LAB_CACHE, S4LAB_LEDGER, S4LAB_WEIGHTS.
SP = Path(os.environ.get("S4LAB_SP", "/private/tmp/claude-501/-Users-kuo-Desktop-code-time-series-research-discovery/5fb41114-37c0-41ee-8ecd-4fa51445ddbd/scratchpad"))
DEVICE = os.environ.get("S4LAB_DEVICE", "mps")
A = SP / "assets"
for p in [A / "remote/s2h", A / "remote/i96_code_v5/vendor_i94", A / "remote/i96_code_v5", A / "remote/s2c", A / "remote/vlm4ts_src"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
WEIGHTS = Path(os.environ.get("S4LAB_WEIGHTS", A / "weights/vit_b_16_plus_240-laion400m_e31-8fb26589.pt"))
CACHE = Path(os.environ.get("S4LAB_CACHE", SP / "main/cache"))
CACHE.mkdir(parents=True, exist_ok=True)
LEDGER = Path(os.environ.get("S4LAB_LEDGER", Path(__file__).resolve().parents[2] / "ledger/stage4_ledger.jsonl"))

_ENC = None


def enc():
    global _ENC
    if _ENC is None:
        import s2_fork_encoder as fe
        if DEVICE == "cuda":
            import torch
            torch.cuda.set_per_process_memory_fraction(0.08)
        _ENC = fe.ForkEncoder(WEIGHTS, device=DEVICE, bs=64)
    return _ENC


def own(x):
    from scipy.signal import detrend
    x = np.asarray(x, float)
    y = detrend(x)
    lo, hi = y.min(), y.max()
    return np.zeros_like(y) if hi - lo <= 1e-9 * (np.abs(x).max() + 1e-300) else (y - lo) / (hi - lo)


def draw(vals):
    import i94_pipeline as pl
    return pl.draw(np.asarray(vals, float), 0)


def starts_of(T, W, S):
    st = list(range(0, max(T - W, 0) + 1, S))
    if st[-1] + W < T:
        st.append(T - W)
    return np.asarray(st)


def resample(seg, n=240):
    seg = np.asarray(seg, float)
    if len(seg) == n:
        return seg
    return np.interp(np.linspace(0, len(seg) - 1, n), np.arange(len(seg)), seg)


def render(z, W=240, S=60, px=240):
    """Windows of W raw points (stride S) of the normalised series z, each resampled to px points then drawn."""
    st = starts_of(len(z), W, S)
    imgs = np.stack([draw(resample(z[s:s + W], px)) for s in st]).astype(np.uint8)
    return imgs, st


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def tokens(imgs, layers=(12,), tag="lab"):
    """-> dict layer -> float16 [n,225,896]; cached on disk by image sha."""
    key = _sha(imgs)[:24] + "_" + "-".join(map(str, layers))
    f = CACHE / f"tok_{key}.npz"
    if f.exists():
        z = np.load(f)
        return {int(k[1:]): z[k] for k in z.files}
    import torch
    t0 = time.perf_counter()
    out = enc().tokens(imgs, layers=layers)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elif DEVICE == "mps":
        torch.mps.synchronize()
    sec = time.perf_counter() - t0
    res = {L: out[L].detach().float().cpu().numpy().reshape(len(imgs), 225, -1).astype(np.float16) for L in layers}
    np.savez(f, **{f"L{L}": v for L, v in res.items()})
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as fh:
        fh.write(json.dumps({"agent": "S4_POP", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "purpose": tag,
                             "n_forward": int(len(imgs)), "gpu_seconds": round(sec, 3), "device": DEVICE,
                             "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
                             "inputs_sha256": _sha(imgs)[:16], "status": "ok"}) + "\n")
    return res


def knn_grid(Zq, Zr, excl, k=3, mode="cross"):
    """Zq [n,N,D] query tokens, Zr [m,N,D] reference tokens, excl [n,m] bool (True = not allowed).
    mode 'cross': per ref window min over all ref positions (OEWK); 'pos': same position only (aligned memory);
    'nbr': positions within +-1 column (and same row band +-1).  -> [n,N] k-th smallest over allowed ref windows."""
    import torch
    F = torch.nn.functional
    dev = DEVICE if DEVICE == "cuda" else ("mps" if torch.backends.mps.is_available() else "cpu")
    zq = F.normalize(torch.from_numpy(np.asarray(Zq, np.float32)).to(dev), dim=-1)
    zr = F.normalize(torch.from_numpy(np.asarray(Zr, np.float32)).to(dev), dim=-1)
    n, N, D = zq.shape
    m = zr.shape[0]
    ex = torch.from_numpy(np.asarray(excl, bool)).to(dev)
    if mode == "cross":
        flat = zr.reshape(m * N, D)
        outc = []
        for a in range(0, n, 8):
            q = zq[a:a + 8]
            sim = (q.reshape(-1, D) @ flat.T).view(q.shape[0], N, m, N).amax(3)
            d = (0.5 * (1 - sim)).masked_fill(ex[a:a + 8][:, None, :], float("inf"))
            outc.append(torch.topk(d, min(k, m), dim=2, largest=False).values[..., -1].cpu())
        return torch.cat(outc).numpy()
    out = []
    for i in range(n):
        if mode == "cross":
            sim = (zq[i] @ zr.reshape(m * N, D).T).view(N, m, N).amax(2)       # [N, m]
        elif mode == "pos":
            sim = torch.einsum("nd,mnd->nm", zq[i], zr)                        # [N, m]
        else:
            g = int(round(N ** 0.5))
            s = torch.einsum("nd,mkd->nmk", zq[i], zr).view(g, g, m, g, g)     # [r,c,m,r',c']
            best = torch.full((g, g, m), -2.0, device=dev)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr = torch.arange(g, device=dev).clamp(0, g - 1)
                    r2 = (rr + dr).clamp(0, g - 1)
                    c2 = (rr + dc).clamp(0, g - 1)
                    v = s[rr[:, None], rr[None, :], :, r2[:, None], c2[None, :]]
                    best = torch.maximum(best, v)
            sim = best.view(N, m)
        d = 0.5 * (1 - sim)
        d[:, ex[i]] = float("inf")
        kk = min(k, int((~ex[i]).sum()))
        out.append(torch.topk(d, max(kk, 1), dim=1, largest=False).values[:, -1].cpu() if kk > 0 else torch.zeros(N))
    return torch.stack(out).numpy()


def readout(grid, st, T, W):
    """grid [n,225] -> point scores: per-view 240 vector (i96 readout: rows bilinear, top-25% rows) -> map to W raw
    points -> average over covering views."""
    import torch
    import i96_core as core
    g = torch.from_numpy(np.nan_to_num(np.asarray(grid, float).reshape(-1, 15, 15), posinf=0.0))
    vec = core.grid_to_window_vectors(g, core.coarse_centres()).cpu().numpy()      # [n,240]
    out, cnt = np.zeros(T), np.zeros(T)
    for v, s in zip(vec, st):
        vv = resample(v, W)
        out[s:s + W] += vv
        cnt[s:s + W] += 1
    cnt[cnt == 0] = 1
    return out / cnt


def overlap_excl(st, W, gap=None):
    gap = W if gap is None else gap
    st = np.asarray(st)
    return np.abs(st[:, None] - st[None, :]) < gap


# ------------------------------------------------------------------ data
DATA = SP / "data/tsbadu/TSB-AD-U"


def load_tsbad(name):
    import pandas as pd
    import glob
    f = glob.glob(str(DATA / (name + ".csv")))[0]
    d = pd.read_csv(f)
    tr = int(name.split("_tr_")[1].split("_")[0])
    return d.Data.values.astype(float), d.Label.values.astype(int), tr


def period_acf(x, maxlag=5000):
    """label-free dominant period: first ACF peak after first zero crossing (on first <=20k points)."""
    x = np.asarray(x, float)
    x = x - x.mean()
    n = min(len(x), 20000)
    f = np.fft.rfft(x[:n], 2 * n)
    a = np.fft.irfft(f * np.conj(f))[:n]
    a = a / (a[0] + 1e-12)
    z = np.where(a < 0)[0]
    if len(z) == 0:
        return -1
    s = z[0]
    e = min(n, s + maxlag)
    return int(s + np.argmax(a[s:e])) if e > s else -1


def metrics(score, label):
    """VUS-PR (TSB-AD), AUC-PR, top-1 hit (UCR rule +-100)."""
    from sklearn.metrics import average_precision_score
    res = {"AUC_PR": float(average_precision_score(label, score))}
    idx = np.where(label > 0)[0]
    a, b = idx.min(), idx.max()
    am = int(np.argmax(score))
    res["top1"] = int(a - 100 <= am <= b + 100)
    res["VUS_PR"] = vus_pr(score, label)
    return res


def vus_pr(score, label, sw=100):
    """TSB-AD v1.5 VUS-PR (vendored), fixed sliding window sw (mini-lab convention; official harness uses TSB-AD's)."""
    import tsbad_basic_metrics_v1_5 as tb
    s = np.asarray(score, float)
    s = (s - s.min()) / (s.max() - s.min() + 1e-12)
    out = tb.basic_metricor().RangeAUC_volume_opt(labels_original=np.asarray(label, int), score=s, windowSize=int(sw))
    return float(out[-1])
