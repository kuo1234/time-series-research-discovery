"""Issue #91 R3 fixture: generators, events, normalisations, renderer (PROTOCOL.md sections 2 and 6).
Labels (event positions) are produced here by construction; the scorer never reads them."""
from __future__ import annotations

import hashlib
from io import BytesIO

import numpy as np
from scipy.signal import detrend

T, WIN, STEP = 1440, 240, 60
STARTS = list(range(0, T - WIN + 1, STEP))          # 21 views
GENERATORS = ("AR2", "SEAS", "RWS")
BASE_SEEDS = tuple(range(202611260001, 202611260011))
SMOKE_SEED = 202611269001
RATIOS = (1, 4, 16)
DISTS = {"NEAR": 90, "FAR": 480}
WTYPES = ("SPIKE4", "REV16")
W_AMP = 0.4
PLOT = ("-", 1, "*", 0.1, "black", (0, 1))


def rng(seed: int, namespace: str) -> np.random.Generator:
    d = hashlib.sha256(namespace.encode()).digest()
    return np.random.default_rng(np.random.SeedSequence([seed, int.from_bytes(d[:4], "little"),
                                                         int.from_bytes(d[4:8], "little")]))


def base_series(gen: str, seed: int, ns: str = "base") -> np.ndarray:
    g = rng(seed, f"r3:{gen}:{ns}")
    t = np.arange(T, dtype=np.float64)
    if gen == "AR2":
        n = 500 + T
        eps = 0.025 * g.standard_t(5, n) / np.sqrt(5.0 / 3.0)
        x = np.zeros(n)
        for i in range(2, n):
            x[i] = 1.90 * x[i - 1] - 0.91 * x[i - 2] + eps[i]
        return x[500:].copy()
    if gen == "SEAS":
        p1 = g.uniform(48, 144)
        p2 = p1 / g.uniform(2.5, 4.0)
        f1, f2 = g.uniform(0, 2 * np.pi, 2)
        slope = g.uniform(-1, 1) / T
        e = g.normal(0, 0.05, T)
        ar = np.zeros(T)
        for i in range(1, T):
            ar[i] = 0.7 * ar[i - 1] + e[i]
        return np.sin(2 * np.pi * t / p1 + f1) + 0.35 * np.sin(2 * np.pi * t / p2 + f2) + slope * t + ar
    if gen == "RWS":
        w = np.cumsum(g.normal(0, 1, T + 8))
        sm = np.convolve(w, np.ones(9) / 9, mode="valid")
        return sm + 0.02 * np.std(sm) * g.normal(0, 1, T)
    raise ValueError(gen)


def events(gen: str, seed: int) -> dict:
    g = rng(seed, f"r3:{gen}:pos")
    tw = int(g.integers(560, 821))
    sw = float(g.choice([-1.0, 1.0]))
    ss = float(g.choice([-1.0, 1.0]))
    return {"t_w": tw, "sign_w": sw, "sign_s": ss, "t_s": {d: tw + off for d, off in DISTS.items()}}


def range_b(x: np.ndarray) -> float:
    y = detrend(x)
    return float(y.max() - y.min())


def add_weak(x: np.ndarray, wtype: str, ev: dict, rb: float) -> np.ndarray:
    y = x.copy()
    tw = ev["t_w"]
    if wtype == "SPIKE4":
        y[tw - 2:tw + 2] += ev["sign_w"] * W_AMP * rb
    elif wtype == "REV16":
        y[tw - 8:tw + 8] = y[tw - 8:tw + 8][::-1].copy()
    else:
        raise ValueError(wtype)
    return y


def add_strong(x: np.ndarray, r: float, ts: int, sign: float, rb: float) -> np.ndarray:
    y = x.copy()
    y[ts - 2:ts + 2] += sign * r * rb
    return y


def weak_span(wtype: str, tw: int) -> tuple[int, int]:
    return (tw - 2, tw + 2) if wtype == "SPIKE4" else (tw - 8, tw + 8)


# ---------------------------------------------------------------- normalisation -> 21 window value arrays
def norm_windows(x: np.ndarray, mode: str, ref: np.ndarray | None = None) -> list[np.ndarray]:
    """mode: OWN | FULLFIX | DTFIX | D1 | D2.  ref = the paired W-only series for the oracles."""
    if mode in ("OWN", "D1", "D2"):
        y = detrend(x)
    else:
        line_ref = ref - detrend(ref)
        y = x - line_ref
    if mode == "OWN" or mode == "DTFIX":
        lo, hi = y.min(), y.max()
        z = (y - lo) / (hi - lo) if hi > lo else np.zeros_like(y)
    elif mode == "FULLFIX":
        yr = detrend(ref)
        lo, hi = yr.min(), yr.max()
        z = (y - lo) / (hi - lo)
    elif mode == "D1":
        lo, hi = np.quantile(y, [0.005, 0.995])
        z = 0.1 + 0.8 * (y - lo) / (hi - lo)
    elif mode == "D2":
        out = []
        for s in STARTS:
            w = y[s:s + WIN]
            lo, hi = w.min(), w.max()
            out.append((w - lo) / (hi - lo) if hi > lo else np.zeros_like(w))
        return out
    else:
        raise ValueError(mode)
    return [z[s:s + WIN] for s in STARTS]


def draw(vals: np.ndarray, x0: int) -> np.ndarray:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    ls, lw, mk, ms, col, ylim = PLOT
    plt.figure(figsize=(2.4, 2.4), dpi=100)
    plt.plot(np.arange(x0, x0 + len(vals), dtype=float), np.asarray(vals, dtype=float), linestyle=ls,
             linewidth=lw, marker=mk, markersize=ms, color=col)
    plt.ylim(ylim)
    plt.xticks([])
    plt.yticks([])
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    plt.margins(0, 0)
    buf = BytesIO()
    plt.savefig(buf, format="png", pad_inches=0)
    plt.close()
    buf.seek(0)
    im = np.asarray(Image.open(buf).convert("RGB"))
    assert im.shape == (240, 240, 3), im.shape
    assert np.array_equal(im[..., 0], im[..., 1]) and np.array_equal(im[..., 0], im[..., 2])
    return im[..., 0].copy()


def render(x: np.ndarray, mode: str, ref: np.ndarray | None = None) -> list[np.ndarray]:
    return [draw(w, s) for w, s in zip(norm_windows(x, mode, ref), STARTS)]


# ---------------------------------------------------------------- condition sets
def conditions(gen: str, seed: int, stage: int) -> tuple[dict, dict]:
    """Returns ({cond: (values, mode, ref_values_or_None)}, meta). 'BANK_<mode>' are REF memory series."""
    x0 = base_series(gen, seed)
    rb = range_b(x0)
    ev = events(gen, seed)
    bank = base_series(gen, seed, ns="ref")
    C, meta = {}, {"gen": gen, "seed": seed, "R_b": rb, **ev, "kappa": {}}
    W = {wt: add_weak(x0, wt, ev, rb) for wt in WTYPES}
    WS = {}
    for wt in WTYPES:
        for r in RATIOS:
            for d, ts in ev["t_s"].items():
                v = add_strong(W[wt], r, ts, ev["sign_s"], rb)
                WS[(wt, r, d)] = v
                meta["kappa"][f"{wt}_r{r}_{d}"] = range_b(v) / range_b(W[wt])
    S = {r: add_strong(x0, r, ev["t_s"]["FAR"], ev["sign_s"], rb) for r in RATIOS}
    if stage == 1:
        C["BANK_OWN"] = (bank, "OWN", None)
        for wt in WTYPES:
            C[f"W_{wt}"] = (W[wt], "OWN", None)
            for r in RATIOS:
                for d in DISTS:
                    C[f"WS_{wt}_r{r}_{d}"] = (WS[(wt, r, d)], "OWN", None)
                    C[f"FULLFIX_{wt}_r{r}_{d}"] = (WS[(wt, r, d)], "FULLFIX", W[wt])
                    if r == 16:
                        C[f"DTFIX_{wt}_r{r}_{d}"] = (WS[(wt, r, d)], "DTFIX", W[wt])
    else:
        for r in RATIOS:
            C[f"S_r{r}|OWN"] = (S[r], "OWN", None)
        C["BANK_OWN"] = (bank, "OWN", None)
        for wt in WTYPES:                      # Amendment A1: same-platform OWN references for Stage 2
            C[f"W_{wt}|OWN"] = (W[wt], "OWN", None)
            for r in RATIOS:
                for d in DISTS:
                    C[f"WS_{wt}_r{r}_{d}|OWN"] = (WS[(wt, r, d)], "OWN", None)
        for D in ("D1", "D2"):
            C[f"BANK_{D}"] = (bank, D, None)
            for r in RATIOS:
                C[f"S_r{r}|{D}"] = (S[r], D, None)
            for wt in WTYPES:
                C[f"W_{wt}|{D}"] = (W[wt], D, None)
                for r in RATIOS:
                    for d in DISTS:
                        C[f"WS_{wt}_r{r}_{d}|{D}"] = (WS[(wt, r, d)], D, None)
    return C, meta
