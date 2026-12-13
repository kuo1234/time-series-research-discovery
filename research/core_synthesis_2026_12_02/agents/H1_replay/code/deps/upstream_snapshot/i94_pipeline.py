"""i94_pipeline.py -- pluggable ViT4TS scorer for Issue #94.

    series --normalize_fn--> canvas coordinates z (T,) in [0,1] (values outside are clipped by the renderer's ylim)
           --render_fn-->    21 grayscale 240x240 images (window 240, stride 60)
           --encode (frozen CLIP ViT-B-16-plus-240, cache by sha1 of the image bytes)--> patch tokens [21,225,896]
           --arms-->         stitched point scores (T,) per arm

Phase-2 tracks swap `normalize_fn` / `render_fn` (and add arms) without touching anything else.

normalize_fn(series) -> np.ndarray (T,)            canvas coordinates for the whole series (windows are z[s:s+240]), or
                     -> list of 21 arrays (240,)   per-window canvases (e.g. per-window min-max)
render_fn(vals, x0) -> uint8 (240, 240)            default `draw` = R3/upstream-identical matplotlib line renderer

Arms (all label-free):
    M0_ORIG  upstream few_shot + UNMODIFIED harmonic_aggregation (idx+1 membership quirk)  [ORIG]
    M0       same-series position-aligned median memory (all 21 views incl. self), FIXED membership (isin(idx))
    OEWK     per-view all-pairs kNN (k=3) over views with |i-j|>3 (window-disjoint), FIXED membership
    REF      median memory of an independent normal series (`bank`) rendered with the same normalize_fn
Torch / open_clip / the VLM4TS@0be0fc5 sources are imported lazily (kuo venv); the normalisers and `draw` need only numpy/scipy/matplotlib.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.signal import detrend

VERSION = "i94_pipeline/1.0"
T, WIN, STEP = 1440, 240, 60
STARTS = list(range(0, T - WIN + 1, STEP))
WEIGHTS_SHA = "8fb26589b9a8bab2e7a683d280e48df89b8e742f3a82132707282620b36facba"
OVL, KNN = 3, 3
PLOT = ("-", 1, "*", 0.1, "black", (0, 1))
_NEAR_CONST = 1e-9      # relative threshold below which a detrended series is treated as constant


# ============================================================================================== normalisers
def _scale(x):
    return float(np.max(np.abs(x))) + 1e-300


class Normalizer:
    """fit(x) -> params ; apply(x, params) -> z ; __call__(x) = apply(x, fit(x)).  Splitting fit/apply lets the geometry
    analysis map a series WITHOUT an event through the mapping fitted on the series WITH it."""
    name = "?"

    def fit(self, x):
        raise NotImplementedError

    def apply(self, x, p):
        raise NotImplementedError

    def __call__(self, x):
        x = np.asarray(x, float)
        return self.apply(x, self.fit(x))


class Own(Normalizer):
    """ORIG/upstream: scipy linear detrend then full-series min-max (== R3 'OWN').  Only change vs R3: a series whose
    detrended range is <= 1e-9*scale is mapped to 0 (R3 had `hi > lo` only); cannot affect any R3/i94 fixture."""
    name = "OWN"

    def fit(self, x):
        y = detrend(x)
        line = x - y
        lo, hi = float(y.min()), float(y.max())
        return {"line": line, "lo": lo, "hi": hi, "const": (hi - lo) <= _NEAR_CONST * _scale(x)}

    def apply(self, x, p):
        if p["const"]:
            return np.zeros_like(x)
        return (x - p["line"] - p["lo"]) / (p["hi"] - p["lo"])


class D1Archive(Normalizer):
    """VERBATIM sealed R3 D1: detrend, q0.005/q0.995 -> [0.1,0.9].  NaN/inf-prone when q-range is 0.  Replay only."""
    name = "D1_ARCHIVE"

    def fit(self, x):
        y = detrend(x)
        lo, hi = np.quantile(y, [0.005, 0.995])
        return {"line": x - y, "lo": lo, "hi": hi}

    def apply(self, x, p):
        return 0.1 + 0.8 * (x - p["line"] - p["lo"]) / (p["hi"] - p["lo"])


class D1Safe(Normalizer):
    """D1 with safe degenerate handling (distinct from the archived behaviour):
       * detrended range <= 1e-9*scale  -> constant canvas 0.5
       * q-range (q_hi-q_lo) < 1e-6 * range -> fall back to full min-max mapped to [0.1,0.9]  (no noise amplification)
       Identical to D1Archive whenever the q-range is non-degenerate (verified on every R3 base)."""
    name = "D1_SAFE"

    def __init__(self, q=(0.005, 0.995), out=(0.1, 0.9)):
        self.q, self.out = q, out

    def fit(self, x):
        y = detrend(x)
        rng = float(y.max() - y.min())
        if rng <= _NEAR_CONST * _scale(x):
            return {"line": x - y, "const": True}
        lo, hi = np.quantile(y, list(self.q))
        fb = False
        if (hi - lo) < 1e-6 * rng:
            lo, hi, fb = float(y.min()), float(y.max()), True
        return {"line": x - y, "lo": float(lo), "hi": float(hi), "const": False, "fallback": fb}

    def apply(self, x, p):
        if p["const"]:
            return np.full_like(x, 0.5)
        a, b = self.out
        return a + (b - a) * (x - p["line"] - p["lo"]) / (p["hi"] - p["lo"])


class D2Safe(Normalizer):
    """Global detrend then per-window min-max (R3 D2, hi>lo guarded).  Returns a list of 21 windows."""
    name = "D2_SAFE"

    def fit(self, x):
        y = detrend(x)
        return {"line": x - y}

    def apply(self, x, p):
        y = x - p["line"]
        out = []
        for s in STARTS:
            w = y[s:s + WIN]
            lo, hi = w.min(), w.max()
            out.append((w - lo) / (hi - lo) if hi > lo else np.zeros_like(w))
        return out


class FullFix(Normalizer):
    """ORACLE (not deployable): detrend line and min/max of the REFERENCE series `ref` (R3 FULLFIX).  Events outside the
    reference range are clipped off the canvas."""
    name = "FULLFIX"

    def __init__(self, ref):
        self.ref = np.asarray(ref, float)

    def fit(self, x):
        yr = detrend(self.ref)
        return {"line": self.ref - yr, "lo": float(yr.min()), "hi": float(yr.max())}

    def apply(self, x, p):
        return (x - p["line"] - p["lo"]) / (p["hi"] - p["lo"])


class DtFix(Normalizer):
    """ORACLE: reference detrend line, min/max recomputed on the series itself (R3 DTFIX)."""
    name = "DTFIX"

    def __init__(self, ref):
        self.ref = np.asarray(ref, float)

    def fit(self, x):
        y = x - (self.ref - detrend(self.ref))
        return {"line": self.ref - detrend(self.ref), "lo": float(y.min()), "hi": float(y.max())}

    def apply(self, x, p):
        return (x - p["line"] - p["lo"]) / (p["hi"] - p["lo"])


NORMALIZERS = {"OWN": Own, "D1_ARCHIVE": D1Archive, "D1_SAFE": D1Safe, "D2_SAFE": D2Safe}


def windows_of(z):
    if isinstance(z, (list, tuple)):
        assert len(z) == len(STARTS)
        return [np.asarray(w, float) for w in z]
    z = np.asarray(z, float)
    assert z.shape == (T,), z.shape
    return [z[s:s + WIN] for s in STARTS]


# ============================================================================================== renderer
def draw(vals: np.ndarray, x0: int) -> np.ndarray:
    """Default renderer: byte-identical to upstream VLM4TS draw_image (R3 gate R0): 240x240 px, no margins, ylim (0,1)."""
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


def render_series(x, normalize_fn, render_fn=draw):
    """-> list of 21 uint8 images"""
    return [render_fn(w, s) for w, s in zip(windows_of(normalize_fn(np.asarray(x, float))), STARTS)]


def sha1_img(im: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(im).tobytes()).hexdigest()


# ============================================================================================== scorer (torch, lazy)
class ViT4TSScorer:
    ARMS = ("M0_ORIG", "M0", "OEWK", "REF")

    def __init__(self, src: str | Path, weights: str | Path, device: str | None = None, nthreads: int = 8, bs: int = 32,
                 cache_dir: str | Path | None = None, max_mem_items: int = 30000):
        self.src, self.weights = Path(src).resolve(), Path(weights).resolve()
        self.device = device or os.environ.get("I94_DEVICE", "cpu")
        self.bs, self.nthreads = bs, nthreads
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_mem = max_mem_items
        self._mem: dict = {}
        self.stats = {"encoded": 0, "cache_hit_mem": 0, "cache_hit_disk": 0, "t_render": 0.0, "t_encode": 0.0, "t_score": 0.0,
                      "n_series": 0}
        self._setup()

    # ------------------------------------------------------------------ setup (same as R3 runner)
    def _setup(self):
        import torch
        torch.set_num_threads(self.nthreads)
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path.insert(0, str(self.src))
        import open_clip
        import models.model_utils as mu
        from models.clip_vision import multi_scale_aggregation
        from models.model_utils import patch_scale
        import ast
        text = (self.src / "models" / "model_utils.py").read_text()
        node = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "harmonic_aggregation"][0]
        seg = ast.get_source_segment(text, node)
        assert seg.count("torch.isin(idx+1, mask_patch)") == 1
        exec(compile(seg.replace("torch.isin(idx+1, mask_patch)", "torch.isin(idx, mask_patch)")
                     .replace("def harmonic_aggregation", "def harmonic_fixed"), "hf", "exec"), mu.__dict__)
        h = hashlib.sha256(Path(self.weights).read_bytes()).hexdigest()
        assert h == WEIGHTS_SHA, h
        vision_cfg = {"output_tokens": True, "width": 896, "image_size": 240, "layers": 12, "patch_size": 16}
        model, _, _ = open_clip.create_model_and_transforms("ViT-B-16-plus-240", pretrained=str(self.weights), vision_cfg=vision_cfg)
        model.eval()
        model.to(self.device)
        self.torch, self.mu, self.msa, self.model = torch, mu, multi_scale_aggregation, model
        self.MASK = patch_scale(image_size=(240, 240))
        self.versions = {"torch": torch.__version__, "open_clip": open_clip.__version__, "device": self.device}

    # ------------------------------------------------------------------ encode with sha1 cache
    def encode(self, imgs):
        """imgs: list/array of uint8 (240,240) -> tokens float32 [n,225,896] (CPU).  Cached by sha1 of the image bytes."""
        torch = self.torch
        keys = [sha1_img(im) for im in imgs]
        need, need_k = [], []
        for im, k in zip(imgs, keys):
            if k in self._mem:
                self.stats["cache_hit_mem"] += 1
            elif self.cache_dir and (self.cache_dir / k[:2] / f"{k}.npy").exists():
                self._mem[k] = torch.from_numpy(np.load(self.cache_dir / k[:2] / f"{k}.npy"))
                self.stats["cache_hit_disk"] += 1
            elif k not in need_k:
                need.append(im)
                need_k.append(k)
        if need:
            t0 = time.time()
            out = []
            with torch.inference_mode():
                for i in range(0, len(need), self.bs):
                    x = torch.from_numpy(np.ascontiguousarray(np.stack(need[i:i + self.bs]))).float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
                    out.append(self.model.encode_image(x.to(self.device))[1].float().cpu())
            tok = torch.cat(out)
            for k, t in zip(need_k, tok):
                self._mem[k] = t.clone()
                if self.cache_dir:
                    d = self.cache_dir / k[:2]
                    d.mkdir(exist_ok=True)
                    np.save(d / f"{k}.npy", t.numpy())
            self.stats["encoded"] += len(need)
            self.stats["t_encode"] += time.time() - t0
        res = torch.stack([self._mem[k] for k in keys])
        while len(self._mem) > self.max_mem:          # FIFO eviction
            self._mem.pop(next(iter(self._mem)))
        return res

    # ------------------------------------------------------------------ scoring primitives (R3 code)
    def _prims(self):
        if hasattr(self, "_p"):
            return self._p
        torch, mu, msa, MASK = self.torch, self.mu, self.msa, self.MASK
        import torch.nn.functional as F

        def member(mask):
            m = mask.T.long()
            A = torch.zeros(225, m.shape[0], dtype=torch.bool)
            for r in range(m.shape[0]):
                A[m[r], r] = True
            return A

        def harmonic_fast(sim, A):
            inv = 1.0 / sim.double()
            num = A.sum(1).double()
            den = torch.where(A.unsqueeze(0), inv.unsqueeze(1), torch.zeros((), dtype=torch.float64)).sum(-1)
            return (num / den).view(-1, 15, 15)

        def medref(Z, sets, memZ=None):
            zq = F.normalize(Z, dim=-1)
            out, cache = [], {}
            for i, S in enumerate(sets):
                key = tuple(S)
                if key not in cache:
                    src = Z[list(S)] if memZ is None else memZ
                    cache[key] = F.normalize(torch.median(src, dim=0).values, dim=-1)
                out.append(0.5 * (1.0 - zq[i] @ cache[key].T).min(dim=1).values)
            return torch.stack(out)

        def pairdist(Z):
            z = F.normalize(Z, dim=-1)
            n, N, Dm = z.shape
            flat = z.reshape(n * N, Dm)
            return torch.stack([0.5 * (1.0 - (z[i] @ flat.T).view(N, n, N).max(dim=2).values) for i in range(n)])

        def ostat(Dt, allowed, k):
            out = []
            for i, S in enumerate(allowed):
                v = Dt[i][:, list(S)]
                out.append(torch.kthvalue(v, min(k, v.shape[1]), dim=1).values)
            return torch.stack(out)

        def fuse_maps(l2, m2, p2):
            fz = torch.nan_to_num((l2 + m2 + p2) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
            return F.interpolate(fz.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).numpy()

        def fuse(sc, Am):
            n = sc["P"].shape[0]
            maps = []
            for i in range(0, n, 25):
                l2 = harmonic_fast(sc["L"][i:i + 25], Am["L"])
                m2 = harmonic_fast(sc["M"][i:i + 25], Am["M"])
                p2 = sc["P"][i:i + 25].reshape(-1, 15, 15)         # keep P float32: do NOT cast before interpolate (R3 gotcha)
                maps.append(fuse_maps(l2, m2, p2))
            return mu.stitch_anomaly_maps(np.concatenate(maps, 0), 4, 0.25)

        def scales(P):
            L, M, Lm, Mm = msa(P, 16, MASK)
            return {"L": L, "M": M, "P": P}, {"L": member(Lm), "M": member(Mm)}, (Lm, Mm)

        self._p = dict(member=member, harmonic_fast=harmonic_fast, medref=medref, pairdist=pairdist, ostat=ostat, fuse=fuse,
                       scales=scales, fuse_maps=fuse_maps)
        return self._p

    def m0_orig(self, P):
        """ORIG: upstream few_shot (median memory) + UNMODIFIED harmonic_aggregation (membership test isin(idx+1))."""
        torch, mu = self.torch, self.mu
        pr = self._prims()
        L, M, Lm, Mm = self.msa(P, 16, self.MASK)
        n = P.shape[0]
        ml = mu.few_shot({"s": L}, L, ["s"] * n)
        mm = mu.few_shot({"s": M}, M, ["s"] * n)
        mp_ = mu.few_shot({"s": P.unsqueeze(2)}, P, ["s"] * n)
        hw = (n, 15, 15)
        hl, hm = mu.harmonic_aggregation(hw, ml, Lm), mu.harmonic_aggregation(hw, mm, Mm)
        fz = torch.nan_to_num((hl + hm + mp_.view(n, 15, 15)) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
        import torch.nn.functional as F
        return mu.stitch_anomaly_maps(F.interpolate(fz.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).numpy(), 4, 0.25)

    def arms(self, P, bankP=None, which=("M0_ORIG", "M0", "OEWK", "REF")):
        pr = self._prims()
        Z, Am, _ = pr["scales"](P)
        n = P.shape[0]
        ids = list(range(n))
        sc, out = {}, {}
        if "M0_ORIG" in which:
            out["M0_ORIG"] = np.asarray(self.m0_orig(P), dtype=np.float64)
        if "M0" in which:
            sc["M0"] = {s: pr["medref"](Z[s], [ids] * n) for s in ("L", "M", "P")}
        if "REF" in which:
            assert bankP is not None, "REF arm needs a bank"
            Zb, _, _ = pr["scales"](bankP)
            sc["REF"] = {s: pr["medref"](Z[s], [ids] * n, memZ=Zb[s]) for s in ("L", "M", "P")}
        if "OEWK" in which:
            V = [[j for j in ids if abs(i - j) > OVL] for i in ids]
            sc["OEWK"] = {}
            for s in ("L", "M", "P"):
                Dt = pr["pairdist"](Z[s])
                sc["OEWK"][s] = pr["ostat"](Dt, V, KNN)
                del Dt
        for a, v in sc.items():
            out[a] = np.asarray(pr["fuse"](v, Am), dtype=np.float64)
        return out

    # ------------------------------------------------------------------ public API
    def score_series(self, x, normalize_fn=None, render_fn=draw, bank=None, which=("M0", "OEWK")):
        """Score one series.  normalize_fn defaults to OWN (ORIG); `bank` = independent normal series for the REF arm
        (normalised by the SAME normalize_fn).  Returns {arm: (T,) float64}."""
        normalize_fn = normalize_fn or Own()
        t0 = time.time()
        imgs = render_series(x, normalize_fn, render_fn)
        bimgs = render_series(bank, normalize_fn, render_fn) if bank is not None else None
        self.stats["t_render"] += time.time() - t0
        return self.score_images(imgs, bimgs, which)

    def score_images(self, imgs, bank_imgs=None, which=("M0", "OEWK")):
        P = self.encode(imgs)
        Pb = self.encode(bank_imgs) if bank_imgs is not None else None
        t0 = time.time()
        out = self.arms(P, Pb, which)
        for v in out.values():
            assert np.isfinite(v).all() and v.shape == (T,)
        self.stats["t_score"] += time.time() - t0
        self.stats["n_series"] += 1
        return out


# ============================================================================================== checks (gates + projection)
def _independent_m0(Z, sets, memZ=None):
    """numpy re-implementation of the median-memory distance: for view i, memory = per-(position, dim) median over views in
    `sets[i]` (or memZ), L2-normalised; score per patch = 0.5*min over memory patches of (1 - cos)."""
    def nrm(a):
        return a / np.linalg.norm(a, axis=-1, keepdims=True)
    out = []
    for i, S in enumerate(sets):
        mem = nrm(np.median(Z[list(S)] if memZ is None else memZ, axis=0))
        out.append(0.5 * (1.0 - nrm(Z[i]) @ mem.T).min(axis=1))
    return np.stack(out)


def _independent_oewk(Z, ovl, k):
    def nrm(a):
        return a / np.linalg.norm(a, axis=-1, keepdims=True)
    z = nrm(Z)
    n, N, _ = z.shape
    out = np.zeros((n, N))
    for i in range(n):
        d = []
        for j in range(n):
            if abs(i - j) <= ovl:
                continue
            d.append(0.5 * (1.0 - (z[i] @ z[j].T).max(axis=1)))
        d = np.sort(np.stack(d, 1), axis=1)
        out[i] = d[:, min(k, d.shape[1]) - 1]
    return out


def check_memory_eligibility(sc: ViT4TSScorer, seed: int = 0, dim: int = 32):
    """Independent-numpy parity of the M0 median memory and the OEWK overlap exclusion on random tokens
    (also asserts the window geometry: |i-j|>3  <=>  windows i,j disjoint)."""
    torch = sc.torch
    pr = sc._prims()
    g = np.random.default_rng(seed)
    n, N = len(STARTS), 225
    Z = g.standard_normal((n, N, dim)).astype(np.float32)
    Z[1] = Z[0]                                                              # view 1 (OVERLAPS view 0) == exact copy of view 0
    Zt = torch.from_numpy(Z)
    ids = list(range(n))
    d_m0 = float(np.abs(pr["medref"](Zt, [ids] * n).numpy() - _independent_m0(Z, [ids] * n)).max())
    V = [[j for j in ids if abs(i - j) > OVL] for i in ids]
    d_oewk = float(np.abs(pr["ostat"](pr["pairdist"](Zt), V, KNN).numpy() - _independent_oewk(Z, OVL, KNN)).max())
    # (a) exclusion: the overlapping exact copy must NOT be visible to view 0 (k=1 distance stays far from 0)
    excl_min = float(pr["ostat"](pr["pairdist"](Zt), V, 1).numpy()[0].min())
    # (b) positive control: a window-DISJOINT copy (view 4 == view 0, view 1 restored) must be visible (distance ~ 0)
    Z2 = g.standard_normal((n, N, dim)).astype(np.float32)
    Z2[4] = Z2[0]
    incl_min = float(pr["ostat"](pr["pairdist"](torch.from_numpy(Z2)), V, 1).numpy()[0].min())
    leak = excl_min
    disjoint = all(((abs(i - j) > OVL) == (STARTS[min(i, j)] + WIN <= STARTS[max(i, j)])) for i in ids for j in ids if i != j)
    return {"M0_max_abs_diff_vs_numpy": d_m0, "OEWK_max_abs_diff_vs_numpy": d_oewk, "overlap_copy_excluded_min_dist(expect>0.1)": excl_min, "disjoint_copy_included_min_dist(expect~0)": incl_min,
            "exclusion_iff_disjoint": bool(disjoint),
            "ref_sets_are_window_disjoint": bool(all(all(STARTS[i] + WIN <= STARTS[j] or STARTS[j] + WIN <= STARTS[i] for j in V[i]) for i in ids))}


def check_stitch_projection(sc: ViT4TSScorer, t0s=(130, 721, 1000, 1439)):
    """Synthetic maps with one lit column at absolute time t0 in every window that covers it -> the stitched vector must be an
    exact indicator of t0 (time projection of window columns back to points)."""
    mu = sc.mu
    res = {}
    for t0 in t0s:
        maps = np.zeros((len(STARTS), 240, 240))
        for i, s in enumerate(STARTS):
            if s <= t0 < s + WIN:
                maps[i][:, t0 - s] = 1.0
        v = mu.stitch_anomaly_maps(maps, 4, 0.25)
        res[t0] = {"len": int(len(v)), "argmax": int(np.argmax(v)), "n_nonzero": int((v != 0).sum()), "max": float(v.max())}
    ok = all(r["len"] == T and r["argmax"] == t and r["n_nonzero"] == 1 and abs(r["max"] - 1) < 1e-12 for t, r in res.items())
    return {"ok": bool(ok), "cases": res}


def gates(sc: ViT4TSScorer, x, tmp_dir="_gate_tmp"):
    """R0 (renderer == upstream draw_image), G1 (harmonic_fast == upstream harmonic w/ isin(idx) fix), G2 (M0 == upstream
    few_shot+harmonic_fixed), G3 (finite, shape).  x = one series."""
    torch, mu = sc.torch, sc.mu
    pr = sc._prims()
    import matplotlib
    matplotlib.use("Agg")
    from preprocessing.draw_image import draw_image
    g = {"R0": {}}
    z = windows_of(Own()(x))
    for k in (0, 7, 14):
        up, _ = draw_image("x", str(tmp_dir), z[k], np.arange(STARTS[k], STARTS[k] + WIN), None, True, False, (240, 240), 100, PLOT, "line")
        g["R0"][k] = int(np.abs(np.rint(np.asarray(up) * 255).astype(int)[0] - draw(z[k], STARTS[k]).astype(int)).max())
    imgs = render_series(x, Own())
    P = sc.encode(imgs)
    Z, Am, (Lm, Mm) = pr["scales"](P)
    n = P.shape[0]
    L, M = Z["L"], Z["M"]
    ml = mu.few_shot({"s": L}, L, ["s"] * n)
    mm = mu.few_shot({"s": M}, M, ["s"] * n)
    mp_ = mu.few_shot({"s": P.unsqueeze(2)}, P, ["s"] * n)
    hw = (n, 15, 15)
    hl, hm = mu.harmonic_fixed(hw, ml, Lm), mu.harmonic_fixed(hw, mm, Mm)
    g["G1"] = max(float((hl - pr["harmonic_fast"](ml, Am["L"])).abs().max()), float((hm - pr["harmonic_fast"](mm, Am["M"])).abs().max()))
    import torch.nn.functional as F
    fz = torch.nan_to_num((hl + hm + mp_.view(n, 15, 15)) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)
    up_vec = mu.stitch_anomaly_maps(F.interpolate(fz.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).numpy(), 4, 0.25)
    a = sc.arms(P, None, which=("M0_ORIG", "M0", "OEWK"))
    g["G2"] = float(np.max(np.abs(a["M0"] - up_vec)))
    g["ORIG_vs_FIXED_max_abs_diff"] = float(np.max(np.abs(a["M0_ORIG"] - a["M0"])))
    g["ORIG_vs_FIXED_spearman"] = float(_spearman(a["M0_ORIG"], a["M0"]))
    g["G3"] = bool(all(np.isfinite(v).all() and v.shape == (T,) for v in a.values()))
    g["ok"] = bool(all(v == 0 for v in g["R0"].values()) and g["G1"] <= 1e-9 and g["G2"] <= 1e-6 and g["G3"])
    return g


def _spearman(a, b):
    from scipy.stats import spearmanr
    return spearmanr(a, b)[0]
