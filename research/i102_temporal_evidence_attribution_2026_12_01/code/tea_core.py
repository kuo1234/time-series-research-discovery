"""tea_core.py -- Issue #102 Temporal Evidence Attribution: CPU-only counterfactual re-scoring of cached ViT4TS tokens.

Everything here operates on the frozen #97 P1 token cache (global P [21,15,15,896] and zoom tiles T [21,15,60,896]); no image is
rendered or encoded.  The scoring primitives are the sealed ones (vendor i94_pipeline ViT4TSScorer._prims for L/M/P = upstream
ViT4TS LMP; i96_core for single-grid arms).  The only generalisation is that the *query* tokens and the *reference* tokens can
come from different series of the same base (token swap), and that the reference-eligibility rule is a parameter.  With
query == reference and the default rules every arm reproduces the sealed per-window maps / stitched scores exactly (tested).

Per-window vectors v[i, p] (i = view, p = window pixel 0..239, time t = STARTS[i] + p) are returned BEFORE overlap
averaging, so that the readout can be analysed separately.  `stitch(v)` is the upstream/i96 mean over covering views.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

I96_CODE = Path(os.environ.get("TEA_I96_CODE", Path(__file__).resolve().parents[2]
                                / "i96_r1_temporal_refinement_2026_11_27" / "code"))
sys.path.insert(0, str(I96_CODE))
sys.path.insert(0, str(I96_CODE / "vendor_i94"))

import i96_core as core  # noqa: E402
import i94_pipeline as pl  # noqa: E402

import torch  # noqa: E402

F = torch.nn.functional
T, WIN = core.T, core.WIN
STARTS = np.asarray(core.STARTS60)
NV = len(STARTS)
K = core.KNN


# ---------------------------------------------------------------------------------------------- eligibility rules
def rule_sets(rule: str):
    """Reference views allowed for query view i.
    OEWK : window-disjoint (|i-j| > 3), the sealed rule.
    ALLJ : every other view j != i (overlapping views allowed) -- diagnostic only."""
    ids = range(NV)
    if rule == "OEWK":
        return [[j for j in ids if abs(i - j) > 3] for i in ids]
    if rule == "ALLJ":
        return [[j for j in ids if j != i] for i in ids]
    raise ValueError(rule)


# ---------------------------------------------------------------------------------------------- LMP (upstream ViT4TS)
class _LightScorer(pl.ViT4TSScorer):
    """ViT4TSScorer without the CLIP model: only the scoring primitives (upstream multi_scale_aggregation, patch_scale,
    fixed harmonic aggregation) are set up, exactly as in the sealed _setup."""

    def _setup(self):
        import ast
        torch.set_num_threads(self.nthreads)
        sys.path.insert(0, str(self.src))
        import models.model_utils as mu
        from models.clip_vision import multi_scale_aggregation
        from models.model_utils import patch_scale
        text = (self.src / "models" / "model_utils.py").read_text()
        node = [n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "harmonic_aggregation"][0]
        seg = ast.get_source_segment(text, node)
        assert seg.count("torch.isin(idx+1, mask_patch)") == 1
        exec(compile(seg.replace("torch.isin(idx+1, mask_patch)", "torch.isin(idx, mask_patch)")
                     .replace("def harmonic_aggregation", "def harmonic_fixed"), "hf", "exec"), mu.__dict__)
        self.torch, self.mu, self.msa, self.model = torch, mu, multi_scale_aggregation, None
        self.MASK = patch_scale(image_size=(240, 240))
        self.versions = {"torch": torch.__version__, "device": "cpu"}


_LIGHT = None


def light(src=None, nthreads=8):
    global _LIGHT
    if _LIGHT is None:
        src = src or os.environ.get("TEA_VLM4TS_SRC", str(Path.home() / "vlm4ts_repo" / "src"))
        _LIGHT = _LightScorer(src, os.devnull, device="cpu", nthreads=nthreads)
    return _LIGHT


def _cross_pairdist(Zq, Zr):
    """[n, N] per (query view i, token) x reference view j: min over reference tokens of 0.5(1-cos).  -> [n, N, n]"""
    zq, zr = F.normalize(Zq.float(), dim=-1), F.normalize(Zr.float(), dim=-1)
    n, N, D = zq.shape
    flat = zr.reshape(-1, D)
    return torch.stack([0.5 * (1.0 - (zq[i] @ flat.T).view(N, zr.shape[0], zr.shape[1]).max(dim=2).values)
                        for i in range(n)])


def _maps_to_vectors(maps):
    """per-window [n,240,240] maps -> [n,240] column vectors (upstream aggregate_anomaly_map, top 25 %)."""
    m = torch.as_tensor(np.asarray(maps), dtype=torch.float64)
    return torch.topk(m, core.TOPK_ROWS, dim=1).values.mean(1).numpy()


def lmp_vectors(Pq, Pr, memory="OEWK", rule="OEWK"):
    """Upstream ViT4TS L/M/P scoring with query tokens Pq and reference tokens Pr (both [21,225,896] CPU float32).
    memory = OEWK (k-th over eligible reference views of min-token distance) or M0 (per-position median memory over all
    reference views, the sealed M0).  Returns per-window vectors [21,240] float64 (before overlap averaging)."""
    sc = light()
    pr = sc._prims()
    Zq, Am, _ = pr["scales"](Pq)
    Zr, _, _ = pr["scales"](Pr)
    out = {}
    if memory == "OEWK":
        V = rule_sets(rule)
        for s in ("L", "M", "P"):
            Dt = _cross_pairdist(Zq[s], Zr[s])
            out[s] = pr["ostat"](Dt, V, K)
    elif memory == "M0":
        ids = list(range(NV))
        for s in ("L", "M", "P"):
            out[s] = pr["medref"](Zq[s], [ids] * NV, memZ=Zr[s])
    else:
        raise ValueError(memory)
    maps = []
    for i in range(0, NV, 25):
        l2 = pr["harmonic_fast"](out["L"][i:i + 25], Am["L"])
        m2 = pr["harmonic_fast"](out["M"][i:i + 25], Am["M"])
        p2 = out["P"][i:i + 25].reshape(-1, 15, 15)
        maps.append(pr["fuse_maps"](l2, m2, p2))
    return _maps_to_vectors(np.concatenate(maps, 0))


def lmp_reference_stitched(P):
    """Sealed path (query == reference): upstream stitch of the vendor fuse -- parity anchor for lmp_vectors."""
    sc = light()
    return sc.arms(P, None, which=("M0", "OEWK"))


# ---------------------------------------------------------------------------------------------- single-grid arms (i96)
def grid_oewk_cross(Gq, Gr, rule="OEWK", k=K, chunk=3):
    """Gq, Gr [n, R, C, D] -> score grid [n, R, C]: k-th over eligible reference views of min-token 0.5(1-cos)."""
    sets = rule_sets(rule)
    n, R, C, D = Gq.shape
    zq = F.normalize(Gq.float().reshape(n, R * C, D), dim=-1)
    zr = F.normalize(Gr.float().reshape(n, R * C, D), dim=-1)
    flat = zr.reshape(-1, D)
    out = []
    for a in range(0, n, chunk):
        sim = (zq[a:a + chunk] @ flat.T).view(-1, R * C, n, R * C).amax(dim=3)
        d = 0.5 * (1.0 - sim)
        for ii, i in enumerate(range(a, min(a + chunk, n))):
            out.append(torch.kthvalue(d[ii][:, sets[i]], min(k, len(sets[i])), dim=1).values)
    return torch.stack(out).view(n, R, C)


def grid_vectors(grid, centres):
    return core.grid_to_window_vectors(torch.nan_to_num(grid, nan=0.0), centres).numpy()


def arm_inputs(P, Tt):
    """From cached tokens build the grid inputs of BASE_P (coarse), TILE_P and JOINT_P (sealed definitions)."""
    P = torch.as_tensor(P)
    cc, tc = core.coarse_centres(), core.tile_centres()
    if Tt is None:                      # global-only tokens (I1 counterfactuals)
        return {"BASE_P": (P, cc)}
    Tt = torch.as_tensor(Tt)
    g = core.interp_cols(P, cc, tc)
    joint = torch.cat([F.normalize(g, dim=-1), F.normalize(Tt, dim=-1)], dim=-1)
    return {"BASE_P": (P, cc), "TILE_P": (Tt, tc), "JOINT_P": (joint, tc)}


ARMS = ("LMP_OEWK", "LMP_M0", "BASE_P", "TILE_P", "JOINT_P")


def window_vectors(q_tokens, r_tokens, arms=ARMS, rule="OEWK"):
    """q_tokens / r_tokens: dict(global=[21,15,15,896], tile=[21,15,60,896]) numpy.  -> {arm: [21,240] float64}"""
    out = {}
    Pq = torch.as_tensor(q_tokens["global"]).reshape(NV, 225, -1)
    Pr = torch.as_tensor(r_tokens["global"]).reshape(NV, 225, -1)
    if "LMP_OEWK" in arms:
        out["LMP_OEWK"] = lmp_vectors(Pq, Pr, "OEWK", rule)
    if "LMP_M0" in arms:
        out["LMP_M0"] = lmp_vectors(Pq, Pr, "M0")
    need = [a for a in arms if a in ("BASE_P", "TILE_P", "JOINT_P")]
    if need:
        qa = arm_inputs(q_tokens["global"], q_tokens.get("tile"))
        ra = qa if r_tokens is q_tokens else arm_inputs(r_tokens["global"], r_tokens.get("tile"))
        for a in need:
            (Gq, c), (Gr, _) = qa[a], ra[a]
            out[a] = grid_vectors(grid_oewk_cross(Gq, Gr, rule), c)
    return out


def stitch(v):
    return core.stitch(v, list(STARTS))


def covering(t):
    """views covering time t"""
    return [i for i, s in enumerate(STARTS) if s <= t < s + WIN]
