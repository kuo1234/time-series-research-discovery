"""I100 R6-B data layer: score loading, raw-series rebuild, background masks, label-free proxies, LOBO thresholds.

Read-only inputs (see PROTOCOL.md §1):
  SA  <root>/stageA/{scores,meta}/<base>.npz|json                (i96 Stage A, 30 DEV bases x 53 conditions)
  DV  <root>/vit_dev_{baselines,candidates}/..., numeric_sub/... (#95 phase 2, 30 DEV bases x 28 conditions)
  P1  <root>/p1/scoring_final/{scores,meta}                      (#97 P1, 6 bases x 24 conditions)
Fixture and evaluator are imported unchanged from main 3d2465b
research/i96_r1_temporal_refinement_2026_11_27/code/vendor_i94/.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import detrend

T = 1440
TOL = 8            # evaluator event tolerance (far_point negatives = outside +-TOL of every event)
HALO = 240         # evaluator halo (far_point_halo negatives = outside +-HALO of every event)
WIN, STEP = 240, 60

FIXTURE_SHA = "32634634817d82765d116e4f81166e45af7ba2ae529dddb886f2a25ab0484300"
EVAL_SHA = "62690409166f13cf8001a5cc0c5126bffd46c65dca23357d9837f6d6f311f11d"


def _sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def import_vendor(vendor_dir: str):
    """Import i94_fixture / i94_eval from the pinned vendor dir after checking their sha256."""
    v = Path(vendor_dir)
    assert _sha(v / "i94_fixture.py") == FIXTURE_SHA, "fixture hash mismatch"
    assert _sha(v / "i94_eval.py") == EVAL_SHA, "evaluator hash mismatch"
    if str(v) not in sys.path:
        sys.path.insert(0, str(v))
    import i94_eval as ev  # noqa: E402
    import i94_fixture as fx  # noqa: E402
    return fx, ev


# ----------------------------------------------------------------------------------------------- loading
def load_store(score_dir: Path, meta_dir: Path, arms=None):
    """-> dict base -> {"scores": {(arm, cond): vec}, "meta": {cond: {...}}}"""
    out = {}
    for p in sorted(Path(score_dir).glob("*.npz")):
        b = p.stem
        z = np.load(p)
        S = {}
        for k in z.files:
            arm, cond = k.split("|", 1)
            if arms is None or arm in arms:
                S[(arm, cond)] = np.asarray(z[k], float)
        M = json.loads((Path(meta_dir) / f"{b}.json").read_text())
        out[b] = {"scores": S, "meta": M}
    return out


def kind_of(cond: str) -> str:
    """N (N0/N1), BEN, W, S, WS."""
    if cond in ("N0", "N1"):
        return "N"
    if cond.startswith("BEN"):
        return "BEN"
    return cond.split("|")[0]


def cond_fields(cond: str) -> dict:
    p = cond.split("|")
    k = kind_of(cond)
    d = {"kind": k, "weak": None, "strong": None, "pos": None}
    if k == "W":
        d["weak"] = p[1]
    elif k == "S":
        d["strong"], d["pos"] = p[1], p[2]
    elif k == "WS":
        d["weak"], d["strong"], d["pos"] = p[1], p[2], p[3]
    return d


@lru_cache(maxsize=None)
def _fixture_conditions(fx_id: int, gen: str, seed: int):
    fx = _FX[fx_id]
    for b in fx.bases("DEV"):
        if b.gen == gen and b.seed == seed:
            return fx.conditions(b)
    raise KeyError((gen, seed))


_FX: dict = {}


def raw_series(fx, base: str, cond: str) -> np.ndarray:
    _FX[id(fx)] = fx
    gen, seed = base.split("_")
    C = _fixture_conditions(id(fx), gen, int(seed))
    return np.asarray(C[cond]["x"], float)


# ----------------------------------------------------------------------------------------------- masks
def event_spans(labels: dict):
    return [(int(e["start"]), int(e["end"]), e["cls"]) for e in labels.get("events", [])]


def bg_mask(labels: dict, pad: int, n: int = T) -> np.ndarray:
    """True = background point: outside +-pad of every event (pad=TOL -> evaluator far_point set)."""
    m = np.ones(n, bool)
    for s, e, _ in event_spans(labels):
        m[max(0, s - pad):min(n, e + pad)] = False
    return m


# ----------------------------------------------------------------------------------------------- proxies (label-free)
def _safe_ratio(num, den, ptp):
    return float(num / den) if den > 1e-12 * max(ptp, 1e-300) else float("nan")


def proxies(x: np.ndarray) -> dict:
    """Label-free scale-compression proxies of ONE series (PROTOCOL §4). Uses only x."""
    x = np.asarray(x, float)
    d = detrend(x)
    ptp = float(np.ptp(d))
    if ptp <= 1e-9 * max(1.0, float(np.max(np.abs(x)))):        # near-constant after detrend: no usable scale
        return {"c1": float("nan"), "c2": float("nan"), "c3": float("nan")}
    q = np.quantile(d, [0.005, 0.995])
    c1 = _safe_ratio(ptp, q[1] - q[0], ptp)
    mad = 1.4826 * float(np.median(np.abs(d - np.median(d))))
    c2 = _safe_ratio(ptp, mad, ptp)
    wr = [np.ptp(d[s:s + WIN]) for s in range(0, len(d) - WIN + 1, STEP)]
    c3 = _safe_ratio(ptp, float(np.median(wr)), ptp)
    return {"c1": c1, "c2": c2, "c3": c3}


# ----------------------------------------------------------------------------------------------- thresholds
def pooled_tau(calib: list[np.ndarray], alpha: float) -> float:
    """Same rule as i94_eval.calibrate_threshold (strict '>' alarms, floor(alpha*n) points allowed above)."""
    v = np.sort(np.concatenate([np.ravel(a) for a in calib]))[::-1]
    k = int(np.floor(alpha * len(v)))
    return float(v[k]) if k < len(v) else float("-inf")


def series_tau(v: np.ndarray, alpha: float) -> float:
    """Per-series threshold with the same discrete rule (fraction strictly above <= alpha)."""
    return pooled_tau([v], alpha)


def lobo_taus(store: dict, arm: str, alpha: float) -> dict:
    """tau0[base] from N0/N1 of `arm` on all OTHER bases (pooled_other_bases_normal)."""
    normals = {b: [store[b]["scores"][(arm, c)] for c in ("N0", "N1") if (arm, c) in store[b]["scores"]] for b in store}
    return {b: pooled_tau([v for bb, vs in normals.items() if bb != b for v in vs], alpha) for b in store}
