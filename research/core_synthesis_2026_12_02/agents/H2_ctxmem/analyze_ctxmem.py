#!/usr/bin/env python3
"""Replay context-matched memory augmentation on frozen P1/I1 tokens only.

No rendering, CLIP forward, training, or CONFIRM access is performed here.
Run on `kuo` under the approved venv; all large outputs go under
~/core2612/H2_ctxmem/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


HOME = Path.home()
I96 = HOME / "i96_r1" / "code_v5"
I96_VENDOR = I96 / "vendor_i94"
I102 = HOME / "i102" / "research" / "i102_temporal_evidence_attribution_2026_12_01"
I102_CODE = I102 / "code"
sys.path[:0] = [str(I102_CODE), str(I96), str(I96_VENDOR)]
os.environ.setdefault("TEA_I96_CODE", str(I96))
os.environ.setdefault("TEA_VLM4TS_SRC", str(HOME / "vlm4ts_repo" / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import i94_eval as ev  # noqa: E402
import i94_fixture as fx  # noqa: E402
import i94_pipeline as pl  # noqa: E402
import i96_core as core  # noqa: E402
import tea_core as tc  # noqa: E402


T = 1440
WIN = 240
STARTS = np.asarray(core.STARTS60, dtype=int)
FAR = 0.01
BOOT = 10_000
BOOT_SEED = 202612021001
BASES_EXPECTED = {
    f"{g}_{s}" for g in ("AR2", "SEAS", "RWS") for s in (202612010001, 202612010002)
}
STRONG_TYPES = ("SPIKE4_a5", "SHIFT128_a3")
POSITIONS = ("SAME", "NEAR", "FAR")
VARIANTS = (
    "AUG_XTYPE", "AUG_XPOS", "AUG_ORACLE",
    "AUG_RAND", "AUG_RAND_XPOS", "AUG_RAND_ORACLE",
)
READOUTS = ("P", "LMP")
METHODS_BASE = ("BASE_P", "BASE_LMP", "TILE_P", "ZFUSE", "OVL_MIN")
REGIONS = ("H1", "H2", "H3", "FAR")


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()


def sha_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def stable_seed(*parts) -> int:
    b = "\x1f".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(b).digest()[:4], "big")


def npz_array_sha(a: np.ndarray) -> str:
    return sha_array(np.asarray(a))


def load_json(p: Path):
    return json.loads(p.read_text())


def write_json(p: Path, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def stitch(v: np.ndarray) -> np.ndarray:
    return tc.stitch(np.asarray(v, dtype=np.float64))


def point_views(v: np.ndarray) -> np.ndarray:
    out = np.full((len(STARTS), T), np.nan, dtype=np.float64)
    for i, s in enumerate(STARTS):
        out[i, s:s + WIN] = np.asarray(v[i], dtype=np.float64)
    return out


def overlap_reduce(v: np.ndarray, reducer: str) -> np.ndarray:
    x = point_views(v)
    if reducer == "min":
        return np.nanmin(x, axis=0)
    if reducer == "median":
        return np.nanmedian(x, axis=0)
    raise ValueError(reducer)


def robust_z(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    scale = mad if mad > 1e-12 else np.std(v) + 1e-12
    return (v - med) / scale


def event_span(labels: dict, cls: str) -> tuple[int, int] | None:
    spans = [(int(e["start"]), int(e["end"])) for e in labels["events"] if e["cls"] == cls]
    return spans[0] if spans else None


def strong_id(cond: str) -> tuple[str, str] | None:
    p = cond.split("|")
    if p[0] == "S":
        return p[1], p[2]
    if p[0] == "WS":
        return p[2], p[3]
    return None


def weak_span(labels: dict) -> tuple[int, int] | None:
    return event_span(labels, "weak")


def point_regions(labels: dict) -> dict[str, np.ndarray]:
    (a, b) = event_span(labels, "strong")
    t = np.arange(T)
    dist = np.maximum(np.maximum(a - t, t - (b - 1)), 0)
    excl_weak = np.zeros(T, dtype=bool)
    ws = weak_span(labels)
    if ws:
        wa, wb = ws
        excl_weak[max(0, wa - 8):min(T, wb + 8)] = True
    masks = {
        "H1": (dist > 8) & (dist <= 60),
        "H2": (dist > 60) & (dist <= 120),
        "H3": (dist > 120) & (dist <= 240),
        "FAR": dist > 240,
    }
    return {k: v & ~excl_weak for k, v in masks.items()}


def event_mask(labels: dict, cls: str) -> np.ndarray:
    out = np.zeros(T, dtype=bool)
    for e in labels["events"]:
        if e["cls"] == cls:
            out[int(e["start"]):int(e["end"])] = True
    return out


def calibration_tau(scores: list[np.ndarray]) -> float:
    return float(ev.calibrate_threshold(scores, FAR)["tau"])


def event_coverage(scores: np.ndarray, labels: dict, cls: str, tau: float) -> float:
    m = event_mask(labels, cls)
    return float((np.asarray(scores)[m] > tau).mean()) if m.any() else float("nan")


def event_recall(scores: np.ndarray, labels: dict, cls: str, tau: float, tol: int = 8) -> float:
    spans = [(int(e["start"]), int(e["end"])) for e in labels["events"] if e["cls"] == cls]
    return float(np.mean([scores[max(0, a - tol):min(T, b + tol)].max() > tau for a, b in spans])) if spans else float("nan")


def weak_contrast(scores: np.ndarray, labels: dict) -> tuple[float, float, float]:
    (a, b), = [(int(e["start"]), int(e["end"])) for e in labels["events"] if e["cls"] == "weak"]
    peak = float(scores[max(0, a - 8):min(T, b + 8)].max())
    ring = np.zeros(T, dtype=bool)
    ring[max(0, a - 64):max(0, a - 16)] = True
    ring[min(T, b + 16):min(T, b + 64)] = True
    ring_med = float(np.median(scores[ring])) if ring.any() else float("nan")
    return peak, ring_med, peak - ring_med


def cell_time_masks(labels: dict) -> dict[str, np.ndarray]:
    """Token-cell masks [view, 15 rows, 15 cols], placed by each patch's pixel center."""
    t_center = STARTS[:, None] + np.arange(15)[None, :] * 16 + 7.5
    t_center = np.broadcast_to(t_center[:, None, :], (len(STARTS), 15, 15))
    event = event_span(labels, "strong")
    a, b = event
    d = np.maximum(np.maximum(a - t_center, t_center - (b - 1)), 0)
    weak = weak_span(labels)
    weak_ex = np.zeros_like(t_center, dtype=bool)
    if weak:
        wa, wb = weak
        weak_ex = (t_center >= max(0, wa - 8)) & (t_center < min(T, wb + 8))
    out = {
        "H1": (d > 8) & (d <= 60),
        "H2": (d > 60) & (d <= 120),
        "H3": (d > 120) & (d <= 240),
        "FAR": d > 240,
    }
    out["weak_event"] = np.zeros_like(t_center, dtype=bool)
    if weak:
        wa, wb = weak
        out["weak_event"] = (t_center >= wa) & (t_center < wb)
    out["strong_event"] = (t_center >= a) & (t_center < b)
    return {k: v & ~weak_ex if k in REGIONS else v for k, v in out.items()}


def selected_source_conditions(cond: str, variant: str, generic_template=("SPIKE4_a5", "SAME")) -> list[str]:
    ident = strong_id(cond)
    target_type, target_pos = ident if ident else generic_template
    if variant == "AUG_XTYPE":
        other = next(x for x in STRONG_TYPES if x != target_type)
        return [f"S|{other}|{p}" for p in POSITIONS if p != target_pos]
    if variant == "AUG_XPOS":
        return [f"S|{target_type}|{p}" for p in POSITIONS if p != target_pos]
    if variant == "AUG_ORACLE":
        return [f"S|{target_type}|{target_pos}"]
    if variant == "AUG_RAND":
        return selected_source_conditions(cond, "AUG_XTYPE", generic_template)
    if variant == "AUG_RAND_XPOS":
        return selected_source_conditions(cond, "AUG_XPOS", generic_template)
    if variant == "AUG_RAND_ORACLE":
        return selected_source_conditions(cond, "AUG_ORACLE", generic_template)
    raise ValueError(variant)


def view_eligible(i: int, j: int) -> bool:
    # Equivalent to i96_core.disjoint_sets: |start_i - start_j| >= 240.
    return abs(int(STARTS[i]) - int(STARTS[j])) >= WIN


def exclusion_columns(span: tuple[int, int], view_idx: int, m: int) -> np.ndarray:
    a, b = span
    s = int(STARTS[view_idx])
    cols = np.arange(15)
    lo, hi = s + cols * 16, s + (cols + 1) * 16
    hit = (lo < b) & (hi > a)
    if m:
        expanded = hit.copy()
        for d in range(1, m + 1):
            expanded[d:] |= hit[:-d]
            expanded[:-d] |= hit[d:]
        hit = expanded
    return hit


def build_keep_indices(labels: dict, m: int, scale_masks: dict[str, np.ndarray]) -> dict[str, list[np.ndarray]]:
    span = event_span(labels, "strong")
    out = {k: [] for k in ("P", "L", "M")}
    for v in range(len(STARTS)):
        excluded = exclusion_columns(span, v, m)
        pkeep = np.asarray([r * 15 + c for r in range(15) for c in range(15) if not excluded[c]], dtype=np.int64)
        out["P"].append(pkeep)
        for scale in ("L", "M"):
            groups = scale_masks[scale].cpu().numpy().astype(np.int64)
            good = []
            for gi in range(groups.shape[1]):
                original = groups[:, gi]
                cols = np.unique(original % 15)
                if not excluded[cols].any():
                    good.append(gi)
            out[scale].append(np.asarray(good, dtype=np.int64))
    return out


def min_view_distances(qn: torch.Tensor, rn: torch.Tensor) -> torch.Tensor:
    """Per query token, min cosine/2 distance in each original reference view."""
    nview, ntok, dim = qn.shape
    sim = qn.reshape(nview * ntok, dim) @ rn.reshape(nview * ntok, dim).T
    sim = sim.view(nview, ntok, nview, ntok).amax(dim=-1)
    return 0.5 * (1.0 - sim)


def make_score_arrays(p_raw: torch.Tensor, prims: dict, device: str) -> tuple[dict, dict, dict]:
    z, memberships, (large_mask, mid_mask) = prims["scales"](p_raw)
    zn = {k: F.normalize(v.float(), dim=-1) for k, v in z.items()}
    scale_masks = {"L": large_mask, "M": mid_mask}
    return z, zn, {
        "memberships": {k: v.to(device) for k, v in memberships.items()},
        "scale_masks": scale_masks,
    }


def base_distance_cache(qn: dict[str, torch.Tensor], refs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {s: min_view_distances(qn[s], refs[s]) for s in ("P", "L", "M")}


def score_augmented(
    base_dists: dict[str, torch.Tensor],
    qn: dict[str, torch.Tensor],
    source_names: list[str],
    variant: str,
    m: int,
    qcond: str,
    base: str,
    labels_by_cond: dict[str, dict],
    zn_by_cond: dict[str, dict[str, torch.Tensor]],
    keep_cache: dict[tuple[str, int], dict[str, list[np.ndarray]]],
    rand_cond: str,
    rng_namespace: str,
    k: int = 3,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[str, float]]]:
    """Return k-th memory distance grids and token-level nearest-neighbor diagnostics."""
    nview = len(STARTS)
    augmented: dict[str, list[list[torch.Tensor]]] = {
        s: [[] for _ in range(nview)] for s in ("P", "L", "M")
    }
    aug_tag_dist: dict[str, list[list[tuple[str, torch.Tensor]]]] = {
        s: [[] for _ in range(nview)] for s in ("P", "L", "M")
    }
    slot_counts = defaultdict(int)
    for source in source_names:
        keep = keep_cache[(source, m)]
        for j in range(nview):
            eligible_queries = [i for i in range(nview) if view_eligible(i, j)]
            if not eligible_queries:
                continue
            for scale in ("P", "L", "M"):
                inds = keep[scale][j]
                if len(inds) == 0:
                    continue
                src_tokens = zn_by_cond[source][scale][j]
                if variant.startswith("AUG_RAND"):
                    # Capacity-matched normal-token slot. The subset size exactly matches
                    # the excluded-event S slot at this view and scale.
                    rng = np.random.default_rng(stable_seed(rng_namespace, base, qcond, source, j, scale))
                    pool_n = int(src_tokens.shape[0])
                    chosen = rng.choice(pool_n, size=len(inds), replace=False)
                    rand_tokens = zn_by_cond[rand_cond][scale][j, torch.as_tensor(chosen, device=src_tokens.device)]
                    # Random slots are drawn from N0/N1 tokens, not from S tokens.
                    ref = rand_tokens
                else:
                    index = torch.as_tensor(inds, dtype=torch.long, device=src_tokens.device)
                    ref = src_tokens[index]
                sim = qn[scale].reshape(-1, qn[scale].shape[-1]) @ ref.T
                d = (0.5 * (1.0 - sim.amax(dim=1))).view(nview, -1)
                for i in eligible_queries:
                    augmented[scale][i].append(d[i])
                    aug_tag_dist[scale][i].append((source, d[i]))
                    slot_counts[(scale, j)] += 1

    out = {}
    for scale in ("P", "L", "M"):
        rows = []
        for i in range(nview):
            ids = [j for j in range(nview) if view_eligible(i, j)]
            orig = base_dists[scale][i][:, ids]
            pieces = [orig]
            if augmented[scale][i]:
                pieces.extend(x[:, None] for x in augmented[scale][i])
            bank = torch.cat(pieces, dim=1)
            rows.append(torch.kthvalue(bank, min(k, bank.shape[1]), dim=1).values)
        out[scale] = torch.stack(rows)

    # P-scale: fraction of query tokens whose closest reference entry is augmented.
    nn = {}
    for i in range(nview):
        ids = [j for j in range(nview) if view_eligible(i, j)]
        orig_min = base_dists["P"][i][:, ids].amin(dim=1)
        if aug_tag_dist["P"][i]:
            aug_stack = torch.stack([d for _, d in aug_tag_dist["P"][i]], dim=-1)
            aug_min = aug_stack.amin(dim=-1)
            nearest_aug = aug_min < orig_min
            nearest_min = torch.minimum(orig_min, aug_min)
        else:
            aug_min = torch.full_like(orig_min, float("inf"))
            nearest_aug = torch.zeros_like(orig_min, dtype=torch.bool)
            nearest_min = orig_min
        nn[i] = (nearest_aug.reshape(15, 15), orig_min.reshape(15, 15),
                 aug_min.reshape(15, 15), nearest_min.reshape(15, 15))
    return out, {"nn": nn, "slot_counts": {f"{k[0]}|view{k[1]}": v for k, v in slot_counts.items()}}


def readout_scores(dists: dict[str, torch.Tensor], raw_scales: dict, metadata: dict, device: str) -> dict[str, np.ndarray]:
    # BASE_P is the P patch grid with the sealed coarse-grid readout.
    # The sealed readout's fuse_maps returns NumPy, so perform the readout on CPU;
    # the expensive nearest-neighbour matrix products may still run on CUDA.
    d_cpu = {k: v.detach().cpu() for k, v in dists.items()}
    pgrid = d_cpu["P"].view(21, 15, 15)
    pwin = core.grid_to_window_vectors(pgrid, core.coarse_centres()).cpu().numpy()
    scores = {"P": stitch(pwin)}

    # Full L/M/P readout: this is the sealed #103 tea_core pipeline, except that
    # each view's k=3 distance bank may include extra memory entries.
    memberships = metadata["memberships"]
    l2 = tc.light()._prims()["harmonic_fast"](d_cpu["L"], memberships["L"].cpu())
    m2 = tc.light()._prims()["harmonic_fast"](d_cpu["M"], memberships["M"].cpu())
    p2 = d_cpu["P"].reshape(-1, 15, 15)
    maps = tc.light()._prims()["fuse_maps"](l2, m2, p2)
    win = tc._maps_to_vectors(maps)
    scores["LMP"] = stitch(win)
    return scores


def archived_scores(archive: np.lib.npyio.NpzFile, cond: str) -> dict[str, np.ndarray]:
    out = {}
    for method, key in (
        ("BASE_P", f"self|OEWK|BASE_P|{cond}"),
        ("BASE_LMP", f"self|OEWK|LMP_OEWK|{cond}"),
        ("TILE_P", f"self|OEWK|TILE_P|{cond}"),
    ):
        if key in archive.files:
            out[method] = stitch(archive[key].astype(np.float64))
    out["OVL_MIN"] = overlap_reduce(archive[f"self|OEWK|LMP_OEWK|{cond}"], "min")
    out["ZFUSE"] = 0.5 * (
        robust_z(out["BASE_P"]) + robust_z(out["TILE_P"])
    )
    return out


def base_metrics(
    method: str,
    score: np.ndarray,
    labels: dict,
    tau: float,
    n0: np.ndarray,
    condition: str,
    base: str,
    m: int,
    extra: dict | None = None,
) -> list[dict]:
    extra = extra or {}
    rows = []

    def add(metric: str, value: float, region: str = "", scope: str | None = None):
        rows.append(dict(base=base, condition=condition, method=method, m=m, metric=metric,
                         region=region, scope=scope or labels["kind"], value=float(value), **extra))

    if labels["events"]:
        result = ev.evaluate(np.asarray(score, float), labels, thresholds={FAR: tau}, compute_vus=True)
        if np.isfinite(result.get("vus_pr_all", np.nan)):
            add("vus_pr", result["vus_pr_all"])
        for cls in ("weak", "strong"):
            local = ev._local_ap(np.asarray(score), labels, cls, 16, 240)
            if np.isfinite(local):
                add(f"{cls}_local_ap", local, scope=labels["kind"])
            cov = event_coverage(score, labels, cls, tau)
            rec = event_recall(score, labels, cls, tau)
            if np.isfinite(cov):
                add(f"{cls}_coverage", cov)
            if np.isfinite(rec):
                add(f"{cls}_recall", rec)
        if event_span(labels, "strong") and "SHIFT128_a3" in condition:
            a, b = event_span(labels, "strong")
            center = (a + b) // 2
            central = np.zeros(T, dtype=bool)
            central[max(a, center - 32):min(b, center + 32)] = True
            add("shift128_center64_coverage", float((score[central] > tau).mean()), scope=labels["kind"])
        if event_span(labels, "weak"):
            peak, ring, contrast = weak_contrast(score, labels)
            scale = float(np.quantile(n0, .75) - np.quantile(n0, .25))
            add("weak_peak_iqr", peak / max(scale, 1e-12))
            add("weak_ring_median_iqr", ring / max(scale, 1e-12))
            add("weak_local_contrast_iqr", contrast / max(scale, 1e-12))
    else:
        add("far_point", float((score > tau).mean()))
    if labels.get("kind") == "benign":
        add("benign_far", float((score > tau).mean()))
    elif labels.get("kind") == "normal":
        add("normal_far", float((score > tau).mean()))
    if event_span(labels, "strong"):
        masks = point_regions(labels)
        scale = float(np.quantile(n0, .75) - np.quantile(n0, .25))
        scale = max(scale, 1e-12)
        for region, mask in masks.items():
            if not mask.any():
                continue
            add(f"halo_uplift_iqr", float((score[mask] - n0[mask]).mean() / scale), region=region)
            add("halo_exceed", float((score[mask] > tau).mean()), region=region)
    return rows


def bootstrap_summary(metric_rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    keys = ["method", "m", "metric", "region", "scope", "family", "pos", "strong_type", "scale_bin"]
    # Not every optional descriptive field exists in the initial control rows.
    for k in keys:
        if k not in metric_rows:
            metric_rows[k] = ""
    base_level = (
        metric_rows.groupby(keys + ["base"], dropna=False)["value"].mean().reset_index()
    )
    rng = np.random.default_rng(BOOT_SEED)
    summaries = []
    for group, g in base_level.groupby(keys, dropna=False):
        vals = g["value"].to_numpy(float)
        draws = rng.choice(vals, size=(BOOT, len(vals)), replace=True).mean(axis=1) if len(vals) else np.array([])
        row = dict(zip(keys, group))
        row.update(mean=float(np.mean(vals)) if len(vals) else float("nan"),
                   ci95_lo=float(np.quantile(draws, .025)) if len(draws) else float("nan"),
                   ci95_hi=float(np.quantile(draws, .975)) if len(draws) else float("nan"),
                   n_pos=int((vals > 0).sum()), n_neg=int((vals < 0).sum()), n_base=len(vals))
        summaries.append(row)

    # Paired differences of each enhancement against the requested frozen baselines.
    contrasts = []
    cond_keys = ["m", "metric", "region", "scope", "family", "pos", "strong_type", "scale_bin"]
    pivot = base_level.pivot_table(index=cond_keys + ["base"], columns="method", values="value", aggfunc="mean")
    augmented_methods = [m for m in pivot.columns if m.startswith("AUG_")]
    for aug in augmented_methods:
        for control in ("BASE_P", "BASE_LMP", "TILE_P", "ZFUSE", "OVL_MIN"):
            if control not in pivot.columns:
                continue
            d = (pivot[aug] - pivot[control]).dropna()
            if d.empty:
                continue
            vals = d.to_numpy(float)
            draws = rng.choice(vals, size=(BOOT, len(vals)), replace=True).mean(axis=1)
            key = d.index[0] if isinstance(d.index, pd.MultiIndex) else ()
            # Group differences by the grouping levels (without base).
            for idx, gg in d.groupby(level=list(range(len(cond_keys))), dropna=False):
                x = gg.to_numpy(float)
                dd = rng.choice(x, size=(BOOT, len(x)), replace=True).mean(axis=1)
                row = dict(zip(cond_keys, idx if isinstance(idx, tuple) else (idx,)))
                row.update(method=aug, control=control, mean_diff=float(x.mean()),
                           ci95_lo=float(np.quantile(dd, .025)), ci95_hi=float(np.quantile(dd, .975)),
                           n_pos=int((x > 0).sum()), n_neg=int((x < 0).sum()), n_base=len(x))
                contrasts.append(row)
    return pd.DataFrame(summaries), base_level, pd.DataFrame(contrasts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HOME / "core2612/H2_ctxmem/results")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--m-sensitivity", action="store_true")
    args = ap.parse_args()
    if args.threads > 6:
        raise ValueError("shared CPU limit is 6 threads")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = args.device
    args.out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    run_dir = HOME / "i96_r1/p1/run"
    token_dir = run_dir / "tokens"
    meta_dir = HOME / "i96_r1/p1/scoring_final/meta"
    archive_dir = HOME / "i102/out/factorial"
    i1_dir = HOME / "i102/out/i1"
    i1_tokens = i1_dir / "tokens"
    plan = load_json(run_dir / "plan.json")
    manifest = load_json(run_dir / "cache_manifest.json")
    assert sha_file(run_dir / "plan.json") == manifest["plan_sha256"]
    cases = {(c["base"], c["cond"]): c for c in plan["cases"]}
    entries = {(e["base"], e["cond"]): e for e in manifest["entries"]}
    bases = sorted({b for b, _ in cases})
    assert set(bases) == BASES_EXPECTED and len(bases) == 6
    assert len(cases) == 144 and len(entries) == 144
    assert all(c["phase"] in (0, 1, 2, 3) for c in plan["cases"])

    # Rebuild the known DEV fixture labels/raw arrays for renderer-scale accounting only.
    fixture_raw = {}
    for b in fx.bases("DEV", n_per_gen=2):
        for cond, item in fx.conditions(b, fx.WEAK_CORE, ("SPIKE4_a5", "SHIFT128_a3"), fx.POS_CORE).items():
            fixture_raw[(b.name, cond)] = item["x"]
    assert {b for b, _ in fixture_raw} == BASES_EXPECTED

    # Sealed readout primitives; light() is CPU-only and never instantiates CLIP.
    sc = tc.light(nthreads=args.threads)
    prims = sc._prims()
    memberships = prims["scales"](torch.zeros((1, 225, 896), dtype=torch.float32))[1]
    scale_masks = prims["scales"](torch.zeros((1, 225, 896), dtype=torch.float32))[2]
    scale_mask_dict = {"L": scale_masks[0], "M": scale_masks[1]}
    assert tuple(memberships["L"].shape) == (225, 169)

    # Read and hash frozen global-token arrays; no tiles/images are used or generated.
    tokens: dict[str, dict[str, torch.Tensor]] = {b: {} for b in bases}
    labels: dict[str, dict[str, dict]] = {b: {} for b in bases}
    metadata: dict[str, dict[str, dict]] = {b: {} for b in bases}
    input_hash_rows = []
    token_hash_rows = []
    for p in (run_dir / "plan.json", run_dir / "cache_manifest.json"):
        input_hash_rows.append(dict(path=str(p), sha256=sha_file(p), category="P1_manifest"))
    for b in bases:
        md_path = meta_dir / f"{b}.json"
        md = load_json(md_path)
        input_hash_rows.append(dict(path=str(md_path), sha256=sha_file(md_path), category="P1_meta"))
        for (bb, cond), case in cases.items():
            if bb != b:
                continue
            entry = entries[(b, cond)]
            token_path = run_dir / entry["cache_path"]
            actual_file_sha = sha_file(token_path)
            assert actual_file_sha == entry["cache_sha256"], (b, cond, "file sha")
            with np.load(token_path, allow_pickle=False) as z:
                p = np.asarray(z["global"], dtype=np.float32)
                assert npz_array_sha(p) == entry["token_sha256"]["global"], (b, cond, "token sha")
                assert p.shape == (21, 15, 15, 896)
            tokens[b][cond] = torch.as_tensor(p.reshape(21, 225, 896), device=device)
            labels[b][cond] = md[cond]["labels"]
            metadata[b][cond] = md[cond]["meta"]
            token_hash_rows.append(dict(base=b, condition=cond, path=str(token_path),
                                        sha256=actual_file_sha, array_sha256=entry["token_sha256"]["global"]))

    # I1 c- tokens only support the context-delta mechanism audit, not a fixed-renderer
    # augmentation arm: these are event-removed partners, not injected-S tokens.
    i1_ledger = {d["key"]: d for d in (json.loads(l) for l in (i1_dir / "ledger.jsonl").read_text().splitlines())}
    ctilde: dict[tuple[str, str], torch.Tensor] = {}
    for b in bases:
        for cond in metadata[b]:
            if not cond.startswith(("S|", "WS|")):
                continue
            key = f"{b}|{cond}"
            item = i1_ledger[key]
            path = i1_tokens / f"{b}__{cond.replace('|', '~')}.npz"
            actual = sha_file(path)
            assert actual == item["file_sha256"]
            with np.load(path, allow_pickle=False) as z:
                arr = np.asarray(z["global_"], dtype=np.float32)
                assert sha_array(arr) == item["token_sha256"]
            ctilde[(b, cond)] = torch.as_tensor(arr.reshape(21, 225, 896), device=device)
            token_hash_rows.append(dict(base=b, condition=cond, path=str(path), sha256=actual,
                                        array_sha256=item["token_sha256"], kind="I1_ctilde"))

    # Load archived scores and source hashes. All scores remain DEV-only.
    archives = {}
    for b in bases:
        p = archive_dir / f"{b}.npz"
        input_hash_rows.append(dict(path=str(p), sha256=sha_file(p), category="sealed_factorial"))
        archives[b] = np.load(p, allow_pickle=False)
    input_hash_rows.extend([
        dict(path=str(i1_dir / "ledger.jsonl"), sha256=sha_file(i1_dir / "ledger.jsonl"), category="I1_ledger"),
        dict(path=str(I96 / "i96_core.py"), sha256=sha_file(I96 / "i96_core.py"), category="scorer"),
        dict(path=str(I96_VENDOR / "i94_pipeline.py"), sha256=sha_file(I96_VENDOR / "i94_pipeline.py"), category="scorer"),
        dict(path=str(I102_CODE / "tea_core.py"), sha256=sha_file(I102_CODE / "tea_core.py"), category="scorer"),
        dict(path=str(I96_VENDOR / "i94_eval.py"), sha256=sha_file(I96_VENDOR / "i94_eval.py"), category="evaluator"),
        dict(path=str(Path(__file__).resolve()), sha256=sha_file(Path(__file__).resolve()), category="analysis_code"),
    ])

    # Exact baseline replay and parity gate over every one of the 144 conditions.
    parity_rows = []
    baseline: dict[str, dict[str, dict[str, np.ndarray]]] = {b: {} for b in bases}
    p1_out = Path(args.out).parent / "parity"
    p1_out.mkdir(parents=True, exist_ok=True)
    t_parity = time.time()
    for b in bases:
        arch = archives[b]
        for cond, p in tokens[b].items():
            raw, qn, md = make_score_arrays(p, prims, device)
            qbase = base_distance_cache(qn, qn)
            empty = score_augmented(qbase, qn, [], "AUG_XTYPE", 1, cond, b,
                                    labels[b], {cond: qn}, {}, "N1", "parity")[0]
            # The empty-memory helper above receives only the query condition and is used
            # solely to reuse the exact original OEWK reference distances.
            score = readout_scores(empty, raw, md, device)
            expected_p = arch[f"self|OEWK|BASE_P|{cond}"].astype(np.float64)
            expected_lmp = arch[f"self|OEWK|LMP_OEWK|{cond}"].astype(np.float64)
            # Compare pre-stitch vectors for sealed precision and archived compatibility.
            pwin = core.grid_to_window_vectors(empty["P"].view(21, 15, 15), core.coarse_centres()).cpu().numpy()
            empty_cpu = {k: v.detach().cpu() for k, v in empty.items()}
            lwin = tc._maps_to_vectors(
                tc.light()._prims()["fuse_maps"](
                    tc.light()._prims()["harmonic_fast"](empty_cpu["L"], md["memberships"]["L"].cpu()),
                    tc.light()._prims()["harmonic_fast"](empty_cpu["M"], md["memberships"]["M"].cpu()),
                    empty_cpu["P"].reshape(-1, 15, 15)),
            )
            for arm, got, expected in (("BASE_P", pwin, expected_p), ("BASE_LMP", lwin, expected_lmp)):
                d = np.abs(np.asarray(got, dtype=float) - np.asarray(expected, dtype=float))
                row = dict(base=b, condition=cond, arm=arm, max_abs=float(d.max()),
                           mean_abs=float(d.mean()), n=int(d.size), passed=bool(d.max() <= 1e-5))
                parity_rows.append(row)
                if d.max() > 1e-5:
                    raise AssertionError(f"parity failed {b}/{cond}/{arm}: {d.max()}")
            baseline[b][cond] = archived_scores(arch, cond)
            baseline[b][cond]["BASE_P"] = stitch(expected_p)
            baseline[b][cond]["BASE_LMP"] = stitch(expected_lmp)
        print("parity", b, flush=True)
    pd.DataFrame(parity_rows).to_csv(p1_out / "parity_by_condition.csv", index=False)
    parity_record = dict(n_conditions=144, n_checks=len(parity_rows),
                         max_abs=max(r["max_abs"] for r in parity_rows),
                         mean_abs=float(np.mean([r["mean_abs"] for r in parity_rows])),
                         tolerance=1e-5, passed=all(r["passed"] for r in parity_rows),
                         seconds=time.time() - t_parity)
    write_json(p1_out / "parity.json", parity_record)

    # Renderer OWN scale audit from frozen raw fixture values. No rendering is done.
    own_scale = {}
    for (b, cond), x in fixture_raw.items():
        fit = pl.Own().fit(np.asarray(x, dtype=float))
        own_scale[(b, cond)] = float(fit["hi"] - fit["lo"])

    # Per-base scale representations are built once and used across query arms.
    enhanced_scores: dict[tuple, np.ndarray] = {}
    mechanism_rows = []
    slot_rows = []
    scale_rows = []
    metric_rows = []
    parity_lookup = {(r["base"], r["condition"]): r for r in parity_rows}
    m_values = [1]
    if args.m_sensitivity:
        m_values.extend([0, 2])

    def process_base(b: str):
        nonlocal enhanced_scores, mechanism_rows, slot_rows, scale_rows, metric_rows
        arch = archives[b]
        raw_scales, norm_scales, readout_meta = {}, {}, {}
        keep_cache: dict[tuple[str, int], dict[str, list[np.ndarray]]] = {}
        for cond, p in tokens[b].items():
            raw_scales[cond], norm_scales[cond], readout_meta[cond] = make_score_arrays(p, prims, device)
        # All event-source masks are fixed by labels; keep only those columns and +/-m.
        for source in tokens[b]:
            if not source.startswith("S|"):
                continue
            for m in m_values:
                keep_cache[(source, m)] = build_keep_indices(labels[b][source], m, scale_mask_dict)

        # Query sets cover N0/N1/BEN, W-only, S, and WS; labels are only read for evaluation,
        # never used to alter the score beyond the predeclared source-selection arm.
        query_conds = list(tokens[b].keys())
        for cond in query_conds:
            # Control methods from frozen score archive; add ZFUSE/OVL_MIN as existing controls.
            base_methods = baseline[b][cond]
            n0_by_readout = {
                "P": baseline[b]["N0"]["BASE_P"],
                "LMP": baseline[b]["N0"]["BASE_LMP"],
            }
            raw, qn, md = raw_scales[cond], norm_scales[cond], readout_meta[cond]
            base_dists = base_distance_cache(qn, qn)
            for variant in VARIANTS:
                for m in m_values:
                    if m != 1 and variant != "AUG_XTYPE":
                        continue
                    src_names = selected_source_conditions(cond, variant)
                    if not set(src_names).issubset(tokens[b]):
                        raise AssertionError((b, cond, variant, src_names))
                    rand_cond = "N0" if cond == "N1" else "N1"
                    dists, mech = score_augmented(
                        base_dists, qn, src_names, variant, m, cond, b, labels[b],
                        norm_scales, keep_cache, rand_cond,
                        f"{BOOT_SEED}|{variant}|m{m}",
                    )
                    score_by_readout = readout_scores(dists, raw, md, device)
                    ident = strong_id(cond)
                    template = ident if ident else ("SPIKE4_a5", "SAME")
                    for readout, score in score_by_readout.items():
                        method = f"{variant}_{readout}"
                        enhanced_scores[(b, cond, method, m)] = score
                        # Store only generated output arrays remotely, for audit/replay.
                        if labels[b][cond]["events"]:
                            tau_key = (variant, readout, m)
                            n0_by_readout[readout]  # retained to make normalization explicit
                        # Per-source renderer-scale mismatch; ratio is geometric mean of donor/query scales.
                        qscale = own_scale[(b, cond)]
                        ratios = [own_scale[(b, s)] / max(qscale, 1e-12) for s in src_names]
                        geo_ratio = float(np.exp(np.mean(np.log(np.maximum(ratios, 1e-12)))))
                        scale_bin = "lt_0.67" if geo_ratio < (1 / 1.5) else (
                            "gt_1.5" if geo_ratio > 1.5 else "0.67_to_1.5")
                        scale_rows.append(dict(base=b, condition=cond, variant=variant, readout=readout, m=m,
                                               sources=";".join(src_names), q_scale=qscale,
                                               source_scale_geomean=float(np.exp(np.mean(np.log([own_scale[(b, s)] for s in src_names])))),
                                               source_to_query_scale_ratio=geo_ratio, scale_bin=scale_bin))
                        # Mechanism audit at P token level.
                        if readout == "P":
                            cell_masks = cell_time_masks(labels[b][cond]) if event_span(labels[b][cond], "strong") else {}
                            if cell_masks:
                                nn = mech["nn"]
                                for region, cmask in cell_masks.items():
                                    selected = []
                                    orig_d, aug_d = [], []
                                    for vi in range(21):
                                        msk = cmask[vi].reshape(-1)
                                        if not msk.any():
                                            continue
                                        near_aug, base_min, aug_min, near_min = nn[vi]
                                        selected.append(near_aug.reshape(-1)[msk].cpu().numpy())
                                        orig_d.append(base_min.reshape(-1)[msk].cpu().numpy())
                                        aug_d.append(near_min.reshape(-1)[msk].cpu().numpy())
                                    if selected:
                                        mechanism_rows.append(dict(
                                            base=b, condition=cond, variant=variant, m=m, readout="P",
                                            region=region, nearest_aug_fraction=float(np.concatenate(selected).mean()),
                                            mean_min_distance_original=float(np.concatenate(orig_d).mean()),
                                            mean_min_distance_after=float(np.concatenate(aug_d).mean()),
                                            n_tokens=int(sum(len(x) for x in selected)),
                                        ))
                    for k, v in mech["slot_counts"].items():
                        slot_rows.append(dict(base=b, condition=cond, variant=variant, m=m, scale_view=k, n_slots=v))
                    del dists, mech
            # Emit a progress line after each condition to make long CPU/GPU runs observable.
            print("scored", b, cond, flush=True)

    for b in bases:
        process_base(b)
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # Method score bank includes frozen comparison arms and generated augmentation.
    all_methods = list(METHODS_BASE) + [
        f"{v}_{r}" for v in VARIANTS for r in READOUTS
    ]
    # LOBO normal thresholds. For each augmented arm normal queries use a fixed,
    # label-free-in-the-query generic donor template (SPIKE4/SAME), same source count.
    taus: dict[tuple[str, str], float] = {}
    for held in bases:
        train = [x for x in bases if x != held]
        for method in all_methods:
            for m in m_values:
                if method.startswith("AUG_"):
                    variant = method.rsplit("_", 1)[0] if method.endswith(("_P", "_LMP")) else ""
                    readout = "P" if method.endswith("_P") else "LMP"
                    cal = [enhanced_scores[(bb, c, method, m)]
                           for bb in train for c in ("N0", "N1")
                           if (bb, c, method, m) in enhanced_scores]
                    if not cal:
                        # m=0/2 only exists for XTYPE.
                        continue
                else:
                    readout = None
                    cal = [baseline[bb][c][method] for bb in train for c in ("N0", "N1")]
                taus[(held, f"{method}|m{m}")] = calibration_tau(cal)

    # Score and summarize all condition/arm metrics using per-method LOBO thresholds.
    for b in bases:
        for cond in tokens[b]:
            lb = labels[b][cond]
            n0_scores = {"P": baseline[b]["N0"]["BASE_P"], "LMP": baseline[b]["N0"]["BASE_LMP"]}
            pos_ident = strong_id(cond)
            pos = pos_ident[1] if pos_ident else ""
            strong_type = pos_ident[0] if pos_ident else ""
            # Existing methods are frozen archive-derived comparisons.
            for method in METHODS_BASE:
                score = baseline[b][cond][method]
                tau = taus[(b, f"{method}|m1")]
                metrics = base_metrics(method, score, lb, tau, n0_scores["P"] if method in ("BASE_P", "TILE_P", "ZFUSE", "OVL_MIN") else n0_scores["LMP"],
                                       cond, b, 1, dict(family=cond.split("|", 1)[0], pos=pos,
                                                        strong_type=strong_type, scale_bin=""))
                metric_rows.extend(metrics)
            for variant in VARIANTS:
                for m in m_values:
                    if m != 1 and variant != "AUG_XTYPE":
                        continue
                    for readout in READOUTS:
                        method = f"{variant}_{readout}"
                        score = enhanced_scores[(b, cond, method, m)]
                        tau = taus[(b, f"{method}|m{m}")]
                        n0 = n0_scores[readout]
                        sc_row = next((r for r in reversed(scale_rows)
                                       if r["base"] == b and r["condition"] == cond and r["variant"] == variant
                                       and r["readout"] == readout and r["m"] == m), None)
                        scale_bin = sc_row["scale_bin"] if sc_row else ""
                        metrics = base_metrics(method, score, lb, tau, n0, cond, b, m,
                                               dict(family=cond.split("|", 1)[0], pos=pos,
                                                    strong_type=strong_type, scale_bin=scale_bin))
                        metric_rows.extend(metrics)

    metric_df = pd.DataFrame(metric_rows)
    summary, base_level, contrasts = bootstrap_summary(metric_df.copy())
    metric_df.to_csv(args.out / "condition_metrics.csv", index=False)
    summary.to_csv(args.out / "metric_summary.csv", index=False)
    base_level.to_csv(args.out / "base_level_metrics.csv", index=False)
    contrasts.to_csv(args.out / "paired_contrasts.csv", index=False)
    pd.DataFrame(parity_rows).to_csv(args.out / "parity_by_condition.csv", index=False)
    write_json(args.out / "parity.json", parity_record)
    pd.DataFrame(token_hash_rows).to_csv(args.out / "verified_token_hashes.csv", index=False)
    pd.DataFrame(input_hash_rows).drop_duplicates("path").to_csv(args.out / "input_hashes.csv", index=False)
    pd.DataFrame(scale_rows).to_csv(args.out / "renderer_scale_pairs.csv", index=False)
    pd.DataFrame(mechanism_rows).to_csv(args.out / "mechanism_nn.csv", index=False)
    pd.DataFrame(slot_rows).to_csv(args.out / "memory_slot_counts.csv", index=False)

    # Cross-type context-delta cosine: matched same base/view/token coordinates versus
    # shuffled coordinates within the base. I1 c- has no event, so this is an attribution
    # audit only; it does not create the fixed-renderer memory arm.
    delta_rows = []
    for b in bases:
        for pos in POSITIONS:
            c1, c2 = f"S|SPIKE4_a5|{pos}", f"S|SHIFT128_a3|{pos}"
            if c1 not in ctilde or c2 not in ctilde:
                continue
            d1 = (tokens[b][c1] - ctilde[(b, c1)]).detach()
            d2 = (tokens[b][c2] - ctilde[(b, c2)]).detach()
            # Exclude the union of event +/-1 patch columns for both event types.
            valid = torch.ones((21, 225), dtype=torch.bool, device=device)
            for c in (c1, c2):
                a, z = event_span(labels[b][c], "strong")
                for vi in range(21):
                    ex = exclusion_columns((a, z), vi, 1)
                    # Row-major flattened patch tokens use row*15+column.
                    mask = torch.as_tensor(np.tile(ex, 15), device=device)
                    valid[vi] &= ~mask
            a = d1.reshape(21, 225, 896)[valid]
            z = d2.reshape(21, 225, 896)[valid]
            norms = torch.linalg.vector_norm(a, dim=-1) * torch.linalg.vector_norm(z, dim=-1)
            good = norms > 1e-10
            matched = F.cosine_similarity(a[good], z[good], dim=-1).cpu().numpy()
            # Random pairing from the same base keeps the marginal delta distribution.
            gen = torch.Generator(device=device).manual_seed(stable_seed(BOOT_SEED, b, pos, "delta_shuffle"))
            perm = torch.randperm(len(z), generator=gen, device=device)
            ar = a
            zr = z[perm]
            nr = torch.linalg.vector_norm(ar, dim=-1) * torch.linalg.vector_norm(zr, dim=-1)
            goodr = nr > 1e-10
            random_cos = F.cosine_similarity(ar[goodr], zr[goodr], dim=-1).cpu().numpy()
            delta_rows.append(dict(base=b, position=pos, pairing="same_base_view_patch",
                                   mean_cos=float(np.mean(matched)), median_cos=float(np.median(matched)),
                                   n=int(len(matched))))
            delta_rows.append(dict(base=b, position=pos, pairing="shuffled_patch",
                                   mean_cos=float(np.mean(random_cos)), median_cos=float(np.median(random_cos)),
                                   n=int(len(random_cos))))
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(args.out / "context_delta_cosine.csv", index=False)

    # Summarize the matched/random cosine at the base unit.
    if not delta_df.empty:
        dsum = delta_df.groupby(["base", "pairing"], as_index=False).mean(numeric_only=True)
        dsum.to_csv(args.out / "context_delta_cosine_base.csv", index=False)

    # Save a compact generated-score cache remotely for audit; score vectors are not copied local.
    score_path = args.out / "enhanced_scores.npz"
    compressed = {}
    for (b, cond, method, m), score in enhanced_scores.items():
        compressed[f"{b}|{cond}|{method}|m{m}"] = np.asarray(score, dtype=np.float32)
    np.savez_compressed(score_path, **compressed)

    # Renderer-scale strata are summarized at base level, not at points.
    if not metric_df.empty:
        scale_summary = (
            metric_df[metric_df["method"].str.startswith("AUG_")]
            .groupby(["method", "metric", "region", "scope", "family", "scale_bin", "base"], dropna=False)["value"]
            .mean().reset_index()
        )
        scale_summary.to_csv(args.out / "renderer_scale_metric_rows.csv", index=False)

    manifest_out = dict(
        no_new_encode=True, no_training=True, confirm_accessed=False,
        device=device, threads=args.threads, n_bases=len(bases), bases=bases,
        n_conditions=len(cases), conditions_per_base={b: len(tokens[b]) for b in bases},
        variants=list(VARIANTS), readouts=list(READOUTS), m_primary=1,
        m_sensitivity=(m_values if len(m_values) > 1 else []),
        k=3, window_disjoint_rule="abs(view_start_query-view_start_ref)>=240 (same as abs(i-j)>=4)",
        count_augmented_slots="one separate OEWK reference entry for each source-S reference view with clean tokens",
        parity=parity_record, generated_score_file_sha256=sha_file(score_path),
        generated_score_file_bytes=score_path.stat().st_size,
        total_seconds=time.time() - t_start,
    )
    write_json(args.out / "run_manifest.json", manifest_out)
    print(json.dumps(manifest_out, indent=2), flush=True)


if __name__ == "__main__":
    main()
