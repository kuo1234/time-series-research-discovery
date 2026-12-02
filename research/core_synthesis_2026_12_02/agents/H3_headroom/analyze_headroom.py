#!/usr/bin/env python3
"""Score-level context-decoupling oracle on the exposed #103 I1 DEV cache.

No image rendering, CLIP encoding, training, or CONFIRM access is performed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/kuo/Desktop/code/tsrd-core")
OUT = ROOT / "research/core_synthesis_2026_12_02/agents/H3_headroom"
I102 = Path("/Users/kuo/Desktop/code/tsrd-i102/research/i102_temporal_evidence_attribution_2026_12_01")
I96 = ROOT / "research/i96_r1_temporal_refinement_2026_11_27"
I94_CODE = I96 / "code/vendor_i94"
sys.path.insert(0, str(I94_CODE))
import i94_eval as ev  # noqa: E402
import p2x_numeric as pn  # noqa: E402

T = 1440
STARTS = np.arange(0, 1201, 60)
WIN = 240
FAR = 0.01
DET_FAR = 0.001
BOOT = 10_000
BOOT_SEED = 202612021003
BASES = [
    f"{gen}_{seed}"
    for gen in ("AR2", "SEAS", "RWS")
    for seed in (202612010001, 202612010002)
]
STRONG_TYPES = ("SPIKE4_a5", "SHIFT128_a3")
WEAK_TYPES = ("SPIKE4_a0.4", "SHIFT32_a0.4")
POSITIONS = ("SAME", "NEAR", "FAR")
POS_GAP = {"SAME": 24, "NEAR": 120, "FAR": 300}
READOUTS = ("LMP_OEWK", "BASE_P")
MARGINS = (0, 8, 16, 32)
FAR_BINS = ((9, 16), (17, 32), (33, 60), (61, 120), (121, 239), (240, T))
CONTROL_METHODS = (
    "BASE_LMP", "BASE_P", "M0_LMP", "TILE_P", "SHIFT15_P", "R5S4_P", "R5S8_P",
    "JOINT_P", "ZFUSE", "NUM_diff1", "NUM_knn1_m4", "NUM_knn1_m16",
    "NUM_knn3_ens", "NUM_knn_ens", "NUM_num_ens",
)


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha_array(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def raw_sha(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").view(np.uint8)).hexdigest()


def stitch(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    out = np.zeros(T, dtype=float)
    n = np.zeros(T, dtype=float)
    for i, start in enumerate(STARTS):
        out[start:start + WIN] += v[i]
        n[start:start + WIN] += 1
    return out / n


def overlap_min(v: np.ndarray) -> np.ndarray:
    x = np.full((len(STARTS), T), np.nan, dtype=float)
    for i, start in enumerate(STARTS):
        x[i, start:start + WIN] = v[i]
    return np.nanmin(x, axis=0)


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    scale = mad if mad > 1e-12 else np.std(x) + 1e-12
    return (x - med) / scale


def span(labels: dict, cls: str) -> tuple[int, int] | None:
    rows = [(int(e["start"]), int(e["end"])) for e in labels["events"] if e["cls"] == cls]
    return rows[0] if rows else None


def event_zone(span_: tuple[int, int], pad: int) -> np.ndarray:
    a, b = span_
    m = np.zeros(T, dtype=bool)
    m[max(0, a - pad):min(T, b + pad)] = True
    return m


def distance_to(span_: tuple[int, int]) -> np.ndarray:
    a, b = span_
    t = np.arange(T)
    return np.maximum(np.maximum(a - t, t - (b - 1)), 0)


def region_masks(labels: dict) -> dict[str, np.ndarray]:
    ss = span(labels, "strong")
    assert ss is not None
    d = distance_to(ss)
    excl_weak = np.zeros(T, dtype=bool)
    ws = span(labels, "weak")
    if ws:
        excl_weak |= event_zone(ws, 8)
    masks = {}
    for lo, hi in FAR_BINS:
        # Distances 1-8 are intentionally left outside all requested FAR bands.
        masks[f"FAR_{lo}_{hi}"] = (d >= lo) & (d <= hi) & ~excl_weak
    return masks


def metric_values(scores: np.ndarray, labels: dict, tau: float, norm_iqr: float) -> dict[str, float]:
    scores = np.asarray(scores, dtype=float)
    out: dict[str, float] = {}
    ss = span(labels, "strong")
    ws = span(labels, "weak")
    tol_mask = np.zeros(T, dtype=bool)
    events = labels.get("events", [])
    for event in events:
        tol_mask[max(0, int(event["start"]) - 8):min(T, int(event["end"]) + 8)] = True
    alarm = scores > tau
    episodes = ev.alarm_episodes(alarm, merge_gap=8)
    false_episodes = [(a, b) for a, b in episodes if not tol_mask[a:b].any()]
    halo_mask = np.zeros(T, dtype=bool)
    for event in events:
        halo_mask[max(0, int(event["start"]) - 240):min(T, int(event["end"]) + 240)] = True
    out["fa_ep_per_1k_1pct"] = float(1000 * len(false_episodes) / T)
    out["far_point_1pct"] = float(alarm[~tol_mask].mean()) if (~tol_mask).any() else float("nan")
    out["far_point_halo_1pct"] = float(alarm[~halo_mask].mean()) if (~halo_mask).any() else float("nan")
    if ws:
        out["weak_local_ap"] = float(ev._local_ap(scores, labels, "weak", 16, 240))
        wa, wb = ws
        out["weak_recall_1pct"] = float(scores[max(0, wa - 8):min(T, wb + 8)].max() > tau)
        peak = float(scores[max(0, wa - 8):min(T, wb + 8)].max())
        ring = np.zeros(T, dtype=bool)
        ring[max(0, wa - 64):max(0, wa - 16)] = True
        ring[min(T, wb + 16):min(T, wb + 64)] = True
        out["weak_local_contrast_iqr"] = float((peak - np.median(scores[ring])) / max(norm_iqr, 1e-12))
        out["weak_coverage_1pct"] = float((scores[wa:wb] > tau).mean())
    if ss:
        sa, sb = ss
        out["strong_local_ap"] = float(ev._local_ap(scores, labels, "strong", 16, 240))
        out["strong_recall_1pct"] = float(scores[max(0, sa - 8):min(T, sb + 8)].max() > tau)
        out["strong_coverage_1pct"] = float((scores[sa:sb] > tau).mean())
        if "SHIFT128_a3" in labels.get("strong_type", ""):
            center = (sa + sb) // 2
            inner = scores[max(sa, center - 32):min(sb, center + 32)]
            out["shift128_inner64_coverage_1pct"] = float((inner > tau).mean())
        elif sb - sa == 128:
            center = (sa + sb) // 2
            inner = scores[max(sa, center - 32):min(sb, center + 32)]
            out["shift128_inner64_coverage_1pct"] = float((inner > tau).mean())
        out["event_outside_far_1pct"] = out["far_point_1pct"]
        for key, mask in region_masks(labels).items():
            if mask.any():
                out[f"event_outside_far_1pct:{key}"] = float((scores[mask] > tau).mean())
        if ws:
            y = np.zeros(T, dtype=int)
            y[sa:sb] = 1
            wa, wb = ws
            y[wa:wb] = 1
            out["vus_pr"] = float(ev.vus_pr(y, scores, window=16))
            out["joint_recall_1pct"] = float(
                scores[max(0, wa - 8):min(T, wb + 8)].max() > tau
                and scores[max(0, sa - 8):min(T, sb + 8)].max() > tau
            )
    return out


def archived_metrics(row: pd.Series) -> dict[str, float]:
    """Map the frozen #97 DEV evaluator outputs onto the common metric names."""
    mapping = {
        "weak_local_ap": "ap_weak_local",
        "weak_recall_1pct": "recall_weak@0.01",
        "weak_coverage_1pct": "cover_weak@0.01",
        "strong_local_ap": "ap_strong_local",
        "strong_recall_1pct": "recall_strong@0.01",
        "strong_coverage_1pct": "cover_strong@0.01",
        "joint_recall_1pct": "joint_recall@0.01",
        "vus_pr": "vus_pr_all",
        "far_point_1pct": "far_point@0.01",
        "far_point_halo_1pct": "far_point_halo@0.01",
        "fa_ep_per_1k_1pct": "fa_ep_per_1k@0.01",
    }
    out = {}
    for metric, source in mapping.items():
        value = row[source]
        if pd.notna(value):
            out[metric] = float(value)
    out["event_outside_far_1pct"] = out.get("far_point_1pct", float("nan"))
    return out


def threshold_from(scores: list[np.ndarray], far: float) -> float:
    return float(ev.calibrate_threshold(scores, far)["tau"])


# Reconstruct only the six named, already-exposed DEV bases and their event arrays
# for the numeric interpolation sensitivity. This does not enumerate or access any
# reserved split or seed.
def dev_rng(seed: int, namespace: str) -> np.random.Generator:
    digest = hashlib.sha256(f"i94:{namespace}".encode()).digest()
    return np.random.default_rng(np.random.SeedSequence([
        int(seed),
        int.from_bytes(digest[:4], "little"),
        int.from_bytes(digest[4:8], "little"),
    ]))


def base_series(gen: str, seed: int, namespace: str = "base") -> np.ndarray:
    g = dev_rng(seed, f"{gen}:{namespace}")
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


def event_shape(spec: str) -> np.ndarray:
    m = re.fullmatch(r"(SPIKE|SHIFT)(\d+)_a([0-9.]+)", spec)
    if not m:
        raise ValueError(f"unsupported exposed P1 event {spec}")
    kind, length = m.group(1), int(m.group(2))
    if kind == "SPIKE":
        return np.ones(length)
    w = np.ones(length)
    r = min(2, length // 4)
    for i in range(r):
        w[i] = w[length - 1 - i] = (i + 1) / (r + 1)
    return w


def raw_event_series(base_name: str, cond: str, base_meta: dict) -> np.ndarray:
    gen, seed_text = base_name.split("_", 1)
    seed = int(seed_text)
    x = base_series(gen, seed)
    detrended = __import__("scipy.signal", fromlist=["detrend"]).detrend(x)
    rb = float(detrended.max() - detrended.min())
    g = dev_rng(seed, f"{gen}:pos")
    _cw_random = 4 * int(g.integers(150, 211)) + int(base_meta["ph"])
    side = int(g.choice([-1, 1]))
    sign_w = float(g.choice([-1.0, 1.0]))
    sign_s = float(g.choice([-1.0, 1.0]))
    cw = int(base_meta["c_w"])
    assert cw == _cw_random and side == int(base_meta["side"])
    parts = cond.split("|")
    weak_spec = parts[1] if parts[0] == "WS" else None
    strong_spec = parts[-2]
    if weak_spec:
        wlen = int(re.search(r"\d+", weak_spec).group())
        a = cw - wlen // 2
        x[a:a + wlen] += sign_w * float(re.search(r"_a([0-9.]+)", weak_spec).group(1)) * rb * event_shape(weak_spec)
    slen = int(re.search(r"\d+", strong_spec).group())
    center = cw + side * (32 + POS_GAP[parts[-1]] + (slen + 1) // 2)
    a = center - slen // 2
    x[a:a + slen] += sign_s * float(re.search(r"_a([0-9.]+)", strong_spec).group(1)) * rb * event_shape(strong_spec)
    return np.asarray(x, dtype=np.float64)


def interpolate_strong(x: np.ndarray, labels: dict) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64).copy()
    a, b = span(labels, "strong")
    assert a > 0 and b < len(y)
    y[a:b] = np.interp(np.arange(a, b), [a - 1, b], [y[a - 1], y[b]])
    return y


def make_groups(rows: list[dict]) -> list[tuple[str, list[dict]]]:
    groups: list[tuple[str, list[dict]]] = []
    ws = [r for r in rows if r["kind"] == "WS"]
    ss = [r for r in rows if r["kind"] == "S"]
    groups.append(("WS", ws))
    groups.append(("S", ss))
    for pos in POSITIONS:
        groups.append((f"WS|pos={pos}", [r for r in ws if r["pos"] == pos]))
        groups.append((f"S|pos={pos}", [r for r in ss if r["pos"] == pos]))
    for strong in STRONG_TYPES:
        groups.append((f"WS|strong={strong}", [r for r in ws if r["strong"] == strong]))
        groups.append((f"S|strong={strong}", [r for r in ss if r["strong"] == strong]))
        for pos in POSITIONS:
            groups.append((f"WS|stratum={pos}|{strong}", [r for r in ws if r["pos"] == pos and r["strong"] == strong]))
            groups.append((f"S|stratum={pos}|{strong}", [r for r in ss if r["pos"] == pos and r["strong"] == strong]))
    return groups


def metric_summary(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for group, subset in make_groups(rows):
        if not subset:
            continue
        keys = sorted(set(k for r in subset for k in r["metrics"]))
        for method in sorted(set(r["method"] for r in subset)):
            method_rows = [r for r in subset if r["method"] == method]
            for metric in keys:
                per_base: dict[str, list[float]] = {}
                for r in method_rows:
                    if metric in r["metrics"] and np.isfinite(r["metrics"][metric]):
                        per_base.setdefault(r["base"], []).append(float(r["metrics"][metric]))
                vals = np.array([np.mean(v) for v in per_base.values()], dtype=float)
                if not len(vals):
                    continue
                lo, hi = bootstrap_mean(vals, BOOT_SEED + stable_offset(group, method, metric))
                out.append(dict(group=group, method=method, metric=metric, mean=float(vals.mean()),
                                ci95_lo=lo, ci95_hi=hi, n_base=len(vals)))
    return pd.DataFrame(out)


def stable_offset(*parts) -> int:
    return int.from_bytes(hashlib.sha256("\x1f".join(map(str, parts)).encode()).digest()[:4], "big") % 100_000


def bootstrap_mean(x: np.ndarray, seed: int) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    # `seed` remains in the API for audit labels; common draws intentionally
    # keep paired metrics/contrasts on the same base resamples.
    draws = x[bootstrap_indices(len(x))].mean(axis=1)
    return float(np.quantile(draws, .025)), float(np.quantile(draws, .975))


@lru_cache(maxsize=None)
def bootstrap_indices(n: int) -> np.ndarray:
    """Use common base-resampling draws across metrics for paired comparisons."""
    rng = np.random.default_rng(BOOT_SEED)
    return rng.integers(0, n, size=(BOOT, n))


def paired_deltas(rows: list[dict], target_methods: list[str], controls: list[str]) -> pd.DataFrame:
    out = []
    groups = make_groups(rows)
    for group, subset in groups:
        if not subset:
            continue
        metrics = sorted(set(k for r in subset for k in r["metrics"]))
        for target in target_methods:
            for control in controls:
                for metric in metrics:
                    values: dict[tuple[str, str], list[float]] = {}
                    for r in subset:
                        if metric in r["metrics"] and np.isfinite(r["metrics"][metric]):
                            values.setdefault((r["base"], r["method"]), []).append(float(r["metrics"][metric]))
                    bases = sorted(set(b for b, m in values if m == target) & set(b for b, m in values if m == control))
                    if len(bases) < 2:
                        continue
                    d = np.array([
                        np.mean(values[(b, target)]) - np.mean(values[(b, control)])
                        for b in bases
                    ])
                    lo, hi = bootstrap_mean(d, BOOT_SEED + 2_000_000 + stable_offset(group, target, control, metric))
                    out.append(dict(group=group, method=target, control=control, metric=metric,
                                    mean_diff=float(d.mean()), ci95_lo=lo, ci95_hi=hi,
                                    n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()), n_base=len(d)))
    return pd.DataFrame(out)


def compare_named_methods(
    subset: list[dict],
    left: str,
    right: str,
    group: str,
    contrast: str,
    seed: int,
) -> list[dict]:
    metrics = sorted(set(k for r in subset for k in r["metrics"]))
    values: dict[tuple[str, str, str], list[float]] = {}
    for r in subset:
        if r["method"] not in (left, right):
            continue
        for metric, value in r["metrics"].items():
            if np.isfinite(value):
                values.setdefault((r["base"], r["method"], metric), []).append(float(value))
    bases = sorted(
        {b for b, m, metric in values if m == left}
        & {b for b, m, metric in values if m == right}
    )
    out = []
    for metric in metrics:
        matched = [
            b for b in bases
            if (b, left, metric) in values and (b, right, metric) in values
        ]
        if len(matched) < 2:
            continue
        delta = np.array([
            np.mean(values[(b, left, metric)]) - np.mean(values[(b, right, metric)])
            for b in matched
        ])
        lo, hi = bootstrap_mean(delta, seed + stable_offset(group, contrast, metric))
        out.append(dict(
            group=group, contrast=contrast, left=left, right=right, metric=metric,
            mean_diff=float(delta.mean()), ci95_lo=lo, ci95_hi=hi,
            n_pos=int((delta > 0).sum()), n_neg=int((delta < 0).sum()), n_base=len(delta),
        ))
    return out


def read_meta() -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text()) for p in sorted((OUT / "input_meta").glob("*.json"))}


def read_numeric_eval() -> pd.DataFrame:
    return pd.read_csv(I96 / "results/dev/eval_all.csv.gz")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = read_meta()
    assert sorted(meta) == sorted(BASES), sorted(meta)
    phase_dir = I102 / "results/factorial"
    i1_dir = I102 / "results/i1/factorial"
    phase = {b: np.load(phase_dir / f"{b}.npz", allow_pickle=False) for b in BASES}
    i1 = {b: np.load(i1_dir / f"{b}.npz", allow_pickle=False) for b in BASES}
    numeric_eval = read_numeric_eval()
    numeric_eval = numeric_eval[numeric_eval.base.isin(BASES)].copy()
    raw_hash_rows = pd.read_csv(
        ROOT / "research/core_synthesis_2026_12_02/agents/H1_replay/results/full_replay/verified_raw_inputs.csv"
    )
    raw_hash_lookup = {
        tuple(r.key.split("|", 1)): r.raw_sha256
        for r in raw_hash_rows.itertuples()
    }

    # Cache all stitched original and candidate method scores on the matched 18 I1 conditions.
    score: dict[tuple[str, str, str], np.ndarray] = {}
    labels: dict[tuple[str, str], dict] = {}
    cond_info: dict[tuple[str, str], dict] = {}
    raw_parity = []
    numeric_parity = []
    score_hash_rows = []
    numeric_interpolated_rows = []
    numeric_repaired_scores: dict[tuple[str, str, str], np.ndarray] = {}

    for base in BASES:
        archive = phase[base]
        i1_archive = i1[base]
        base_meta = meta[base]["N0"]["meta"]
        event_conds = sorted(
            c for c in meta[base]
            if c.startswith("S|") or c.startswith("WS|")
        )
        assert len(event_conds) == 18, (base, len(event_conds))

        for cond in event_conds:
            lb = meta[base][cond]["labels"]
            labels[(base, cond)] = lb
            p = cond.split("|")
            strong_type = p[-2]
            pos = p[-1]
            info = dict(kind=p[0], strong=strong_type, pos=pos)
            cond_info[(base, cond)] = info
            assert span(lb, "strong") is not None

            # Original score vectors and counterfactual score vectors are both
            # the exact pre-stitch I1 vectors, stitched with the archived rule.
            for arm, tag in (("LMP_OEWK", "BASE_LMP"), ("BASE_P", "BASE_P")):
                orig = stitch(archive[f"self|OEWK|{arm}|{cond}"])
                repair_ref_c = stitch(i1_archive[f"i1xr|{arm}|{cond}"])
                repair_ref_tilde = stitch(i1_archive[f"i1self|{arm}|{cond}"])
                score[(base, cond, f"{tag}__ORIG")] = orig
                score[(base, cond, f"{tag}__REPAIR_REF_C")] = repair_ref_c
                score[(base, cond, f"{tag}__REPAIR_REF_TILDE")] = repair_ref_tilde

            # Comparison score arrays are replayed from the archived #97/#103
            # per-window vectors, not recomputed with altered readouts.
            lmp = score[(base, cond, "BASE_LMP__ORIG")]
            pscore = score[(base, cond, "BASE_P__ORIG")]
            tile = stitch(archive[f"self|OEWK|TILE_P|{cond}"])
            joint = stitch(archive[f"self|OEWK|JOINT_P|{cond}"])
            score[(base, cond, "TILE_P")] = tile
            score[(base, cond, "JOINT_P")] = joint
            score[(base, cond, "M0_LMP")] = stitch(archive[f"self|OEWK|LMP_M0|{cond}"])
            score[(base, cond, "ZFUSE")] = 0.5 * (robust_z(lmp) + robust_z(tile))
            # Input hash parity on the six explicitly exposed DEV bases.
            raw = raw_event_series(base, cond, base_meta)
            expected_raw_hash = raw_hash_lookup[(base, cond)]
            got_raw_hash = raw_sha(raw)
            raw_parity.append(dict(
                base=base, cond=cond, expected_sha256=expected_raw_hash,
                local_sha256=got_raw_hash, exact_match=(got_raw_hash == expected_raw_hash),
                expected_hash_verified_by_h1=True,
            ))

            # Numeric baselines and interpolation sensitivity; the linear repair
            # is applied to the true strong span, leaving an accompanying weak
            # event intact. The original scores are recomputed as a parity gate.
            y_orig = pn.prep(raw)
            num_orig = {
                "NUM_knn1_m4": pn.knn_profile(y_orig, 4, 1),
                "NUM_diff1": pn.diff1(y_orig),
            }
            raw_lin = interpolate_strong(raw, lb)
            y_lin = pn.prep(raw_lin)
            num_lin = {
                "NUM_knn1_m4": pn.knn_profile(y_lin, 4, 1),
                "NUM_diff1": pn.diff1(y_lin),
            }
            for method in ("NUM_knn1_m4", "NUM_diff1"):
                score[(base, cond, method)] = num_orig[method]
                numeric_repaired_scores[(base, cond, method)] = num_lin[method]
                old = numeric_eval[
                    (numeric_eval.base == base)
                    & (numeric_eval.cond == cond)
                    & (numeric_eval.arm == method)
                ]
                assert len(old) == 1, (base, cond, method, len(old))
                tau = float(old.iloc[0]["tau@0.01"])
                # Score-level parity is checked on the published event metrics;
                # no point score from the numeric archive is copied locally.
                calc = metric_values(num_orig[method], lb, tau, 1.0)
                checks = {
                    "weak_local_ap": "ap_weak_local",
                    "strong_local_ap": "ap_strong_local",
                    "weak_recall_1pct": "recall_weak@0.01",
                    "strong_coverage_1pct": "cover_strong@0.01",
                    "vus_pr": "vus_pr_all",
                }
                for ours, col in checks.items():
                    if ours in calc and pd.notna(old.iloc[0][col]):
                        numeric_parity.append(dict(
                            base=base, cond=cond, method=method, metric=ours,
                            recomputed=float(calc[ours]), archived=float(old.iloc[0][col]),
                            abs_diff=abs(float(calc[ours]) - float(old.iloc[0][col])),
                        ))
    # The original normal score maps are unchanged under every oracle definition.
    # Only the two oracle readouts need recalibrated LOBO thresholds; the
    # comparison methods below use their already-published #97 thresholds.
    controls = {"BASE_LMP": {}, "BASE_P": {}}
    lobo_taus: dict[tuple[str, str], float] = {}
    detection_tau: dict[str, float] = {}
    for base in BASES:
        archive = phase[base]
        for cond in ("N0", "N1"):
            lmp = stitch(archive[f"self|OEWK|LMP_OEWK|{cond}"])
            pscore = stitch(archive[f"self|OEWK|BASE_P|{cond}"])
            controls["BASE_LMP"].setdefault(base, {})[cond] = lmp
            controls["BASE_P"].setdefault(base, {})[cond] = pscore
    for held in BASES:
        for method in ("BASE_LMP", "BASE_P"):
            cal = [controls[method][b][c] for b in BASES if b != held for c in ("N0", "N1")]
            lobo_taus[(held, method)] = threshold_from(cal, FAR)
        cal_lmp = [controls["BASE_LMP"][b][c] for b in BASES if b != held for c in ("N0", "N1")]
        detection_tau[held] = threshold_from(cal_lmp, DET_FAR)

    # Add oracle output rows for each matched condition, readout, m, reference,
    # plus same-condition simple comparators.
    output_rows: list[dict] = []
    detect_rows: list[dict] = []
    for base in BASES:
        archive = phase[base]
        for cond in sorted(c for (b, c) in labels if b == base):
            lb = labels[(base, cond)]
            info = cond_info[(base, cond)]
            ss = span(lb, "strong")
            assert ss is not None
            orig_masks = {
                m: event_zone(ss, m)
                for m in MARGINS
            }
            lmp_original = score[(base, cond, "BASE_LMP__ORIG")]
            detect_mask = lmp_original > detection_tau[base]
            # Fixed label-free detector: LOBO 99.9% LMP threshold; contiguous
            # high points, then symmetric expansion by the default m=8.
            predicted_ranges = np.zeros(T, dtype=bool)
            idx = np.flatnonzero(detect_mask)
            if idx.size:
                predicted_ranges[idx] = True
            for shift in range(1, 9):
                predicted_ranges[shift:] |= detect_mask[:-shift]
                predicted_ranges[:-shift] |= detect_mask[shift:]
            target = event_zone(ss, 8)
            detected_any = bool(detect_mask[ss[0]:ss[1]].any())
            det_tp = int((predicted_ranges & target).sum())
            det_fp = int((predicted_ranges & ~target).sum())
            det_fn = int((target & ~predicted_ranges).sum())
            detect_rows.append(dict(
                base=base, cond=cond, kind=info["kind"], pos=info["pos"], strong=info["strong"],
                tau_lmp_99_9=detection_tau[base],
                detect_event=detected_any,
                event_hit=detected_any,
                raw_high_points=int(detect_mask.sum()),
                predicted_mask_points=int(predicted_ranges.sum()),
                target_event_pm8_points=int(target.sum()),
                mask_precision=det_tp / max(det_tp + det_fp, 1),
                mask_recall=det_tp / max(det_tp + det_fn, 1),
            ))

            for readout in READOUTS:
                method = "BASE_LMP" if readout == "LMP_OEWK" else "BASE_P"
                orig = score[(base, cond, f"{method}__ORIG")]
                for ref_name in ("c", "ctilde"):
                    repaired = score[(base, cond, f"{method}__REPAIR_REF_C" if ref_name == "c" else f"{method}__REPAIR_REF_TILDE")]
                    n0 = controls[method][base]["N0"]
                    scale = float(np.quantile(n0, .75) - np.quantile(n0, .25))
                    for margin in MARGINS:
                        mask = orig_masks[margin]
                        candidate = orig.copy()
                        candidate[~mask] = repaired[~mask]
                        metrics = metric_values(candidate, lb, lobo_taus[(base, method)], scale)
                        score_hash_rows.append(dict(
                            base=base, cond=cond, method=f"OR_FULL_{readout}_m{margin}_ref{ref_name}",
                            score_sha256=sha_array(candidate),
                        ))
                        output_rows.append(dict(
                            base=base, cond=cond, method=f"OR_FULL_{readout}_m{margin}_ref{ref_name}",
                            analysis="OR_FULL", readout=readout, margin=margin, reference=ref_name,
                            kind=info["kind"], pos=info["pos"], strong=info["strong"], metrics=metrics,
                        ))

                    if ref_name == "c":
                        candidate = orig.copy()
                        if detect_mask.any():
                            candidate[~predicted_ranges] = repaired[~predicted_ranges]
                        metrics = metric_values(candidate, lb, lobo_taus[(base, method)], scale)
                        score_hash_rows.append(dict(
                            base=base, cond=cond, method=f"OR_DET_{readout}_m8_refc",
                            score_sha256=sha_array(candidate),
                        ))
                        output_rows.append(dict(
                            base=base, cond=cond, method=f"OR_DET_{readout}_m8_refc",
                            analysis="OR_DET", readout=readout, margin=8, reference=ref_name,
                            kind=info["kind"], pos=info["pos"], strong=info["strong"], metrics=metrics,
                        ))

    # Numeric linear-interpolation repair sensitivity, restricted to the same
    # I1 S/WS cases. The original numeric score is recomputed for direct pairing.
    for base in BASES:
        for cond in sorted(c for b, c in labels if b == base):
            lb = labels[(base, cond)]
            info = cond_info[(base, cond)]
            for method in ("NUM_knn1_m4", "NUM_diff1"):
                original = score[(base, cond, method)]
                repaired = numeric_repaired_scores[(base, cond, method)]
                tau_row = numeric_eval[
                    (numeric_eval.base == base)
                    & (numeric_eval.cond == cond)
                    & (numeric_eval.arm == method)
                ].iloc[0]
                tau = float(tau_row["tau@0.01"])
                # Metric contrast uses the numeric N0 distribution's IQR from
                # #97's published score cache summary rather than point IID.
                # Recreate N0 score once using the same numeric implementation.
                gen, seed_text = base.split("_", 1)
                x0 = base_series(gen, int(seed_text))
                y0 = pn.prep(x0)
                n0 = pn.knn_profile(y0, 4, 1) if method == "NUM_knn1_m4" else pn.diff1(y0)
                norm = float(np.quantile(n0, .75) - np.quantile(n0, .25))
                for name, scores in ((method, original), (f"{method}_LIN", repaired)):
                    metrics = metric_values(scores, lb, tau, norm)
                    score_hash_rows.append(dict(
                        base=base, cond=cond, method=name, score_sha256=sha_array(scores),
                    ))
                    numeric_interpolated_rows.append(dict(
                        base=base, cond=cond, method=name, analysis="NUM_LINEAR_REPAIR",
                        readout="numeric", margin=0, reference="normal_interp_event_span",
                        kind=info["kind"], pos=info["pos"], strong=info["strong"], metrics=metrics,
                    ))

    # Comparison rows use the original #97 DEV evaluator output. This includes
    # visual variants that are not present in the smaller #103 factorial cache.
    for base in BASES:
        for cond in sorted(c for b, c in labels if b == base):
            info = cond_info[(base, cond)]
            for method in CONTROL_METHODS:
                old = numeric_eval[
                    (numeric_eval.base == base)
                    & (numeric_eval.cond == cond)
                    & (numeric_eval.arm == method)
                ]
                assert len(old) == 1, (base, cond, method, len(old))
                output_rows.append(dict(
                    base=base, cond=cond, method=method, analysis="CONTROL", readout="",
                    margin=-1, reference="original", kind=info["kind"], pos=info["pos"],
                    strong=info["strong"], metrics=archived_metrics(old.iloc[0]),
                ))

    # Persist long-form condition metrics for independent audit.
    flat_rows = []
    for r in output_rows + numeric_interpolated_rows:
        for metric, value in r["metrics"].items():
            flat_rows.append({k: v for k, v in r.items() if k != "metrics"} | {
                "metric": metric, "value": value,
            })
    pd.DataFrame(flat_rows).to_csv(OUT / "condition_metrics.csv", index=False)

    # Summaries and paired bootstrap contrasts are all based on base as the unit.
    absolute = metric_summary(output_rows)
    absolute.to_csv(OUT / "metric_summary.csv", index=False)
    targets = [
        f"OR_FULL_{readout}_m{m}_ref{ref_name}"
        for readout in READOUTS for m in MARGINS for ref_name in ("c", "ctilde")
    ] + [f"OR_DET_{readout}_m8_refc" for readout in READOUTS]
    pdeltas = paired_deltas(output_rows, targets, list(CONTROL_METHODS))
    pdeltas.to_csv(OUT / "paired_control_deltas.csv", index=False)

    # Directly compare reference choice and the protected-margin sweep with
    # paired base bootstrap, keeping the other oracle choices fixed.
    variant_rows = []
    for readout in READOUTS:
        for group, subset in make_groups(output_rows):
            for margin in MARGINS:
                left = f"OR_FULL_{readout}_m{margin}_refctilde"
                right = f"OR_FULL_{readout}_m{margin}_refc"
                variant_rows.extend(compare_named_methods(
                    subset, left, right, group, "reference_ctilde_minus_c",
                    BOOT_SEED + 4_000_000 + stable_offset(group, readout, margin),
                ))
            for ref_name in ("c", "ctilde"):
                anchor = f"OR_FULL_{readout}_m8_ref{ref_name}"
                for margin in (0, 16, 32):
                    variant = f"OR_FULL_{readout}_m{margin}_ref{ref_name}"
                    variant_rows.extend(compare_named_methods(
                        subset, variant, anchor, group, f"margin_{margin}_minus_8_ref{ref_name}",
                        BOOT_SEED + 5_000_000 + stable_offset(group, readout, ref_name, margin),
                    ))
    pd.DataFrame(variant_rows).to_csv(OUT / "oracle_variant_deltas.csv", index=False)

    # OR_DET - OR_FULL(m=8, reference=c) isolates detection error from repair.
    gap_rows = []
    for readout in READOUTS:
        det = f"OR_DET_{readout}_m8_refc"
        full = f"OR_FULL_{readout}_m8_refc"
        for group, subset in make_groups(output_rows):
            sub = [r for r in subset if r["method"] in (det, full) and r["reference"] == "c"]
            for metric in sorted(set(k for r in sub for k in r["metrics"])):
                vals: dict[tuple[str, str], list[float]] = {}
                for r in sub:
                    if metric in r["metrics"] and np.isfinite(r["metrics"][metric]):
                        vals.setdefault((r["base"], r["method"]), []).append(float(r["metrics"][metric]))
                bases = sorted(set(b for b, m in vals if m == det) & set(b for b, m in vals if m == full))
                if len(bases) < 2:
                    continue
                d = np.array([np.mean(vals[(b, det)]) - np.mean(vals[(b, full)]) for b in bases])
                lo, hi = bootstrap_mean(d, BOOT_SEED + 3_000_000 + stable_offset(group, readout, metric))
                gap_rows.append(dict(group=group, readout=readout, metric=metric,
                                     mean_diff_det_minus_full=float(d.mean()), ci95_lo=lo, ci95_hi=hi,
                                     n_pos=int((d > 0).sum()), n_neg=int((d < 0).sum()), n_base=len(d)))
    pd.DataFrame(gap_rows).to_csv(OUT / "detection_gap.csv", index=False)

    # Numeric sensitivity summary plus paired changes relative to original numeric arms.
    nflat = [r for r in numeric_interpolated_rows]
    numeric_summary = metric_summary(nflat)
    numeric_summary.to_csv(OUT / "numeric_linear_summary.csv", index=False)
    n_delta = paired_deltas(
        nflat,
        ["NUM_knn1_m4_LIN", "NUM_diff1_LIN"],
        ["NUM_knn1_m4", "NUM_diff1"],
    )
    n_delta = n_delta[
        n_delta.apply(
            lambda row: row["method"].removesuffix("_LIN") == row["control"],
            axis=1,
        )
    ].copy()
    n_delta.to_csv(OUT / "numeric_linear_deltas.csv", index=False)

    # Label-free detection consequences for conditions with no c-tilde. These
    # cases are not altered: their original score is retained and detections
    # are only recorded, never "repaired".
    no_tilde_rows = []
    for base in BASES:
        archive = phase[base]
        for cond in sorted(meta[base]):
            if cond.startswith(("S|", "WS|")):
                continue
            lb = meta[base][cond]["labels"]
            lmp = stitch(archive[f"self|OEWK|LMP_OEWK|{cond}"])
            above = lmp > detection_tau[base]
            events = lb.get("events", [])
            non_event_mask = np.ones(T, dtype=bool)
            for e in events:
                non_event_mask[max(0, int(e["start"]) - 8):min(T, int(e["end"]) + 8)] = False
            # Count contiguous runs of high first-stage points.
            idx = np.flatnonzero(above)
            runs = []
            if idx.size:
                start = prev = int(idx[0])
                for i in idx[1:]:
                    i = int(i)
                    if i > prev + 1:
                        runs.append((start, prev + 1))
                        start = i
                    prev = i
                runs.append((start, prev + 1))
            strong_events = [e for e in events if e["cls"] == "strong"]
            false_runs = sum(
                not any(e["start"] < b and e["end"] > a for e in strong_events)
                for a, b in runs
            )
            no_tilde_rows.append(dict(
                base=base, cond=cond, kind=cond.split("|", 1)[0],
                tau_lmp_99_9=detection_tau[base], high_points=int(above.sum()),
                high_point_rate=float(above.mean()),
                high_runs=len(runs), false_runs=int(false_runs),
                false_point_rate=float(above.mean()) if not strong_events else
                float((above & non_event_mask).sum() / max(non_event_mask.sum(), 1)),
                score_unchanged=True, repair_applied=False,
            ))
    pd.DataFrame(no_tilde_rows).to_csv(OUT / "no_counterfactual_detection.csv", index=False)
    pd.DataFrame(detect_rows).to_csv(OUT / "or_det_mask_diagnostics.csv", index=False)
    pd.DataFrame(raw_parity).to_csv(OUT / "raw_input_parity.csv", index=False)
    pd.DataFrame(score_hash_rows).to_csv(OUT / "score_hashes.csv", index=False)
    np_df = pd.DataFrame(numeric_parity)
    np_df.to_csv(OUT / "numeric_score_parity.csv", index=False)
    max_numeric_parity = float(np_df.abs_diff.max()) if len(np_df) else float("nan")
    raw_exact_matches = sum(bool(r["exact_match"]) for r in raw_parity)
    assert len(raw_parity) == 108
    assert len(np_df) > 0 and max_numeric_parity <= 5e-5, max_numeric_parity

    # Score-metric parity for every locally reconstructible baseline available
    # in both the #103 score cache and the #97 published evaluator.
    parity_methods = []
    local_score_keys = {
        "BASE_LMP": "BASE_LMP__ORIG",
        "BASE_P": "BASE_P__ORIG",
        "M0_LMP": "M0_LMP",
        "TILE_P": "TILE_P",
        "JOINT_P": "JOINT_P",
        "ZFUSE": "ZFUSE",
        "NUM_knn1_m4": "NUM_knn1_m4",
        "NUM_diff1": "NUM_diff1",
    }
    for base in BASES:
      for cond in sorted(c for b, c in labels if b == base):
        lb = labels[(base, cond)]
        for method, score_key in local_score_keys.items():
            old = numeric_eval[
                (numeric_eval.base == base)
                & (numeric_eval.cond == cond)
                & (numeric_eval.arm == method)
            ]
            assert len(old) == 1, (base, cond, method, len(old))
            old = old.iloc[0]
            local_scores = score[(base, cond, score_key)]
            local_metrics = metric_values(local_scores, lb, float(old["tau@0.01"]), 1.0)
            for ours, col in (
                ("weak_local_ap", "ap_weak_local"),
                ("strong_local_ap", "ap_strong_local"),
                ("weak_recall_1pct", "recall_weak@0.01"),
                ("strong_coverage_1pct", "cover_strong@0.01"),
                ("vus_pr", "vus_pr_all"),
                ("far_point_1pct", "far_point@0.01"),
            ):
                if ours in local_metrics and pd.notna(old[col]):
                    parity_methods.append(dict(
                        base=base, cond=cond, method=method, metric=ours,
                        recomputed=float(local_metrics[ours]), archived=float(old[col]),
                        abs_diff=abs(float(local_metrics[ours]) - float(old[col])),
                    ))
    parity_method_df = pd.DataFrame(parity_methods)
    parity_method_df.to_csv(OUT / "baseline_metric_parity.csv", index=False)
    max_method_parity = float(parity_method_df.abs_diff.max()) if len(parity_method_df) else float("nan")
    assert max_method_parity <= 5e-5, max_method_parity

    # Hash only directly used inputs and this script. Input caches remain in
    # their original locations; no bulky token/score arrays are copied here.
    hashed = [
        Path(__file__),
        I102 / "PROTOCOL_I1.md",
        I102 / "results/i1/render_parity.json",
        I102 / "results/i1/ledger.jsonl",
        I96 / "results/dev/eval_all.csv.gz",
        I94_CODE / "i94_eval.py",
        I94_CODE / "p2x_numeric.py",
        ROOT / "research/core_synthesis_2026_12_02/agents/H1_replay/results/full_replay/verified_raw_inputs.csv",
    ]
    hashed += sorted((OUT / "input_meta").glob("*.json"))
    hashed += [phase_dir / f"{b}.npz" for b in BASES]
    hashed += [i1_dir / f"{b}.npz" for b in BASES]
    input_hashes = [
        dict(path=str(p), sha256=sha_file(p), bytes=p.stat().st_size)
        for p in hashed if p.exists()
    ]
    pd.DataFrame(input_hashes).to_csv(OUT / "input_hashes.csv", index=False)
    manifest = dict(
        no_new_encode=True,
        no_training=True,
        confirm_accessed=False,
        exploration_only=True,
        procedural_deviation=(
            "During upstream fixture review, the declaration that a split seed was reserved was seen. "
            "No CONFIRM data, tokens, or labels were read, generated, or unsealed; no CONFIRM result "
            "was accessed. This disclosure is retained as a process deviation."
        ),
        base_sampling_unit=True,
        n_bases=len(BASES),
        bases=BASES,
        n_i1_conditions=len(raw_parity),
        methods=list(CONTROL_METHODS) + targets,
        oracle_margins=list(MARGINS),
        or_det_rule="BASE_LMP LOBO 99.9th percentile, strict >; all above-threshold points dilated +/-8; if no point triggers, leave the score unchanged; no score repair without c-tilde",
        primary_reference="c",
        bootstrap_draws=BOOT,
        bootstrap_seed=BOOT_SEED,
        bootstrap_resampling="10,000 common bootstrap index draws over base-level means; same resamples shared across metrics/contrasts",
        raw_parity_n=len(raw_parity),
        numeric_metric_parity_max_abs=max_numeric_parity,
        baseline_metric_parity_max_abs=max_method_parity,
        linear_repair="label-known strong interval, replace raw samples by straight-line interpolation between adjacent exterior points; recompute NUM via p2x_numeric; keep existing normal LOBO threshold",
        raw_hash_exact_matches=raw_exact_matches,
        raw_hash_environment_note="Local macOS NumPy 2.5.3 differs from archived H1 Linux NumPy 1.26.4; local deterministic fixture hashes are recorded without asserting cross-version byte identity. Existing H1 raw hashes were verified in the matching Linux environment.",
        numpy_version=np.__version__,
        score_hashes_file="score_hashes.csv",
        score_hash_rows=len(score_hash_rows),
        output_score_hashes_sha256=sha_file(OUT / "score_hashes.csv"),
        input_hashes=input_hashes,
    )
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "bases": len(BASES),
        "i1_cases": len(raw_parity),
        "metric_rows": len(flat_rows),
        "baseline_metric_parity_max_abs": max_method_parity,
        "numeric_metric_parity_max_abs": max_numeric_parity,
        "headroom_rows": len(pdeltas),
        "detection_gap_rows": len(gap_rows),
    }, indent=2))


if __name__ == "__main__":
    main()
