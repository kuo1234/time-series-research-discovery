#!/usr/bin/env python3
"""CPU-only LOBO probes for separating borrowed context from local evidence.

The script reads only exposed DEV token caches and DEV label metadata copied from
H3's input_meta. It performs no rendering, fixture generation, ViT forward, or
GPU work. All fitted predictors are small ridge/logistic models.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

SEED = 20261203
PROJ_D = 32
RIDGE_FRAC = 0.01
BOOTSTRAPS = 10000
BASE_ORDER = [
    "AR2_202612010001", "SEAS_202612010001", "RWS_202612010001",
    "AR2_202612010002", "SEAS_202612010002", "RWS_202612010002",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_array_update(h, x: np.ndarray) -> None:
    h.update(str(x.shape).encode())
    h.update(str(x.dtype).encode())
    h.update(np.ascontiguousarray(x).view(np.uint8))


def mean_ci(values: np.ndarray, seed: int) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(BOOTSTRAPS, len(values)), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(values.mean()), float(lo), float(hi)


def npz_array(path: Path, key: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        return np.asarray(z[key], dtype=np.float32)


def unit_projection(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(896, PROJ_D)).astype(np.float32)
    # Orthonormal columns permit the predicted low-rank displacement to be
    # lifted back into the original 896-D token space without rescaling.
    q, _ = np.linalg.qr(p.astype(np.float64), mode="reduced")
    return q.astype(np.float32)


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = np.einsum("...d,...d->...", a, b, optimize=True)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return num / np.maximum(den, 1e-8)


def aligned_tile(tile: np.ndarray) -> np.ndarray:
    # i96_core.tile_centres(): fine column c covers [4c, 4c+4).
    # Coarse global column j is centered at 16j+7.5; average the two
    # closest fine columns (4j+1 and 4j+2) to create a local-view proxy.
    pieces = [tile[:, :, 4 * j + 1:4 * j + 3, :].mean(axis=2)
              for j in range(15)]
    return np.stack(pieces, axis=2)


def view_disagreement(global_tokens: np.ndarray) -> np.ndarray:
    """Cosine distance to other-view tokens at the nearest same-time patch.

    Output shape is [view,row,column]. Only same-row matches within 8 time
    points are included; this is a descriptive cross-view context-stability
    proxy, not a label-free anomaly score.
    """
    starts = np.arange(21) * 60
    centres = starts[:, None] + 7.5 + np.arange(15)[None, :] * 16.0
    result = np.zeros((21, 15, 15), dtype=np.float32)
    for k in range(21):
        for j in range(15):
            t = centres[k, j]
            matches = []
            for k2 in range(21):
                if k2 == k:
                    continue
                j2 = int(np.argmin(np.abs(centres[k2] - t)))
                if abs(centres[k2, j2] - t) <= 8.0:
                    matches.append(global_tokens[k2, :, j2, :])
            if not matches:
                continue
            other = np.mean(matches, axis=0)
            result[k, :, j] = 1.0 - cosine_rows(global_tokens[k, :, j, :], other)
    return result


def event_masks(events: list[dict]) -> dict[str, np.ndarray]:
    starts = np.arange(21) * 60
    centres = starts[:, None] + 7.5 + np.arange(15)[None, :] * 16.0
    t = centres.reshape(-1)
    strong = [e for e in events if e["cls"] == "strong"]
    weak = [e for e in events if e["cls"] == "weak"]
    any_events = events

    def inside(evlist):
        m = np.zeros(t.shape, dtype=bool)
        for e in evlist:
            m |= (t >= int(e["start"])) & (t < int(e["end"]))
        return m

    strong_inside = inside(strong)
    weak_inside = inside(weak)
    any_inside = inside(any_events)
    dist = np.full(t.shape, np.inf, dtype=np.float64)
    same_view = np.zeros(t.shape, dtype=bool)
    for e in strong:
        a, b = int(e["start"]), int(e["end"])
        dist = np.minimum(dist, np.where(t < a, a - t, np.where(t >= b, t - b, 0)))
        view_idx = np.repeat(np.arange(21), 15)
        vstart = view_idx * 60
        same_view |= (vstart < b) & (vstart + 240 > a)
    halo = (~any_inside) & (~weak_inside) & (dist >= 8) & (dist <= 60) & same_view
    long_inner = np.zeros(t.shape, dtype=bool)
    for e in strong:
        if "SHIFT128" in e.get("id", "") or (int(e["end"]) - int(e["start"]) >= 100):
            a, b = int(e["start"]), int(e["end"])
            long_inner |= (t >= a + 32) & (t < b - 32)
    return {
        "all": np.ones(t.shape, dtype=bool).reshape(21, 15),
        "halo_8_60": halo.reshape(21, 15),
        "long_shift_inner64": long_inner.reshape(21, 15),
        "strong_local": strong_inside.reshape(21, 15),
        "weak_local": weak_inside.reshape(21, 15),
        "non_event": (~any_inside).reshape(21, 15),
    }


def token_mask(mask: np.ndarray) -> np.ndarray:
    return np.broadcast_to(mask[:, None, :], (21, 15, 15)).reshape(-1)


def fit_ridge(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm = x.mean(axis=0)
    xs = x.std(axis=0)
    xs[xs < 1e-6] = 1.0
    ym = y.mean(axis=0)
    z = (x - xm) / xs
    zty = z.T @ (y - ym)
    ztz = z.T @ z
    alpha = RIDGE_FRAC * max(len(z), 1)
    coef = np.linalg.solve(ztz + alpha * np.eye(ztz.shape[0]), zty)
    return xm, xs, ym, coef


def apply_ridge(model, x: np.ndarray) -> np.ndarray:
    xm, xs, ym, coef = model
    return ((x.astype(np.float64) - xm) / xs) @ coef + ym


def delta_metrics(y: np.ndarray, p: np.ndarray, x: np.ndarray) -> dict[str, float]:
    if not len(y):
        return {k: float("nan") for k in
                ["delta_r2", "delta_cosine", "pred_true_norm_ratio",
                 "target_delta_rel_token", "update_rel_token",
                 "output_cosine", "output_norm_ratio"]}
    y = y.astype(np.float64)
    p = p.astype(np.float64)
    x = x.astype(np.float64)
    y2 = np.mean(np.sum(y * y, axis=1))
    err2 = np.mean(np.sum((y - p) ** 2, axis=1))
    p2 = np.mean(np.sum(p * p, axis=1))
    x2 = np.mean(np.sum(x * x, axis=1))
    valid = (np.linalg.norm(y, axis=1) > 1e-5) & (np.linalg.norm(p, axis=1) > 1e-5)
    delta_defined = y2 >= 1e-8
    dc = float(np.mean(cosine_rows(y[valid], p[valid]))) if valid.any() and delta_defined else float("nan")
    out = x + p
    return {
        "delta_r2": float(1.0 - err2 / max(y2, 1e-12)) if delta_defined else float("nan"),
        "delta_cosine": dc,
        "pred_true_norm_ratio": float(np.sqrt(p2 / max(y2, 1e-12))) if delta_defined else float("nan"),
        "target_delta_rel_token": float(np.sqrt(y2 / max(x2, 1e-12))),
        "update_rel_token": float(np.sqrt(p2 / max(x2, 1e-12))),
        "output_cosine": float(np.mean(cosine_rows(x, out))),
        "output_norm_ratio": float(np.sqrt(np.mean(np.sum(out * out, axis=1)) / max(x2, 1e-12))),
    }


def self_test() -> None:
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(1200, 8))
    a = rng.normal(size=(8, 3))
    y = x @ a + 0.02 * rng.normal(size=(1200, 3))
    model = fit_ridge(x[:900], y[:900])
    pred = apply_ridge(model, x[900:])
    score = 1 - np.mean((pred - y[900:]) ** 2) / np.mean(y[900:] ** 2)
    if score < 0.90:
        raise RuntimeError(f"ridge self-test failed: R2={score}")


def run_token_score_eval(cases, metadata, model_by_fold, output_basis, p1_scores_root: Path,
                         phase2_scores_path: Path, out_dir: Path) -> list[Path]:
    """Score the same label-free low-rank correction on every condition.

    Uses the frozen P-only OEWK scorer on CPU; BASE_P/TILE_P/ZFUSE_P and
    phase-2 LMP/TILE/ZFUSE score vectors are read-only controls. No encode.
    """
    import sys
    import torch
    import pandas as pd

    code = Path.home() / "i96_r1" / "code_v5"
    sys.path.insert(0, str(code))
    sys.path.insert(0, str(code / "vendor_i94"))
    import i96_core as core
    import i94_eval as ev
    import eval_scores

    torch.set_num_threads(min(6, torch.get_num_threads()))
    torch.set_grad_enabled(False)
    starts = np.arange(21) * 60
    centres = core.coarse_centres()
    score_root = out_dir / "candidate_score_store"
    score_dir, meta_dir = score_root / "scores", score_root / "meta"
    score_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    arms = [
        "BASE_P", "TILE_P", "ZFUSE_P", "LMP", "TILE", "ZFUSE",
        "CORR_MEAN_P", "CORR_GLOBAL_P", "CORR_GLOBAL_TILE_P", "FUSE_CORR_TILE_P",
    ]
    with np.load(phase2_scores_path, allow_pickle=False) as z:
        phase2 = {k: np.asarray(z[k], dtype=np.float64) for k in z.files}

    parity = None
    for held in BASE_ORDER:
        mean_y, global_model, gt_model = model_by_fold[held]
        base_cases = [c for c in cases if c["base"] == held]
        with np.load(p1_scores_root / f"{held}.npz", allow_pickle=False) as p1s:
            save = {}
            for c in base_cases:
                cond = c["cond"]
                p1_base = np.asarray(p1s[f"BASE_P|{cond}"], dtype=np.float64)
                p1_tile = np.asarray(p1s[f"TILE_P|{cond}"], dtype=np.float64)
                p1_zfuse = np.asarray(p1s[f"ZFUSE_P|{cond}"], dtype=np.float64)
                save[f"BASE_P|{cond}"] = p1_base
                save[f"TILE_P|{cond}"] = p1_tile
                save[f"ZFUSE_P|{cond}"] = p1_zfuse
                for arm, key in (
                    ("LMP", f"LMP|{held}|{cond}"),
                    ("TILE", f"TILE|{held}|{cond}"),
                    ("ZFUSE", f"ZFUSE|{held}|{cond}"),
                ):
                    save[f"{arm}|{cond}"] = phase2[key]

                if parity is None and cond == "N0":
                    replay = core.score_grid(torch.from_numpy(c["graw"].copy()), centres, starts)
                    err = float(np.max(np.abs(replay - p1_base)))
                    parity = {"base": held, "condition": cond, "max_abs_BASE_P": err}
                    if err > 1e-5:
                        raise RuntimeError(f"BASE_P token scorer parity failed: {err}")

                features = np.concatenate([c["gp"], c["tp"]], axis=1)
                pred_by_arm = {
                    "CORR_MEAN_P": np.broadcast_to(mean_y, (len(c["gp"]), PROJ_D)),
                    "CORR_GLOBAL_P": apply_ridge(global_model, c["gp"]),
                    "CORR_GLOBAL_TILE_P": apply_ridge(gt_model, features),
                }
                for arm, pred in pred_by_arm.items():
                    full_delta = pred @ output_basis.T
                    corrected = (c["graw"].reshape(-1, 896) + full_delta.astype(np.float32)).reshape(
                        21, 15, 15, 896
                    )
                    score = core.score_grid(torch.from_numpy(corrected), centres, starts)
                    save[f"{arm}|{cond}"] = score.astype(np.float64)
                save[f"FUSE_CORR_TILE_P|{cond}"] = 0.5 * (
                    core.robust_z(save[f"CORR_GLOBAL_TILE_P|{cond}"]) + core.robust_z(p1_tile)
                )
        np.savez_compressed(score_dir / f"{held}.npz", **save)
        (meta_dir / f"{held}.json").write_text(json.dumps(metadata[held], separators=(",", ":")) + "\n")

    (out_dir / "token_score_parity.json").write_text(json.dumps(parity, indent=2) + "\n")
    scores_by_base = {}
    for base in BASE_ORDER:
        with np.load(score_dir / f"{base}.npz", allow_pickle=False) as z:
            scores_by_base[base] = {k: np.asarray(z[k]) for k in z.files}
    score_rows = []
    thresholds_by_base = {}
    threshold_rows = []
    for held in BASE_ORDER:
        other = [b for b in BASE_ORDER if b != held]
        thresholds = {}
        for arm in arms:
            cal = [scores_by_base[b][f"{arm}|{cond}"] for b in other for cond in ("N0", "N1")]
            thresholds[arm] = {}
            for f in eval_scores.FARS:
                result = ev.calibrate_threshold(cal, f)
                thresholds[arm][f] = result["tau"]
                threshold_rows.append({
                    "heldout_base": held, "arm": arm, "far": f,
                    "tau": result["tau"], "realised_far": result["realised_far"],
                    "n_points": result["n_points"], "calibration_bases": "|".join(other),
                    "calibration_conditions": "N0|N1",
                })
        thresholds_by_base[held] = thresholds
        score_rows.extend(eval_scores._job((score_root, held, thresholds, set(arms))))

    # Add a prespecified center-64 SHIFT128 coverage diagnostic at the same
    # legal per-arm, other-five-base 1% threshold.
    for row in score_rows:
        labels = metadata[row["base"]][row["cond"]]["labels"]
        strong_name = metadata[row["base"]][row["cond"]]["meta"].get("strong") or ""
        is_shift128 = "SHIFT128" in strong_name
        spans = [e for e in labels["events"] if is_shift128 and e["cls"] == "strong"]
        shift_values = []
        if spans:
            score = scores_by_base[row["base"]][f'{row["arm"]}|{row["cond"]}']
            tau = thresholds_by_base[row["base"]][row["arm"]][0.01]
            t = np.arange(1440)
            for e in spans:
                a, b = int(e["start"]), int(e["end"])
                mask = (t >= a + 32) & (t < b - 32)
                if mask.any():
                    shift_values.append(float(np.mean(score[mask] > tau)))
        row["shift_inner64@0.01"] = float(np.mean(shift_values)) if shift_values else float("nan")
    conditions_path = out_dir / "token_score_conditions.csv"
    pd.DataFrame(score_rows).to_csv(conditions_path, index=False)

    # Score-scale diagnostics: N0-IQR compared with each arm's own stored scores.
    scale_rows = []
    for base in BASE_ORDER:
        for arm in arms:
            s = scores_by_base[base][f"{arm}|N0"]
            scale_rows.append({"base": base, "arm": arm,
                               "n0_iqr": float(np.quantile(s, .75) - np.quantile(s, .25)),
                               "n0_std": float(np.std(s)),
                               "n0_tau_1pct": float(thresholds_by_base[base][arm][0.01])})
    scales = pd.DataFrame(scale_rows)
    base_iqr = scales[scales.arm == "BASE_P"].set_index("base").n0_iqr
    scales["n0_iqr_ratio_vs_BASE_P"] = [r.n0_iqr / max(base_iqr[r.base], 1e-12)
                                        for r in scales.itertuples()]
    scales.to_csv(out_dir / "token_score_scale.csv", index=False)

    # Keep all primary metrics; conditions are averaged within base, then bases
    # are the only bootstrap units. WS position strata remain explicit.
    metric_columns = [
        "ap_all", "vus_pr_all", "ap_weak_local", "ap_strong_local",
        "recall_weak@0.01", "recall_all@0.01", "joint_recall@0.01",
        "cover_strong@0.01", "shift_inner64@0.01", "far_point@0.01",
        "fa_ep_per_1k@0.01",
    ]
    group_specs = [
        ("WS", lambda r: r["kind_c"] == "WS", None),
        ("WS_SAME", lambda r: r["kind_c"] == "WS" and r["pos"] == "SAME", "SAME"),
        ("WS_NEAR", lambda r: r["kind_c"] == "WS" and r["pos"] == "NEAR", "NEAR"),
        ("WS_FAR", lambda r: r["kind_c"] == "WS" and r["pos"] == "FAR", "FAR"),
        ("S", lambda r: r["kind_c"] == "S", None),
        ("W", lambda r: r["kind_c"] == "W", None),
        ("N0", lambda r: r["cond"] == "N0", None),
        ("N1", lambda r: r["cond"] == "N1", None),
        ("BEN_LVL", lambda r: r["cond"] == "BEN_LVL", None),
        ("BEN_AMP", lambda r: r["cond"] == "BEN_AMP", None),
    ]
    summary_rows = []
    paired_rows = []
    rng_seed = SEED + 2200

    def bootstrap_delta(vals, seed):
        vals = np.asarray(vals, dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if not len(vals):
            return float("nan"), float("nan"), float("nan"), 0, 0
        rng = np.random.default_rng(seed)
        draws = rng.choice(vals, size=(BOOTSTRAPS, len(vals)), replace=True).mean(axis=1)
        lo, hi = np.quantile(draws, [.025, .975])
        return float(vals.mean()), float(lo), float(hi), int(np.sum(vals > 0)), int(np.sum(vals < 0))

    for group, predicate, pos in group_specs:
        selected = [r for r in score_rows if predicate(r)]
        for metric in metric_columns:
            if metric not in selected[0] if selected else True:
                continue
            by_base_arm = defaultdict(list)
            for r in selected:
                v = r.get(metric)
                if v is not None and np.isfinite(float(v)):
                    by_base_arm[(r["base"], r["arm"])].append(float(v))
            means = {key: float(np.mean(vals)) for key, vals in by_base_arm.items()}
            for arm in arms:
                vals = [means[(b, arm)] for b in BASE_ORDER if (b, arm) in means]
                if vals:
                    m, lo, hi = mean_ci(np.asarray(vals), rng_seed + len(summary_rows))
                    summary_rows.append({"group": group, "pos": pos or "ALL", "metric": metric,
                                         "arm": arm, "mean_base_equal": m, "ci95_low": lo,
                                         "ci95_high": hi, "n_bases": len(vals)})
            controls = ["BASE_P", "TILE_P", "ZFUSE_P", "LMP", "ZFUSE", "FUSE_CORR_TILE_P"]
            for arm in ("CORR_MEAN_P", "CORR_GLOBAL_P", "CORR_GLOBAL_TILE_P", "FUSE_CORR_TILE_P"):
                if arm not in arms:
                    continue
                for ctrl in controls:
                    deltas = [means[(b, arm)] - means[(b, ctrl)] for b in BASE_ORDER
                              if (b, arm) in means and (b, ctrl) in means]
                    if len(deltas) == len(BASE_ORDER):
                        m, lo, hi, npos, nneg = bootstrap_delta(deltas, rng_seed + len(paired_rows))
                        paired_rows.append({"group": group, "pos": pos or "ALL", "metric": metric,
                                            "candidate": arm, "control": ctrl, "mean_delta": m,
                                            "ci95_low": lo, "ci95_high": hi, "n_pos": npos,
                                            "n_neg": nneg, "n_bases": len(deltas)})

    summary_path = out_dir / "token_score_summary.csv"
    paired_path = out_dir / "token_score_paired_deltas.csv"
    thresholds_path = out_dir / "token_score_thresholds.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    pd.DataFrame(paired_rows).to_csv(paired_path, index=False)
    pd.DataFrame(threshold_rows).to_csv(thresholds_path, index=False)
    return [conditions_path, out_dir / "token_score_scale.csv", summary_path, paired_path,
            thresholds_path, out_dir / "token_score_parity.json"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p1-root", type=Path)
    ap.add_argument("--i1-token-root", type=Path)
    ap.add_argument("--meta-dir", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--p1-scores-root", type=Path)
    ap.add_argument("--phase2-scores", type=Path)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        print("self-test PASS")
        return
    if any(x is None for x in [args.p1_root, args.i1_token_root, args.meta_dir, args.out_dir,
                               args.p1_scores_root, args.phase2_scores]):
        ap.error("all cache/output paths are required unless --self-test is set")

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = args.p1_root / "plan.json"
    plan_raw = plan_path.read_bytes()
    plan = json.loads(plan_raw)
    entries = {(c["base"], c["cond"]): c for c in plan["cases"]}
    metadata = {}
    meta_paths = sorted(args.meta_dir.glob("*.json"))
    for path in meta_paths:
        obj = json.loads(path.read_text())
        # H3 stores one JSON per exposed DEV base; no split other than DEV is read.
        base = next(iter(obj.values()))["meta"]["base"]
        metadata[base] = obj
    if set(metadata) != set(BASE_ORDER):
        raise RuntimeError(f"expected exactly six DEV metadata bases, got {sorted(metadata)}")

    rg = unit_projection(SEED)
    rt = unit_projection(SEED + 1)
    cases = []
    input_hash = hashlib.sha256()
    input_hash.update(plan_raw)
    for mp in meta_paths:
        input_hash.update(mp.name.encode())
        input_hash.update(mp.read_bytes())

    i1_files = sorted(args.i1_token_root.glob("*.npz"))
    paired_paths = {}
    for path in i1_files:
        stem = path.stem
        if "__" not in stem:
            continue
        base, encoded_cond = stem.split("__", 1)
        cond = encoded_cond.replace("~", "|")
        paired_paths[(base, cond)] = path
    if len(paired_paths) != 108:
        raise RuntimeError(f"expected 108 I1 c-tilde files, got {len(paired_paths)}")

    for (base, cond), ent in sorted(entries.items(), key=lambda kv: kv[1]["index"]):
        if base not in BASE_ORDER:
            continue
        idx = int(ent["index"])
        p1_path = args.p1_root / "tokens" / f"{idx:03d}.npz"
        # Hash loaded arrays, not compressed containers; this is stable across zip metadata.
        with np.load(p1_path, allow_pickle=False) as z:
            g = np.asarray(z["global"], dtype=np.float32)
            tile = np.asarray(z["tile"], dtype=np.float32)
        if g.shape != (21, 15, 15, 896) or tile.shape != (21, 15, 60, 896):
            raise RuntimeError(f"unexpected P1 shapes for {base} {cond}: {g.shape} {tile.shape}")
        tile_g = aligned_tile(tile)
        input_hash.update(f"P1|{base}|{cond}".encode())
        sha256_array_update(input_hash, g)
        sha256_array_update(input_hash, tile)

        pair_path = paired_paths.get((base, cond))
        ydelta = None
        if pair_path:
            with np.load(pair_path, allow_pickle=False) as z:
                ct = np.asarray(z["global_"], dtype=np.float32)
            if ct.shape != g.shape:
                raise RuntimeError(f"c/c-tilde shape mismatch {base} {cond}")
            input_hash.update(f"I1|{base}|{cond}".encode())
            sha256_array_update(input_hash, ct)
            ydelta = ct - g

        # Feature arrays have one sample per final patch token.
        gp = (g @ rg).reshape(-1, PROJ_D)
        tp = (tile_g @ rt).reshape(-1, PROJ_D)
        disagree = view_disagreement(g).reshape(-1, 1)
        gt_cos = cosine_rows(g, tile_g).reshape(-1, 1)
        evs = metadata[base].get(cond, {}).get("labels", {}).get("events", [])
        masks = event_masks(evs)
        gproj_delta = (ydelta @ rg).reshape(-1, PROJ_D) if ydelta is not None else None
        cases.append({
            "base": base, "cond": cond, "index": idx, "paired": pair_path is not None,
            "kind": cond.split("|", 1)[0], "strong": metadata[base].get(cond, {}).get("meta", {}).get("strong", ""),
            "events": evs, "graw": g, "gp": gp, "tp": tp, "disagree": disagree, "gt_cos": gt_cos,
            "yd": gproj_delta, "masks": masks,
        })

    if len(cases) != 144 or sum(c["paired"] for c in cases) != 108:
        raise RuntimeError(f"unexpected case counts: cases={len(cases)} paired={sum(c['paired'] for c in cases)}")

    # ---- LOBO c-tilde prediction. The same mapping is applied to all 144
    # conditions (including those without c-tilde); only S/WS provide training
    # targets. There is no runtime condition/cache router.
    prediction_rows = []
    route_rows = []
    methods = ["zero", "train_mean", "global_ridge", "global_tile_ridge"]
    model_by_fold = {}
    for held in BASE_ORDER:
        train = [c for c in cases if c["paired"] and c["base"] != held]
        test = [c for c in cases if c["base"] == held]
        Xg = np.concatenate([c["gp"] for c in train])
        Xt = np.concatenate([c["tp"] for c in train])
        Y = np.concatenate([c["yd"] for c in train])
        global_model = fit_ridge(Xg, Y)
        gt_model = fit_ridge(np.concatenate([Xg, Xt], axis=1), Y)
        mean_y = Y.mean(axis=0)
        model_by_fold[held] = (mean_y, global_model, gt_model)

        for c in test:
            n = len(c["gp"])
            region_masks = c["masks"]
            if c["paired"]:
                for method in methods:
                    if method == "zero":
                        pred = np.zeros((n, PROJ_D), dtype=np.float32)
                    elif method == "train_mean":
                        pred = np.broadcast_to(mean_y, (n, PROJ_D))
                    elif method == "global_ridge":
                        pred = apply_ridge(global_model, c["gp"])
                    else:
                        pred = apply_ridge(gt_model, np.concatenate([c["gp"], c["tp"]], axis=1))
                    for region, mask in region_masks.items():
                        m = token_mask(mask)
                        if not m.any():
                            continue
                        row = {"heldout_base": held, "base": c["base"], "condition": c["cond"],
                               "family": c["kind"], "strong_type": c["strong"] or "none",
                               "method": method, "region": region, "n_tokens": int(m.sum())}
                        row.update(delta_metrics(c["yd"][m], pred[m], c["gp"][m]))
                        prediction_rows.append(row)

            # Unified routing diagnostics: apply the learned global+tile correction
            # to every condition. No c-tilde availability branch is used.
            pred = apply_ridge(gt_model, np.concatenate([c["gp"], c["tp"]], axis=1))
            stats = delta_metrics(
                np.zeros_like(pred), pred, c["gp"]
            )
            route_rows.append({
                "heldout_base": held, "condition": c["cond"], "family": c["kind"],
                "paired_training_target_available": int(c["paired"]),
                "update_rel_token": stats["update_rel_token"],
                "output_cosine": stats["output_cosine"],
                "output_norm_ratio": stats["output_norm_ratio"],
            })

    # Aggregate condition-equal within base before base bootstrap.
    summary_rows = []
    metric_names = ["delta_r2", "delta_cosine", "pred_true_norm_ratio",
                    "target_delta_rel_token", "update_rel_token",
                    "output_cosine", "output_norm_ratio"]
    groups = [("all", lambda c: True), ("S", lambda c: c["kind"] == "S"),
              ("WS", lambda c: c["kind"] == "WS")]
    # event-label diagnostic strata; S/WS output remains exploratory.
    for method in methods:
        for group_name, predicate in groups:
            selected = [r for r in prediction_rows
                        if r["method"] == method and predicate({"kind": r["family"]})]
            for region in ["all", "halo_8_60", "long_shift_inner64", "strong_local", "weak_local", "non_event"]:
                rr = [r for r in selected if r["region"] == region]
                if not rr:
                    continue
                base_metrics = defaultdict(lambda: defaultdict(list))
                for r in rr:
                    for metric in metric_names:
                        if np.isfinite(r[metric]):
                            base_metrics[r["heldout_base"]][metric].append(r[metric])
                for metric in metric_names:
                    per_base = [np.mean(base_metrics[b][metric]) for b in BASE_ORDER
                                if base_metrics[b][metric]]
                    mean, lo, hi = mean_ci(np.asarray(per_base), SEED + len(summary_rows))
                    summary_rows.append({
                        "method": method, "group": group_name, "region": region, "metric": metric,
                        "mean_base_equal": mean, "ci95_low": lo, "ci95_high": hi,
                        "n_bases": len(per_base),
                    })

    # ---- Supervised, LOBO linear probe: can final/global, local tile, and
    # same-column cross-view stability distinguish halo from long-event interior?
    classifier_rows = []
    classifier_features = {
        "global": lambda c: c["gp"],
        "global_tile": lambda c: np.concatenate([c["gp"], c["tp"], c["gt_cos"]], axis=1),
        "global_tile_view": lambda c: np.concatenate(
            [c["gp"], c["tp"], c["gt_cos"], c["disagree"]], axis=1),
    }
    probe_cases = [c for c in cases if c["kind"] == "S" and "SHIFT128" in c["strong"]]
    for held in BASE_ORDER:
        train_cases = [c for c in probe_cases if c["base"] != held]
        test_cases = [c for c in probe_cases if c["base"] == held]
        ytr = []
        case_ids = []
        for ci, c in enumerate(train_cases):
            h = token_mask(c["masks"]["halo_8_60"])
            l = token_mask(c["masks"]["long_shift_inner64"])
            yy = np.full(len(h), -1, dtype=np.int8)
            yy[h] = 0
            yy[l] = 1
            use = yy >= 0
            ytr.append(yy[use])
            case_ids.append(np.full(int(use.sum()), ci, dtype=np.int32))
        ytr = np.concatenate(ytr)
        case_ids = np.concatenate(case_ids)
        for fname, getter in classifier_features.items():
            xtr = np.concatenate([getter(c)[(token_mask(c["masks"]["halo_8_60"]) |
                                                       token_mask(c["masks"]["long_shift_inner64"]))].astype(np.float32)
                                 for c in train_cases])
            # Equal total weight for each event-condition, then equal class weight.
            weights = np.zeros(len(ytr), dtype=np.float64)
            for ci in range(len(train_cases)):
                for cls in (0, 1):
                    m = (case_ids == ci) & (ytr == cls)
                    if m.any():
                        weights[m] = 1.0 / (len(train_cases) * 2 * int(m.sum()))
            scaler = StandardScaler()
            xtr_s = scaler.fit_transform(xtr)
            clf = LogisticRegression(C=0.1, solver="lbfgs", max_iter=250, random_state=SEED)
            clf.fit(xtr_s, ytr, sample_weight=weights)

            xtest = []
            ytest = []
            for c in test_cases:
                mask_h = token_mask(c["masks"]["halo_8_60"])
                mask_l = token_mask(c["masks"]["long_shift_inner64"])
                yy = np.full(len(mask_h), -1, dtype=np.int8)
                yy[mask_h] = 0
                yy[mask_l] = 1
                use = yy >= 0
                xtest.append(getter(c)[use].astype(np.float32))
                ytest.append(yy[use])
            xtest = np.concatenate(xtest)
            ytest = np.concatenate(ytest)
            score = clf.predict_proba(scaler.transform(xtest))[:, 1]
            classifier_rows.append({
                "heldout_base": held, "feature_set": fname, "auc": float(roc_auc_score(ytest, score)),
                "balanced_accuracy_0p5": float(balanced_accuracy_score(ytest, score >= 0.5)),
                "n_halo": int(np.sum(ytest == 0)), "n_long_inner": int(np.sum(ytest == 1)),
                "n_train_cases": len(train_cases), "n_test_cases": len(test_cases),
                "parameters": int(xtr.shape[1] + 1),
            })

    classifier_summary = []
    for fname in classifier_features:
        rr = [r for r in classifier_rows if r["feature_set"] == fname]
        auc = np.asarray([r["auc"] for r in rr])
        bal = np.asarray([r["balanced_accuracy_0p5"] for r in rr])
        am, al, ah = mean_ci(auc, SEED + 911 + len(classifier_summary))
        bm, bl, bh = mean_ci(bal, SEED + 1211 + len(classifier_summary))
        # Paired base-level delta against global-only probe (kept separate from
        # the absolute exploratory AUC and never treated as independent tokens).
        auc_by = {r["heldout_base"]: r["auc"] for r in rr}
        auc_global = {r["heldout_base"]: r["auc"] for r in classifier_rows
                      if r["feature_set"] == "global"}
        delta = np.asarray([auc_by[b] - auc_global[b] for b in BASE_ORDER])
        dm, dl, dh = mean_ci(delta, SEED + 1511 + len(classifier_summary))
        classifier_summary.append({
            "feature_set": fname, "auc_mean_base": am, "auc_ci95_low": al, "auc_ci95_high": ah,
            "auc_positive_bases_vs_0p5": int(np.sum(auc > 0.5)),
            "auc_delta_vs_global": dm, "auc_delta_ci95_low": dl, "auc_delta_ci95_high": dh,
            "balanced_accuracy_mean": bm, "balanced_accuracy_ci95_low": bl,
            "balanced_accuracy_ci95_high": bh, "n_bases": len(rr),
        })

    score_input_paths = [args.p1_scores_root / f"{base}.npz" for base in BASE_ORDER]
    score_input_paths.append(args.phase2_scores)
    score_input_hashes = {str(p): sha256_file(p) for p in score_input_paths}
    for path, digest in sorted(score_input_hashes.items()):
        input_hash.update(path.encode())
        input_hash.update(digest.encode())

    score_outputs = run_token_score_eval(
        cases, metadata, model_by_fold, rg, args.p1_scores_root, args.phase2_scores, args.out_dir
    )

    def write_csv(name, rows):
        path = args.out_dir / name
        if not rows:
            path.write_text("")
            return path
        keys = list(rows[0])
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        return path

    output_paths = [
        write_csv("ctilde_prediction_lobo.csv", prediction_rows),
        write_csv("ctilde_prediction_summary.csv", summary_rows),
        write_csv("unified_routing_displacement.csv", route_rows),
        write_csv("halo_long_probe_lobo.csv", classifier_rows),
        write_csv("halo_long_probe_summary.csv", classifier_summary),
    ] + score_outputs
    source_hash = input_hash.hexdigest()
    output_hashes = {p.name: sha256_file(p) for p in output_paths}
    manifest = {
        "agent": "S2F_repr",
        "data_scope": "exposed DEV only: 6 bases, 144 P1 token cases; 108 I1 c-tilde pairs",
        "actions": {"new_viT_forward": 0, "new_encode": 0, "gpu_seconds": 0.0,
                    "gpu_training_seconds": 0.0, "cpu_training": "ridge + logistic, LOBO by base",
                    "cpu_token_score_scorer": "P-only OEWK; frozen-token inputs; CPU torch"},
        "score_replay": {
            "candidate": "LOBO ridge prediction of projected (c_tilde - c) token delta, lifted through the same orthonormal 32-D basis",
            "evaluation": "frozen P-only OEWK score_grid; same transform on all 144 conditions; no condition router",
            "threshold": "each arm separately calibrated at 1% and 2% on other-five-base pooled N0/N1 points",
            "controls": ["BASE_P", "TILE_P", "ZFUSE_P", "LMP", "TILE", "ZFUSE"],
            "candidates": ["CORR_MEAN_P", "CORR_GLOBAL_P", "CORR_GLOBAL_TILE_P", "FUSE_CORR_TILE_P"],
        },
        "seed": SEED,
        "projection_dim_each_view": PROJ_D,
        "ridge_alpha": "0.01 * number of training token samples after input standardization",
        "logistic": {"C": 0.1, "solver": "lbfgs", "max_iter": 250},
        "input_sha256": source_hash,
        "plan_sha256": hashlib.sha256(plan_raw).hexdigest(),
        "metadata_sha256": {p.name: sha256_file(p) for p in meta_paths},
        "score_input_sha256": score_input_hashes,
        "analysis_script_sha256": sha256_file(Path(__file__)),
        "output_sha256": output_hashes,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "elapsed_cpu_wall_seconds": time.time() - t0,
        "self_test": "PASS",
        "runtime_contract": "same learned global+tile transform evaluated on all N0/N1/BEN/W/S/WS; no c-tilde presence router",
        "limitations": [
            "c-tilde supervision is present only on S/WS and itself removes strong-event content.",
            "inference uses only held-out tokens, but training targets are counterfactual c-tilde deltas that may remove desired strong-event evidence; generalization is unverified.",
            "6-base LOBO is exposed DEV exploration; no independent confirmation.",
        ],
    }
    manifest_path = args.out_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({
        "cases": len(cases), "paired": sum(c["paired"] for c in cases),
        "output_sha256": output_hashes, "input_sha256": source_hash,
        "elapsed_cpu_wall_seconds": manifest["elapsed_cpu_wall_seconds"],
        "gpu_seconds": 0.0,
    }, indent=2))


if __name__ == "__main__":
    main()
