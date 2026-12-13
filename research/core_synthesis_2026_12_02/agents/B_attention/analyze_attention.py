#!/usr/bin/env python3
"""CPU-only analysis of the frozen I1 and P1 token caches.

The script is intended to run on kuo's DGX through the approved venv. It reads
the archived caches but writes only below ~/core2612/B_attention.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HOME = Path.home()
OUT = HOME / "core2612" / "B_attention"
P1 = HOME / "i96_r1" / "p1" / "run"
P1_FINAL = HOME / "i96_r1" / "p1" / "scoring_final"
META_DIR = P1_FINAL / "meta"
I1 = HOME / "i102" / "out" / "i1"
I102_PHASE2 = HOME / "i102" / "out" / "phase2"
CODE = HOME / "i96_r1" / "code_v5"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "vendor_i94"))

import i96_core as core  # noqa: E402
import i94_eval as ev  # noqa: E402
import eval_scores  # noqa: E402

torch.set_num_threads(min(6, torch.get_num_threads()))
torch.set_grad_enabled(False)
T, D, NVIEW, NPOS = 1440, 896, 21, 225
STARTS = np.arange(NVIEW) * 60
CENTRES = core.coarse_centres()
KNN_SETS = core.disjoint_sets(STARTS)


def read_json(path: Path):
    return json.loads(path.read_text())


def load_archive(path: Path, key: str):
    with np.load(path, allow_pickle=False) as z:
        return z[key].astype(np.float32, copy=False)


def p1_entries():
    manifest = read_json(P1 / "cache_manifest.json")
    return manifest, {(e["base"], e["cond"]): e for e in manifest["entries"]}


def load_global(entry):
    return load_archive(P1 / entry["cache_path"], "global")


def fit_pca(train_bases, entries, mode="patch"):
    """PCA basis from normal P1 tokens only; train_bases excludes held-out base."""
    rows = []
    for base in train_bases:
        entry = entries[(base, "N0")]
        x = load_global(entry).reshape(NVIEW, NPOS, D)
        rows.append(x.reshape(-1, D) if mode == "patch" else x.mean(axis=1))
    x = np.concatenate(rows, axis=0).astype(np.float32, copy=False)
    mean = x.mean(axis=0, keepdims=True)
    xc = x - mean
    cov = (xc.T @ xc) / max(1, len(xc) - 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    return vecs[:, order[:32]].astype(np.float32), vals[order].astype(np.float64), len(x)


def metadata(base):
    return read_json(META_DIR / f"{base}.json")


def get_event_spans(meta, cls):
    return [(e["start"], e["end"]) for e in meta["labels"]["events"] if e["cls"] == cls]


def region_grid(labels, view):
    """Return row/column masks using patch-column centres and event spans."""
    strong = get_event_spans({"labels": labels}, "strong")
    weak = get_event_spans({"labels": labels}, "weak")
    if not strong:
        return None
    a, b = strong[0]
    s = int(STARTS[view])
    centres = s + CENTRES
    dist = np.maximum(np.maximum(a - centres, centres - (b - 1)), 0)
    lo = s + np.arange(15) * 16
    hi = lo + 16
    event_support = ((lo[None, :] < b) & (hi[None, :] > a)).reshape(15)
    weak_excl = np.zeros(15, dtype=bool)
    for wa, wb in weak:
        weak_excl |= (lo < wb + 8) & (hi > wa - 8)
    cols = {
        "event_support": event_support,
        "d0_8": (dist <= 8) & ~event_support,
        "H1": (dist > 8) & (dist <= 60),
        "H2": (dist > 60) & (dist <= 120),
        "H3": (dist > 120) & (dist <= 240),
        "FAR": dist > 240,
    }
    return {k: np.broadcast_to((v & ~weak_excl)[None, :], (15, 15)).reshape(-1)
            for k, v in cols.items()}


def cosine_rows(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def pair_oewk(q0_np, q1_np):
    """P-scale scores for q0/q1 against the same q0 memory, plus nearest-pair switches."""
    q0 = F.normalize(torch.from_numpy(q0_np.reshape(NVIEW, NPOS, D)), dim=-1)
    q1 = F.normalize(torch.from_numpy(q1_np.reshape(NVIEW, NPOS, D)), dim=-1)
    out0, out1, switches = [], [], []
    for i, allowed in enumerate(KNN_SETS):
        refs = torch.stack([q0[j] for j in allowed], dim=0).reshape(-1, D)
        query = torch.stack([q0[i], q1[i]], dim=0)
        sim = (query @ refs.T).reshape(2, NPOS, len(allowed), NPOS)
        best_patch_sim, best_patch_idx = sim.max(dim=-1)
        # OEWK: min over patches within each reference view, then k=3 over views.
        dist_by_view = 0.5 * (1.0 - best_patch_sim)
        out0.append(torch.kthvalue(dist_by_view[0], min(3, len(allowed)), dim=1).values)
        out1.append(torch.kthvalue(dist_by_view[1], min(3, len(allowed)), dim=1).values)
        best_view_idx = best_patch_sim.argmax(dim=-1)
        best_patch = best_patch_idx.gather(-1, best_view_idx.unsqueeze(-1)).squeeze(-1)
        switches.append((best_view_idx[0] != best_view_idx[1]) | (best_patch[0] != best_patch[1]))
    return (torch.stack(out0).numpy(), torch.stack(out1).numpy(),
            torch.stack(switches).numpy())


def geometry_analysis(entries, bases, pca_patch, out):
    geom, views, normal_norms = [], [], []
    context_by_base = {b: [] for b in bases}
    # Fixed renderer pairs: event token cache c vs P1's corresponding c~.
    cases = [(b, c) for (b, c) in entries if c.split("|")[0] in ("S", "WS")]
    for ci, (base, cond) in enumerate(sorted(cases)):
        entry = entries[(base, cond)]
        p1 = load_global(entry)
        tiled_name = f"{base}__{cond.replace('|', '~')}.npz"
        tilde = load_archive(I1 / "tokens" / tiled_name, "global_")
        labels = metadata(base)[cond]["labels"]
        pca = pca_patch[base]
        delta = p1 - tilde
        n0 = load_global(entries[(base, "N0")]).reshape(NVIEW, NPOS, D)
        n0_norm = np.linalg.norm(n0, axis=-1)
        n0_p99 = float(np.quantile(n0_norm, 0.99))
        q1_norm = np.linalg.norm(p1.reshape(NVIEW, NPOS, D), axis=-1)
        q0_norm = np.linalg.norm(tilde.reshape(NVIEW, NPOS, D), axis=-1)
        q1 = p1.reshape(NVIEW, NPOS, D)
        q0 = tilde.reshape(NVIEW, NPOS, D)
        q_cos = np.sum(cosine_rows(q1) * cosine_rows(q0), axis=-1).clip(-1, 1)
        angle = np.degrees(np.arccos(q_cos))
        dmat = delta.reshape(NVIEW, NPOS, D)
        dnorm = np.linalg.norm(dmat, axis=-1)
        dunit = dmat / np.maximum(dnorm[..., None], 1e-12)
        proj32 = (dmat @ pca[:, :32]) ** 2
        proj16 = (dmat @ pca[:, :16]) ** 2
        proj8 = (dmat @ pca[:, :8]) ** 2
        den = np.maximum(np.sum(dmat * dmat, axis=-1), 1e-12)
        score0, score1, nn_switch = pair_oewk(tilde, p1)
        score_delta = score1 - score0
        norm_relative = (q1_norm - q0_norm) / np.maximum(q0_norm, 1e-8)
        event_vecs = []
        # Store per-view rank/common-mode measures and direction alignment.
        for vi in range(NVIEW):
            masks = region_grid(labels, vi)
            if masks is None:
                continue
            em = masks["event_support"]
            if em.any():
                ev_delta = dmat[vi, em].mean(0)
                if np.linalg.norm(ev_delta) > 1e-8:
                    event_vecs.append(ev_delta / np.linalg.norm(ev_delta))
                    event_dir = ev_delta / np.linalg.norm(ev_delta)
                else:
                    event_dir = None
            else:
                event_dir = None
            # Non-event context displacement: exclude the event's patch support and weak guard.
            bg = masks["d0_8"] | masks["H1"] | masks["H2"] | masks["H3"] | masks["FAR"]
            xb_all = dmat[vi, bg]
            # Rows from windows with no pixels of the inserted event have exactly
            # zero displacement. Exclude those rows from direction/rank summaries;
            # otherwise they dilute the common-mode statistics by view coverage.
            xb = xb_all[np.linalg.norm(xb_all, axis=1) > 1e-6]
            if len(xb) > 4:
                xbunit = cosine_rows(xb)
                common_ratio = float(np.linalg.norm(xb.mean(0)) ** 2 /
                                     max(np.mean(np.sum(xb * xb, axis=1)), 1e-12))
                mean_pair_cos = float((np.sum(xbunit, axis=0) @ np.sum(xbunit, axis=0) - len(xbunit)) /
                                      max(len(xbunit) * (len(xbunit) - 1), 1))
                gram = xb @ xb.T
                eig = np.linalg.eigvalsh(gram)
                eig = np.maximum(eig, 0)
                share1 = float(eig[-1] / max(eig.sum(), 1e-12))
                share8 = float(eig[-8:].sum() / max(eig.sum(), 1e-12))
                common_cos_evt = (float(np.mean(xbunit @ event_dir))
                                  if event_dir is not None else float("nan"))
            else:
                common_ratio = mean_pair_cos = share1 = share8 = common_cos_evt = float("nan")
            views.append(dict(base=base, cond=cond, view=vi, event_view=bool(em.any()),
                              n_background=int(len(xb)), common_energy_ratio=common_ratio,
                              mean_pair_cos=mean_pair_cos, sv1_share=share1, sv8_share=share8,
                              background_delta_cos_event=common_cos_evt))
            # Unit context-direction examples for base-held-out weak-signal comparison.
            if len(xb) > 0:
                context_by_base[base].append(cosine_rows(xb))
            for region, mask in masks.items():
                if not mask.any():
                    continue
                idx = np.where(mask)[0]
                x = dmat[vi, idx]
                dn = dnorm[vi, idx]
                vals = dict(
                    delta_norm=float(dn.mean()),
                    delta_norm_median=float(np.median(dn)),
                    delta_norm_p95=float(np.quantile(dn, .95)),
                    delta_relative_norm=float(norm_relative[vi, idx].mean()),
                    angular_shift_deg=float(angle[vi, idx].mean()),
                    score_delta=float(score_delta[vi, idx].mean()),
                    score_delta_pos_fraction=float((score_delta[vi, idx] > 0).mean()),
                    nn_pair_switch=float(nn_switch[vi, idx].mean()),
                    q1_norm=float(q1_norm[vi, idx].mean()),
                    q0_norm=float(q0_norm[vi, idx].mean()),
                    q1_norm_above_n0_p99=float((q1_norm[vi, idx] > n0_p99).mean()),
                    delta_pc8_energy=float((proj8[vi, idx].sum(-1) / den[vi, idx]).mean()),
                    delta_pc16_energy=float((proj16[vi, idx].sum(-1) / den[vi, idx]).mean()),
                    delta_pc32_energy=float((proj32[vi, idx].sum(-1) / den[vi, idx]).mean()),
                )
                event_direction_cos = float(np.mean(dunit[vi, idx] @ event_dir)) if event_dir is not None else float("nan")
                vals["delta_cos_event_direction"] = event_direction_cos
                geom.append(dict(base=base, cond=cond, kind=cond.split("|")[0], region=region,
                                 event_distance_kind=cond.split("|")[-2], pos=cond.split("|")[-1], **vals))
        if ci % 12 == 0:
            print(f"geometry {ci + 1}/{len(cases)}", flush=True)

    # Fixed renderer context direction, trained across event conditions in the other five bases only.
    context_unit = {}
    for base in bases:
        all_rows = [x for b in bases if b != base for x in context_by_base[b]]
        if all_rows:
            mean = np.concatenate(all_rows, axis=0).mean(axis=0)
            context_unit[base] = mean / max(np.linalg.norm(mean), 1e-12)

    weak_rows = []
    for base in bases:
        u = context_unit.get(base)
        if u is None:
            continue
        meta = metadata(base)
        for cond in sorted(c for c in meta if c.startswith("W|")):
            labels = meta[cond]["labels"]
            spans = get_event_spans({"labels": labels}, "weak")
            if not spans:
                continue
            a, b = spans[0]
            weak = load_global(entries[(base, cond)]).reshape(NVIEW, NPOS, D)
            normal = load_global(entries[(base, "N0")]).reshape(NVIEW, NPOS, D)
            pieces = []
            for vi, s in enumerate(STARTS):
                lo, hi = s + np.arange(15) * 16, s + (np.arange(15) + 1) * 16
                cols = (lo < b) & (hi > a)
                if cols.any():
                    pieces.append((weak[vi].reshape(15, 15, D)[:, cols, :] -
                                   normal[vi].reshape(15, 15, D)[:, cols, :]).reshape(-1, D))
            if not pieces:
                continue
            signal = np.concatenate(pieces, axis=0).mean(0)
            signal_norm = float(np.linalg.norm(signal))
            cos = float(signal @ u / max(signal_norm, 1e-12))
            weak_rows.append(dict(base=base, cond=cond, weak_type=cond.split("|")[1],
                                  n_tokens=sum(len(x) for x in pieces), weak_delta_norm=signal_norm,
                                  weak_context_cos=cos, weak_energy_removed_by_context_projection=cos * cos,
                                  weak_energy_retained=1.0 - cos * cos))

    pd.DataFrame(geom).to_csv(out / "geometry_by_region.csv", index=False)
    pd.DataFrame(views).to_csv(out / "geometry_by_view.csv", index=False)
    pd.DataFrame(weak_rows).to_csv(out / "weak_context_direction.csv", index=False)
    # N0 token-norm tails are separate from event context and use only normal data.
    for base in bases:
        x = load_global(entries[(base, "N0")]).reshape(-1, D)
        norms = np.linalg.norm(x, axis=1)
        normal_norms.append(dict(base=base, n=len(norms), p50=float(np.quantile(norms, .5)),
                                 p95=float(np.quantile(norms, .95)), p99=float(np.quantile(norms, .99)),
                                 max=float(norms.max()), top1pct_energy_share=float(
                                     np.sum(norms[norms >= np.quantile(norms, .99)] ** 2) /
                                     np.sum(norms ** 2))))
    pd.DataFrame(normal_norms).to_csv(out / "normal_token_norms.csv", index=False)


def candidate_transform(x, name, patch_basis, view_basis):
    x = x.reshape(NVIEW, NPOS, D).copy()
    if name == "VIEW_CENTER":
        x -= x.mean(axis=1, keepdims=True)
    elif name == "VIEW_CENTER_HALF":
        x -= 0.5 * x.mean(axis=1, keepdims=True)
    elif name == "PATCH_PC16":
        u = patch_basis[:, :16]
        x -= (x @ u) @ u.T
    elif name == "VIEWPC8":
        u = view_basis[:, :8]
        x -= (x @ u) @ u.T
    else:
        raise ValueError(name)
    return x.reshape(NVIEW, 15, 15, D).astype(np.float32, copy=False)


def run_candidate_scores(entries, bases, pca_patch, pca_view, out):
    names = ("VIEW_CENTER", "VIEW_CENTER_HALF", "PATCH_PC16", "VIEWPC8")
    store = out / "candidate_store"
    (store / "scores").mkdir(parents=True, exist_ok=True)
    (store / "meta").mkdir(parents=True, exist_ok=True)
    for base in bases:
        fold_patch, fold_view = pca_patch[base], pca_view[base]
        meta = metadata(base)
        save = {}
        for cond in sorted(meta):
            entry = entries[(base, cond)]
            x = load_global(entry)
            # Gate the scoring implementation against the frozen P1 replay on the first item.
            if base == bases[0] and cond == "N0":
                replay_path = P1 / "replay" / f"{entry['index']:03d}.npz"
                with np.load(replay_path, allow_pickle=False) as z:
                    ref = z["BASE_P"]
                test = core.score_grid(torch.from_numpy(x), CENTRES, STARTS)
                err = float(np.max(np.abs(test - ref)))
                if err > 1e-5:
                    raise RuntimeError(f"baseline token-scoring parity failed: {err}")
                (out / "candidate_parity.json").write_text(json.dumps(
                    {"base": base, "cond": cond, "max_abs_vs_P1_BASE_P": err}, indent=2) + "\n")
            for name in names:
                tx = candidate_transform(x, name, fold_patch, fold_view)
                score = core.score_grid(torch.from_numpy(tx), CENTRES, STARTS)
                save[f"{name}|{cond}"] = score.astype(np.float64)
        np.savez_compressed(store / "scores" / f"{base}.npz", **save)
        (store / "meta" / f"{base}.json").write_text(json.dumps(meta) + "\n")
        print(f"candidate scores: {base}", flush=True)

    # Exact LOBO normal calibration and original i94 evaluator for both candidates and P1 controls.
    # OVL_MIN is a sealed I102 readout control, not a new token scorer. Copy its
    # existing point-score vectors into our analysis output so the same evaluator
    # and LOBO calibration can compare it to the P-only token transforms.
    ovl_store = out / "ovl_min_control_store"
    (ovl_store / "scores").mkdir(parents=True, exist_ok=True)
    (ovl_store / "meta").mkdir(parents=True, exist_ok=True)
    with np.load(I102_PHASE2 / "scores.npz", allow_pickle=False) as z:
        for base in bases:
            meta = metadata(base)
            save = {
                f"OVL_MIN|{cond}": z[f"OVL_MIN|{base}|{cond}"]
                for cond in meta
            }
            np.savez_compressed(ovl_store / "scores" / f"{base}.npz", **save)
            (ovl_store / "meta" / f"{base}.json").write_text(json.dumps(meta) + "\n")

    stores = {
        "candidate": (store, names),
        "P1": (P1_FINAL, ("BASE_P", "TILE_P", "ZFUSE_P", "ZFUSE_TINT", "SHARED_TOKEN", "SHARED_VIEW", "INDEP_VIEW")),
        "OVL_MIN": (ovl_store, ("OVL_MIN",)),
    }
    all_rows = []
    for store_name, (root, arms) in stores.items():
        scores_by_base = {}
        for base in bases:
            with np.load(root / "scores" / f"{base}.npz", allow_pickle=False) as z:
                scores_by_base[base] = {k: z[k] for k in z.files}
        for base in bases:
            thresholds = {}
            other = [b for b in bases if b != base]
            for arm in arms:
                cal = [scores_by_base[b][f"{arm}|{c}"] for b in other for c in ("N0", "N1")]
                thresholds[arm] = {f: ev.calibrate_threshold(cal, f)["tau"] for f in eval_scores.FARS}
            rows = eval_scores._job((root, base, thresholds, set(arms)))
            for row in rows:
                row["store"] = store_name
            all_rows.extend(rows)
        print(f"evaluated {store_name} store", flush=True)
    df = pd.DataFrame(all_rows)
    df.to_csv(out / "candidate_eval_conditions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    # Gate the imported OVL_MIN control against its sealed I102 evaluator output.
    # This prevents a score-store or LOBO-threshold mismatch from contaminating
    # the cross-control comparisons.
    expected_ovl = pd.read_csv(I102_PHASE2 / "eval.csv.gz")
    expected_ovl = expected_ovl[expected_ovl.method == "OVL_MIN"].copy()
    actual_ovl = df[df.store == "OVL_MIN"].copy()
    join_keys = ["base", "cond"]
    numeric_cols = [
        c for c in expected_ovl.columns
        if c in actual_ovl.columns and c not in join_keys
        and pd.api.types.is_numeric_dtype(expected_ovl[c])
        and pd.api.types.is_numeric_dtype(actual_ovl[c])
    ]
    merged_ovl = expected_ovl[join_keys + numeric_cols].merge(
        actual_ovl[join_keys + numeric_cols], on=join_keys, suffixes=("_expected", "_replay"),
        validate="one_to_one")
    if len(merged_ovl) != len(expected_ovl) or len(expected_ovl) != len(actual_ovl):
        raise RuntimeError("OVL_MIN control inventory parity failed")
    ovl_errors = {}
    for col in numeric_cols:
        left, right = merged_ovl[f"{col}_expected"].to_numpy(float), merged_ovl[f"{col}_replay"].to_numpy(float)
        if not np.array_equal(np.isnan(left), np.isnan(right)):
            raise RuntimeError(f"OVL_MIN NaN parity failed for {col}")
        err = float(np.nanmax(np.abs(left - right))) if np.isfinite(left).any() else 0.0
        ovl_errors[col] = err
        if err > 1e-6:
            raise RuntimeError(f"OVL_MIN evaluator parity failed for {col}: {err}")
    (out / "ovl_min_parity.json").write_text(json.dumps(
        {"n_conditions": len(actual_ovl), "max_abs_by_metric": ovl_errors,
         "max_abs": max(ovl_errors.values(), default=0.0)}, indent=2) + "\n")

    metrics = ("ap_all", "vus_pr_all", "ap_weak_local", "ap_weak_halo",
               "ap_strong_local", "far_point@0.01", "far_point_halo@0.01",
               "recall_weak@0.01", "joint_recall@0.01", "cover_strong@0.01")
    by_base_rows, paired_rows = [], []
    for kind in ("WS", "W", "S"):
        sub = df[df.kind_c == kind]
        if sub.empty:
            continue
        for metric in metrics:
            if metric not in sub:
                continue
            levels = sub.groupby(["store", "base", "arm"], as_index=False)[metric].mean()
            for r in levels.itertuples(index=False):
                by_base_rows.append(dict(kind=kind, metric=metric, store=r.store, base=r.base,
                                         arm=r.arm, value=float(r[3])))
            pivot = levels.pivot(index="base", columns="arm", values=metric)
            candidates = list(names) if kind == "WS" else list(names)
            controls = ["BASE_P", "TILE_P", "ZFUSE_P", "ZFUSE_TINT", "SHARED_TOKEN", "OVL_MIN"]
            for cand in candidates:
                if cand not in pivot.columns:
                    continue
                for ctrl in controls:
                    if ctrl not in pivot.columns:
                        continue
                    delta = (pivot[cand] - pivot[ctrl]).dropna()
                    if len(delta) != len(bases):
                        continue
                    rng = np.random.default_rng(20261202)
                    vals = delta.to_numpy(float)
                    boot = np.mean(rng.choice(vals, size=(2000, len(vals)), replace=True), axis=1)
                    paired_rows.append(dict(kind=kind, metric=metric, candidate=cand, control=ctrl,
                                            mean=float(vals.mean()), lo=float(np.quantile(boot, .025)),
                                            hi=float(np.quantile(boot, .975)), n_base=len(vals),
                                            n_pos=int((vals > 0).sum()), n_neg=int((vals < 0).sum())))
    pd.DataFrame(by_base_rows).to_csv(out / "candidate_eval_by_base.csv", index=False)
    pd.DataFrame(paired_rows).to_csv(out / "candidate_eval_paired.csv", index=False)

    # Candidate score deltas and weak local contrast on the exact event masks.
    halo_rows, weak_rows = [], []
    for base in bases:
        meta = metadata(base)
        with np.load(store / "scores" / f"{base}.npz", allow_pickle=False) as z:
            scores = {k: z[k] for k in z.files}
        for arm in names:
            n0 = scores[f"{arm}|N0"]
            iqr = float(np.quantile(n0, .75) - np.quantile(n0, .25))
            iqr = max(iqr, 1e-12)
            for cond in meta:
                if not cond.startswith(("S|", "WS|")):
                    continue
                parts = cond.split("|")
                partner = "N0" if parts[0] == "S" else f"W|{parts[1]}"
                labels = meta[cond]["labels"]
                strong = get_event_spans({"labels": labels}, "strong")[0]
                t = np.arange(T)
                dist = np.maximum(np.maximum(strong[0] - t, t - (strong[1] - 1)), 0)
                weak_excl = np.zeros(T, dtype=bool)
                for wa, wb in get_event_spans({"labels": labels}, "weak"):
                    weak_excl[max(0, wa - 8):min(T, wb + 8)] = True
                delta = scores[f"{arm}|{cond}"] - scores[f"{arm}|{partner}"]
                for region, mask in (("H1", (dist > 8) & (dist <= 60)),
                                     ("H2", (dist > 60) & (dist <= 120)),
                                     ("H3", (dist > 120) & (dist <= 240))):
                    mask &= ~weak_excl
                    halo_rows.append(dict(base=base, arm=arm, cond=cond, region=region,
                                          delta_iqr=float(delta[mask].mean() / iqr), n=int(mask.sum())))
                if parts[0] == "WS":
                    (wa, wb), = get_event_spans({"labels": labels}, "weak")
                    ring = np.zeros(T, dtype=bool)
                    ring[max(0, wa - 64):max(0, wa - 16)] = True
                    ring[min(T, wb + 16):min(T, wb + 64)] = True
                    for cnd in (cond, partner):
                        score = scores[f"{arm}|{cnd}"]
                        peak = float(score[max(0, wa - 8):min(T, wb + 8)].max())
                        contrast = peak - float(np.median(score[ring]))
                        weak_rows.append(dict(base=base, arm=arm, cond=cond, scored_condition=cnd,
                                              weak_contrast_iqr=contrast / iqr))
    pd.DataFrame(halo_rows).to_csv(out / "candidate_halo_pairs.csv", index=False)
    pd.DataFrame(weak_rows).to_csv(out / "candidate_weak_contrast.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest, entries = p1_entries()
    cases = manifest["entries"]
    bases = sorted({e["base"] for e in cases})
    if len(cases) != 144 or len(bases) != 6:
        raise RuntimeError(f"unexpected P1 cache inventory: {len(cases)} entries, {len(bases)} bases")
    # Fit six strict leave-one-base-out normal-only bases for both token and view-mean subspaces.
    pca_patch, pca_view, pca_meta = {}, {}, {}
    for held in bases:
        train = [b for b in bases if b != held]
        pca_patch[held], vals, n = fit_pca(train, entries, "patch")
        pca_view[held], vvals, vn = fit_pca(train, entries, "view")
        pca_meta[held] = {"train_bases": train, "patch_normal_vectors": n, "view_means": vn,
                          "patch_explained_top8": float(vals[:8].sum() / vals.sum()),
                          "view_explained_top8": float(vvals[:8].sum() / vvals.sum())}
        print(f"PCA fold held={held} train={len(train)}", flush=True)
    (OUT / "pca_lobo_manifest.json").write_text(json.dumps(pca_meta, indent=2) + "\n")

    t0 = time.time()
    geometry_analysis(entries, bases, pca_patch, OUT)
    print(f"geometry elapsed={time.time() - t0:.1f}s", flush=True)
    t1 = time.time()
    run_candidate_scores(entries, bases, pca_patch, pca_view, OUT)
    print(f"candidate scoring/evaluation elapsed={time.time() - t1:.1f}s", flush=True)

    # Compact manifest: all results are DEV-only and no CLIP forward was run.
    summary = {"task": "B_attention", "data": "DEV P1 + DEV I1 caches only",
               "p1_entries": len(cases), "bases": bases, "encode_count": 0,
               "device": "CPU", "threads": torch.get_num_threads(),
               "p1_manifest_sha256": __import__("hashlib").sha256((P1 / "cache_manifest.json").read_bytes()).hexdigest(),
               "i1_ledger_sha256": __import__("hashlib").sha256((I1 / "ledger.jsonl").read_bytes()).hexdigest(),
               "i102_phase2_scores_sha256": __import__("hashlib").sha256(
                   (I102_PHASE2 / "scores.npz").read_bytes()).hexdigest()}
    (OUT / "run_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
