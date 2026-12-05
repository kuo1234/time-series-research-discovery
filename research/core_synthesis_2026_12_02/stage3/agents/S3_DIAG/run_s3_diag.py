#!/usr/bin/env python3
"""Reproducible Stage 3 post-hoc failure diagnosis; reads existing caches only."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path("/Users/kuo/Desktop/code/tsrd-core")
STAGE3 = ROOT / "research/core_synthesis_2026_12_02/stage3"
sys.path.insert(0, str(STAGE3 / "harness"))
import s3_eval as E  # noqa: E402

T, WIN = E.T, E.WIN
METHODS_FOR_MATCH = (
    "BASE_LMP",
    "BASE_P",
    "NUM_knn1_m4",
    "ZFUSE_NUM",
    "STITCHED_PRESERVE_DET_TRIM_NUM",
    "PRESERVE_VIEWEX_DET_TRIM_NUM",
)
BOOT_N = 10_000
BOOT_SEED = 202712050003
SHAM_SEED = 202712050004


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha_json(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def family_of(base: str) -> str:
    for prefix in ("ARMA21_T", "DUALDRIFT", "SMOOTH_SV", "AR2", "SEAS", "RWS"):
        if base == prefix or base.startswith(prefix + "_"):
            return prefix
    return base.split("_", 1)[0]


def robust_stats(x):
    x = np.asarray(x, dtype=float)
    med = float(np.median(x))
    scale = float(1.4826 * np.median(np.abs(x - med)))
    if scale <= 1e-12:
        scale = float(np.std(x) + 1e-12)
    return med, scale


def pooled_tail(x, ref):
    """Monotone empirical upper-tail score, calibrated only on other-base normals."""
    x = np.asarray(x, dtype=float)
    ref = np.asarray(ref, dtype=float)
    left = np.searchsorted(ref, x, side="left")
    tail = (len(ref) - left + 0.5) / (len(ref) + 1.0)
    return -np.log10(np.maximum(tail, 0.5 / (len(ref) + 1.0)))


class FactorRoute(E.Method):
    """2x3x2x2 diagnostic grid: scaling x fusion x preserve x view exclusion."""

    def __init__(self, scale: str, fuse: str, preserve: bool, viewex: bool):
        self.scale, self.fuse = scale, fuse
        self.preserve, self.viewex = preserve, viewex
        self.name = (
            f"F_{scale.upper()}_{fuse.upper()}_P{int(preserve)}_V{int(viewex)}"
        )
        self.masker = E.Stage2Candidate("STITCHED_PRESERVE_DET_TRIM_NUM")

    def fit(self, normal_items):
        state = {"gate": E.stage2_gate(normal_items)}
        if self.scale == "tail":
            state["lmp_ref"] = np.sort(np.concatenate([x["lmp"] for x in normal_items]))
            state["num_ref"] = np.sort(np.concatenate([x["num"] for x in normal_items]))
        return state

    def _mask_input(self, item, state):
        return self.masker.harness.make_cond_inputs(
            self.masker._item(item), state["gate"]
        )

    def score(self, item, state):
        inp = self._mask_input(item, state)
        mask, _ = self.masker.harness.make_mask("DET_TRIM", inp, "num")
        source = np.asarray(item["lmp"], dtype=float).copy()
        if self.viewex:
            # D_VIEWEX maps the NUM fallback onto the original LMP robust
            # location/scale before it is stitched with surviving LMP views.
            aligned_num = self.masker.d.rz_aligned_to(item["num"], item["lmp"])
            source = self.masker.harness.view_excluded_lmp(
                inp, mask, aligned_num, footprint=16
            )
        if self.scale == "rz":
            zl = E.robust_z(source)
            zn = E.robust_z(item["num"])
            zoriginal = E.robust_z(item["lmp"])
        else:
            zl = pooled_tail(source, state["lmp_ref"])
            zn = pooled_tail(item["num"], state["num_ref"])
            zoriginal = pooled_tail(item["lmp"], state["lmp_ref"])
        if self.fuse == "mean":
            score = 0.5 * (zl + zn)
        elif self.fuse == "max":
            score = np.maximum(zl, zn)
        else:
            score = zl.copy()
        if self.preserve and mask.any():
            score[mask] = np.maximum(score[mask], zoriginal[mask])
        return score


class RouteAblation(E.Method):
    """Label-free no-fallback and frozen-scale controls for view exclusion."""

    def __init__(self, mode: str):
        self.mode = mode
        self.name = mode
        self.masker = E.Stage2Candidate("STITCHED_PRESERVE_DET_TRIM_NUM")
        self.d = self.masker.d

    def fit(self, normal_items):
        return {"gate": E.stage2_gate(normal_items)}

    def score(self, item, state):
        inp = self.masker.harness.make_cond_inputs(
            self.masker._item(item), state["gate"]
        )
        mask, _ = self.masker.harness.make_mask("DET_TRIM", inp, "num")
        original = np.asarray(item["lmp"], dtype=float)
        if self.mode == "VIEWEX_NO_FALLBACK":
            source = self.masker.harness.view_excluded_lmp(
                inp, mask, original, footprint=16
            )
        elif self.mode == "VIEWEX_FROZEN_SCALE":
            aligned_num = self.d.rz_aligned_to(item["num"], original)
            source = self.masker.harness.view_excluded_lmp(
                inp, mask, aligned_num, footprint=16
            )
            med, scale = robust_stats(original)
            score = 0.5 * (
                (source - med) / scale + E.robust_z(item["num"])
            )
            if mask.any():
                score[mask] = np.maximum(score[mask], E.robust_z(original)[mask])
            return score
        else:
            raise ValueError(self.mode)
        return self.d.strict_score(source, original, item["num"], mask)


def factor_grid():
    return [
        FactorRoute(scale, fuse, preserve, viewex)
        for scale in ("rz", "tail")
        for fuse in ("mean", "max", "lmp")
        for preserve in (False, True)
        for viewex in (False, True)
    ]


def load_datasets():
    return {
        "DEV6": E.load_dev6(),
        "CONF2": E.load_cache("conf2"),
    }


def eval_dataset(dataset, items, labels):
    methods = {
        **E.BASELINES,
        **E.stage2_methods(),
        **{x.name: x for x in factor_grid()},
        "VIEWEX_NO_FALLBACK": RouteAblation("VIEWEX_NO_FALLBACK"),
        "VIEWEX_FROZEN_SCALE": RouteAblation("VIEWEX_FROZEN_SCALE"),
    }
    frame, taus, kept = E.outer_lobo(items, labels, methods, keep_scores=True)
    frame["dataset"] = dataset
    summary = E.summary(frame, methods=list(methods))
    summary.insert(0, "dataset", dataset)
    summary["family"] = "ALL"
    return frame, taus, kept, methods, summary


def boot_mean(values, seed=BOOT_SEED):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(BOOT_N, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def base_metric_table(frame, dataset):
    rows = []
    for (group, method, base), sub in frame.groupby(
        ["group", "method", "base"], sort=True
    ):
        for metric in E.METRICS:
            if metric not in sub:
                continue
            vals = sub[metric].dropna()
            if len(vals):
                rows.append({
                    "dataset": dataset,
                    "family": family_of(base),
                    "group": group,
                    "method": method,
                    "base": base,
                    "metric": metric,
                    "value": float(vals.mean()),
                    "n_condition": int(len(vals)),
                })
    return pd.DataFrame(rows)


def summarize_base_values(table, keys):
    rows = []
    for group_key, sub in table.groupby(keys, sort=True, dropna=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        vals = sub["value"].to_numpy(float)
        lo, hi = boot_mean(vals)
        row = dict(zip(keys, group_key))
        row.update({
            "mean": float(np.mean(vals)),
            "ci95_lo": lo,
            "ci95_hi": hi,
            "n_base": int(len(vals)),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def paired_base_deltas(table, keys, a, b):
    rows = []
    id_keys = [k for k in keys if k not in ("method",)]
    sub = table[table.method.isin((a, b))]
    for group_key, g in sub.groupby(id_keys, sort=True, dropna=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        p = g.pivot(index="base", columns="method", values="value").dropna()
        if a not in p or b not in p or p.empty:
            continue
        d = (p[a] - p[b]).to_numpy(float)
        lo, hi = boot_mean(d)
        row = dict(zip(id_keys, group_key))
        row.update({
            "a": a,
            "b": b,
            "delta": float(d.mean()),
            "ci95_lo": lo,
            "ci95_hi": hi,
            "n_base": len(d),
            "n_pos": int((d > 1e-12).sum()),
            "n_neg": int((d < -1e-12).sum()),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def run_matched_curves(dataset, kept, labels):
    rows = []
    for match, targets in (
        ("point", (0.002, 0.005, 0.01, 0.02, 0.04, 0.06)),
        ("episodes", (0.10, 0.25, 0.50, 1.0, 1.5, 2.0, 3.0)),
    ):
        for target in targets:
            result = E.matched_fp(
                kept,
                labels,
                list(METHODS_FOR_MATCH),
                lambda cond: cond.startswith("WS|"),
                target,
                match=match,
            )
            result["dataset"] = dataset
            result["match_type"] = match
            result["target"] = target
            rows.append(result)
    raw = pd.concat(rows, ignore_index=True)
    out = []
    curve_keys = ["dataset", "match_type", "target", "group", "method"]
    for key, sub in raw.groupby(curve_keys, sort=True):
        by_base = sub.groupby("base")[list(E.METRICS)].mean(numeric_only=True)
        for metric in by_base:
            v = by_base[metric].dropna()
            if not len(v):
                continue
            lo, hi = boot_mean(v.to_numpy())
            out.append({
                **dict(zip(curve_keys, key)),
                "metric": metric,
                "mean": float(v.mean()),
                "ci95_lo": lo,
                "ci95_hi": hi,
                "n_base": int(len(v)),
            })
    return raw, pd.DataFrame(out)


def true_mask(labels):
    mask = np.zeros(T, dtype=bool)
    for e in labels.get("events", []):
        if e.get("cls") == "strong":
            mask[max(0, int(e["start"]) - 8):min(T, int(e["end"]) + 8)] = True
    return mask


def oracle_score(candidate, item, mask, viewex):
    inp = candidate.harness.make_cond_inputs(candidate._item(item), {})
    source = np.asarray(item["lmp"], dtype=float)
    if viewex:
        aligned = candidate.d.rz_aligned_to(item["num"], item["lmp"])
        source = candidate.harness.view_excluded_lmp(
            inp, mask, aligned, footprint=16
        )
    return candidate.d.strict_score(source, item["lmp"], item["num"], mask)


def long_mask_and_oracle(dataset, items, labels, kept, taus):
    tau_map = {
        (str(r.held), str(r.method)): float(r.tau)
        for r in taus.itertuples(index=False)
    } if isinstance(taus, pd.DataFrame) else taus
    candidate = E.Stage2Candidate("STITCHED_PRESERVE_DET_TRIM_NUM")
    viewex_method = E.Stage2Candidate("PRESERVE_VIEWEX_DET_TRIM_NUM")
    methods = E.stage2_methods()
    rows = []
    for held in E.bases_of(items):
        normals = [
            items[(b, c)]
            for b in E.bases_of(items) if b != held
            for c in E.NORMAL_CONDS if (b, c) in items
        ]
        state = candidate.fit(normals)
        for (base, cond), item in items.items():
            if base != held or not cond.startswith(("S|", "WS|")):
                continue
            span = E.h.span(labels[(base, cond)], "strong")
            if not span or span[1] - span[0] < 100:
                continue
            if "SHIFT128" not in labels[(base, cond)].get("strong_type", cond):
                continue
            mask = candidate.mask(item, state)
            target = E.h.event_zone(span, 8)
            body = np.zeros(T, dtype=bool)
            body[span[0]:span[1]] = True
            outside_body = body & ~mask
            ids = candidate.harness.views_for_mask(mask, footprint=16)
            cover = np.zeros((T, len(E.STARTS)), dtype=np.int8)
            for i, start in enumerate(E.STARTS):
                cover[start:start + WIN, i] = 1
            n_all = cover.sum(axis=1)
            n_removed = cover[:, ids].sum(axis=1) if ids else np.zeros(T, dtype=int)
            n_remain = n_all - n_removed
            aligned_num = candidate.d.rz_aligned_to(item["num"], item["lmp"])
            source_viewex = candidate.harness.view_excluded_lmp(
                candidate.harness.make_cond_inputs(candidate._item(item), state["gate"]),
                mask,
                aligned_num,
                footprint=16,
            )
            lo_body = source_viewex[outside_body]
            pre_body = item["lmp"][outside_body]
            event_views = np.flatnonzero((cover[body & ~mask].sum(axis=0) > 0))
            row = {
                "dataset": dataset,
                "family": family_of(base),
                "base": base,
                "condition": cond,
                "group": E.group_for(cond),
                "position": E.position_for(cond),
                "estimated_mask_points": int(mask.sum()),
                "estimated_mask_event_pm8_recall": float((mask & target).sum() / max(target.sum(), 1)),
                "estimated_mask_event_pm8_precision": float((mask & target).sum() / max(mask.sum(), 1)),
                "estimated_mask_event_body_recall": float((mask & body).sum() / max(body.sum(), 1)),
                "event_body_outside_mask_points": int(outside_body.sum()),
                "excluded_views_total": int(len(ids)),
                "excluded_views_touching_event_outside_mask": int(len(event_views)),
                "mean_excluded_views_per_event_outside_point": float(np.mean(n_removed[outside_body])) if outside_body.any() else np.nan,
                "median_excluded_views_per_event_outside_point": float(np.median(n_removed[outside_body])) if outside_body.any() else np.nan,
                "no_surviving_view_event_outside_fraction": float(np.mean(n_remain[outside_body] == 0)) if outside_body.any() else np.nan,
                "lmp_before_mean_event_outside_mask": float(np.mean(pre_body)) if len(pre_body) else np.nan,
                "lmp_after_mean_event_outside_mask": float(np.mean(lo_body)) if len(lo_body) else np.nan,
                "lmp_before_median_event_outside_mask": float(np.median(pre_body)) if len(pre_body) else np.nan,
                "lmp_after_median_event_outside_mask": float(np.median(lo_body)) if len(lo_body) else np.nan,
                "lmp_change_mean_event_outside_mask": float(np.mean(lo_body - pre_body)) if len(pre_body) else np.nan,
            }
            # ORACLE_ uses true strong-event +/-8 mask, not a deployable candidate.
            gold = true_mask(labels[(base, cond)])
            gold_preserve = oracle_score(candidate, item, gold, False)
            gold_viewex = oracle_score(viewex_method, item, gold, True)
            legal_tau = tau_map[(base, "ZFUSE_NUM")]
            for name, score in (
                ("ORACLE_MASK_PRESERVE", gold_preserve),
                ("ORACLE_MASK_VIEWEX", gold_viewex),
            ):
                metric = E.h.metric_values(score, labels[(base, cond)], legal_tau, 1.0)
                row[f"{name}_strong_coverage"] = metric.get("strong_coverage_1pct", np.nan)
                row[f"{name}_inner64"] = metric.get("shift128_inner64_coverage_1pct", np.nan)
            # Deployable methods at their own legal outer-LOBO thresholds.
            for name in ("STITCHED_PRESERVE_DET_TRIM_NUM", "PRESERVE_VIEWEX_DET_TRIM_NUM", "BASE_LMP", "ZFUSE_NUM"):
                score = kept[(base, cond, name)]
                metric = E.h.metric_values(score, labels[(base, cond)], tau_map[(base, name)], 1.0)
                row[f"{name}_strong_coverage"] = metric.get("strong_coverage_1pct", np.nan)
                row[f"{name}_inner64"] = metric.get("shift128_inner64_coverage_1pct", np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def scale_mad_table(dataset, items, labels):
    n0 = {}
    for (base, cond), item in items.items():
        if cond == "N0":
            n0[base] = item
    rows = []
    for (base, cond), item in items.items():
        if not cond.startswith(("S|", "WS|")):
            continue
        if "SHIFT128" not in cond:
            continue
        n0_item = n0.get(base)
        if n0_item is None:
            continue
        for channel in ("lmp", "num"):
            med_s, scale_s = robust_stats(item[channel])
            med_n, scale_n = robust_stats(n0_item[channel])
            rows.append({
                "dataset": dataset,
                "family": family_of(base),
                "base": base,
                "condition": cond,
                "group": E.group_for(cond),
                "position": E.position_for(cond),
                "channel": channel,
                "scale_S_or_WS": scale_s,
                "scale_same_base_N0": scale_n,
                "scale_ratio": scale_s / scale_n if scale_n else np.nan,
                "median_S_or_WS": med_s,
                "median_same_base_N0": med_n,
            })
    return pd.DataFrame(rows)


def stable_rng(base, cond, seed=SHAM_SEED):
    digest = hashlib.sha256(f"{seed}|{base}|{cond}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def viewex_with_ids(item, mask, blocked_ids, fallback):
    blocked = set(map(int, blocked_ids))
    source = np.asarray(item["lmp"], dtype=float).copy()
    sums = np.zeros(T, dtype=float)
    counts = np.zeros(T, dtype=np.int32)
    reachable = np.zeros(T, dtype=bool)
    for i, start_ in enumerate(E.STARTS):
        start = int(start_)
        end = start + WIN
        if i in blocked:
            reachable[start:end] = True
            continue
        sums[start:end] += item["lmp_views"][i]
        counts[start:end] += 1
    available = counts > 0
    use = (~mask) & reachable & available
    source[use] = sums[use] / counts[use]
    source[(~mask) & reachable & (~available)] = fallback[(~mask) & reachable & (~available)]
    return source


def short_viewex_decomp(dataset, items, labels, kept, taus):
    tau_map = {
        (str(r.held), str(r.method)): float(r.tau)
        for r in taus.itertuples(index=False)
    } if isinstance(taus, pd.DataFrame) else taus
    stage = E.Stage2Candidate("STITCHED_PRESERVE_DET_TRIM_NUM")
    viewex_method = E.Stage2Candidate("PRESERVE_VIEWEX_DET_TRIM_NUM")
    rows, score_rows = [], []
    methods = (
        "STITCHED_PRESERVE_DET_TRIM_NUM",
        "VIEWEX_NO_FALLBACK",
        "PRESERVE_VIEWEX_DET_TRIM_NUM",
        "VIEWEX_FROZEN_SCALE",
    )
    for held in E.bases_of(items):
        normals = [
            items[(b, c)]
            for b in E.bases_of(items) if b != held
            for c in E.NORMAL_CONDS if (b, c) in items
        ]
        state = stage.fit(normals)
        for (base, cond), item in items.items():
            if base != held or not cond.startswith("WS|"):
                continue
            lab = labels[(base, cond)]
            weak = E.h.span(lab, "weak")
            strong = E.h.span(lab, "strong")
            if not weak or not strong:
                continue
            inp = stage.harness.make_cond_inputs(stage._item(item), state["gate"])
            mask, _ = stage.harness.make_mask("DET_TRIM", inp, "num")
            scores = {m: kept[(base, cond, m)] for m in methods if (base, cond, m) in kept}
            source_no_fb = stage.harness.view_excluded_lmp(
                inp, mask, item["lmp"], footprint=16
            )
            scores["VIEWEX_NO_FALLBACK"] = stage.d.strict_score(
                source_no_fb, item["lmp"], item["num"], mask
            )
            # The actual fallback uses NUM aligned to original LMP scale.
            aligned = stage.d.rz_aligned_to(item["num"], item["lmp"])
            blocked = stage.harness.views_for_mask(mask, footprint=16)
            rng = stable_rng(base, cond)
            gold_neighborhood = np.zeros(T, dtype=bool)
            for event in lab.get("events", []):
                gold_neighborhood[
                    max(0, int(event["start"]) - 8):
                    min(T, int(event["end"]) + 8)
                ] = True
            candidates = []
            for i, start in enumerate(E.STARTS):
                stop = int(start) + WIN
                if not gold_neighborhood[int(start):stop].any():
                    candidates.append(i)
            if len(candidates) < len(blocked):
                candidates = [i for i in range(len(E.STARTS)) if i not in blocked]
            sham_ids = (
                sorted(rng.choice(candidates, size=len(blocked), replace=False).tolist())
                if blocked and len(candidates) >= len(blocked)
                else []
            )
            sham_source = viewex_with_ids(item, mask, sham_ids, aligned)
            sham_score = stage.d.strict_score(sham_source, item["lmp"], item["num"], mask)
            scores["SHAM_RANDOM_VIEWEX"] = sham_score
            # AP itself is threshold-independent; use the legal threshold only for recall/coverage.
            for name, score in scores.items():
                met = E.h.metric_values(
                    score, lab, tau_map[(base, name)] if (base, name) in tau_map else tau_map[(base, "STITCHED_PRESERVE_DET_TRIM_NUM")],
                    1.0,
                )
                wm = np.zeros(T, dtype=bool)
                wm[weak[0]:weak[1]] = True
                tol = np.zeros(T, dtype=bool)
                tol[max(0, strong[0] - 8):min(T, strong[1] + 8)] = True
                weak_tol = np.zeros(T, dtype=bool)
                weak_tol[max(0, weak[0] - 8):min(T, weak[1] + 8)] = True
                halo = np.zeros(T, dtype=bool)
                halo[max(0, strong[0] - 240):min(T, strong[1] + 240)] = True
                halo &= ~tol & ~weak_tol
                clean = ~(halo | tol | weak_tol)
                rows.append({
                    "dataset": dataset,
                    "family": family_of(base),
                    "base": base,
                    "condition": cond,
                    "group": E.group_for(cond),
                    "position": E.position_for(cond),
                    "method": name,
                    "weak_local_ap": met.get("weak_local_ap", np.nan),
                    "weak_recall_1pct": met.get("weak_recall_1pct", np.nan),
                    "mask_points": int(mask.sum()),
                    "excluded_views_actual": len(blocked),
                    "excluded_views_sham": len(sham_ids),
                    "sham_placement_found": bool(sham_ids),
                    "weak_positive_score_mean": float(score[wm].mean()),
                    "halo_negative_score_mean": float(score[halo].mean()) if halo.any() else np.nan,
                    "clean_negative_score_mean": float(score[clean].mean()) if clean.any() else np.nan,
                })
                score_rows.append({
                    "dataset": dataset,
                    "family": family_of(base),
                    "base": base,
                    "condition": cond,
                    "position": E.position_for(cond),
                    "method": name,
                    "positive_mean": float(score[wm].mean()),
                    "halo_mean": float(score[halo].mean()) if halo.any() else np.nan,
                    "clean_mean": float(score[clean].mean()) if clean.any() else np.nan,
                })
    return pd.DataFrame(rows), pd.DataFrame(score_rows)


def view_structure(dataset, items, labels):
    rows = []
    for (base, cond), item in items.items():
        if not cond.startswith(("S|", "WS|", "W|")):
            continue
        lab = labels[(base, cond)]
        spans = []
        for cls in ("strong", "weak"):
            ss = E.h.span(lab, cls)
            if ss is None:
                continue
            kind = "strong_long" if cls == "strong" and ss[1] - ss[0] >= 100 else (
                "strong_short" if cls == "strong" else "weak"
            )
            event = np.zeros(T, bool)
            event[ss[0]:ss[1]] = True
            halo = np.zeros(T, bool)
            halo[max(0, ss[0] - 240):min(T, ss[1] + 240)] = True
            halo &= ~event
            spans.append((kind, event, halo))
        for kind, event, halo in spans:
            for i, start_ in enumerate(E.STARTS):
                start = int(start_)
                end = start + WIN
                ev = event[start:end]
                if not ev.any():
                    continue
                score = item["lmp_views"][i]
                non = ~ev
                fraction = float(ev.mean())
                bucket = (
                    "0.00-0.10" if fraction < 0.10 else
                    "0.10-0.25" if fraction < 0.25 else
                    "0.25-0.50" if fraction < 0.50 else "0.50-1.00"
                )
                rows.append({
                    "dataset": dataset,
                    "family": family_of(base),
                    "base": base,
                    "condition": cond,
                    "view": i,
                    "structure": kind,
                    "event_fraction": fraction,
                    "event_fraction_bin": bucket,
                    "event_mean": float(score[ev].mean()),
                    "non_event_mean": float(score[non].mean()) if non.any() else np.nan,
                    "within_view_event_minus_nonevent": float(score[ev].mean() - score[non].mean()) if non.any() else np.nan,
                    "within_view_ratio": float(score[ev].mean() / score[non].mean()) if non.any() and abs(score[non].mean()) > 1e-12 else np.nan,
                })
                hm = halo[start:end]
                clean = ~(halo[start:end] | event[start:end])
                if hm.any():
                    rows.append({
                        "dataset": dataset,
                        "family": family_of(base),
                        "base": base,
                        "condition": cond,
                        "view": i,
                        "structure": f"{kind}_halo",
                        "event_fraction": float(hm.mean()),
                        "event_fraction_bin": bucket,
                        "event_mean": float(score[hm].mean()),
                        "non_event_mean": float(score[clean].mean()) if clean.any() else np.nan,
                        "within_view_event_minus_nonevent": float(score[hm].mean() - score[clean].mean()) if clean.any() else np.nan,
                        "within_view_ratio": float(score[hm].mean() / score[clean].mean()) if clean.any() and abs(score[clean].mean()) > 1e-12 else np.nan,
                    })
    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail
    # First collapse views/conditions within base, then give each base equal weight.
    numeric = ["event_fraction", "event_mean", "non_event_mean", "within_view_event_minus_nonevent", "within_view_ratio"]
    per_base = detail.groupby(
        ["dataset", "family", "base", "structure", "event_fraction_bin"],
        dropna=False,
    )[numeric].mean().reset_index()
    out = []
    for keys, sub in per_base.groupby(
        ["dataset", "family", "structure", "event_fraction_bin"], dropna=False, sort=True
    ):
        for metric in numeric:
            v = sub[metric].dropna().to_numpy(float)
            if len(v):
                lo, hi = boot_mean(v)
                out.append({
                    **dict(zip(["dataset", "family", "structure", "event_fraction_bin"], keys)),
                    "metric": metric,
                    "mean": float(v.mean()),
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                    "n_base": len(v),
                    "n_view_condition_rows": int(len(detail[
                        (detail.dataset == keys[0])
                        & (detail.family == keys[1])
                        & (detail.structure == keys[2])
                        & (detail.event_fraction_bin == keys[3])
                    ])),
                })
    return pd.DataFrame(out)


def process_family_table(frame, dataset):
    base_table = base_metric_table(frame, dataset)
    chosen = base_table[
        base_table.group.isin(("WS", "S"))
        & base_table.method.isin((
            "BASE_LMP", "BASE_P", "NUM_knn1_m4", "ZFUSE_NUM",
            "STITCHED_PRESERVE_DET_TRIM_NUM", "PRESERVE_VIEWEX_DET_TRIM_NUM",
        ))
        & base_table.metric.isin((
            "weak_local_ap", "weak_recall_1pct", "strong_coverage_1pct",
            "shift128_inner64_coverage_1pct", "far_point_1pct",
            "fa_ep_per_1k_1pct",
        ))
    ]
    return summarize_base_values(
        chosen, ["dataset", "family", "group", "method", "metric"]
    )


def main():
    if (HERE / "run_manifest.json").exists() or any(HERE.glob("*.csv")):
        raise FileExistsError(f"refusing to overwrite existing analysis outputs: {HERE}")
    datasets = load_datasets()
    all_legal, all_bases, all_matched, all_mask, all_scale = [], [], [], [], []
    all_decomp, all_views, all_family = [], [], []
    input_files = [
        STAGE3 / "harness/s3_eval.py",
        ROOT / "research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/s2_harness.py",
        ROOT / "research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/followup2/run_part_a.py",
        ROOT / "research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/score_block_d.py",
        ROOT / "research/core_synthesis_2026_12_02/agents/H3_headroom/analyze_headroom.py",
        STAGE3 / "cache/conf2.npz",
    ]
    # DEV inputs are read-only pre-existing score archives + metadata.
    h3 = E.H3
    i102 = E.I102
    input_files.extend(sorted((h3 / "input_meta").glob("*.json")))
    input_files.extend(sorted(i102.joinpath("results/factorial").glob("*.npz")))

    for dataset, (items, labels) in datasets.items():
        print(f"[{dataset}] evaluating {len(items)} cached conditions", flush=True)
        frame, taus, kept, methods, summary = eval_dataset(dataset, items, labels)
        all_legal.append(summary)
        base_table = base_metric_table(frame, dataset)
        all_bases.append(base_table)
        all_family.append(process_family_table(frame, dataset))

        pair_rows = []
        for group in ("WS", "S"):
            for metric in (
                "weak_local_ap", "weak_recall_1pct", "strong_coverage_1pct",
                "shift128_inner64_coverage_1pct", "far_point_1pct",
                "fa_ep_per_1k_1pct", "vus_pr",
            ):
                for a, b in (
                    ("STITCHED_PRESERVE_DET_TRIM_NUM", "ZFUSE_NUM"),
                    ("PRESERVE_VIEWEX_DET_TRIM_NUM", "STITCHED_PRESERVE_DET_TRIM_NUM"),
                    ("STITCHED_PRESERVE_DET_TRIM_NUM", "BASE_LMP"),
                    ("ZFUSE_NUM", "BASE_LMP"),
                    ("VIEWEX_NO_FALLBACK", "STITCHED_PRESERVE_DET_TRIM_NUM"),
                    ("VIEWEX_FROZEN_SCALE", "PRESERVE_VIEWEX_DET_TRIM_NUM"),
                ):
                    vals = paired_base_deltas(
                        base_table[
                            (base_table.group == group) & (base_table.metric == metric)
                        ],
                        ["dataset", "group", "metric", "method"],
                        a,
                        b,
                    )
                    if not vals.empty:
                        pair_rows.append(vals)
        # Full factorial contrast table at base unit.
        factor_summary = summarize_base_values(
            base_table[
                base_table.group.isin(("WS", "S"))
                & base_table.method.str.startswith("F_")
                & base_table.metric.isin((
                    "weak_local_ap", "weak_recall_1pct", "strong_coverage_1pct",
                    "shift128_inner64_coverage_1pct", "far_point_1pct",
                    "fa_ep_per_1k_1pct", "vus_pr",
                ))
            ],
            ["dataset", "family", "group", "method", "metric"],
        )
        pair_rows.append(factor_summary)
        all_factor_parts = pair_rows
        all_decomp.extend(all_factor_parts)

        raw_point, point_curve = run_matched_curves(dataset, kept, labels)
        all_matched.append(point_curve)
        mask_diag = long_mask_and_oracle(dataset, items, labels, kept, taus)
        if not mask_diag.empty:
            all_mask.append(mask_diag)
        all_scale.append(scale_mad_table(dataset, items, labels))
        decomp, score_decomp = short_viewex_decomp(dataset, items, labels, kept, taus)
        decomp.to_csv(HERE / f"{dataset.lower()}_short_viewex_decomposition_conditions.csv", index=False)
        score_decomp.to_csv(HERE / f"{dataset.lower()}_short_viewex_score_components.csv", index=False)
        all_views.append(view_structure(dataset, items, labels))

        # Factor-route parity checks are useful safeguards against reimplementing Stage 2.
        parity = []
        for (base, cond, _method), score in kept.items():
            for factor_name, stage_name in (
                ("F_RZ_MEAN_P1_V0", "STITCHED_PRESERVE_DET_TRIM_NUM"),
                ("F_RZ_MEAN_P1_V1", "PRESERVE_VIEWEX_DET_TRIM_NUM"),
            ):
                if factor_name in methods and stage_name in methods:
                    delta = np.max(np.abs(score - kept[(base, cond, stage_name)])) if _method == factor_name else None
                    if delta is not None:
                        if delta > 1e-10:
                            raise AssertionError(
                                f"factor parity failed: {dataset}/{base}/{cond}/"
                                f"{factor_name} vs {stage_name}: {delta}"
                            )
                        parity.append({
                            "dataset": dataset,
                            "base": base,
                            "condition": cond,
                            "factor": factor_name,
                            "stage2": stage_name,
                            "max_abs_score_diff": float(delta),
                        })
        pd.DataFrame(parity).to_csv(HERE / f"{dataset.lower()}_score_parity.csv", index=False)

    legal = pd.concat(all_legal, ignore_index=True)
    legal.to_csv(HERE / "legal_outer_lobo_summary.csv", index=False)
    bases = pd.concat(all_bases, ignore_index=True)
    bases.to_csv(HERE / "legal_outer_lobo_per_base.csv", index=False)
    matched = pd.concat(all_matched, ignore_index=True)
    matched.to_csv(HERE / "matched_fp_curves.csv", index=False)
    if all_mask:
        mask_df = pd.concat(all_mask, ignore_index=True)
        mask_df.to_csv(HERE / "long_mask_oracle_diagnostics.csv", index=False)
    scale_df = pd.concat(all_scale, ignore_index=True)
    scale_df.to_csv(HERE / "per_series_mad_ratios.csv", index=False)
    factors = pd.concat(all_decomp, ignore_index=True)
    factors.to_csv(HERE / "factorial_and_paired_contrasts.csv", index=False)
    family = pd.concat(all_family, ignore_index=True)
    family.to_csv(HERE / "process_family_summary.csv", index=False)
    views = [x for x in all_views if not x.empty]
    if views:
        pd.concat(views, ignore_index=True).to_csv(HERE / "per_view_structure_summary.csv", index=False)

    manifest = {
        "agent": "S3_DIAG",
        "execution_model_reported": "openai/gpt-6-luna variant xhigh (user-designated execution model; runtime model identity not independently queryable)",
        "date": "2026-12-05",
        "analysis": "post-hoc failure diagnosis on exposed DEV6 and CONF2 caches; no encoding or training",
        "n_forward": 0,
        "datasets": {
            name: {
                "n_items": len(items),
                "n_bases": len(E.bases_of(items)),
                "items_sha256": hashlib.sha256(
                    b"".join(
                        np.ascontiguousarray(it["lmp_views"]).view(np.uint8).tobytes()
                        for _, it in sorted(items.items())
                    )
                ).hexdigest(),
            }
            for name, (items, _labels) in datasets.items()
        },
        "bootstrap": {"draws": BOOT_N, "seed": BOOT_SEED},
        "sham_seed": SHAM_SEED,
        "matched_fp_targets": {
            "event_exterior_point_far": [0.002, 0.005, 0.01, 0.02, 0.04, 0.06],
            "false_episodes_per_1k": [0.10, 0.25, 0.50, 1.0, 1.5, 2.0, 3.0],
        },
        "inputs_sha256": {str(p): sha_file(p) for p in input_files},
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": importlib.metadata.version("scipy"),
            "scikit_learn": importlib.metadata.version("scikit-learn"),
        },
    }
    outputs = sorted(p for p in HERE.iterdir() if p.is_file() and p.name != "run_manifest.json")
    manifest["outputs_sha256"] = {p.name: sha_file(p) for p in outputs}
    (HERE / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "outputs": len(outputs) + 1,
        "legal_rows": len(legal),
        "matched_curve_rows": len(matched),
        "mask_rows": sum(len(x) for x in all_mask),
        "scale_rows": len(scale_df),
        "manifest": str(HERE / "run_manifest.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
