#!/usr/bin/env python3
"""DEV-only, zero-encode local-boundary detector analysis for H3.

Uses only the six explicitly exposed DEV bases, cached visual scores, and the
existing deterministic numeric scorer. It never enumerates or accesses CONFIRM.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/kuo/Desktop/code/tsrd-core")
OUT = ROOT / "research/core_synthesis_2026_12_02/agents/H3_headroom"
I102 = Path("/Users/kuo/Desktop/code/tsrd-i102/research/i102_temporal_evidence_attribution_2026_12_01")
I96 = ROOT / "research/i96_r1_temporal_refinement_2026_11_27"
I94_CODE = I96 / "code/vendor_i94"
sys.path.insert(0, str(OUT))
import analyze_headroom as h  # noqa: E402

T = h.T
BASES = list(h.BASES)
X_ARMS = ("TILE_P", "NUM_knn1_m4", "BASE_P")
READOUTS = ("LMP_OEWK", "BASE_P")
MARGINS = (0, 8)
SCORE_CONTROLS = ("BASE_LMP", "BASE_P", "ZFUSE", "JOINT_P", "TILE_P", "NUM_knn1_m4")
ORACLE_CONTROLS = (
    "OR_FULL_LMP_OEWK_m0_refc",
    "OR_FULL_LMP_OEWK_m8_refc",
    "OR_FULL_BASE_P_m0_refc",
    "OR_FULL_BASE_P_m8_refc",
    "OR_DET_LMP_OEWK_m8_refc",
    "OR_DET_BASE_P_m8_refc",
)
PAIR_CONTROLS = SCORE_CONTROLS + ORACLE_CONTROLS
W_ONLY_ARMS = ("BASE_LMP", "BASE_P", "TILE_P", "NUM_knn1_m4")
BOOT = h.BOOT
BOOT_SEED = h.BOOT_SEED
DETECT_FAR = 0.001
EVAL_FAR = 0.01


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strict_runs(points: np.ndarray) -> list[tuple[int, int]]:
    """Maximal consecutive runs of strict-threshold exceedance points."""
    idx = np.flatnonzero(points)
    if not idx.size:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1) + 1
    return [
        (int(part[0]), int(part[-1]) + 1)
        for part in np.split(idx, cuts)
        if part.size
    ]


def expand_points(points: np.ndarray, margin: int) -> np.ndarray:
    """Union of closed +/-margin neighborhoods around all true points."""
    delta = np.zeros(T + 1, dtype=np.int32)
    for idx in np.flatnonzero(points):
        delta[max(0, idx - margin)] += 1
        delta[min(T, idx + margin + 1)] -= 1
    return np.cumsum(delta[:-1]) > 0


def trim_lmp_runs(
    lmp_runs: list[tuple[int, int]],
    x_points: np.ndarray,
    margin: int,
) -> tuple[np.ndarray, int, int]:
    """Keep only the outermost X-hit interval (+/-margin) inside each LMP run."""
    mask = np.zeros(T, dtype=bool)
    supported = 0
    unsupported = 0
    for start, end in lmp_runs:
        hits = np.flatnonzero(x_points[start:end]) + start
        if not hits.size:
            unsupported += 1
            continue
        supported += 1
        lo = max(0, int(hits[0]) - margin)
        hi = min(T, int(hits[-1]) + margin + 1)
        mask[lo:hi] = True
    return mask, supported, unsupported


def event_mask(labels: dict) -> np.ndarray:
    strong = h.span(labels, "strong")
    assert strong is not None
    return h.event_zone(strong, 8)


def mask_quality(mask: np.ndarray, labels: dict) -> dict:
    target = event_mask(labels)
    tp = int((mask & target).sum())
    fp = int((mask & ~target).sum())
    fn = int((target & ~mask).sum())
    return {
        "target_pm8_points": int(target.sum()),
        "mask_points": int(mask.sum()),
        "mask_tp": tp,
        "mask_fp": fp,
        "mask_fn": fn,
        "mask_precision": tp / max(tp + fp, 1),
        "mask_recall": tp / max(tp + fn, 1),
        "event_hit": bool(mask[h.span(labels, "strong")[0]:h.span(labels, "strong")[1]].any()),
    }


def draw_base_signs(base: str, meta: dict) -> tuple[int, int, float, float, float]:
    gen, seed_text = base.split("_", 1)
    seed = int(seed_text)
    base_meta = meta[base]["N0"]["meta"]
    g = h.dev_rng(seed, f"{gen}:pos")
    cw = 4 * int(g.integers(150, 211)) + int(base_meta["ph"])
    side = int(g.choice([-1, 1]))
    sign_w = float(g.choice([-1.0, 1.0]))
    sign_s = float(g.choice([-1.0, 1.0]))
    assert cw == int(base_meta["c_w"]) and side == int(base_meta["side"])
    return cw, side, sign_w, sign_s, float(base_meta["R_b"])


def raw_series(base: str, cond: str, meta: dict) -> np.ndarray:
    """Reconstruct only named exposed DEV fixture conditions, with no labels in scoring."""
    if cond.startswith(("S|", "WS|")):
        return h.raw_event_series(base, cond, meta[base]["N0"]["meta"])
    gen, seed_text = base.split("_", 1)
    seed = int(seed_text)
    if cond == "N0":
        return h.base_series(gen, seed)
    if cond == "N1":
        return h.base_series(gen, seed, namespace="ref")
    x = h.base_series(gen, seed)
    cw, _side, sign_w, sign_s, rb = draw_base_signs(base, meta)
    if cond.startswith("W|"):
        spec = cond.split("|", 1)[1]
        length = int(re.search(r"\d+", spec).group())
        start = cw - length // 2
        amp = float(re.search(r"_a([0-9.]+)", spec).group(1))
        x[start:start + length] += sign_w * amp * rb * h.event_shape(spec)
        return x
    if cond in ("BEN_LVL", "BEN_AMP"):
        p = int(meta[base][cond]["meta"]["p_ben"])
        if cond == "BEN_LVL":
            x[p:] += sign_s * 0.8 * rb
        else:
            x[p:] = x[p] + 2.0 * (x[p:] - x[p])
        return x
    raise ValueError(f"unsupported exposed DEV condition: {base}|{cond}")


def numeric_knn_score(base: str, cond: str, meta: dict) -> np.ndarray:
    raw = raw_series(base, cond, meta)
    return h.pn.knn_profile(h.pn.prep(raw), 4, 1)


def summary_rows(rows: list[dict], group_keys: tuple[str, ...]) -> pd.DataFrame:
    out = []
    df = pd.DataFrame(rows)
    groups = [("ALL", df)] if not group_keys else []
    if group_keys:
        for key, sub in df.groupby(list(group_keys), sort=True, dropna=False):
            key = key if isinstance(key, tuple) else (key,)
            groups.append((key, sub))
    for group_value, sub in groups:
        if sub.empty:
            continue
        for method, method_rows in sub.groupby("method", sort=True):
            for metric, metric_rows in method_rows.groupby("metric", sort=True):
                per_base = metric_rows.groupby("base", sort=True)["value"].mean()
                vals = per_base.to_numpy(dtype=float)
                if len(vals) == 0:
                    continue
                lo, hi = h.bootstrap_mean(vals, BOOT_SEED)
                row = dict(method=method, metric=metric, mean=float(vals.mean()),
                           ci95_lo=lo, ci95_hi=hi, n_base=len(vals))
                if group_keys:
                    for key, value in zip(group_keys, group_value):
                        row[key] = value
                out.append(row)
    return pd.DataFrame(out)


def paired_rows(rows: list[dict], new_methods: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for group in ("WS", "S"):
        sub = df[df["group"] == group]
        metrics = sorted(set(sub["metric"]))
        for treatment in new_methods:
            for control in PAIR_CONTROLS:
                for metric in metrics:
                    v = sub[(sub["metric"] == metric) & sub["method"].isin((treatment, control))]
                    pivot = v.groupby(["base", "method"], sort=True)["value"].mean().unstack("method")
                    if treatment not in pivot or control not in pivot:
                        continue
                    pair = pivot[[treatment, control]].dropna()
                    if len(pair) < 2:
                        continue
                    delta = (pair[treatment] - pair[control]).to_numpy(dtype=float)
                    lo, hi = h.bootstrap_mean(delta, BOOT_SEED)
                    out.append(dict(
                        group=group,
                        method=treatment,
                        control=control,
                        metric=metric,
                        mean_diff=float(delta.mean()),
                        ci95_lo=lo,
                        ci95_hi=hi,
                        n_pos=int((delta > 0).sum()),
                        n_neg=int((delta < 0).sum()),
                        n_base=len(delta),
                    ))
    return pd.DataFrame(out)


def main() -> None:
    meta = {
        p.stem: json.loads(p.read_text())
        for p in sorted((OUT / "input_meta").glob("*.json"))
    }
    assert sorted(meta) == sorted(BASES)
    phase_dir = I102 / "results/factorial"
    i1_dir = I102 / "results/i1/factorial"
    phase = {b: np.load(phase_dir / f"{b}.npz", allow_pickle=False) for b in BASES}
    i1 = {b: np.load(i1_dir / f"{b}.npz", allow_pickle=False) for b in BASES}
    eval_df = pd.read_csv(I96 / "results/dev/eval_all.csv.gz")
    eval_df = eval_df[eval_df.base.isin(BASES)].copy()

    allowed_conds = {}
    for base in BASES:
        allowed_conds[base] = sorted(
            c for c in meta[base]
            if c in ("N0", "N1", "BEN_LVL", "BEN_AMP")
            or c.startswith(("W|", "S|", "WS|"))
        )
        assert all(meta[base][c]["meta"]["split"] == "DEV" for c in allowed_conds[base])
        assert sum(c.startswith("S|") or c.startswith("WS|") for c in allowed_conds[base]) == 18
        assert sum(c.startswith("W|") for c in allowed_conds[base]) == 2

    # Score vectors for only these six DEV bases and explicitly listed conditions.
    scores: dict[tuple[str, str, str], np.ndarray] = {}
    labels: dict[tuple[str, str], dict] = {}
    cond_info: dict[tuple[str, str], dict] = {}
    numeric_score_hashes = []
    for base in BASES:
        for cond in allowed_conds[base]:
            p = cond.split("|")
            kind = p[0]
            if kind in ("S", "WS"):
                labels[(base, cond)] = meta[base][cond]["labels"]
                cond_info[(base, cond)] = dict(
                    group=kind,
                    pos=p[-1],
                    strong=p[-2],
                )
            elif kind == "W":
                labels[(base, cond)] = meta[base][cond]["labels"]
                cond_info[(base, cond)] = dict(group="W", weak=p[1])
            elif cond in ("N0", "N1"):
                labels[(base, cond)] = meta[base][cond]["labels"]
                cond_info[(base, cond)] = dict(group=cond)
            else:
                labels[(base, cond)] = meta[base][cond]["labels"]
                cond_info[(base, cond)] = dict(group="BEN")

            a = phase[base]
            lmp = h.stitch(a[f"self|OEWK|LMP_OEWK|{cond}"])
            base_p = h.stitch(a[f"self|OEWK|BASE_P|{cond}"])
            tile = h.stitch(a[f"self|OEWK|TILE_P|{cond}"])
            joint = h.stitch(a[f"self|OEWK|JOINT_P|{cond}"])
            scores[(base, cond, "BASE_LMP")] = lmp
            scores[(base, cond, "BASE_P")] = base_p
            scores[(base, cond, "TILE_P")] = tile
            scores[(base, cond, "JOINT_P")] = joint
            scores[(base, cond, "ZFUSE")] = 0.5 * (h.robust_z(lmp) + h.robust_z(tile))
            num = numeric_knn_score(base, cond, meta)
            scores[(base, cond, "NUM_knn1_m4")] = num
            numeric_score_hashes.append(dict(
                base=base, cond=cond,
                score_sha256=h.sha_array(num),
            ))

    # Compute detector thresholds independently for each held-out base.
    detector_tau: dict[tuple[str, str], float] = {}
    threshold_rows = []
    for held in BASES:
        for x_arm in ("BASE_LMP",) + X_ARMS:
            calib = [
                scores[(base, cond, x_arm)]
                for base in BASES if base != held
                for cond in ("N0", "N1")
            ]
            tau = h.threshold_from(calib, DETECT_FAR)
            detector_tau[(held, x_arm)] = tau
            threshold_rows.append(dict(
                held_base=held,
                detector=x_arm,
                far=DETECT_FAR,
                tau=tau,
                n_calibration_series=len(calib),
                n_calibration_points=sum(len(x) for x in calib),
                calibration="other five DEV bases x N0,N1",
            ))

    # Score thresholds for oracle readouts are also LOBO 1% N0/N1 thresholds.
    readout_tau: dict[tuple[str, str], float] = {}
    for held in BASES:
        for readout, arm in (("LMP_OEWK", "BASE_LMP"), ("BASE_P", "BASE_P")):
            calib = [
                scores[(base, cond, arm)]
                for base in BASES if base != held
                for cond in ("N0", "N1")
            ]
            readout_tau[(held, readout)] = h.threshold_from(calib, EVAL_FAR)

    def archived_tau(base: str, cond: str, arm: str) -> float:
        hit = eval_df[
            (eval_df.base == base)
            & (eval_df.cond == cond)
            & (eval_df.arm == arm)
        ]
        assert len(hit) == 1, (base, cond, arm, len(hit))
        return float(hit.iloc[0]["tau@0.01"])

    condition_rows = []
    diagnostics = []
    output_methods: set[str] = set()
    local_methods: list[str] = []
    w_only_rows = []

    # Event-condition score rows: all requested baseline controls, the matching
    # full/detection oracles, and each local-boundary method on both readouts.
    for base in BASES:
        for cond in allowed_conds[base]:
            info = cond_info[(base, cond)]
            lb = labels[(base, cond)]
            if info["group"] == "W":
                for arm in W_ONLY_ARMS:
                    tau = archived_tau(base, cond, arm)
                    met = h.metric_values(scores[(base, cond, arm)], lb, tau, 1.0)
                    if "weak_recall_1pct" in met:
                        w_only_rows.append(dict(
                            base=base, cond=cond, method=arm,
                            weak=info["weak"], metric="weak_recall_1pct",
                            value=float(met["weak_recall_1pct"]),
                        ))
                continue
            if info["group"] not in ("S", "WS"):
                continue

            # Existing baselines retain their published LOBO thresholds.
            for arm in SCORE_CONTROLS:
                tau = archived_tau(base, cond, arm)
                met = h.metric_values(scores[(base, cond, arm)], lb, tau, 1.0)
                method = arm
                output_methods.add(method)
                for metric, value in met.items():
                    if np.isfinite(value):
                        condition_rows.append(dict(
                            base=base, cond=cond, group=info["group"],
                            method=method, metric=metric, value=float(value),
                        ))

            strong = h.span(lb, "strong")
            assert strong is not None
            true_masks = {m: h.event_zone(strong, m) for m in MARGINS}
            lmp_score = scores[(base, cond, "BASE_LMP")]
            lmp_points = lmp_score > detector_tau[(base, "BASE_LMP")]
            lmp_runs = strict_runs(lmp_points)
            original = {
                "LMP_OEWK": lmp_score,
                "BASE_P": scores[(base, cond, "BASE_P")],
            }
            repaired = {
                "LMP_OEWK": h.stitch(i1[base][f"i1xr|LMP_OEWK|{cond}"]),
                "BASE_P": h.stitch(i1[base][f"i1xr|BASE_P|{cond}"]),
            }
            for readout in READOUTS:
                arm = "BASE_LMP" if readout == "LMP_OEWK" else "BASE_P"
                n0 = scores[(base, "N0", arm)]
                norm_iqr = float(np.quantile(n0, .75) - np.quantile(n0, .25))
                tau = readout_tau[(base, readout)]

                # OR_FULL references retained for paired comparison; label masks
                # are never used by the local-boundary detector.
                for margin in MARGINS:
                    full_score = original[readout].copy()
                    full_score[~true_masks[margin]] = repaired[readout][~true_masks[margin]]
                    full_method = f"OR_FULL_{readout}_m{margin}_refc"
                    output_methods.add(full_method)
                    for metric, value in h.metric_values(full_score, lb, tau, norm_iqr).items():
                        if np.isfinite(value):
                            condition_rows.append(dict(
                                base=base, cond=cond, group=info["group"],
                                method=full_method, metric=metric, value=float(value),
                            ))

                # OR_DET comparator: BASE_LMP LOBO 99.9% points, +/-8 dilation.
                det_mask = expand_points(lmp_points, 8)
                det_score = original[readout].copy()
                if lmp_points.any():
                    det_score[~det_mask] = repaired[readout][~det_mask]
                det_method = f"OR_DET_{readout}_m8_refc"
                output_methods.add(det_method)
                for metric, value in h.metric_values(det_score, lb, tau, norm_iqr).items():
                    if np.isfinite(value):
                        condition_rows.append(dict(
                            base=base, cond=cond, group=info["group"],
                            method=det_method, metric=metric, value=float(value),
                        ))

                for x_arm in X_ARMS:
                    x_score = scores[(base, cond, x_arm)]
                    x_points = x_score > detector_tau[(base, x_arm)]
                    x_runs = strict_runs(x_points)
                    for detector in ("DET_LOC", "DET_TRIM"):
                        for margin in MARGINS:
                            if detector == "DET_LOC":
                                mask = expand_points(x_points, margin)
                                gate_runs = len(x_runs)
                                supported_runs = len(x_runs)
                                unsupported_runs = 0
                                # No local trigger => keep the original score,
                                # matching the fixed no-trigger OR_DET policy.
                                trigger = bool(x_points.any())
                            else:
                                mask, supported_runs, unsupported_runs = trim_lmp_runs(
                                    lmp_runs, x_points, margin
                                )
                                gate_runs = len(lmp_runs)
                                # No LMP gate trigger => preserve the original.
                                # An unsupported LMP run is left outside the
                                # preserved mask and therefore uses c-tilde.
                                trigger = bool(lmp_points.any())

                            quality = mask_quality(mask, lb)
                            diagnostic = dict(
                                base=base, cond=cond, group=info["group"],
                                detector=detector, x_arm=x_arm, score_readout=readout,
                                margin=margin,
                                tau_x_99_9=detector_tau[(base, x_arm)],
                                tau_lmp_99_9=detector_tau[(base, "BASE_LMP")],
                                x_high_points=int(x_points.sum()),
                                x_high_runs=len(x_runs),
                                lmp_high_points=int(lmp_points.sum()),
                                lmp_high_runs=gate_runs,
                                supported_runs=supported_runs,
                                unsupported_runs=unsupported_runs,
                                repair_applied=trigger,
                            ) | quality
                            diagnostics.append(diagnostic)

                            candidate = original[readout].copy()
                            if trigger:
                                candidate[~mask] = repaired[readout][~mask]
                            method = f"{detector}_{x_arm}_{readout}_m{margin}_refc"
                            local_methods.append(method)
                            output_methods.add(method)
                            metrics = h.metric_values(candidate, lb, tau, norm_iqr)
                            for metric, value in metrics.items():
                                if np.isfinite(value):
                                    condition_rows.append(dict(
                                        base=base, cond=cond, group=info["group"],
                                        method=method, metric=metric, value=float(value),
                                    ))

    # Deduplicate the method registry (same names are repeated by base/condition).
    local_methods = sorted(set(local_methods))
    condition_df = pd.DataFrame(condition_rows)
    condition_df.to_csv(OUT / "local_boundary_condition_metrics.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUT / "local_boundary_mask_diagnostics.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(OUT / "local_boundary_thresholds.csv", index=False)
    pd.DataFrame(numeric_score_hashes).to_csv(OUT / "local_boundary_numeric_score_hashes.csv", index=False)

    absolute = summary_rows(condition_rows, ("group",))
    absolute.to_csv(OUT / "local_boundary_metric_summary.csv", index=False)
    paired = paired_rows(condition_rows, local_methods)
    paired.to_csv(OUT / "local_boundary_paired_deltas.csv", index=False)
    margin_rows = []
    for detector in ("DET_LOC", "DET_TRIM"):
        for x_arm in X_ARMS:
            for readout in READOUTS:
                m0 = f"{detector}_{x_arm}_{readout}_m0_refc"
                m8 = f"{detector}_{x_arm}_{readout}_m8_refc"
                for group in ("WS", "S"):
                    sub = condition_df[
                        (condition_df["group"] == group)
                        & (condition_df["method"].isin((m0, m8)))
                    ]
                    for metric in sorted(set(sub["metric"])):
                        values = sub[sub["metric"] == metric].groupby(
                            ["base", "method"], sort=True
                        )["value"].mean().unstack("method")
                        if m0 not in values or m8 not in values:
                            continue
                        pair = values[[m0, m8]].dropna()
                        if len(pair) < 2:
                            continue
                        delta = (pair[m8] - pair[m0]).to_numpy(dtype=float)
                        lo, hi = h.bootstrap_mean(delta, BOOT_SEED)
                        margin_rows.append(dict(
                            group=group,
                            detector=detector,
                            x_arm=x_arm,
                            score_readout=readout,
                            contrast="m8_minus_m0",
                            metric=metric,
                            mean_diff=float(delta.mean()),
                            ci95_lo=lo,
                            ci95_hi=hi,
                            n_pos=int((delta > 0).sum()),
                            n_neg=int((delta < 0).sum()),
                            n_base=len(delta),
                        ))
    pd.DataFrame(margin_rows).to_csv(OUT / "local_boundary_margin_deltas.csv", index=False)

    # Mask quality is descriptive per condition, with uncertainty still
    # bootstrapped over base means as in the main H3 report.
    diag_rows = []
    for row in diagnostics:
        for metric in ("mask_precision", "mask_recall", "event_hit", "mask_points"):
            diag_rows.append(dict(
                base=row["base"], group=row["group"],
                method=f'{row["detector"]}_{row["x_arm"]}_m{row["margin"]}',
                metric=metric,
                value=float(row[metric]),
            ))
    mask_summary = summary_rows(diag_rows, ("group",))
    mask_summary.to_csv(OUT / "local_boundary_mask_summary.csv", index=False)

    # No-c-tilde trigger counts are measured before margin expansion. For a
    # trimmed detector, "trigger segments" are LMP runs with at least one X hit.
    trigger_rows = []
    trigger_summary_rows = []
    no_cft_kinds = ("N0", "N1", "W", "BEN")
    for base in BASES:
        for cond in allowed_conds[base]:
            kind = cond.split("|", 1)[0]
            if kind not in ("N0", "N1", "W", "BEN_LVL", "BEN_AMP"):
                continue
            group = "BEN" if kind.startswith("BEN_") else kind
            lmp = scores[(base, cond, "BASE_LMP")]
            lmp_points = lmp > detector_tau[(base, "BASE_LMP")]
            lmp_runs = strict_runs(lmp_points)
            for x_arm in X_ARMS:
                x_points = scores[(base, cond, x_arm)] > detector_tau[(base, x_arm)]
                x_runs = strict_runs(x_points)
                supported = sum(bool(np.any(x_points[a:b])) for a, b in lmp_runs)
                unsupported = len(lmp_runs) - supported
                for detector, trigger_n, gate_n, support_n, unsupported_n in (
                    ("DET_LOC", len(x_runs), len(x_runs), len(x_runs), 0),
                    ("DET_TRIM", supported, len(lmp_runs), supported, unsupported),
                ):
                    trigger_rows.append(dict(
                        base=base, cond=cond, kind=group, detector=detector,
                        x_arm=x_arm, trigger_segments=trigger_n,
                        lmp_gate_segments=gate_n,
                        supported_segments=support_n,
                        unsupported_segments=unsupported_n,
                        raw_x_high_points=int(x_points.sum()),
                        raw_lmp_high_points=int(lmp_points.sum()),
                    ))
    trigger_df = pd.DataFrame(trigger_rows)
    trigger_df.to_csv(OUT / "local_boundary_no_ctilde_triggers.csv", index=False)
    for (detector, x_arm), sub in trigger_df.groupby(["detector", "x_arm"], sort=True):
        for kind, kind_rows in list(sub.groupby("kind", sort=True)) + [("NO_CFT_TOTAL", sub)]:
            trigger_n = int(kind_rows.trigger_segments.sum())
            gate_n = int(kind_rows.lmp_gate_segments.sum())
            support_n = int(kind_rows.supported_segments.sum())
            unsupported_n = int(kind_rows.unsupported_segments.sum())
            n_conditions = len(kind_rows)
            any_n = int((kind_rows.trigger_segments > 0).sum())
            trigger_summary_rows.append(dict(
                detector=detector, x_arm=x_arm, kind=kind,
                n_conditions=n_conditions,
                conditions_with_trigger=any_n,
                condition_trigger_rate=any_n / max(n_conditions, 1),
                total_trigger_segments=trigger_n,
                mean_trigger_segments=trigger_n / max(n_conditions, 1),
                lmp_gate_segments=gate_n,
                supported_segments=support_n,
                unsupported_segments=unsupported_n,
                total_raw_x_high_points=int(kind_rows.raw_x_high_points.sum()),
                total_raw_lmp_high_points=int(kind_rows.raw_lmp_high_points.sum()),
            ))
    pd.DataFrame(trigger_summary_rows).to_csv(OUT / "local_boundary_trigger_summary.csv", index=False)

    # W-only weak sensitivity, using each baseline's existing LOBO 1% threshold.
    wdf = pd.DataFrame(w_only_rows)
    wdf.to_csv(OUT / "w_only_weak_recall_conditions.csv", index=False)
    w_summary = []
    for arm in W_ONLY_ARMS:
        for group, subset in [("W", wdf[wdf.method == arm])]:
            per_base = subset.groupby("base", sort=True)["value"].mean()
            lo, hi = h.bootstrap_mean(per_base.to_numpy(), BOOT_SEED)
            w_summary.append(dict(
                group=group, method=arm, metric="weak_recall_1pct",
                mean=float(per_base.mean()), ci95_lo=lo, ci95_hi=hi,
                n_base=len(per_base), n_condition=len(subset),
            ))
        for weak, subset in wdf[wdf.method == arm].groupby("weak", sort=True):
            per_base = subset.groupby("base", sort=True)["value"].mean()
            lo, hi = h.bootstrap_mean(per_base.to_numpy(), BOOT_SEED)
            w_summary.append(dict(
                group=f"W|weak={weak}", method=arm, metric="weak_recall_1pct",
                mean=float(per_base.mean()), ci95_lo=lo, ci95_hi=hi,
                n_base=len(per_base), n_condition=len(subset),
            ))
    pd.DataFrame(w_summary).to_csv(OUT / "w_only_weak_recall.csv", index=False)
    w_only_contrasts = []
    full_ws = condition_df[
        (condition_df["group"] == "WS")
        & (condition_df["method"] == "OR_FULL_LMP_OEWK_m8_refc")
        & (condition_df["metric"] == "weak_recall_1pct")
    ].groupby("base", sort=True)["value"].mean()
    for arm in W_ONLY_ARMS:
        w_per_base = wdf[wdf["method"] == arm].groupby("base", sort=True)["value"].mean()
        paired_base_delta = (w_per_base - full_ws).dropna()
        delta = paired_base_delta.to_numpy(dtype=float)
        lo, hi = h.bootstrap_mean(delta, BOOT_SEED)
        w_only_contrasts.append(dict(
            contrast=f"W_only_{arm}_minus_OR_FULL_LMP_m8_WS",
            method=arm,
            control="OR_FULL_LMP_OEWK_m8_refc",
            metric="weak_recall_1pct",
            mean_diff=float(delta.mean()),
            ci95_lo=lo,
            ci95_hi=hi,
            n_pos=int((delta > 0).sum()),
            n_neg=int((delta < 0).sum()),
            n_base=len(delta),
            note="Base-matched descriptive contrast across different condition sets; not a condition-level causal estimate.",
        ))
    pd.DataFrame(w_only_contrasts).to_csv(OUT / "w_only_vs_or_full_paired.csv", index=False)

    hashed_inputs = [
        Path(__file__),
        OUT / "analyze_headroom.py",
        I102 / "PROTOCOL_I1.md",
        I96 / "results/dev/eval_all.csv.gz",
        I94_CODE / "i94_eval.py",
        I94_CODE / "p2x_numeric.py",
    ]
    hashed_inputs += sorted((OUT / "input_meta").glob("*.json"))
    hashed_inputs += [phase_dir / f"{b}.npz" for b in BASES]
    hashed_inputs += [i1_dir / f"{b}.npz" for b in BASES]
    input_hashes = [
        dict(path=str(path), sha256=sha_file(path), bytes=path.stat().st_size)
        for path in hashed_inputs
    ]
    pd.DataFrame(input_hashes).to_csv(OUT / "local_boundary_input_hashes.csv", index=False)

    output_names = [
        "local_boundary_condition_metrics.csv",
        "local_boundary_mask_diagnostics.csv",
        "local_boundary_thresholds.csv",
        "local_boundary_numeric_score_hashes.csv",
        "local_boundary_metric_summary.csv",
        "local_boundary_paired_deltas.csv",
        "local_boundary_margin_deltas.csv",
        "local_boundary_mask_summary.csv",
        "local_boundary_no_ctilde_triggers.csv",
        "local_boundary_trigger_summary.csv",
        "w_only_weak_recall.csv",
        "w_only_weak_recall_conditions.csv",
        "w_only_vs_or_full_paired.csv",
        "local_boundary_input_hashes.csv",
    ]
    manifest = dict(
        analysis="H3 local-boundary detector addendum",
        no_new_encode=True,
        no_training=True,
        confirm_accessed=False,
        exploration_only=True,
        n_bases=len(BASES),
        bases=BASES,
        n_event_conditions=108,
        n_no_counterfactual_conditions=36,
        base_sampling_unit=True,
        x_arms=list(X_ARMS),
        score_readouts=list(READOUTS),
        margins=list(MARGINS),
        detector_threshold="Per-held-base LOBO 99.9th percentile over pooled N0/N1 score points from the other five DEV bases; strict >.",
        evaluation_threshold="Existing LOBO 1% normal thresholds for archived comparators; recomputed from other-five-base N0/N1 for OR readouts.",
        det_loc_rule="All X strict-threshold points, dilated +/-m; no X trigger => leave original score unchanged.",
        det_trim_rule="Take contiguous BASE_LMP strict-threshold runs; within each, retain the closed interval from first to last X strict-threshold point, expanded +/-m. A run without X support is unmasked. If BASE_LMP has no trigger, leave score unchanged.",
        score_repair="Preserve original score inside the final mask; replace outside by cached I1 c-tilde score with reference c, matching OR_DET. No new image/token/encoder work.",
        mask_quality_target="Strong event span +/-8; precision/recall are descriptive condition averages, summarized with base bootstrap.",
        no_ctilde_trigger_definition="N0/N1/W/BEN; all trigger segments are false for the strong-event detector. DET_LOC counts X exceedance runs; DET_TRIM counts BASE_LMP runs with local X support. Counts are before +/-m expansion.",
        bootstrap_draws=BOOT,
        bootstrap_seed=BOOT_SEED,
        numpy_version=np.__version__,
        n_condition_metric_rows=len(condition_df),
        n_mask_diagnostic_rows=len(diagnostics),
        n_paired_delta_rows=len(paired),
        input_hashes=input_hashes,
        output_hashes={
            name: sha_file(OUT / name)
            for name in output_names
        },
    )
    (OUT / "local_boundary_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "bases": len(BASES),
        "event_conditions": 108,
        "no_counterfactual_conditions": 36,
        "condition_metric_rows": len(condition_df),
        "mask_diagnostics": len(diagnostics),
        "paired_delta_rows": len(paired),
        "numeric_score_arrays": len(numeric_score_hashes),
    }, indent=2))


if __name__ == "__main__":
    main()
