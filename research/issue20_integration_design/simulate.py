"""Synthetic-only mechanism prototype; not a benchmark or reproduction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import NamedTuple

import numpy as np
from scipy.fft import rfft
from sklearn.metrics import average_precision_score

SEEDS = tuple(range(202610250, 202610262))
REFERENCE_SEEDS = tuple(range(202611000, 202611012))
CALIBRATION_SEEDS = tuple(range(202612000, 202612012))
REGIME_CONTROL_SEEDS = tuple(range(202613250, 202613262))
WIDTHS = (1, 17, 65)
FLANK = 32
BANK_MAX = 512
K_RETRIEVE = 32
K_CENTER = 3
LENGTH = 1024
FAMILIES = ("point", "level", "inversion", "frequency", "repeated", "omission")
CONTROLS = ("clean", "regime", "unseen_regime", "drift")
_DESCRIPTOR_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}


class Realization(NamedTuple):
    values: np.ndarray
    labels: np.ndarray
    family: str = "clean"


def _bins(x: np.ndarray, count: int = 8) -> np.ndarray:
    return np.array([part.mean() for part in np.array_split(np.asarray(x), min(count, len(x)))])


def _fft_bands(x: np.ndarray) -> np.ndarray:
    power = np.abs(rfft(np.asarray(x) - np.mean(x))) ** 2
    bands = np.array_split(power[1:], 3)
    return np.log1p([part.mean() if part.size else 0.0 for part in bands])


def context_descriptor(left: np.ndarray, center: np.ndarray, right: np.ndarray,
                       use_fft: bool = True) -> np.ndarray:
    """Describe only flanks; center is accepted to make leakage testable."""
    del center
    parts = [np.array([left.mean(), left.std(), right.mean(), right.std()]),
             _bins(left), _bins(right)]
    if use_fft and min(len(left), len(right)) >= 17:
        parts.extend((_fft_bands(left), _fft_bands(right)))
    return np.concatenate(parts)


def center_descriptor(center: np.ndarray, use_fft: bool = True) -> np.ndarray:
    parts = [np.array([center.mean(), center.std()]), _bins(center)]
    if use_fft and len(center) >= 17:
        parts.append(_fft_bands(center))
    return np.concatenate(parts)


def _background(rng: np.random.Generator, length: int, unseen: bool = False) -> np.ndarray:
    t = np.arange(length)
    phase = rng.uniform(0, 2 * np.pi)
    regime = (np.arange(length) // 128) % 2
    amp = np.where(regime == 0, 0.7, 1.4)
    if unseen:
        amp = np.where(regime == 0, 1.9, 2.3)
    periodic = amp * (np.sin(2 * np.pi * t / 32 + phase) +
                      0.45 * np.sin(2 * np.pi * t / 64 + phase / 2))
    eps = rng.normal(0, 0.12, length)
    noise = np.empty(length)
    noise[0] = eps[0]
    for i in range(1, length):
        noise[i] = eps[i] + 0.1 * noise[i - 1]
    return periodic + noise


def make_normal_series(seed: int, length: int = LENGTH, mode: str = "normal") -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = _background(rng, length, unseen=(mode == "unseen"))
    if mode == "drift":
        x += np.linspace(0, 1.5, length)
    return x


def make_realization(seed: int, family: str) -> Realization:
    rng = np.random.default_rng(seed)
    # Keep anomaly families on a paired shared background. The second clean
    # control is a distinct same-process realization, not a duplicate row.
    x = _background(np.random.default_rng(seed + 3000)
                    if family == "regime" else rng, LENGTH)
    y = np.zeros(LENGTH, dtype=np.int8)
    if family == "clean":
        pass
    elif family == "regime":
        # Naturally occurring regime boundary; no injected event.
        pass
    elif family == "unseen_regime":
        x = _background(rng, LENGTH, unseen=True)
    elif family == "drift":
        x += np.linspace(0, 1.5, LENGTH)
    elif family == "point":
        i = 400
        x[i] += 5.0
        y[i] = 1
    elif family in ("level", "inversion", "frequency", "repeated", "omission"):
        spans = [(400, 448)] if family not in ("frequency", "omission") else (
            [(400, 464)] if family == "frequency" else [(400, 432)])
        if family == "repeated":
            spans = [(320, 344), (440, 464), (560, 584)]
        for lo, hi in spans:
            y[lo:hi] = 1
            if family == "level":
                x[lo:hi] += 2.5
            elif family == "inversion":
                x[lo:hi] = -x[lo:hi]
            elif family == "frequency":
                t = np.arange(hi - lo)
                x[lo:hi] = 1.1 * np.sin(2 * np.pi * t / 11) + rng.normal(0, 0.12, hi - lo)
            elif family == "repeated":
                x[lo:hi] += 2.0
            elif family == "omission":
                # The flanks retain the periodic phase; center replaces expected pulse.
                x[lo:hi] = np.median(x[lo - 48:lo - 32])
    else:
        raise ValueError(f"unknown family: {family}")
    return Realization(x, y, family)


def _window_parts(x: np.ndarray, center: int, width: int):
    half = width // 2
    lo, hi = center - half, center - half + width
    return x[lo - FLANK:lo], x[lo:hi], x[hi:hi + FLANK]


def _descriptor_rows(x: np.ndarray, width: int, use_fft: bool, centers=None):
    x = np.asarray(x)
    if centers is None:
        centers = range(FLANK + 32, len(x) - FLANK - 32)
    center_key = (centers.start, centers.stop, centers.step) if isinstance(centers, range) else tuple(centers)
    key = (hashlib.sha256(x.tobytes()).digest(), x.shape, x.dtype.str,
           width, use_fft, center_key)
    cached = _DESCRIPTOR_CACHE.get(key)
    if cached is not None:
        return cached
    parts = [_window_parts(x, c, width) for c in centers]
    contexts = np.asarray([context_descriptor(left, center, right, use_fft=use_fft)
                           for left, center, right in parts])
    centers_out = np.asarray([center_descriptor(center, use_fft=use_fft)
                              for _, center, _ in parts])
    _DESCRIPTOR_CACHE[key] = (contexts, centers_out)
    return contexts, centers_out


def _standardize_fit(a: np.ndarray):
    mu = a.mean(axis=0)
    sd = np.maximum(a.std(axis=0), 1e-6)
    return mu, sd


def _distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum(0, (a * a).sum(axis=1)[:, None] + (b * b).sum(axis=1)[None, :] - 2 * a @ b.T)


def fit_model(reference: np.ndarray, width: int, variant: str = "conditional"):
    use_fft = variant != "time_only"
    contexts, centers = _descriptor_rows(np.asarray(reference), width, use_fft)
    contexts, centers = contexts[::4][:BANK_MAX], centers[::4][:BANK_MAX]
    cmu, csd = _standardize_fit(contexts)
    zmu, zsd = _standardize_fit(centers)
    return {"width": width, "variant": variant, "context": (contexts - cmu) / csd,
            "center": (centers - zmu) / zsd, "cmu": cmu, "csd": csd,
            "zmu": zmu, "zsd": zsd}


def _local_residual(x: np.ndarray, width: int) -> np.ndarray:
    # One common center index set; median neighborhood has fixed width 29.
    out = []
    for c in range(FLANK + 32, len(x) - FLANK - 32):
        window = x[c - 14:c + 15]
        out.append(abs(x[c] - np.median(window)))
    return np.asarray(out)


def score_windows(model, series: np.ndarray, variant: str = "conditional") -> np.ndarray:
    x = np.asarray(series)
    contexts, centers = _descriptor_rows(x, model["width"], variant != "time_only")
    qctx = (contexts - model["cmu"]) / model["csd"]
    qcen = (centers - model["zmu"]) / model["zsd"]
    if variant == "residual":
        return _local_residual(x, model["width"])
    if variant == "fusion":
        # Raw branch combination is deferred to calibrated p-value fusion in run().
        return _score_branch(model, qctx, qcen, "conditional")
    if variant == "global":
        d = _distance(qcen, model["center"])
        return np.sqrt(np.partition(d, K_CENTER - 1, axis=1)[:, :K_CENTER]).mean(axis=1)
    if variant == "random":
        rng = np.random.default_rng(8128)
        idx = rng.choice(len(model["center"]), size=min(K_RETRIEVE, len(model["center"])), replace=False)
        d = _distance(qcen, model["center"][idx])
        return np.sqrt(np.partition(d, min(K_CENTER, d.shape[1]) - 1, axis=1)[:, :K_CENTER]).mean(axis=1)
    return _score_branch(model, qctx, qcen, "conditional")


def _score_branch(model, qctx, qcen, mode):
    dctx = _distance(qctx, model["context"])
    chosen = np.argpartition(dctx, min(K_RETRIEVE, dctx.shape[1]) - 1, axis=1)[:, :K_RETRIEVE]
    dcenter = _distance(qcen, model["center"])
    selected = np.take_along_axis(dcenter, chosen, axis=1)
    return np.sqrt(np.partition(selected, K_CENTER - 1, axis=1)[:, :K_CENTER]).mean(axis=1)


def empirical_tail_p(value: float, calibration: np.ndarray) -> float:
    return (1 + int(np.count_nonzero(np.asarray(calibration) >= value))) / (len(calibration) + 1)


def _event_metrics(pvalues, labels, alpha=0.01):
    labels = np.asarray(labels, dtype=bool)
    scores = -np.log(np.maximum(np.asarray(pvalues), np.finfo(float).tiny))
    top_n = max(1, int(np.ceil(len(scores) * alpha)))
    top = np.argsort(-scores, kind="stable")[:top_n]
    changes = np.diff(np.r_[False, labels, False].astype(int))
    intervals = list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))
    hits = sum(bool(labels[lo:hi][np.isin(np.arange(lo, hi), top)].any()) for lo, hi in intervals)
    return {"ap": float(average_precision_score(labels, scores)) if labels.any() else None,
            "event_hit_top1pct": hits,
            "event_hit_fraction_top1pct": hits / len(intervals) if intervals else None,
            "point_recall_at_cal_alpha": float(labels[np.asarray(pvalues) <= alpha].sum() / labels.sum()) if labels.any() else 0.0,
            "normal_fpr": float((np.asarray(pvalues)[~labels] <= alpha).mean()) if (~labels).any() else 0.0,
            "alarm_fraction": float((np.asarray(pvalues) <= alpha).mean())}


def _source_digest() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _manifest():
    probe = make_normal_series(REFERENCE_SEEDS[0], 2048)
    dims = {str(w): {"context": int(_descriptor_rows(probe, w, True)[0].shape[1]),
                     "center": int(_descriptor_rows(probe, w, True)[1].shape[1]),
                     "time_only_context": int(_descriptor_rows(probe, w, False)[0].shape[1]),
                     "time_only_center": int(_descriptor_rows(probe, w, False)[1].shape[1])}
            for w in WIDTHS}
    return {"seeds": SEEDS, "reference_seeds": REFERENCE_SEEDS,
            "calibration_seeds": CALIBRATION_SEEDS, "widths": WIDTHS,
            "flank": FLANK, "common_valid_centers": [64, LENGTH - 65],
            "bank_stride": 4, "bank_max": BANK_MAX,
            "k_retrieve": K_RETRIEVE, "k_center": K_CENTER, "length": LENGTH,
            "families": FAMILIES, "controls": CONTROLS,
            "descriptor_dimensions": dims,
            "descriptor_definition": "up to8 equal-width bin means + mean/std per segment; center excludes flank features; nonDC rFFT power split into3 equal bins, log1p mean power included for segment width>=17; standardized by reference mean/std floor1e-6",
            "offline_notes": "Uses future flanks and whole-sequence top1% ranks; no causal latency claim. Contextual omission is a synthetic periodic-suppression proxy, not a counterfactual event-semantic task.",
            "control_regime_seeds": REGIME_CONTROL_SEEDS,
            "split_sha256": {"reference": hashlib.sha256(np.asarray(REFERENCE_SEEDS, dtype="int64").tobytes()).hexdigest(),
                             "calibration": hashlib.sha256(np.asarray(CALIBRATION_SEEDS, dtype="int64").tobytes()).hexdigest(),
                             "test": hashlib.sha256(np.asarray(SEEDS, dtype="int64").tobytes()).hexdigest(),
                             "regime_control": hashlib.sha256(np.asarray(REGIME_CONTROL_SEEDS, dtype="int64").tobytes()).hexdigest()},
            "source_sha256": _source_digest(),
            "note": "Synthetic mechanism prototype only; empirical tail p values do not have a finite-sample guarantee for serially dependent windows."}


def run(output_dir: Path | None = None):
    output_dir = output_dir or Path(__file__).parent / "simulation_results"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = _manifest()
    (output_dir / "pre_run_manifest.json").write_text(json.dumps(manifest, indent=2))
    started = time.perf_counter()
    branches = ("conditional", "global", "random", "time_only")
    records = []
    for seed, refseed, calseed in zip(SEEDS, REFERENCE_SEEDS, CALIBRATION_SEEDS):
        _DESCRIPTOR_CACHE.clear()
        reference = make_normal_series(refseed, 2048)
        calibration = make_normal_series(calseed, LENGTH)
        tests = {f: make_realization(seed, f) for f in (*FAMILIES, *CONTROLS)}
        models = { (branch, width): fit_model(reference, width, branch)
                   for branch in branches for width in WIDTHS }
        cal_raw = {key: score_windows(model, calibration, key[0])
                   for key, model in models.items()}
        local_cal = _local_residual(calibration, WIDTHS[-1])

        def calibrated(values, cal):
            return np.asarray([empirical_tail_p(float(v), cal) for v in values])

        for family, realization in tests.items():
            labels = realization.labels[FLANK + 32:len(realization.values) - FLANK - 32]
            branch_p = {}
            branch_raw = {}
            for branch in branches:
                ps, raws = [], []
                for width in WIDTHS:
                    raw = score_windows(models[(branch, width)], realization.values, branch)
                    raws.append(raw)
                    ps.append(calibrated(raw, cal_raw[(branch, width)]))
                branch_raw[branch] = raws
                branch_p[branch] = np.minimum(1.0, len(WIDTHS) * np.min(ps, axis=0))
                records.append({"seed": seed, "family": family, "method": branch,
                                **_event_metrics(branch_p[branch], labels)})

            local = _local_residual(realization.values, WIDTHS[-1])
            local_p = calibrated(local, local_cal)
            records.append({"seed": seed, "family": family, "method": "local_residual",
                            **_event_metrics(local_p, labels)})
            fused_p = np.minimum(1.0, 4 * np.minimum(local_p, np.min(
                [calibrated(raw, cal_raw[("conditional", width)])
                 for raw, width in zip(branch_raw["conditional"], WIDTHS)], axis=0)))
            records.append({"seed": seed, "family": family, "method": "local_conditional_union",
                            **_event_metrics(fused_p, labels)})

            # Explicit simple uncalibrated rank/max comparator, thresholded at its
            # independent clean-calibration 99th percentile for FPR/recall reporting.
            ranks = [np.argsort(np.argsort(raw, kind="stable"), kind="stable") / len(raw)
                     for raw in (*branch_raw["conditional"], local)]
            rank_score = np.maximum.reduce(ranks)
            cal_ranks = [np.argsort(np.argsort(raw, kind="stable"), kind="stable") / len(raw)
                         for raw in (*[cal_raw[("conditional", w)] for w in WIDTHS], local_cal)]
            rank_cal = np.maximum.reduce(cal_ranks)
            rank_p = calibrated(rank_score, rank_cal)
            records.append({"seed": seed, "family": family, "method": "rank_max",
                            **_event_metrics(rank_p, labels)})

        # Fixed 5% point contamination stress on reference only; same cal/test.
        contaminated = reference.copy()
        contam_rng = np.random.default_rng(refseed + 99)
        idx = contam_rng.choice(len(contaminated), size=int(.05 * len(contaminated)), replace=False)
        contaminated[idx] += 5.0
        for family, realization in tests.items():
            labels = realization.labels[FLANK + 32:len(realization.values) - FLANK - 32]
            for width in WIDTHS:
                clean_model = models[("conditional", width)]
                dirty_model = fit_model(contaminated, width, "conditional")
                dirty_raw = score_windows(dirty_model, realization.values, "conditional")
                dirty_cal = score_windows(dirty_model, calibration, "conditional")
                clean_raw = score_windows(clean_model, realization.values, "conditional")
                clean_cal = cal_raw[("conditional", width)]
                records.append({"seed": seed, "family": family, "method": "conditional_clean_ref_stress_pair",
                                "width": width, **_event_metrics(calibrated(clean_raw, clean_cal), labels)})
                records.append({"seed": seed, "family": family, "method": "conditional_contaminated_ref",
                                "width": width, **_event_metrics(calibrated(dirty_raw, dirty_cal), labels)})
                # Shuffle the context-to-center association while preserving bank marginals.
                shuffled = dict(clean_model)
                perm = np.random.default_rng(refseed + width).permutation(len(clean_model["center"]))
                shuffled["center"] = clean_model["center"][perm]
                shuffled_raw = score_windows(shuffled, realization.values, "conditional")
                shuffled_cal = score_windows(shuffled, calibration, "conditional")
                records.append({"seed": seed, "family": family, "method": "conditional_shuffled_pairing",
                                "width": width, **_event_metrics(calibrated(shuffled_raw, shuffled_cal), labels)})
    elapsed = time.perf_counter() - started
    ap = lambda method, fam: float(np.mean([r["ap"] for r in records
        if r["method"] == method and r["family"] == fam and r["ap"] is not None]))
    interval_families = ("level", "inversion", "frequency", "repeated", "omission")
    lift = {fam: ap("local_conditional_union", fam) - ap("local_residual", fam)
            for fam in interval_families}
    gate = {"integrated_lift_by_family": lift,
            "integrated_lift_ge_005_count": sum(v >= .05 for v in lift.values()),
            "spike_ap_delta_vs_local": ap("local_conditional_union", "point") - ap("local_residual", "point"),
            "control_alarm_fraction_by_family": {fam: float(np.mean([r["alarm_fraction"] for r in records
                if r["method"] == "local_conditional_union" and r["family"] == fam])) for fam in CONTROLS},
            "conditional_lift_vs_random_macro": float(np.mean([ap("conditional", f) - ap("random", f) for f in interval_families])),
            "conditional_lift_vs_global_macro": float(np.mean([ap("conditional", f) - ap("global", f) for f in interval_families]))}
    gate["decision"] = "SIMULATION_MECHANISM_SIGNAL" if (
        gate["integrated_lift_ge_005_count"] >= 2 and gate["spike_ap_delta_vs_local"] >= -.02 and
        np.mean(list(gate["control_alarm_fraction_by_family"].values())) <= .03 and
        gate["conditional_lift_vs_random_macro"] >= .02 and gate["conditional_lift_vs_global_macro"] >= .02
    ) else "SIMULATION_REFRAME"
    config = {"elapsed_seconds": elapsed, "records": len(records),
              "gate_summary": gate, "source_sha256": _source_digest()}
    (output_dir / "rows.json").write_text(json.dumps(records, indent=2))
    (output_dir / "run_summary.json").write_text(json.dumps(config, indent=2))
    import csv
    fields = list(dict.fromkeys(key for record in records for key in record))
    with (output_dir / "rows.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    return records, {**manifest, **config}


if __name__ == "__main__":
    run()
