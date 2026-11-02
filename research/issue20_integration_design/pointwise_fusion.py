"""Synthetic-only pointwise fusion probe; not a benchmark or real-data claim."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

_HERE = Path(__file__).resolve().parent
_SIM_PATH = _HERE / "simulate.py"
_spec = importlib.util.spec_from_file_location("issue20_frozen_simulate", _SIM_PATH)
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)

TRAIN_SEEDS = tuple(range(310000, 310016))
VALIDATION_SEEDS = tuple(range(320000, 320006))
TEST_SEEDS = tuple(range(330000, 330012))
FAMILIES = tuple(sim.FAMILIES)
CONTROLS = tuple(sim.CONTROLS)
WIDTHS = tuple(sim.WIDTHS)
VALID = slice(sim.FLANK + 32, sim.LENGTH - sim.FLANK - 32)
METHODS = ("local_raw", "global_union", "conditional_union", "continuous_max",
           "local_conditional_union", "local_only", "local_global_head",
           "local_conditional_head", "full_head")
HEAD_FEATURES = {"local_only": (0,), "local_global_head": (0, 1, 2, 3),
                 "local_conditional_head": (0, 4, 5, 6), "full_head": tuple(range(7))}
MODEL_CONFIG = {"max_iter": 100, "max_leaf_nodes": 15, "learning_rate": .1,
                "l2_regularization": 1., "early_stopping": False,
                "random_state": 20261025}


def _realization(seed: int, family: str):
    return sim.make_realization(seed, family)


def _raw_channels(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Return aligned [local, global(3), conditional(3)] continuous scores."""
    values, reference = np.asarray(values), np.asarray(reference)
    cols = [sim._local_residual(values, WIDTHS[-1])]
    for variant in ("global", "conditional"):
        for width in WIDTHS:
            model = sim.fit_model(reference, width, variant)
            cols.append(sim.score_windows(model, values, variant))
    scores = np.column_stack(cols)
    expected = len(values) - 2 * (sim.FLANK + 32)
    if scores.shape != (expected, 7) or not np.isfinite(scores).all():
        raise ValueError(f"unaligned or nonfinite channels: {scores.shape}, expected {(expected, 7)}")
    return scores


def _transform(raw: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    z = (np.asarray(raw) - mu) / np.maximum(sd, 1e-6)
    return np.sign(z) * np.log1p(np.abs(z))


def _calibration_params(cal_raw: np.ndarray):
    values = np.asarray(cal_raw)
    return values.mean(axis=0), np.maximum(values.std(axis=0), 1e-6)


def _tail(values: np.ndarray, cal: np.ndarray) -> np.ndarray:
    a = np.asarray(cal)
    return (1 + np.sum(a[None, :] >= np.asarray(values)[:, None], axis=1)) / (len(a) + 1)


def _threshold(scores: np.ndarray, alpha: float = .01) -> float:
    return float(np.quantile(np.asarray(scores), 1 - alpha, method="higher"))


def _model():
    return HistGradientBoostingClassifier(**MODEL_CONFIG)


def _fit_heads(x: np.ndarray, y: np.ndarray):
    heads = {}
    y = np.asarray(y, dtype=np.int8)
    weights = np.where(y == 1, len(y) / (2 * max(int(y.sum()), 1)),
                       len(y) / (2 * max(int((y == 0).sum()), 1)))
    for name, indices in HEAD_FEATURES.items():
        head = _model()
        head.fit(x[:, indices], y, sample_weight=weights)
        heads[name] = (head, indices)
    return heads


def _scores(raw: np.ndarray, transformed: np.ndarray, heads, cal_raw: np.ndarray):
    p = {"local_raw": raw[:, 0]}
    for label, indices in (("global_union", (1, 2, 3)),
                           ("conditional_union", (4, 5, 6))):
        branch = np.column_stack([_tail(raw[:, i], cal_raw[:, i]) for i in indices])
        p[label] = -np.log(np.maximum(np.minimum(1., len(indices) * np.min(branch, axis=1)),
                                      np.finfo(float).tiny))
    z = (raw - cal_raw.mean(axis=0)) / np.maximum(cal_raw.std(axis=0), 1e-6)
    # Frozen raw standardized max: no per-test rank transform.
    p["continuous_max"] = np.max(z[:, :4], axis=1)
    all_branch = np.column_stack([_tail(raw[:, 0], cal_raw[:, 0]),
        *[_tail(raw[:, i], cal_raw[:, i]) for i in (4, 5, 6)]])
    p["local_conditional_union"] = -np.log(np.maximum(np.minimum(1., 4 * np.min(all_branch, axis=1)),
                                                       np.finfo(float).tiny))
    for name, (head, indices) in heads.items():
        p[name] = head.predict_proba(transformed[:, indices])[:, 1]
    return p


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _event_hit_fraction(labels: np.ndarray, scores: np.ndarray, alpha: float = .01):
    y, s = np.asarray(labels, dtype=bool), np.asarray(scores)
    changes = np.diff(np.r_[False, y, False].astype(int))
    events = list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))
    top = np.argsort(-s, kind="stable")[:max(1, int(np.ceil(len(s) * alpha)))]
    return (sum(bool(np.any(np.isin(np.arange(lo, hi), top))) for lo, hi in events) /
            len(events)) if events else None


def run(output_dir: Path | None = None):
    """Run fixed synthetic splits. Refuses overwrite; caller freezes protocol first."""
    threadpool_limits(limits=4)
    output_dir = output_dir or (_HERE / "simulation_results" / "pointwise_final")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    manifest = {"phase": "scores_only", "labels_read_for_metrics": False,
                "scope": "synthetic-only; same-distribution transfer; no real-data or novelty claim",
                "control_scope": "all four control families, including unseen_regime and drift, appear in training for every seed; test controls are new realizations with a new reference bank, not unseen mechanisms or OOD tests",
                "train_seeds": TRAIN_SEEDS, "validation_seeds": VALIDATION_SEEDS,
                "test_seeds": TEST_SEEDS, "families": FAMILIES, "controls": CONTROLS,
                "feature_channels": ["local", "global_w1", "global_w17", "global_w65",
                                     "conditional_w1", "conditional_w17", "conditional_w65"],
                "feature_definition": "pointwise raw scores; standardize on independent normal calibration, floor std at 1e-6, signed log1p(abs(z)); no clipping",
                "model_config": MODEL_CONFIG, "methods": METHODS,
                "cpu_thread_limit": 4,
                "balanced_point_class_sample_weights": True,
                "source_sha256": _digest(Path(__file__)), "frozen_simulate_sha256": _digest(_SIM_PATH),
                "frozen_protocol_sha256": _digest(_HERE / "POINTWISE_PROTOCOL.md"),
                "validation_role": "diagnostic only; no model selection"}
    (output_dir / "pre_run_manifest.json").write_text(json.dumps(manifest, indent=2))

    # Each seed has its own reference and normal-calibration streams.
    cal_by_seed, ref_by_seed, scale_by_seed = {}, {}, {}
    train_x, train_y = [], []
    for seed in TRAIN_SEEDS:
        sim._DESCRIPTOR_CACHE.clear()
        ref_by_seed[seed] = sim.make_normal_series(seed + 1_000_000, 2048)
        cal = sim.make_normal_series(seed + 2_000_000, 1024)
        cal_by_seed[seed] = _raw_channels(cal, ref_by_seed[seed])
        scale_by_seed[seed] = _calibration_params(cal_by_seed[seed])
    for seed in TRAIN_SEEDS:
        family = FAMILIES[(seed - TRAIN_SEEDS[0]) % len(FAMILIES)]
        for label in (family, *CONTROLS):
            realization = _realization(seed, label)
            raw = _raw_channels(realization.values, ref_by_seed[seed])
            mu, sd = scale_by_seed[seed]
            train_x.append(_transform(raw, mu, sd))
            train_y.append(realization.labels[VALID])
    x_train, y_train = np.concatenate(train_x), np.concatenate(train_y)
    heads = _fit_heads(x_train, y_train)
    model_path = output_dir / "heads.pkl"
    model_path.write_bytes(pickle.dumps(heads, protocol=pickle.HIGHEST_PROTOCOL))

    # Score-only artifacts are written one seed at a time for recoverability.
    score_rows = []
    for split in ("validation", "test"):
        seeds = VALIDATION_SEEDS if split == "validation" else TEST_SEEDS
        for seed in seeds:
            sim._DESCRIPTOR_CACHE.clear()
            reference = sim.make_normal_series(seed + 1_000_000, 2048)
            cal_values = sim.make_normal_series(seed + 2_000_000, 1024)
            cal_raw = _raw_channels(cal_values, reference)
            mu, sd = _calibration_params(cal_raw)
            tc = _transform(cal_raw, mu, sd)
            cal_scores = {name: [] for name in METHODS}
            cal_preds = _scores(cal_raw, tc, heads, cal_raw)
            for name in METHODS:
                cal_scores[name] = cal_preds[name]
            thresholds = {name: _threshold(cal_scores[name]) for name in METHODS}
            for family in ((*FAMILIES, *CONTROLS) if split != "train" else ()):
                realization = _realization(seed, family)
                raw = _raw_channels(realization.values, reference)
                tx = _transform(raw, mu, sd)
                scores = _scores(raw, tx, heads, cal_raw)
                for method in METHODS:
                    score_rows.append({"split": split, "seed": seed, "family": family,
                                       "method": method, "scores": scores[method].tolist(),
                                       "threshold": thresholds[method],
                                       "labels": realization.labels[VALID].tolist()})
            seed_path = output_dir / f"{split}_{seed}_scores.json"
            seed_rows = [r for r in score_rows if r["split"] == split and r["seed"] == seed]
            seed_path.write_text(json.dumps(seed_rows, separators=(",", ":")))
    score_path = output_dir / "scores_and_labels.json"
    score_path.write_text(json.dumps(score_rows, separators=(",", ":")))
    score_manifest = {"phase": "scores_saved_before_metrics", "model_sha256": _digest(model_path),
                      "scores_sha256": _digest(score_path), "rows": len(score_rows),
                      "train_rows": int(len(y_train)), "train_positive_rows": int(y_train.sum()),
                      "calibration_rule": "per-seed normal calibration 99th percentile method=higher, strict score > threshold",
                      "elapsed_seconds": time.perf_counter() - started}
    (output_dir / "scores_manifest.json").write_text(json.dumps(score_manifest, indent=2))
    metrics = evaluate(score_path)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def evaluate(score_path: Path, thresholds: dict[str, float] | None = None):
    """Metrics are computed only after the score manifest and score file exist."""
    rows = json.loads(Path(score_path).read_text())
    by = {}
    for row in rows:
        y, s, method = np.asarray(row["labels"], dtype=bool), np.asarray(row["scores"]), row["method"]
        key = (row["split"], row["family"], method)
        hit_fraction = _event_hit_fraction(y, s)
        threshold = row["threshold"] if "threshold" in row else (thresholds or {})[method]
        recall = float(y[s > threshold].sum() / y.sum()) if y.any() else None
        by.setdefault(key, []).append({"seed": row["seed"], "ap": float(average_precision_score(y, s)) if y.any() else None,
            "event_top1_fraction": hit_fraction,
            "point_recall_at_cal_alpha": recall,
            "alarm_fraction": float(np.mean(s > threshold)),
            "normal_fpr": float(np.mean(s[~y] > threshold)) if (~y).any() else 0.})
    def mean(split, family, method, field):
        vals = [x[field] for (sp, fa, me), xs in by.items() if sp == split and fa == family and me == method for x in xs]
        vals = [value for value in vals if value is not None]
        return float(np.mean(vals)) if vals else None
    interval = ("level", "inversion", "frequency", "repeated", "omission")
    macro = lambda method: float(np.mean([mean("test", f, method, "ap") for f in interval]))
    full_macro, cont_macro = macro("full_head"), macro("continuous_max")
    controls_fpr = {f: mean("test", f, "full_head", "normal_fpr") for f in CONTROLS}
    clean_regime_mean = float(np.mean([mean("test", f, "full_head", "alarm_fraction")
                                       for f in ("clean", "regime")]))
    gates = {"full_minus_continuous_max_interval_macro": full_macro - cont_macro,
             "full_minus_local_spike_ap": mean("test", "point", "full_head", "ap") - mean("test", "point", "local_raw", "ap"),
             "full_minus_local_global_head_interval_macro": full_macro - macro("local_global_head"),
             "full_minus_local_conditional_head_interval_macro": full_macro - macro("local_conditional_head"),
             "control_fpr_by_family": controls_fpr,
             "all_controls_fpr_le_003": all(v <= .03 for v in controls_fpr.values()),
             "clean_regime_mean_alarm_fraction": clean_regime_mean,
             "core_gates_pass": full_macro - cont_macro >= .03 and
                mean("test", "point", "full_head", "ap") - mean("test", "point", "local_raw", "ap") >= -.02 and
                clean_regime_mean <= .03,
             "context_value_flag": full_macro - macro("local_global_head") >= .02}
    gates["decision"] = "EXPLORATORY_POINTWISE_SIGNAL" if gates["core_gates_pass"] else "POINTWISE_STOP"
    def per_family(split):
        return {f: {m: {"ap": mean(split, f, m, "ap"),
                                  "event_top1_fraction": mean(split, f, m, "event_top1_fraction"),
                                  "point_recall_at_cal_alpha": mean(split, f, m, "point_recall_at_cal_alpha"),
                                  "alarm_fraction": mean(split, f, m, "alarm_fraction"),
                                  "normal_fpr": mean(split, f, m, "normal_fpr")} for m in METHODS} for f in (*FAMILIES, *CONTROLS)}
    per_seed = [{"split": split, "seed": record["seed"], "family": family, "method": method,
                 **{key: record[key] for key in ("ap", "event_top1_fraction", "point_recall_at_cal_alpha", "alarm_fraction", "normal_fpr")}}
                for (split, family, method), records in by.items() for record in records]
    return {"scope": "synthetic same-distribution transfer only; all controls were represented in training; validation diagnostic; no novelty or real-data proof",
            "per_family": per_family("test"),
            "validation_per_family": per_family("validation"),
            "per_seed": per_seed,
            "gates": gates}


if __name__ == "__main__":
    run()
