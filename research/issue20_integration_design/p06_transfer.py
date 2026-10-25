"""Frozen-head synthetic transfer protocol; no fitting or training is permitted."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pickle
import platform
from pathlib import Path
from typing import NamedTuple

import numpy as np
import scipy
import sklearn
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
SIM_PATH = HERE / "simulate.py"
POINTWISE_PATH = HERE / "pointwise_fusion.py"
PROTOCOL_PATH = HERE / "P06_PROTOCOL.md"
EXPECTED_MODEL_SHA256 = "68eb90baa63cf6473d761f070913c5fba92c97350292e9d30558ada040ef8483"
TEST_SEEDS = tuple(range(340000, 340012))
FAMILIES = ("point", "level", "inversion", "frequency", "repeated", "omission")
CONTROLS = ("clean", "regime", "unseen_regime", "drift")
FORMAL_FAMILIES = (*FAMILIES, *CONTROLS)
METHODS = ("local_raw", "global_union", "conditional_union", "continuous_max",
           "local_conditional_union", "local_only", "local_global_head",
           "local_conditional_head", "full_head")
LENGTH = 1024
ALPHA = .01


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sim = _load_module("p06_frozen_simulate", SIM_PATH)
fusion = _load_module("p06_frozen_pointwise", POINTWISE_PATH)
VALID = fusion.VALID


class Stream(NamedTuple):
    values: np.ndarray
    labels: np.ndarray
    event_spans: tuple[tuple[int, int], ...]
    family: str


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_model(path: Path, expected_sha256: str = EXPECTED_MODEL_SHA256):
    payload = bytes(path) if isinstance(path, (bytes, bytearray)) else Path(path).read_bytes()
    actual = hashlib.sha256(payload).hexdigest()
    if actual.lower() != expected_sha256.lower():
        raise ValueError(f"model SHA-256 mismatch: expected {expected_sha256}, got {actual}")
    # The digest is checked before any pickle operation. The digest identifies the
    # previously reviewed immutable local artifact, not a general safe-pickle format.
    return pickle.loads(payload), actual


def draw_parameters(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    period = int(rng.choice((24, 48, 96)))
    return {"period": period, "second_period": 2 * period,
            "noise_sigma": float(rng.choice((.08, .25))),
            "dwell": int(rng.choice((96, 192))),
            "amp0": float(rng.uniform(.6, .9)), "amp1": float(rng.uniform(1.1, 1.6)),
            "rho": float(rng.uniform(0, .4)), "phase": float(rng.uniform(0, 2 * np.pi)),
            "drift_amount": float(rng.uniform(.5, 1.5))}


def periodic_component(params: dict, positions: np.ndarray) -> np.ndarray:
    p, q = params["period"], params["second_period"]
    t = np.asarray(positions)
    # Piecewise regime amplitude follows absolute stream position.
    regime = ((t // params["dwell"]) % 2) == 1
    amp = np.where(regime, params["amp1"], params["amp0"])
    phase = params["phase"]
    return amp * (np.sin(2 * np.pi * t / p + phase) +
                  .45 * np.sin(2 * np.pi * t / q + phase / 2))


def _noise(params: dict, rng: np.random.Generator, length: int = LENGTH) -> np.ndarray:
    eps = rng.normal(0, params["noise_sigma"], length)
    out = np.empty(length)
    out[0] = eps[0]
    for i in range(1, length):
        out[i] = eps[i] + params["rho"] * out[i - 1]
    return out


def make_background(params: dict, seed: int, *, length: int = LENGTH, reference: bool = False) -> np.ndarray:
    t = np.arange(length)
    rng = np.random.default_rng(seed)
    stream_params = {**params, "phase": float(rng.uniform(0, 2 * np.pi))}
    series = periodic_component(stream_params, t) + _noise(params, rng, length)
    if reference:
        # Reference/calibration use independent seed streams; this flag exists to
        # keep call sites explicit and does not change their generating law.
        return series
    return series


def stream_phase(seed: int) -> float:
    return float(np.random.default_rng(seed).uniform(0, 2 * np.pi))


def _intervals(rng: np.random.Generator, n: int, low: int, high: int,
               gap: int = 0) -> list[tuple[int, int]]:
    spans = []
    attempts = 0
    while len(spans) < n and attempts < 2000:
        attempts += 1
        width = int(rng.integers(low, high + 1))
        lo = int(rng.integers(128, LENGTH - 128 - width + 1))
        if all(lo >= hi + gap or lo + width <= old_lo - gap for old_lo, hi in spans):
            spans.append((lo, lo + width))
    if len(spans) != n:
        raise RuntimeError("could not sample nonoverlapping event intervals")
    return sorted(spans)


def make_stream(params: dict, seed: int, family: str) -> Stream:
    # Same-family arms share the exact normal background and event RNG is separate.
    test_rng = np.random.default_rng(seed + 4_000_000)
    test_params = {**params, "phase": float(test_rng.uniform(0, 2 * np.pi))}
    x = periodic_component(test_params, np.arange(LENGTH)) + _noise(params, test_rng)
    rng = np.random.default_rng(seed + 5_000_000)
    labels = np.zeros(LENGTH, dtype=np.int8)
    spans: list[tuple[int, int]] = []
    if family in ("point",):
        lo = int(rng.integers(128, LENGTH - 128))
        magnitude = float(rng.uniform(3, 8) * params["noise_sigma"])
        x[lo] += rng.choice((-1., 1.)) * magnitude
        spans = [(lo, lo + 1)]
    elif family in ("level", "inversion", "frequency", "omission"):
        lo, hi = _intervals(rng, 1, 16, 96)[0]
        spans = [(lo, hi)]
        if family == "level":
            x[lo:hi] += rng.choice((-1., 1.)) * rng.uniform(2, 6) * params["noise_sigma"]
        elif family == "inversion":
            x[lo:hi] = -x[lo:hi]
        elif family == "frequency":
            factor = float(rng.choice((.5, 1.5)))
            t = np.arange(lo, hi)
            amp = np.where(((t // params["dwell"]) % 2) == 1, params["amp1"], params["amp0"])
            phase = test_params["phase"]
            changed = amp * (np.sin(2 * np.pi * t / (params["period"] * factor) + phase) +
                             .45 * np.sin(2 * np.pi * t / (params["second_period"] * factor) + phase / 2))
            original = periodic_component(test_params, t)
            x[lo:hi] = changed + x[lo:hi] - original
        else:
            x[lo:hi] -= periodic_component(test_params, np.arange(lo, hi))
    elif family == "repeated":
        spans = _intervals(rng, 3, 16, 48, gap=32)
        amplitude = rng.choice((-1., 1.)) * rng.uniform(2, 6) * params["noise_sigma"]
        for lo, hi in spans:
            x[lo:hi] += amplitude
    elif family == "clean":
        pass
    elif family == "regime":
        # Independent normal realization with the same process parameters.
        x = make_background(params, seed + 6_000_000)
    elif family == "unseen_regime":
        x = make_background({**params, "amp0": 1.5 * params["amp0"],
                             "amp1": 1.5 * params["amp1"]}, seed + 6_000_000)
    elif family == "drift":
        x += np.linspace(0, params["drift_amount"] * (params["amp0"] + params["amp1"]) / 2, LENGTH)
    else:
        raise ValueError(f"unknown family: {family}")
    for lo, hi in spans:
        labels[lo:hi] = 1
    return Stream(x, labels, tuple(spans), family)


def context_overlap(spans, centers, width: int) -> dict:
    anomaly = np.zeros(LENGTH, dtype=bool)
    for lo, hi in spans:
        anomaly[lo:hi] = True
    half = width // 2
    flank = []
    center = []
    for c in centers:
        left = anomaly[max(0, c - half - sim.FLANK):max(0, c - half)]
        right = anomaly[min(LENGTH, c - half + width):min(LENGTH, c - half + width + sim.FLANK)]
        flank.append(float(np.mean(np.r_[left, right])) if len(left) + len(right) else 0.)
        center_lo = max(0, c - half)
        center_hi = min(LENGTH, center_lo + width)
        center.append(bool(np.any(anomaly[center_lo:center_hi])))
    return {"flank_anomaly_fraction": float(np.mean(np.asarray(flank) > 0)) if flank else 0.,
            "flank_anomaly_point_fraction": float(np.mean(flank)) if flank else 0.,
            "center_contamination_fraction": float(np.mean(center)) if center else 0.}


def paired_flank_repair(observed: np.ndarray, clean_background: np.ndarray,
                        center: int, width: int = 65) -> np.ndarray:
    """Oracle-only diagnostic copy: substitute flanks while preserving center samples."""
    out = np.asarray(observed).copy()
    clean = np.asarray(clean_background)
    lo = center - width // 2
    hi = lo + width
    out[lo - sim.FLANK:lo] = clean[lo - sim.FLANK:lo]
    out[hi:hi + sim.FLANK] = clean[hi:hi + sim.FLANK]
    return out


def _conditional_center_score(model: dict, values: np.ndarray, center: int, width: int = 65) -> float:
    left, middle, right = sim._window_parts(values, center, width)
    context = sim.context_descriptor(left, middle, right, use_fft=True)
    center_desc = sim.center_descriptor(middle, use_fft=True)
    qctx = ((context - model["cmu"]) / model["csd"])[None, :]
    qcen = ((center_desc - model["zmu"]) / model["zsd"])[None, :]
    return float(sim._score_branch(model, qctx, qcen, "conditional")[0])


def oracle_context_rows(params: dict, seed: int, family: str, stream: Stream,
                        clean_background: np.ndarray, reference: np.ndarray,
                        scale_calibration: np.ndarray) -> list[dict]:
    """Fixed center-matched, oracle-only context diagnostic; never a gate arm."""
    model = sim.fit_model(reference, 65, "conditional")
    centers = np.linspace(VALID.start, VALID.stop - 1, 32, dtype=int)
    rows = []
    for center in centers:
        repaired = paired_flank_repair(stream.values, clean_background, int(center), 65)
        observed_score = _conditional_center_score(model, stream.values, int(center))
        repaired_score = _conditional_center_score(model, repaired, int(center))
        if not np.array_equal(stream.values[center - 32:center + 33], repaired[center - 32:center + 33]):
            raise AssertionError("oracle repair changed the center descriptor input")
        rows.append({"seed": seed, "family": family, "center": int(center),
                     "center_anomalous": bool(stream.labels[center - 32:center + 33].any()),
                     "flank_anomaly_fraction": context_overlap(stream.event_spans, [int(center)], 65)["flank_anomaly_point_fraction"],
                     "observed_raw": observed_score, "repaired_raw": repaired_score,
                     "observed_scale_cal_tail": sim.empirical_tail_p(observed_score, scale_calibration),
                     "repaired_scale_cal_tail": sim.empirical_tail_p(repaired_score, scale_calibration),
                     "arm": "ORACLE_CONTEXT_DIAGNOSTIC_ONLY"})
    return rows


def metrics_for(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict:
    s, y = np.asarray(scores), np.asarray(labels, dtype=bool)
    alarm = s > threshold
    changes = np.diff(np.r_[False, y, False].astype(np.int8))
    events = list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))
    alarm_changes = np.diff(np.r_[False, alarm, False].astype(np.int8))
    alarm_events = list(zip(np.flatnonzero(alarm_changes == 1), np.flatnonzero(alarm_changes == -1)))
    event_hits = sum(any(max(lo, a) < min(hi, b) for a, b in alarm_events) for lo, hi in events)
    alarm_matches = [-1] * len(events)

    def assign_alarm(alarm_index, seen):
        a, b = alarm_events[alarm_index]
        for event_index, (lo, hi) in enumerate(events):
            if event_index in seen or max(lo, a) >= min(hi, b):
                continue
            seen.add(event_index)
            if alarm_matches[event_index] == -1 or assign_alarm(alarm_matches[event_index], seen):
                alarm_matches[event_index] = alarm_index
                return True
        return False

    alarm_event_hits = sum(assign_alarm(i, set()) for i in range(len(alarm_events)))
    peaks = np.argsort(-s, kind="stable")[:max(1, int(np.ceil(len(s) * ALPHA)))]
    top_hits = sum(bool(np.any((peaks >= lo) & (peaks < hi))) for lo, hi in events)
    alarm_points = np.flatnonzero(alarm)
    localization = [float(np.min(np.maximum(lo - alarm_points, np.maximum(alarm_points - (hi - 1), 0))))
                    if len(alarm_points) else None for lo, hi in events]
    tp = int(np.sum(alarm & y))
    return {"raw_point_ap": float(average_precision_score(y, s)) if y.any() else None,
            "event_recall": event_hits / len(events) if events else None,
            "event_precision": alarm_event_hits / len(alarm_events) if alarm_events else None,
            "point_precision": tp / int(alarm.sum()) if alarm.any() else None,
            "normal_fpr": float(alarm[~y].mean()) if (~y).any() else 0.,
            "anomaly_point_recall": float(alarm[y].mean()) if y.any() else None,
            "event_top1pct_localization": top_hits / len(events) if events else None,
            "event_nearest_alarm_distance": localization,
            "event_count": len(events), "alarm_event_count": len(alarm_events),
            "alarm_fraction": float(alarm.mean())}


def _thresholds(cal_scores: dict[str, np.ndarray]) -> dict[str, float]:
    return {name: fusion._threshold(scores, ALPHA) for name, scores in cal_scores.items()}


def aggregate_metrics(records: list[dict]) -> dict:
    intervals = ("level", "inversion", "frequency", "repeated", "omission")
    by = {(r["seed"], r["family"], r["method"]): r for r in records}
    seeds = sorted({r["seed"] for r in records})

    def vals(family, method, metric):
        return [by[(seed, family, method)].get(metric) for seed in seeds]

    def mean(values):
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else None

    def family_mean(family, method, metric):
        return mean(vals(family, method, metric))

    def macro_by_seed(method, metric):
        return np.asarray([np.mean([by[(seed, family, method)][metric] for family in intervals])
                           for seed in seeds], dtype=float)

    rng = np.random.default_rng(20261025)
    bootstrap = {}
    for label, a, b in (("full_minus_continuous_max", "full_head", "continuous_max"),
                        ("full_minus_local_global", "full_head", "local_global_head")):
        delta = macro_by_seed(a, "raw_point_ap") - macro_by_seed(b, "raw_point_ap")
        samples = np.mean(delta[rng.integers(0, len(delta), size=(2000, len(delta)))], axis=1)
        bootstrap[label] = {"mean": float(delta.mean()), "ci95": [float(np.quantile(samples, .025)),
                                                                  float(np.quantile(samples, .975))],
                            "replicates": 2000, "rng_seed": 20261025}

    ap_macro_full = float(macro_by_seed("full_head", "raw_point_ap").mean())
    ap_macro_cont = float(macro_by_seed("continuous_max", "raw_point_ap").mean())
    ap_macro_lg = float(macro_by_seed("local_global_head", "raw_point_ap").mean())
    spike_delta = family_mean("point", "full_head", "raw_point_ap") - family_mean("point", "local_raw", "raw_point_ap")
    controls = {f: family_mean(f, "full_head", "alarm_fraction") for f in CONTROLS}
    anomaly_fpr = {f: family_mean(f, "full_head", "normal_fpr") for f in FAMILIES}
    event_recall = {f: family_mean(f, "full_head", "event_recall") for f in intervals}
    gates = {
        "USEFUL_INCREMENT": ap_macro_full - ap_macro_cont >= .03 and ap_macro_full - ap_macro_lg >= .02,
        "POINT_RETENTION": spike_delta >= -.02,
        "ALL_CONTROL_SAFETY": all(v is not None and v <= .03 for v in controls.values()),
        "NORMAL_POINT_SAFETY": all(v is not None and v <= .03 for v in anomaly_fpr.values()),
        "EVENT_UTILITY": all(v is not None and v >= .50 for v in event_recall.values()),
    }
    gates["decision"] = "TRANSFER_RETAINED" if all(gates.values()) else "TRANSFER_FAIL/REFRAME"
    per_family = {family: {method: {metric: family_mean(family, method, metric)
                      for metric in ("raw_point_ap", "event_recall", "event_precision", "point_precision",
                                    "normal_fpr", "anomaly_point_recall", "event_top1pct_localization",
                                    "alarm_fraction")}
                      for method in METHODS} for family in (*FAMILIES, *CONTROLS)}
    return {"per_family": per_family,
            "control_alarm_fraction": controls,
            "anomaly_family_normal_point_fpr": anomaly_fpr,
            "interval_event_recall": event_recall,
            "full_head_interval_macro_ap": ap_macro_full,
            "full_minus_continuous_max": ap_macro_full - ap_macro_cont,
            "full_minus_local_global": ap_macro_full - ap_macro_lg,
            "point_ap_delta_vs_local": spike_delta,
            "paired_seed_bootstrap": bootstrap, "gates": gates}


def score_stream(raw: np.ndarray, mu: np.ndarray, sd: np.ndarray, heads, scale_raw: np.ndarray):
    """All empirical tails use scaling calibration; alarm calibration sets thresholds only."""
    return fusion._scores(raw, fusion._transform(raw, mu, sd), heads, scale_raw)


def _array_hash(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values).tobytes()).hexdigest()


def prepare(output: Path, model_path: Path) -> None:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing nonempty output directory: {output}")
    if not PROTOCOL_PATH.is_file():
        raise RuntimeError("P06_PROTOCOL.md must be sealed before prepare-only")
    model_path = Path(model_path)
    model_digest = sha256(model_path)
    if model_digest != EXPECTED_MODEL_SHA256:
        raise ValueError(f"model SHA-256 mismatch: expected {EXPECTED_MODEL_SHA256}, got {model_digest}")
    output.mkdir(parents=True, exist_ok=True)
    episodes = []
    for i, seed in enumerate(TEST_SEEDS):
        params = draw_parameters(400000 + i)
        reference = make_background(params, seed + 1_000_000, length=2048)
        scaling = make_background(params, seed + 2_000_000)
        threshold = make_background(params, seed + 3_000_000)
        clean = make_stream(params, seed, "clean").values
        arrays = (reference, scaling, threshold, clean)
        if len({_array_hash(x) for x in arrays}) != 4:
            raise ValueError(f"stream collision in episode {seed}")
        # Every annotation must be fully contained in the scored center range.
        interventions = {family: make_stream(params, seed, family) for family in FAMILIES}
        for family, item in interventions.items():
            if any(lo < 128 or hi > LENGTH - 128 for lo, hi in item.event_spans):
                raise ValueError(f"out-of-margin event in {family}/{seed}")
            if item.labels.sum() != sum(hi - lo for lo, hi in item.event_spans):
                raise ValueError(f"label/span mismatch in {family}/{seed}")
        if any(len(make_stream(params, seed, f).values[VALID]) != 896 for f in FAMILIES):
            raise ValueError("valid-center alignment is not 896 points")
        phases = {str(s): stream_phase(s) for s in
                  (seed + 1_000_000, seed + 2_000_000, seed + 3_000_000, seed + 4_000_000)}
        if len(set(phases.values())) != len(phases):
            raise ValueError(f"stream phase collision in episode {seed}")
        episodes.append({"seed": seed, "parameter_seed": 400000 + i,
                         "stream_sha256": {name: _array_hash(a) for name, a in
                             zip(("reference", "scaling_calibration", "alarm_calibration", "base_test"), arrays)},
                         "phase_by_stream": phases,
                         "event_spans": {f: v.event_spans for f, v in interventions.items()}})
    record = {"phase": "P06_PREPARE_ONLY", "execution_authorized": False,
              "model_path": str(model_path), "model_sha256": model_digest,
              "source_sha256": sha256(Path(__file__)), "protocol_sha256": sha256(PROTOCOL_PATH),
              "test_seeds": TEST_SEEDS, "episodes": episodes,
              "python": platform.python_version(), "platform": platform.platform(),
              "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
              "note": "Verified hashes and generator preflight only. No pickle load, model inference, metrics, or fit."}
    (output / "pre_run_manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def run(model_path: Path, output: Path) -> None:
    if not PROTOCOL_PATH.is_file():
        raise RuntimeError("P06_PROTOCOL.md must be sealed before execute mode")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing nonempty output directory: {output}")
    model_payload = Path(model_path).read_bytes()
    heads, model_digest = load_frozen_model(model_payload)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    episode_streams = []
    manifest = {"phase": "P06_RUNNING", "model_sha256": model_digest,
                "expected_model_sha256": EXPECTED_MODEL_SHA256, "protocol_sha256": sha256(PROTOCOL_PATH),
                "source_sha256": sha256(Path(__file__)), "simulate_sha256": sha256(SIM_PATH),
                "pointwise_fusion_sha256": sha256(POINTWISE_PATH),
                "python": platform.python_version(), "platform": platform.platform(),
                "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                "threads": 4, "seeds": TEST_SEEDS, "episode_streams": episode_streams}
    (output / "pre_run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    oracle_rows = []
    for i, seed in enumerate(TEST_SEEDS):
        sim._DESCRIPTOR_CACHE.clear()
        params = draw_parameters(400000 + i)
        reference = make_background(params, seed + 1_000_000, length=2048, reference=True)
        scale_values = make_background(params, seed + 2_000_000)
        threshold_values = make_background(params, seed + 3_000_000)
        base_test = make_background(params, seed + 4_000_000)
        episode_streams.append({"seed": seed, "parameter_seed": 400000 + i,
                                "parameters": params,
                                "stream_seeds": {"reference": seed + 1_000_000,
                                    "scaling_calibration": seed + 2_000_000,
                                    "alarm_calibration": seed + 3_000_000,
                                    "base_test": seed + 4_000_000,
                                    "anomaly_injection": seed + 5_000_000,
                                    "independent_normal_control": seed + 6_000_000},
                                "reference_sha256": _array_hash(reference),
                                "scaling_calibration_sha256": _array_hash(scale_values),
                                "alarm_calibration_sha256": _array_hash(threshold_values),
                                "base_test_sha256": _array_hash(base_test),
                                "phase_by_stream": {str(s): stream_phase(s) for s in
                                    (seed + 1_000_000, seed + 2_000_000, seed + 3_000_000, seed + 4_000_000)}})
        (output / "pre_run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        scale_raw = fusion._raw_channels(scale_values, reference)
        mu, sd = fusion._calibration_params(scale_raw)
        threshold_raw = fusion._raw_channels(threshold_values, reference)
        cal_scores = score_stream(threshold_raw, mu, sd, heads, scale_raw)
        thresholds = _thresholds(cal_scores)
        stream_rows = []
        for family in FORMAL_FAMILIES:
            stream = make_stream(params, seed, family)
            raw = fusion._raw_channels(stream.values, reference)
            scores = score_stream(raw, mu, sd, heads, scale_raw)
            labels = stream.labels[VALID]
            for method in METHODS:
                stream_rows.append({"seed": seed, "family": family, "method": method,
                                    "scores": scores[method].tolist(), "labels": labels.tolist(),
                                    "threshold": thresholds[method], "events": stream.event_spans,
                                    "test_stream_sha256": _array_hash(stream.values),
                                    "context_overlap": {str(w): context_overlap(stream.event_spans,
                                        np.arange(VALID.start, VALID.stop), w) for w in sim.WIDTHS}})
        # Raw per-seed scores/labels are durable before any metrics are generated.
        path = output / f"test_{seed}_scores.json"
        path.write_text(json.dumps(stream_rows, separators=(",", ":")), encoding="utf-8")
        families = FORMAL_FAMILIES
        np.savez_compressed(output / f"test_{seed}_scores.npz",
                            families=np.asarray(families), methods=np.asarray(METHODS),
                            scores=np.asarray([[r["scores"] for r in stream_rows
                                               if r["family"] == family] for family in families], dtype=np.float64),
                            labels=np.asarray([next(r["labels"] for r in stream_rows if r["family"] == family)
                                                for family in families], dtype=np.int8),
                            thresholds=np.asarray([[next(r["threshold"] for r in stream_rows
                                                          if r["family"] == family and r["method"] == method)
                                                    for method in METHODS] for family in families], dtype=np.float64))
        rows.extend(stream_rows)
        for family in FAMILIES:
            stream = make_stream(params, seed, family)
            oracle_rows.extend(oracle_context_rows(params, seed, family, stream, base_test,
                                                  reference, scale_raw[:, 6]))
        (output / f"oracle_context_{seed}.json").write_text(
            json.dumps([r for r in oracle_rows if r["seed"] == seed], separators=(",", ":")), encoding="utf-8")
    score_path = output / "scores_and_labels.json"
    score_path.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    npz_files = sorted(output.glob("test_*_scores.npz"))
    manifest.update({"phase": "P06_scores_saved_before_metrics", "model_sha256": model_digest,
                "model_expected_sha256": EXPECTED_MODEL_SHA256, "protocol_sha256": sha256(PROTOCOL_PATH),
                "source_sha256": sha256(Path(__file__)), "simulate_sha256": sha256(SIM_PATH),
                "pointwise_fusion_sha256": sha256(POINTWISE_PATH), "scores_sha256": sha256(score_path),
                "episode_score_npz_sha256": {path.name: sha256(path) for path in npz_files},
                "rows": len(rows), "seeds": TEST_SEEDS,
                "threshold_rule": "independent threshold-cal stream per seed/method; 99th percentile method=higher; alarm iff score > threshold",
                "split_streams": "reference +1000000, scaling calibration +2000000, threshold calibration +3000000, test +4000000, injection RNG +5000000",
                "execution_note": "Frozen heads only. No fit/train. Synthetic transfer; no real-data or deployment claim."})
    (output / "scores_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    by_seed = []
    for row in rows:
        result = metrics_for(np.asarray(row["scores"]), np.asarray(row["labels"]), row["threshold"])
        by_seed.append({k: v for k, v in row.items() if k not in ("scores", "labels")} | result)
    aggregate = aggregate_metrics(by_seed)
    (output / "metrics.json").write_text(json.dumps({"per_seed": by_seed, **aggregate}, indent=2), encoding="utf-8")
    (output / "oracle_context_diagnostic.json").write_text(json.dumps({
        "arm": "ORACLE_CONTEXT_DIAGNOSTIC_ONLY", "is_gate_arm": False,
        "per_center": oracle_rows,
        "mean_observed_scale_cal_tail": float(np.mean([r["observed_scale_cal_tail"] for r in oracle_rows])),
        "mean_oracle_repaired_scale_cal_tail": float(np.mean([r["repaired_scale_cal_tail"] for r in oracle_rows])),
        "note": "Simulation ground-truth counterfactual flanks; label-aware diagnostic only, not deployable and excluded from all gates."}, indent=2), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if args.prepare_only:
        prepare(args.out, args.model)
        return 0
    run(args.model, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
