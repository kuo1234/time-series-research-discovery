"""Unexecuted P07 prospective generator draft; importing defines plans only."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import numpy as np

P06_PATH = Path(__file__).with_name("p06_transfer.py")
P06_SOURCE_SHA256 = "479393f0095a8e9e9076733cc686a7a1aefde7520df8feb2ed102d3d1d2a525b"
DEPENDENCY_SHA256 = {'p06_transfer.py': '479393f0095a8e9e9076733cc686a7a1aefde7520df8feb2ed102d3d1d2a525b', 'simulate.py': '2a21335476af54997d22f4ab93e70cf89535a14333c116fbd78fdbf5f1c00a51', 'pointwise_fusion.py': '562143dc1103f9d638902ed276b2b99a3d241f72d9b39ba02954aee1f9533c33'}
for _name, _expected in DEPENDENCY_SHA256.items():
    _actual = hashlib.sha256(P06_PATH.with_name(_name).read_bytes()).hexdigest()
    if _actual != _expected:
        raise RuntimeError(f"Source pin mismatch for {_name}: expected {_expected}, got {_actual}")
_spec = importlib.util.spec_from_file_location("p07_pinned_p06", P06_PATH)
p06 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p06)
FAMILIES = p06.FAMILIES
CONTROLS = p06.CONTROLS
ALL_FAMILIES = (*FAMILIES, *CONTROLS)
LENGTH = p06.LENGTH


def source_sha256():
    return hashlib.sha256(P06_PATH.read_bytes()).hexdigest()


def plan(split: str):
    """Return frozen seed/stratum assignments only; never draws RNG or series."""
    if split not in ("validation", "confirm"):
        raise ValueError("split must be validation or confirm")
    periods, noises = ((24, 48, 96), (.08, .25)) if split == "confirm" else ((20, 40, 80), (.10, .20))
    first, count = (350000, 24) if split == "confirm" else (360000, 12)
    result = []
    for i in range(count):
        stratum = i % 12 if split == "confirm" else i
        period = periods[stratum % 3]
        noise = noises[(stratum // 3) % 2]
        severity_band = ((3., 5.5), (5.5, 8.))[(stratum // 6) % 2]
        replica = i // 12 if split == "confirm" else 0
        dwell = (96, 192)[replica % 2] if split == "confirm" else (128, 256)[stratum % 2]
        result.append({"split": split, "index": i, "stratum": stratum,
                       "seed": first + i, "period": period, "noise_sigma": noise,
                       "point_severity_band": severity_band, "replica": replica,
                       "dwell": dwell, "point_sign": (-1) ** (stratum + replica)})
    return tuple(result)


def fixture_spec(seed=99500):
    if seed != 99500:
        raise ValueError("only the designated development fixture seed is allowed")
    return {"split": "fixture", "index": 0, "stratum": 0, "seed": seed,
            "period": 24, "noise_sigma": .08, "point_severity_band": (3., 5.5),
            "replica": 0, "dwell": 96, "point_sign": 1}


def _parameters(spec):
    """P07 parameter stream (+7m); fully specified here, without model operations."""
    rng = np.random.default_rng(spec["seed"] + 7_000_000)
    period = spec["period"]
    return {"period": period, "second_period": 2 * period,
            "noise_sigma": spec["noise_sigma"], "dwell": spec["dwell"],
            "amp0": float(rng.uniform(.6, .9)), "amp1": float(rng.uniform(1.1, 1.6)),
            "rho": float(rng.uniform(0, .4)), "drift_amount": float(rng.uniform(.5, 1.5))}


def _intervals(rng, n, low, high, gap=0):
    spans, attempts = [], 0
    while len(spans) < n and attempts < 2000:
        attempts += 1
        width = int(rng.integers(low, high + 1))
        lo = int(rng.integers(128, LENGTH - 128 - width + 1))
        if all(lo >= hi + gap or lo + width <= old_lo - gap for old_lo, hi in spans):
            spans.append((lo, lo + width))
    if len(spans) != n:
        raise RuntimeError("could not sample nonoverlapping event intervals")
    return sorted(spans)


def _episode_family(params, seed, family, point_band=(3., 8.), point_sign=None):
    """Construct one synthetic family with the P06 mechanisms and independent streams."""
    test_seed = seed + 4_000_000
    phase = p06.stream_phase(test_seed)
    stream_params = {**params, "phase": phase}
    x = p06.make_background(params, test_seed)
    inject = np.random.default_rng(seed + 5_000_000)
    labels = np.zeros(LENGTH, dtype=np.int8)
    spans = []
    if family == "point":
        lo = int(inject.integers(128, LENGTH - 128))
        magnitude = float(inject.uniform(*point_band) * params["noise_sigma"])
        sign = point_sign if point_sign is not None else float(inject.choice((-1., 1.)))
        x[lo] += sign * magnitude
        spans = [(lo, lo + 1)]
    elif family in ("level", "inversion", "frequency", "omission"):
        lo, hi = _intervals(inject, 1, 16, 96)[0]
        spans = [(lo, hi)]
        t = np.arange(lo, hi)
        if family == "level":
            x[lo:hi] += inject.choice((-1., 1.)) * inject.uniform(2, 6) * params["noise_sigma"]
        elif family == "inversion":
            x[lo:hi] = -x[lo:hi]
        elif family == "frequency":
            factor = float(inject.choice((.5, 1.5)))
            amp = np.where(((t // params["dwell"]) % 2) == 1, params["amp1"], params["amp0"])
            changed = amp * (np.sin(2*np.pi*t/(params["period"]*factor)+phase) +
                             .45*np.sin(2*np.pi*t/(params["second_period"]*factor)+phase/2))
            x[lo:hi] += changed - p06.periodic_component(stream_params, t)
        else:
            x[lo:hi] -= p06.periodic_component(stream_params, t)
    elif family == "repeated":
        spans = _intervals(inject, 3, 16, 48, gap=32)
        delta = inject.choice((-1., 1.)) * inject.uniform(2, 6) * params["noise_sigma"]
        for lo, hi in spans:
            x[lo:hi] += delta
    elif family in ("clean", "regime", "unseen_regime", "drift"):
        if family != "clean":
            ctrl = {**params, "amp0": 1.5 * params["amp0"] if family == "unseen_regime" else params["amp0"],
                    "amp1": 1.5 * params["amp1"] if family == "unseen_regime" else params["amp1"]}
            x = p06.make_background(ctrl, seed + 6_000_000)
            if family == "drift":
                amount = params["drift_amount"]
                x += np.linspace(0, amount * (params["amp0"] + params["amp1"]) / 2, LENGTH)
    else:
        raise ValueError(f"unknown family: {family}")
    for lo, hi in spans:
        labels[lo:hi] = 1
    return {"values": x, "labels": labels, "event_spans": tuple(spans), "family": family}


def _build_episode(spec):
    """Build parameter/reference/calibration/query streams for a fixture spec only."""
    params = _parameters(spec)
    seed = spec["seed"]
    streams = {
        "reference": p06.make_background(params, seed + 1_000_000, length=2048, reference=True),
        "scale_calibration": p06.make_background(params, seed + 2_000_000),
        "alarm_calibration": p06.make_background(params, seed + 3_000_000),
        "query_background": p06.make_background(params, seed + 4_000_000),
        "normal_control": p06.make_background(params, seed + 6_000_000),
    }
    streams["families"] = {family: _episode_family(params, seed, family,
                               spec["point_severity_band"], spec["point_sign"])
                            for family in ALL_FAMILIES}
    return {"spec": dict(spec), "parameters": params, "streams": streams,
            "source_sha256": P06_SOURCE_SHA256,
            "note": "Synthetic design fixture only; labels describe generated spans, not domain events."}


def generate_episode(spec, *, allow_scientific=False):
    """Execution guard: validation/confirm construction awaits separate authorization."""
    if spec.get("split") != "fixture" or spec.get("seed") != 99500 or not allow_scientific:
        raise RuntimeError("scientific series construction is disabled in this design draft")
    return _build_episode(spec)
