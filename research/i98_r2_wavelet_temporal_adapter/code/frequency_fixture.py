"""Issue #98 exposed synthetic frequency pairs (NumPy only).

There are 12 independent base seeds. Each base has two distinct normal draws
and three interventions. N0 is a seasonal background with normal, transient
oscillations/jitter; N1 independently draws the background, nuisance levels,
normal packets and positions from the same mechanism. Each intervention
replaces one N0 packet while keeping the background, other packets, and
half-open support identical:

* FREQ: a faster local oscillation in place of a slower, harmonic-rich one.
  The normal harmonic partially compensates for the first differences of the
  faster carrier.
* BURST: a short coherent packet with concentrated energy in place of more
  dispersed, irregular high-frequency activity.
* PHASE: a local, recovering phase/period excursion in place of slow phase
  wander in the same carrier.

Labels cover the nominal packet support, including the two zero-weight
endpoints. Within each pair the added components have the same demeaned RMS
by construction; peak-to-peak, raw RMS, and first differences are measured on
both the observed series and the components. Across the 36 raw pairs,
event/normal ratios range from 0.960–1.052 for RMS, 0.787–1.168 for
peak-to-peak, and 0.844–1.181 for slope RMS. Peak slope matches less well
(0.595–1.386). The raw window includes the common background, which can
mask discrepancies in the components. First-difference diagnostics include
the two boundary transitions.

These are labeled synthetic interventions based on a specified normal
mechanism, not evidence that these events are anomalous in nature. Packet
shapes, width and placement distributions are shared across bases; residual
shape, concentration and slope shortcuts remain possible. There is no
held-back split. Use base as the unit of splitting or resampling. For
leave-one-base-out, use only N0/N1 from other bases as normal references;
when scoring a held-out case, its counterpart, span and matching diagnostics
are evaluation-only. No detector or detector feature is used to construct
the signals. In particular, do not use the supplied widths to select features
or a scoring window per case.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator

import numpy as np

T = 1440
SEED_NAMESPACE = "i98:r2:frequency-pairs:exposed:v1"
BASE_SEEDS = tuple(range(202612980001, 202612980013))
EVENT_WIDTHS = {"FREQ": 96, "BURST": 24, "PHASE": 64}


def _rng(seed: int, stream: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{SEED_NAMESPACE}:{stream}".encode()).digest()
    entropy = [seed, int.from_bytes(digest[:8], "little")]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def _background(rng: np.random.Generator) -> np.ndarray:
    t = np.arange(T)
    periods = rng.uniform([52, 113, 330], [89, 161, 510])
    amplitudes = rng.uniform([0.44, 0.20, 0.08], [0.70, 0.37, 0.17])
    phases = rng.uniform(0.0, 2 * np.pi, size=3)
    seasonal = amplitudes @ np.sin(2 * np.pi * t / periods[:, None] + phases[:, None])
    noise = np.convolve(rng.normal(0.0, 0.09, T + 2), [0.20, 0.60, 0.20], mode="valid")
    return seasonal + noise + rng.uniform(-0.45, 0.45) * (t / T - 0.5)


def _packet(
    family: str, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, dict]:
    width = EVENT_WIDTHS[family]
    t = np.arange(width)
    taper = np.sin(np.pi * t / (width - 1)) ** 2
    taper[[0, -1]] = 0.0
    angle = rng.uniform(0, 2 * np.pi)
    if family == "FREQ":
        period = rng.uniform(17.0, 22.0)
        ratio = rng.uniform(1.38, 1.53)
        theta = 2 * np.pi * t / period
        harmonic = np.sqrt((ratio**2 - 1) / (9 - ratio**2))
        normal = np.sin(theta + angle) + harmonic * np.sin(3 * theta + rng.uniform(0, 2 * np.pi))
        event = np.sin(ratio * theta + angle)
        params = {"normal_period": period, "event_period": period / ratio, "normal_third_harmonic": harmonic}
    elif family == "BURST":
        period = rng.uniform(5.1, 5.9)
        theta = 2 * np.pi * t / period
        jitter = rng.normal(0.0, 0.26, width)
        normal = np.sin(0.70 * theta + angle) + 0.66 * np.sin(1.29 * theta + rng.uniform(0, 2 * np.pi)) + jitter
        event = taper**1.5 * np.sin(theta + angle)
        params = {"event_period": period, "normal_periods": [period / 0.70, period / 1.29]}
    else:
        period = rng.uniform(12.5, 17.0)
        theta = 2 * np.pi * t / period
        direction = rng.choice([-1.0, 1.0])
        normal_excursion = direction * 0.14 * np.pi
        event_excursion = direction * rng.uniform(0.70, 0.95) * np.pi
        normal = np.sin(theta + angle + normal_excursion * taper)
        event = np.sin(theta + angle + event_excursion * taper)
        params = {
            "carrier_period": period,
            "normal_phase_excursion_rad": normal_excursion,
            "event_phase_excursion_rad": event_excursion,
        }

    target_rms = rng.uniform(0.16, 0.23)
    components = []
    for carrier in (normal, event):
        # Weighted demeaning keeps the packet mean at zero after tapering.
        component = taper * (carrier - np.average(carrier, weights=taper))
        components.append(target_rms * component / _rms(component))
    return components[0], components[1], params


def _normal_draw(seed: int, cond: str) -> tuple[np.ndarray, dict]:
    background = _background(_rng(seed, f"{cond}:background"))
    rng = _rng(seed, f"{cond}:position")
    # Randomly assign families to separated slots; jitter centres within slots.
    centres = np.array([308, 720, 1132]) + rng.integers(-100, 101, size=3)
    packets = {}
    for family, centre in zip(rng.permutation(tuple(EVENT_WIDTHS)), centres):
        family = str(family)
        normal, event, params = _packet(family, _rng(seed, f"{cond}:{family}"))
        start = int(centre) - len(normal) // 2
        end = start + len(normal)
        packets[family] = (start, end, normal, event, params)
    return background, packets


def _profile(x: np.ndarray, start: int, end: int) -> dict:
    segment = x[start:end]
    slopes = np.diff(x[start - 1 : end + 1])
    return {
        "rms": _rms(segment),
        "centered_rms": _rms(segment - segment.mean()),
        "peak_to_peak": float(np.ptp(segment)),
        "slope_rms": _rms(slopes),
        "slope_peak": float(np.max(np.abs(slopes))),
    }


def _match(event: np.ndarray, normal: np.ndarray, start: int, end: int) -> dict:
    event_stats = _profile(event, start, end)
    normal_stats = _profile(normal, start, end)
    return {
        "event": event_stats,
        "normal": normal_stats,
        "event_over_normal": {key: value / normal_stats[key] for key, value in event_stats.items()},
    }


def cases() -> Iterator[dict]:
    """Yield N0, N1, FREQ, BURST, PHASE per independent base, in that order."""
    for seed in BASE_SEEDS:
        base = f"I98F_{seed}"
        seed_details = {"seed": seed, "seed_namespace": SEED_NAMESPACE}
        for cond in ("N0", "N1"):
            background, packets = _normal_draw(seed, cond)
            x = background.copy()
            for start, end, normal, _, _ in packets.values():
                x[start:end] += normal
            if cond == "N0":
                n0, n0_background, n0_packets = x.copy(), background, packets
            yield {
                "base": base,
                "cond": cond,
                "x": x,
                "labels": {"T": T, "kind": "normal", "events": []},
                "details": {
                    **seed_details,
                    "normal_packets": {
                        family: {"start": packet[0], "end": packet[1]}
                        for family, packet in packets.items()
                    },
                },
            }
        for family in EVENT_WIDTHS:
            start, end, normal, event, params = n0_packets[family]
            x = n0.copy()
            x[start:end] = n0_background[start:end] + event
            yield {
                "base": base,
                "cond": family,
                "x": x,
                "labels": {
                    "T": T,
                    "kind": "anomalous",
                    "events": [{"id": f"{family.lower()}0", "cls": "weak", "start": start, "end": end}],
                },
                "details": {
                    **seed_details,
                    "width": end - start,
                    "comparison": {"cond": "N0", "start": start, "end": end},
                    "packet_parameters": params,
                    "match": _match(x, n0, start, end),
                    "component_match": _match(np.pad(event, 1), np.pad(normal, 1), 1, len(event) + 1),
                },
            }
