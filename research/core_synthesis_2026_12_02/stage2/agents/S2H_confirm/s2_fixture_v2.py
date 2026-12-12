"""S2H confirmation fixture v2.

This module deliberately has no CONFIRM-split/unlock API.  GENSMOKE is the
only split callable without an Owner-authored frozen authorization manifest.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy.signal import detrend

VERSION = "s2_fixture_v2/1.0"
SEED_NAMESPACE = "S2H:fixture-v2"
CONF2_NAMESPACE = "S2H:CONF2:v1"
GENSMOKE_NAMESPACE = "S2H:GENSMOKE:v1"
T, WIN, STEP = 1440, 240, 60
STARTS = tuple(range(0, T - WIN + 1, STEP))
N_VIEWS = len(STARTS)

GENERATORS = ("ARMA21_T", "DUALDRIFT", "SMOOTH_SV")
GENSMOKE_SEEDS = (202701019001, 202701019002, 202701019003)
# Proposed, reserved-only range.  It is not passed to any generator here.
CONF2_SEED_RANGE = range(202701010001, 202701010013)

GAPS = {"SAME": 24, "NEAR": 120, "FAR": 300}
WEAK_CORE = ("SPIKE4_a0.4", "SHIFT32_a0.4")
STRONG_CORE = ("SPIKE4_a5", "SHIFT128_a3")
WEAK_SCOPE = ("BUMP16_a0.5", "VAR64_a0.06", "FREQ96_a0.1")
CORE_CONDITION_COUNT = 24
SCOPE_CONDITION_COUNT = len(WEAK_SCOPE)
CONDITIONS_PER_BASE = CORE_CONDITION_COUNT + SCOPE_CONDITION_COUNT

_SPEC = re.compile(r"^(SPIKE|BUMP|SHIFT|VAR|FREQ)(\d+)_a([0-9.]+)$")


def _rng(seed: int, family: str, stream: str) -> np.random.Generator:
    digest = hashlib.sha256(
        f"{SEED_NAMESPACE}:{family}:{stream}".encode("utf-8")
    ).digest()
    words = [
        int(seed),
        int.from_bytes(digest[:4], "little"),
        int.from_bytes(digest[4:8], "little"),
    ]
    return np.random.default_rng(np.random.SeedSequence(words))


@dataclass(frozen=True)
class EventSpec:
    kind: str
    length: int
    amplitude: float

    @property
    def name(self) -> str:
        return f"{self.kind}{self.length}_a{self.amplitude:g}"


def parse_spec(name: str) -> EventSpec:
    match = _SPEC.fullmatch(name)
    if not match:
        raise ValueError(f"unknown event specification: {name}")
    return EventSpec(match.group(1), int(match.group(2)), float(match.group(3)))


def robust_range(x: np.ndarray) -> float:
    """i94-style detrended range, made robust to isolated heavy-tail extremes."""
    y = detrend(np.asarray(x, dtype=np.float64))
    lo, hi = np.quantile(y, (0.005, 0.995))
    value = float(hi - lo)
    if not np.isfinite(value) or value <= 1e-12:
        raise ValueError("base has a degenerate robust detrended range")
    return value


def base_series(family: str, seed: int, stream: str = "base") -> np.ndarray:
    """Generate one event-free, length-1440 stochastic process."""
    if family not in GENERATORS:
        raise ValueError(f"unknown v2 generator family: {family}")
    rng = _rng(seed, family, stream)
    t = np.arange(T, dtype=np.float64)

    if family == "ARMA21_T":
        # Stable AR(2) + MA(1), with variance-standardized Student-t(4) shocks.
        n = T + 512
        raw = rng.standard_t(4, n + 1) / np.sqrt(2.0)
        eps = 0.12 * raw
        x = np.zeros(n + 1, dtype=np.float64)
        for i in range(2, n + 1):
            x[i] = 0.55 * x[i - 1] - 0.18 * x[i - 2] + eps[i] + 0.62 * eps[i - 1]
        return x[512:512 + T].copy()

    if family == "DUALDRIFT":
        # Two incommensurate carriers with smooth, time-varying instantaneous
        # periods, plus a low-pass stochastic drift (not fixed sinusoids+trend).
        p1, p2 = rng.uniform(52, 118), rng.uniform(17, 31)
        ph1, ph2 = rng.uniform(0, 2 * np.pi, 2)
        u = t / (T - 1)
        mod1 = 1.0 + 0.12 * np.sin(2 * np.pi * (u * 1.3 + rng.uniform()))
        mod2 = 1.0 + 0.08 * np.cos(2 * np.pi * (u * 0.8 + rng.uniform()))
        phase1 = ph1 + 2 * np.pi * np.cumsum(mod1 / p1)
        phase2 = ph2 + 2 * np.pi * np.cumsum(mod2 / p2)
        white = rng.normal(size=T + 160)
        kernel = np.hanning(161)
        kernel /= kernel.sum()
        drift = np.convolve(white, kernel, mode="valid")
        drift = drift[:T]
        drift /= max(float(np.std(drift)), 1e-12)
        noise = rng.normal(0.0, 0.08, T)
        return (
            np.sin(phase1)
            + 0.32 * np.sin(phase2)
            + 0.42 * drift
            + noise
        )

    # Smoothly varying stochastic volatility on a mean-reverting process.
    latent = np.zeros(T + 512, dtype=np.float64)
    innovations = rng.normal(0.0, 0.035, len(latent))
    for i in range(1, len(latent)):
        latent[i] = 0.995 * latent[i - 1] + innovations[i]
    latent = latent[512:]
    latent -= np.median(latent)
    sigma = np.exp(np.clip(latent, -0.9, 0.9))
    sigma /= np.median(sigma)
    shocks = rng.standard_t(6, T) / np.sqrt(6.0 / 4.0)
    x = np.zeros(T, dtype=np.float64)
    for i in range(1, T):
        x[i] = 0.58 * x[i - 1] + 0.18 * sigma[i] * shocks[i]
    return x


@dataclass(frozen=True)
class Base:
    family: str
    seed: int
    split: str
    x0: np.ndarray
    bank: np.ndarray
    rb: float
    weak_center: int
    strong_side: int
    weak_sign: float
    strong_sign: float
    benign_change: int

    @property
    def name(self) -> str:
        return f"{self.family}_{self.seed}"


def _validate_authorization(
    base_ids: Sequence[Mapping], authorization: Mapping | None
) -> None:
    if not authorization or authorization.get("status") not in {
        "FROZEN", "MAIN_MODEL_PLAN",
    }:
        raise PermissionError(
            "CONF2 generation requires a FROZEN manifest or explicit main-model plan"
        )
    if authorization.get("seed_namespace") != CONF2_NAMESPACE:
        raise PermissionError("frozen manifest has the wrong seed namespace")
    if not authorization.get("candidate_methods"):
        raise PermissionError("authorization must list candidate methods")
    if authorization.get("status") == "FROZEN":
        if not authorization.get("primary_endpoints"):
            raise PermissionError("frozen manifest must list primary endpoints")
        if not authorization.get("decision_rules"):
            raise PermissionError("frozen manifest must list decision rules")
    allowed = set(CONF2_SEED_RANGE)
    seeds = {int(item["seed"]) for item in base_ids}
    if not seeds.issubset(allowed):
        raise PermissionError("seed list is outside the proposed CONF2 range")
    if any(item.get("family") not in GENERATORS for item in base_ids):
        raise PermissionError("frozen manifest contains an unknown generator family")
    if len(base_ids) > len(CONF2_SEED_RANGE):
        raise PermissionError("authorization exceeds the 12-base CONF2 seed range")
    if len({(row["family"], int(row["seed"])) for row in base_ids}) != len(base_ids):
        raise PermissionError("authorization contains duplicate base IDs")
    if authorization.get("status") == "MAIN_MODEL_PLAN":
        if len(base_ids) != int(authorization.get("n_bases", -1)):
            raise PermissionError("main-model plan base count does not match base_ids")


def make_base(
    family: str,
    seed: int,
    split: str = "GENSMOKE",
    *,
    authorization: Mapping | None = None,
) -> Base:
    if split == "GENSMOKE":
        if int(seed) not in GENSMOKE_SEEDS:
            raise ValueError("GENSMOKE seed is outside its registered namespace")
    elif split == "CONF2":
        _validate_authorization(
            authorization.get("base_ids", ()) if authorization else (),
            authorization,
        )
        if not any(
            item.get("family") == family and int(item.get("seed", -1)) == int(seed)
            for item in authorization["base_ids"]
        ):
            raise PermissionError("base is not explicitly listed in the frozen plan")
    else:
        raise ValueError("only GENSMOKE and frozen CONF2 are valid v2 splits")
    x0 = base_series(family, seed)
    bank = base_series(family, seed, "reference:N1")
    rng = _rng(seed, family, "layout")
    return Base(
        family=family,
        seed=int(seed),
        split=split,
        x0=x0,
        bank=bank,
        rb=robust_range(x0),
        weak_center=int(rng.integers(480, 961)),
        strong_side=int(rng.choice((-1, 1))),
        weak_sign=float(rng.choice((-1.0, 1.0))),
        strong_sign=float(rng.choice((-1.0, 1.0))),
        benign_change=int(rng.integers(420, 1021)),
    )


def bases(
    split: str = "GENSMOKE",
    seeds: Sequence[int] | None = None,
    *,
    authorization: Mapping | None = None,
) -> list[Base]:
    if split == "GENSMOKE":
        selected = tuple(GENSMOKE_SEEDS if seeds is None else map(int, seeds))
        if not set(selected).issubset(GENSMOKE_SEEDS):
            raise ValueError("GENSMOKE requested a non-GENSMOKE seed")
        if len(selected) != len(GENERATORS):
            raise ValueError("GENSMOKE requires one registered seed per process family")
        return [
            make_base(family, seed, split)
            for family, seed in zip(GENERATORS, selected)
        ]
    elif split == "CONF2":
        if seeds is not None:
            raise PermissionError("CONF2 uses explicit family/seed base_ids only")
        if not authorization:
            raise PermissionError("CONF2 requires a FROZEN Owner manifest")
        base_ids = authorization.get("base_ids", ())
        _validate_authorization(base_ids, authorization)
        return [
            make_base(
                str(item["family"]), int(item["seed"]), split,
                authorization=authorization,
            )
            for item in base_ids
        ]
    else:
        raise ValueError(split)
    return [
        make_base(family, seed, split, authorization=authorization)
        for seed in selected
        for family in GENERATORS
    ]


def span_of(spec: EventSpec, center: int) -> tuple[int, int]:
    start = center - spec.length // 2
    return start, start + spec.length


def _shape(spec: EventSpec, center: int, rng: np.random.Generator) -> np.ndarray:
    length = spec.length
    if spec.kind == "SPIKE":
        return np.ones(length)
    if spec.kind == "BUMP":
        k = np.arange(length)
        return 0.5 * (1 - np.cos(2 * np.pi * (k + 0.5) / length))
    if spec.kind == "SHIFT":
        values = np.ones(length)
        ramp = min(2, length // 4)
        for i in range(ramp):
            values[i] = values[length - 1 - i] = (i + 1) / (ramp + 1)
        return values
    if spec.kind == "FREQ":
        local_t = np.arange(length, dtype=np.float64)
        f0, f1 = 1 / 36.0, 1 / 8.0
        phase = 2 * np.pi * (
            f0 * local_t
            + (f1 - f0) * local_t**2 / (2 * max(length - 1, 1))
        )
        phase += float(rng.uniform(0, 2 * np.pi))
        taper = np.sin(np.pi * local_t / max(length - 1, 1)) ** 2
        return taper * np.sin(phase)
    raise ValueError(f"no deterministic shape for {spec.kind}")


def inject(
    x: np.ndarray,
    spec: EventSpec,
    center: int,
    sign: float,
    rb: float,
    seed: int,
    role: str,
) -> tuple[np.ndarray, tuple[int, int]]:
    start, end = span_of(spec, center)
    if start < 1 or end >= len(x):
        raise ValueError(f"event outside safe plot interval: {(start, end)}")
    y = np.asarray(x, dtype=np.float64).copy()
    if spec.kind == "VAR":
        g = _rng(seed, "events", f"variance:{role}:{spec.name}")
        y[start:end] += spec.amplitude * rb * g.standard_normal(spec.length)
    else:
        g = _rng(seed, "events", f"shape:{role}:{spec.name}")
        y[start:end] += sign * spec.amplitude * rb * _shape(spec, center, g)
    return y, (start, end)


def _strong_center(base: Base, spec: EventSpec, position: str) -> int:
    # Preserve i94's relative-position convention, but randomize the absolute
    # weak center and left/right side for every base.
    half_weak_max = 32
    offset = half_weak_max + GAPS[position] + (spec.length + 1) // 2
    return base.weak_center + base.strong_side * offset


def _labels(events: list[dict], kind: str = "anomalous") -> dict:
    return {"T": T, "kind": kind, "events": events}


def _case(
    base: Base,
    name: str,
    x: np.ndarray,
    events: list[dict],
    **meta,
) -> dict:
    return {
        "name": name,
        "x": np.asarray(x, dtype=np.float64),
        "labels": _labels(events, "benign" if name.startswith("BEN_") else "anomalous"),
        "meta": {
            "base": base.name,
            "family": base.family,
            "seed": base.seed,
            "split": base.split,
            "R_b": base.rb,
            "weak_center": base.weak_center,
            **meta,
        },
    }


def build(
    base: Base,
    condition: str,
    *,
    weak: str | None = None,
    strong: str | None = None,
    position: str | None = None,
) -> dict:
    x = base.x0.copy()
    events: list[dict] = []
    meta: dict = {}
    if condition == "N0":
        x = base.x0.copy()
    elif condition == "N1":
        x = base.bank.copy()
    elif condition == "BEN_LVL":
        x[base.benign_change:] += 0.8 * base.strong_sign * base.rb
        meta["benign_change"] = base.benign_change
    elif condition == "BEN_AMP":
        p = base.benign_change
        x[p:] = x[p] + 2.0 * (x[p:] - x[p])
        meta["benign_change"] = p
    else:
        if weak is None and strong is None:
            raise ValueError(f"event condition {condition!r} needs an event spec")
        if weak is not None:
            spec = parse_spec(weak)
            x, (start, end) = inject(
                x, spec, base.weak_center, base.weak_sign, base.rb,
                base.seed, "weak",
            )
            events.append({
                "id": "weak0", "cls": "weak", "start": start, "end": end,
                "type": spec.name,
            })
            meta.update(weak_type=spec.name, weak_center=base.weak_center)
        if strong is not None:
            if position is None:
                rng = _rng(base.seed, base.family, f"s_only:{strong}")
                center = int(rng.integers(96, T - 96))
            else:
                if position not in GAPS:
                    raise ValueError(position)
                center = _strong_center(base, parse_spec(strong), position)
            spec = parse_spec(strong)
            x, (start, end) = inject(
                x, spec, center, base.strong_sign, base.rb,
                base.seed, "strong",
            )
            events.append({
                "id": "strong0", "cls": "strong", "start": start,
                "end": end, "type": spec.name,
            })
            meta.update(strong_type=spec.name, strong_center=center, position=position)
    return _case(base, condition, x, events, **meta)


def conditions(base: Base, include_scope: bool = True) -> dict[str, dict]:
    cases: dict[str, dict] = {
        name: build(base, name)
        for name in ("N0", "N1", "BEN_LVL", "BEN_AMP")
    }
    for weak in WEAK_CORE:
        cases[f"W|{weak}"] = build(base, "W", weak=weak)
    for strong in STRONG_CORE:
        for position in GAPS:
            key = f"S|{strong}|{position}"
            cases[key] = build(base, "S", strong=strong, position=position)
    for weak in WEAK_CORE:
        for strong in STRONG_CORE:
            for position in GAPS:
                key = f"WS|{weak}|{strong}|{position}"
                cases[key] = build(
                    base, "WS", weak=weak, strong=strong, position=position
                )
    if include_scope:
        for weak in WEAK_SCOPE:
            key = f"W|{weak}"
            cases[key] = build(base, "W", weak=weak)
    expected = CORE_CONDITION_COUNT + (SCOPE_CONDITION_COUNT if include_scope else 0)
    if len(cases) != expected:
        raise AssertionError(f"condition count mismatch: {len(cases)} != {expected}")
    return cases


def event_spans(case: dict) -> list[tuple[int, int]]:
    return [
        (int(event["start"]), int(event["end"]))
        for event in case["labels"].get("events", [])
    ]


def views_any(span: tuple[int, int]) -> list[int]:
    a, b = span
    return [
        i for i, start in enumerate(STARTS)
        if a < start + WIN and b > start
    ]


def raw_sha(x: np.ndarray) -> str:
    payload = np.ascontiguousarray(x, dtype="<f8").view(np.uint8)
    return hashlib.sha256(payload).hexdigest()


def array_sha(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def verify_known_seed_disjointness() -> dict:
    """Audit known experiment seed ranges without opening any reserved split."""
    used_ranges = (
        range(202611260001, 202611260011),  # R3 bases
        (202611269001,),                    # R3 smoke
        range(202612010001, 202612010011),  # i94 DEV, #101/#103
        (202612019001, 202612019002),       # i94 smoke
        range(202612020001, 202612020011),  # i94 reserved range (record only)
        range(202612110001, 202612110401),  # i96 teacher train
        range(202612120001, 202612120041),  # i96 teacher validation
        range(202612140001, 202612140601),  # i96 augmentation
        range(202612150001, 202612150041),  # i96 augmentation validation
        range(202612980001, 202612980013),  # #99 H2 exposed frequency bases
        range(202612993001, 202612993004),  # #99 H1
        range(202612994001, 202612994013),  # #99 H2 held-out
        range(202612996001, 202612996005),  # #99 H3D
        range(202612997001, 202612997013),  # #99 H3F/H3X
        range(202612990101, 202612990291),  # #99 adapter-pilot event IDs
    )
    smoke = set(GENSMOKE_SEEDS)
    confirm2 = set(CONF2_SEED_RANGE)
    known = set().union(*(set(r) for r in used_ranges))
    assert not (smoke | confirm2) & known
    assert not smoke & confirm2
    return {
        "gen_smoke_seeds": sorted(smoke),
        "conf2_proposed_reserved_range": [
            min(confirm2), max(confirm2), len(confirm2)
        ],
        "known_ranges_checked": len(used_ranges),
        "overlap": False,
    }
