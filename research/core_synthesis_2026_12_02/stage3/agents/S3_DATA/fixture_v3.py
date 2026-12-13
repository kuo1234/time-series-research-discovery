"""Sealed Stage 3 confirmation-data fixture (generation/rendering only).

This module intentionally has no detector, score, kNN, matrix-profile, or
encoder API.  It builds arrays, renders views, checks event visibility, and
hashes those artifacts only.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import detrend

VERSION = "fixture_v3/1.0"
SEED_NAMESPACE = "S3:CONF3:v1"
T, WIN, STEP = 1440, 240, 60
STARTS = tuple(range(0, T - WIN + 1, STEP))
N_VIEWS = len(STARTS)

GAPS = {"SAME": 24, "NEAR": 120, "FAR": 300}
WEAK_CORE = ("SPIKE4_a0.4", "SHIFT32_a0.4")
STRONG_CORE = ("SPIKE4_a5", "SHIFT128_a3")
WEAK_SCOPE = ("BUMP16_a0.5", "VAR64_a0.06", "FREQ96_a0.1")
CONTEXT_SCOPE = ("CTXPHASE96", "CTXFLAT64")
CONDITIONS_PER_BASE = 29
UCR_SAMPLE_SEED = 202712060101
SEMI_UCR_SELECT_SEED = 202712060001


def rng_for(seed: int, family: str, stream: str) -> np.random.Generator:
    digest = hashlib.sha256(
        f"{SEED_NAMESPACE}:{family}:{stream}".encode("utf-8")
    ).digest()
    words = [
        int(seed),
        int.from_bytes(digest[:4], "little"),
        int.from_bytes(digest[4:8], "little"),
    ]
    return np.random.default_rng(np.random.SeedSequence(words))


def robust_range(x: np.ndarray) -> float:
    y = detrend(np.asarray(x, dtype=np.float64))
    lo, hi = np.quantile(y, (0.005, 0.995))
    result = float(hi - lo)
    if not np.isfinite(result) or result <= 1e-12:
        raise ValueError("degenerate robust detrended range")
    return result


def acf_summary(x: np.ndarray, max_lag: int = 4096) -> dict[str, Any]:
    """Label-free ACF period estimate.

    Select the first local maximum at lag >=24 with ACF >=0.15.  If none
    exists, use the maximum ACF on lags 24..240 and mark the fallback.
    """
    y = detrend(np.asarray(x, dtype=np.float64))
    y = y - float(np.mean(y))
    n = len(y)
    if n < 64 or not np.isfinite(y).all() or float(np.dot(y, y)) <= 1e-20:
        return {
            "period": 24,
            "acf_at_period": 0.0,
            "rule": "degenerate_fallback_lag24",
            "acf_peak_24_240": 0.0,
        }
    max_lag = min(int(max_lag), n // 3, n - 2)
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(y, nfft)
    acf = np.fft.irfft(f * np.conjugate(f), nfft)[: max_lag + 1]
    if not np.isfinite(acf[0]) or acf[0] <= 1e-20:
        return {
            "period": 24,
            "acf_at_period": 0.0,
            "rule": "degenerate_fallback_lag24",
            "acf_peak_24_240": 0.0,
        }
    acf = acf / acf[0]
    lo = min(24, max_lag)
    hi = min(240, max_lag)
    q = acf[lo : hi + 1]
    peak_lag_24_240 = lo + int(np.argmax(q)) if len(q) else lo
    peak_24_240 = float(acf[peak_lag_24_240])

    selected = None
    for lag in range(24, max_lag):
        if acf[lag] >= 0.15 and acf[lag] >= acf[lag - 1] and acf[lag] >= acf[lag + 1]:
            selected = lag
            break
    if selected is None:
        selected = peak_lag_24_240
        rule = "fallback_max_acf_lag24_240"
    else:
        rule = "first_local_max_acf_ge_0.15_lag24_to_max"
    return {
        "period": int(selected),
        "acf_at_period": float(acf[selected]),
        "rule": rule,
        "acf_peak_24_240": peak_24_240,
    }


def downsample_factor(acf: dict[str, Any]) -> int:
    period = int(acf["period"])
    if period <= 240:
        return 1
    return max(2, int(round(period / 120.0)))


def decimate_integer(x: np.ndarray, factor: int) -> np.ndarray:
    if int(factor) < 1:
        raise ValueError("downsampling factor must be a positive integer")
    return np.ascontiguousarray(np.asarray(x, dtype=np.float64)[:: int(factor)])


def raw_sha(x: np.ndarray) -> str:
    payload = np.ascontiguousarray(x, dtype="<f8").view(np.uint8)
    return hashlib.sha256(payload).hexdigest()


def array_sha(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_spec(name: str) -> tuple[str, int, float]:
    import re

    match = re.fullmatch(r"(SPIKE|BUMP|SHIFT|VAR|FREQ)(\d+)_a([0-9.]+)", name)
    if not match:
        raise ValueError(f"unknown event specification: {name}")
    return match.group(1), int(match.group(2)), float(match.group(3))


def _shape(kind: str, length: int, center: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "SPIKE":
        return np.ones(length, dtype=np.float64)
    if kind == "BUMP":
        k = np.arange(length, dtype=np.float64)
        return 0.5 * (1.0 - np.cos(2.0 * np.pi * (k + 0.5) / length))
    if kind == "SHIFT":
        values = np.ones(length, dtype=np.float64)
        ramp = min(2, length // 4)
        for i in range(ramp):
            values[i] = values[length - 1 - i] = (i + 1) / (ramp + 1)
        return values
    if kind == "FREQ":
        local_t = np.arange(length, dtype=np.float64)
        f0, f1 = 1 / 36.0, 1 / 8.0
        phase = 2 * np.pi * (
            f0 * local_t + (f1 - f0) * local_t**2 / (2 * max(length - 1, 1))
        )
        phase += float(rng.uniform(0, 2 * np.pi))
        taper = np.sin(np.pi * local_t / max(length - 1, 1)) ** 2
        return taper * np.sin(phase)
    raise ValueError(f"unsupported event shape {kind}")


def inject(
    x: np.ndarray,
    name: str,
    center: int,
    sign: float,
    rb: float,
    seed: int,
    family: str,
    role: str,
) -> tuple[np.ndarray, tuple[int, int]]:
    kind, length, amplitude = parse_spec(name)
    start = int(center) - length // 2
    end = start + length
    if start < 1 or end >= len(x):
        raise ValueError(f"event outside safe interval: {(start, end)}")
    out = np.asarray(x, dtype=np.float64).copy()
    rng = rng_for(seed, family, f"event:{role}:{name}")
    if kind == "VAR":
        out[start:end] += amplitude * rb * rng.standard_normal(length)
    else:
        out[start:end] += sign * amplitude * rb * _shape(kind, length, center, rng)
    return out, (start, end)


def _event(event_id: str, cls: str, span: tuple[int, int], event_type: str) -> dict:
    return {
        "id": event_id,
        "cls": cls,
        "start": int(span[0]),
        "end": int(span[1]),
        "type": event_type,
    }


def _case(base: dict, condition: str, x: np.ndarray, events: list[dict], **meta) -> dict:
    return {
        "name": condition,
        "base": base["name"],
        "x": np.asarray(x, dtype=np.float64),
        "labels": {
            "T": T,
            "kind": "benign" if condition.startswith("BEN_") else "anomalous",
            "events": events,
        },
        "meta": {
            **base["meta"],
            "base": base["name"],
            "seed": int(base["seed"]),
            "seed_namespace": SEED_NAMESPACE,
            "R_b": float(base["rb"]),
            **meta,
        },
    }


def _strong_center(weak_center: int, strong: str, position: str, side: int) -> int:
    _, length, _ = parse_spec(strong)
    offset = 32 + GAPS[position] + (length + 1) // 2
    return int(weak_center + side * offset)


def _ctx_phase(
    x: np.ndarray,
    start: int,
    period: int,
    seed: int,
    family: str,
) -> tuple[np.ndarray, int, str]:
    length = 96
    end = start + length
    candidates: list[tuple[float, int]] = []
    for source_start in range(0, len(x) - length + 1):
        if not (source_start + length <= start or source_start >= end):
            continue
        phase = (source_start - start) % period
        distance = abs(phase - period / 2.0)
        distance = min(distance, period - distance)
        candidates.append((distance, source_start))
    if not candidates:
        raise ValueError("no non-overlapping same-sequence phase source")
    best = min(value for value, _ in candidates)
    nearest = [s for value, s in candidates if value <= best + 1e-12]
    rng = rng_for(seed, family, "context_phase_source")
    source_start = int(rng.choice(nearest))
    source = np.asarray(x[source_start : source_start + length], dtype=np.float64)
    target = np.asarray(x[start:end], dtype=np.float64)
    source_std = float(np.std(source))
    target_std = float(np.std(target))
    if source_std <= 1e-12:
        replacement = np.full(length, float(np.mean(target)), dtype=np.float64)
    else:
        replacement = float(np.mean(target)) + (source - float(np.mean(source))) * (
            target_std / source_std
        )
    qlo, qhi = np.quantile(np.asarray(x, dtype=np.float64), (0.005, 0.995))
    replacement = np.clip(replacement, qlo, qhi)
    out = np.asarray(x, dtype=np.float64).copy()
    out[start:end] = replacement
    event_type = f"CTXPHASE96_acfP{period}_src{source_start}"
    return out, source_start, event_type


def _ctx_flat(x: np.ndarray, start: int, noise_scale: float = 0.15) -> np.ndarray:
    end = start + 64
    out = np.asarray(x, dtype=np.float64).copy()
    segment = out[start:end].copy()
    local_mean = float(np.mean(segment))
    flat = local_mean + noise_scale * (segment - local_mean)
    qlo, qhi = np.quantile(np.asarray(x, dtype=np.float64), (0.005, 0.995))
    out[start:end] = np.clip(flat, qlo, qhi)
    return out


def conditions_for_base(base: dict) -> dict[str, dict]:
    """Create exactly 29 fixture-v2 conditions plus two contextual conditions."""
    x0 = np.asarray(base["x0"], dtype=np.float64)
    if x0.shape != (T,) or not np.isfinite(x0).all():
        raise ValueError(f"{base['name']} N0 must be finite shape {(T,)}")
    rng = rng_for(int(base["seed"]), base["name"], "layout")
    weak_center = int(rng.integers(480, 961))
    strong_side = int(rng.choice((-1, 1)))
    weak_sign = float(rng.choice((-1.0, 1.0)))
    strong_sign = float(rng.choice((-1.0, 1.0)))
    benign_change = int(rng.integers(420, 1021))
    rb = float(base["rb"])
    cases: dict[str, dict] = {}

    cases["N0"] = _case(base, "N0", x0.copy(), [])
    cases["N1"] = _case(base, "N1", np.asarray(base["x1"], dtype=np.float64).copy(), [])
    x = x0.copy()
    x[benign_change:] += 0.8 * strong_sign * rb
    cases["BEN_LVL"] = _case(
        base, "BEN_LVL", x, [], benign_change=benign_change
    )
    x = x0.copy()
    x[benign_change:] = x[benign_change] + 2.0 * (
        x[benign_change:] - x[benign_change]
    )
    cases["BEN_AMP"] = _case(
        base, "BEN_AMP", x, [], benign_change=benign_change
    )

    for weak in WEAK_CORE:
        y, span = inject(
            x0, weak, weak_center, weak_sign, rb, int(base["seed"]),
            base["name"], "weak",
        )
        cases[f"W|{weak}"] = _case(
            base, f"W|{weak}", y, [_event("weak0", "weak", span, weak)],
            weak_type=weak, weak_center=weak_center,
        )

    for strong in STRONG_CORE:
        _, length, _ = parse_spec(strong)
        for position in GAPS:
            center = _strong_center(weak_center, strong, position, strong_side)
            y, span = inject(
                x0, strong, center, strong_sign, rb, int(base["seed"]),
                base["name"], "strong",
            )
            key = f"S|{strong}|{position}"
            cases[key] = _case(
                base, key, y, [_event("strong0", "strong", span, strong)],
                strong_type=strong, strong_center=center, position=position,
            )

    for weak in WEAK_CORE:
        for strong in STRONG_CORE:
            _, strong_length, _ = parse_spec(strong)
            for position in GAPS:
                center = _strong_center(weak_center, strong, position, strong_side)
                y, weak_span = inject(
                    x0, weak, weak_center, weak_sign, rb, int(base["seed"]),
                    base["name"], "weak",
                )
                y, strong_span = inject(
                    y, strong, center, strong_sign, rb, int(base["seed"]),
                    base["name"], "strong",
                )
                key = f"WS|{weak}|{strong}|{position}"
                cases[key] = _case(
                    base, key, y,
                    [
                        _event("weak0", "weak", weak_span, weak),
                        _event("strong0", "strong", strong_span, strong),
                    ],
                    weak_type=weak, strong_type=strong, weak_center=weak_center,
                    strong_center=center, position=position,
                )

    for spec in WEAK_SCOPE:
        y, span = inject(
            x0, spec, weak_center, weak_sign, rb, int(base["seed"]),
            base["name"], "scope",
        )
        key = f"W|{spec}"
        cases[key] = _case(
            base, key, y, [_event("weak0", "weak", span, spec)],
            weak_type=spec, weak_center=weak_center,
        )

    phase = base["meta"].get("acf", {})
    period = int(phase.get("period", 24))
    ctx_rng = rng_for(int(base["seed"]), base["name"], "context_layout")
    phase_center = int(ctx_rng.integers(480, 961))
    phase_start = phase_center - 48
    phase_x, phase_source, phase_type = _ctx_phase(
        x0, phase_start, period, int(base["seed"]), base["name"]
    )
    cases["W|CTXPHASE96"] = _case(
        base, "W|CTXPHASE96", phase_x,
        [_event("weak0", "weak", (phase_start, phase_start + 96), phase_type)],
        weak_center=phase_center, acf_period=period, phase_source_start=phase_source,
        contextual_rule=phase.get("rule", "acf_unspecified"),
        contextual_acf=float(phase.get("acf_at_period", 0.0)),
    )

    flat_center = int(ctx_rng.integers(480, 961))
    flat_start = flat_center - 32
    flat_x = _ctx_flat(x0, flat_start)
    cases["W|CTXFLAT64"] = _case(
        base, "W|CTXFLAT64", flat_x,
        [_event("weak0", "weak", (flat_start, flat_start + 64), "CTXFLAT64_noise0.15")],
        weak_center=flat_center, contextual_noise_scale=0.15,
    )

    if len(cases) != CONDITIONS_PER_BASE:
        raise AssertionError(
            f"condition count {len(cases)} != {CONDITIONS_PER_BASE}"
        )
    return cases


def load_renderer(renderer_path: str | Path):
    path = Path(renderer_path).expanduser().resolve()
    spec = importlib.util.spec_from_file_location("s3_i94_renderer", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import renderer at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render_views(x: np.ndarray, renderer) -> np.ndarray:
    own = renderer.Own()
    z = own(np.asarray(x, dtype=np.float64))
    images = np.stack(
        [
            renderer.draw(z[start : start + WIN], start)
            for start in STARTS
        ],
        axis=0,
    ).astype(np.uint8, copy=False)
    if images.shape != (N_VIEWS, WIN, WIN):
        raise AssertionError(f"renderer shape mismatch: {images.shape}")
    return images


def visible_event_views(
    images: np.ndarray, reference: np.ndarray, event: dict
) -> list[int]:
    start, end = int(event["start"]), int(event["end"])
    visible = []
    for i, view_start in enumerate(STARTS):
        lo_time = max(start, view_start)
        hi_time = min(end, view_start + WIN)
        if lo_time >= hi_time:
            continue
        lo_col = max(0, int(math.floor(lo_time - view_start - 1)))
        hi_col = min(WIN, int(math.ceil(hi_time - view_start + 1)))
        if hi_col > lo_col and np.any(
            images[i, :, lo_col:hi_col] != reference[i, :, lo_col:hi_col]
        ):
            visible.append(i)
    return visible


def write_dataset(
    cases: list[dict],
    bases: list[dict],
    out_dir: str | Path,
    renderer_path: str | Path,
    manifest_extra: dict | None = None,
) -> dict:
    """Render/hash cases and save NPZ plus JSON manifest; no scoring/encoding."""
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    renderer = load_renderer(renderer_path)
    base_by_name = {base["name"]: base for base in bases}
    references = {
        name: render_views(base["x0"], renderer)
        for name, base in base_by_name.items()
    }

    all_x = []
    keys = []
    labels = []
    metadata = []
    case_manifest = []
    visibility_rows = []
    for case in cases:
        x = np.asarray(case["x"], dtype=np.float64)
        if x.shape != (T,) or not np.isfinite(x).all():
            raise ValueError(f"invalid case array {case['base']}:{case['name']}")
        images = render_views(x, renderer)
        event_rows = []
        for event in case["labels"].get("events", []):
            visible_views = visible_event_views(
                images, references[case["base"]], event
            )
            row = {
                "base": case["base"],
                "condition": case["name"],
                "event_id": event["id"],
                "span": [int(event["start"]), int(event["end"])],
                "visible_views": visible_views,
                "visible": bool(visible_views),
            }
            visibility_rows.append(row)
            event_rows.append(row)
            if not visible_views:
                raise RuntimeError(
                    "event not visible in any event-column view: "
                    f"{case['base']}:{case['name']}:{event['id']}"
                )
        all_x.append(x)
        keys.append([case["base"], case["name"]])
        labels.append(case["labels"])
        metadata.append(case["meta"])
        case_manifest.append(
            {
                "base": case["base"],
                "condition": case["name"],
                "raw_sha256": raw_sha(x),
                "view_pixel_sha256": [
                    hashlib.sha256(np.ascontiguousarray(im).tobytes()).hexdigest()
                    for im in images
                ],
                "events_visibility": event_rows,
            }
        )

    x_array = np.stack(all_x).astype(np.float64, copy=False)
    np.savez_compressed(
        out_dir / "cases.npz",
        x=x_array,
        keys_json=np.asarray(json.dumps(keys, ensure_ascii=False)),
        labels_json=np.asarray(json.dumps(labels, ensure_ascii=False)),
        meta_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    manifest = {
        "fixture_version": VERSION,
        "seed_namespace": SEED_NAMESPACE,
        "T": T,
        "n_views_per_case": N_VIEWS,
        "view_starts": list(STARTS),
        "renderer_path": str(Path(renderer_path).expanduser()),
        "renderer_sha256": sha256_file(renderer_path),
        "normalizer": "i94_pipeline.Own",
        "render_fn": "i94_pipeline.draw",
        "cases_npz_sha256": sha256_file(out_dir / "cases.npz"),
        "n_cases": len(cases),
        "n_views": len(cases) * N_VIEWS,
        "bases": [
            {
                "name": base["name"],
                "seed": int(base["seed"]),
                "source": base["meta"].get("source"),
                "source_file": base["meta"].get("source_file"),
                "channel": base["meta"].get("channel"),
                "N0_source_range": base["meta"].get("N0_source_range"),
                "N1_source_range": base["meta"].get("N1_source_range"),
                "train_cut_raw": base["meta"].get("train_cut_raw"),
                "UCR_source_crop_range": base["meta"].get("UCR_source_crop_range"),
                "original_anomaly_range": base["meta"].get("original_anomaly_range"),
                "original_anomaly_length": base["meta"].get("original_anomaly_length"),
                "downsampled_anomaly_length": base["meta"].get(
                    "downsampled_anomaly_length"
                ),
                "downsample_factor": int(base["meta"].get("downsample_factor", 1)),
                "R_b": float(base["rb"]),
                "acf": base["meta"].get("acf"),
                "selection": base["meta"].get("selection"),
            }
            for base in bases
        ],
        "visibility": {
            "events_checked": len(visibility_rows),
            "events_visible": sum(bool(row["visible"]) for row in visibility_rows),
            "all_visible": all(bool(row["visible"]) for row in visibility_rows),
        },
        "cases": case_manifest,
        **(manifest_extra or {}),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest
