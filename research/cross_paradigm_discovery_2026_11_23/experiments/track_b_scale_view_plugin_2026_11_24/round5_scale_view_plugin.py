#!/usr/bin/env python3
"""Frozen Round 5 ViT4TS scale × view plug-in runner.

The three modes are deliberately separate. ``--phase0`` uses only newly
generated normal fixtures and exits before any condition labels or quality
metrics exist. ``--encode`` writes raw, per-view score arrays only. ``--evaluate``
reads those sealed arrays and computes the preregistered metrics.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import inspect
import json
import math
import os
import sys
import time
import types
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

import numpy as np

ROUND_DIR = Path(__file__).resolve().parent
SOURCE_COMMIT = "0be0fc57112debc488b646202884547465d4a0fa"
RAW_BASE = f"https://raw.githubusercontent.com/ZLHe0/VLM4TS/{SOURCE_COMMIT}/src/"
HF_REPO = "timm/vit_base_patch16_plus_clip_240.laion400m_e31"
HF_REV = "6dbe024bee4f13f90ad3676d92957e68868a616d"
HF_SHA256 = "f65b63daa30d38e9c4afe87ebd40140cee700cf0a1091711248f512f48706840"
HF_BYTES = 833543412
OPEN_CLIP_VERSION = "3.2.0"
OPEN_CLIP_SOURCE = Path("/tmp/trackb_openclip_3_2_0")
CHECKPOINT_DEFAULT = Path(
    "/private/tmp/trackb_hf_cache/models--timm--vit_base_patch16_plus_clip_240.laion400m_e31"
    f"/snapshots/{HF_REV}/open_clip_model.safetensors"
)

SOURCE_PINS = {
    "preprocessing/preprocess.py": "ea28f2da6a2722de4b4f5841ad959c719177f1b6dba5f9dc5aa80cc66085c6b3",
    "preprocessing/draw_image.py": "7838a40d69a7a5ff5efde70d73f58f8315d0f1798ea105ddc1a474d2d0221432",
    "models/model_utils.py": "1a71411ce0a9ccfe67fb758161ed6060d4544cb5c62dc892134d80af1f25efc3",
    "models/clip_vision.py": "4bdedd3cc63b21b0c2f8735e7f46e8170a43a3fa9b2e3a23be11d890ea21313f",
}

T = 720
WINDOW = 240
STEP = 60
N_VIEWS = 9
PATCH = 16
GRID = 15
WIDTH = 896
N_SCALES = 4  # P, M, L, and direct original LMP.
SCALE_NAMES = ("P", "M", "L", "LMP")
PLOT_PARAMS = ("-", 1, "*", 2, "black", (0, 1))
IMAGE_SIZE = (240, 240)
DEVICE_BATCH = 8

SUPPORT_SEEDS = tuple(range(202612051001, 202612051013))
RANK_FIT_SEEDS = tuple(range(202612052001, 202612052019))
GATE_CAL_SEEDS = tuple(range(202612053001, 202612053019))
TEST_SEEDS = tuple(range(202612054001, 202612054031))
RANDOM_VIEW_SEED = 202612059001
BOOTSTRAP_SEED = 202612059002

TEST_CONDITIONS = (
    "normal", "spike1", "spike4", "reversal8", "medium16", "long64",
    "phase_plus8", "period_drift_plus3pct", "linewidth2", "expanded_y",
    "spike4_linewidth2",
)
EVENT_INTERVALS = {
    "spike1": (360, 361),
    "spike4": (358, 362),
    "spike4_linewidth2": (358, 362),
    "reversal8": (356, 364),
    "medium16": (352, 368),
    "long64": (328, 392),
}
EVENT_FAMILIES = ("spike4", "reversal8", "medium16", "long64", "spike1")
LOCAL_DETAIL_FAMILY = ("spike4", "reversal8")
BENIGN_CONDITIONS = ("normal", "phase_plus8", "period_drift_plus3pct", "linewidth2", "expanded_y")
PRIMARY_START, PRIMARY_STOP = 180, 540


class GateFailure(RuntimeError):
    def __init__(self, gate: str, message: str, evidence: dict[str, Any] | None = None):
        super().__init__(message)
        self.gate = gate
        self.evidence = evidence or {}


@dataclass
class RuntimeStack:
    torch: Any
    functional: Any
    open_clip: Any
    model_cls: Any
    model_utils: Any
    draw_image: Callable[..., Any]
    preprocess: Callable[..., np.ndarray]
    source_hashes: dict[str, str]
    source_bytes: dict[str, bytes]
    checkpoint_path: Path
    checkpoint_sha256: str
    device: Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonable(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return "NaN" if math.isnan(number) else ("Infinity" if number > 0 else "-Infinity")
        return number
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def write_json_new(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(jsonable(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def load_and_pin_source() -> tuple[dict[str, bytes], dict[str, str]]:
    source_bytes: dict[str, bytes] = {}
    hashes: dict[str, str] = {}
    for relative, expected in SOURCE_PINS.items():
        url = RAW_BASE + relative
        try:
            data = urllib.request.urlopen(url, timeout=45).read()
        except Exception as exc:
            raise GateFailure("PINNED_SOURCE_FETCH", f"failed to fetch {relative}: {exc}") from exc
        actual = sha256_bytes(data)
        hashes[relative] = actual
        source_bytes[relative] = data
        if actual != expected:
            raise GateFailure("PINNED_SOURCE_HASH", f"pinned source hash mismatch for {relative}", {
                "expected_sha256": expected, "observed_sha256": actual,
            })
    return source_bytes, hashes


def verify_checkpoint(path: Path) -> tuple[Path, str]:
    requested = path.expanduser().absolute()
    if not requested.is_file():
        raise GateFailure("CHECKPOINT_ABSENT", f"checkpoint file not found: {requested}")
    actual_path = requested.resolve()
    actual_sha = sha256_file(actual_path)
    actual_bytes = actual_path.stat().st_size
    if actual_sha != HF_SHA256 or actual_bytes != HF_BYTES:
        raise GateFailure("CHECKPOINT_HASH", "pinned checkpoint identity mismatch", {
            "path": str(actual_path), "expected_sha256": HF_SHA256,
            "observed_sha256": actual_sha, "expected_bytes": HF_BYTES,
            "observed_bytes": actual_bytes,
        })
    if requested.name != "open_clip_model.safetensors" or HF_REV not in requested.parts:
        raise GateFailure("CHECKPOINT_REVISION_PATH", "checkpoint path does not name the sealed HF snapshot", {
            "requested_path": str(requested), "required_revision": HF_REV,
        })
    cache_root = requested.parents[3]
    repo_cache = cache_root / f"models--{HF_REPO.replace('/', '--')}"
    ref_path = repo_cache / "refs" / "main"
    if not ref_path.is_file() or ref_path.read_text(encoding="utf-8").strip() != HF_REV:
        raise GateFailure("CHECKPOINT_HF_REF", "isolated HF cache main ref is not pinned to the sealed revision", {
            "ref_path": str(ref_path), "expected_revision": HF_REV,
            "observed_revision": ref_path.read_text(encoding="utf-8").strip() if ref_path.is_file() else None,
        })
    os.environ["HF_HUB_CACHE"] = str(cache_root)
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        from huggingface_hub import hf_hub_download
        resolved = Path(hf_hub_download(
            repo_id=HF_REPO, filename="open_clip_model.safetensors", revision=HF_REV,
            cache_dir=str(cache_root), local_files_only=True,
        )).resolve()
    except Exception as exc:
        raise GateFailure("CHECKPOINT_HF_RESOLVER", f"pinned HF resolver could not use the cached checkpoint: {exc}") from exc
    if resolved != actual_path:
        raise GateFailure("CHECKPOINT_HF_RESOLVER", "pinned HF resolver selected a different checkpoint", {
            "expected_path": str(actual_path), "resolved_path": str(resolved),
        })
    return actual_path, actual_sha


def runtime_stack(checkpoint: Path, open_clip_source: Path, work_dir: Path) -> RuntimeStack:
    checkpoint_path, checkpoint_sha = verify_checkpoint(checkpoint)
    source_bytes, source_hashes = load_and_pin_source()

    source_path = open_clip_source.expanduser().resolve()
    if not source_path.is_dir():
        raise GateFailure("OPEN_CLIP_SOURCE_ABSENT", f"isolated OpenCLIP source directory is absent: {source_path}")
    if "open_clip" in sys.modules:
        del sys.modules["open_clip"]
    sys.path.insert(0, str(source_path))
    importlib.invalidate_caches()
    try:
        open_clip = importlib.import_module("open_clip")
    except Exception as exc:
        raise GateFailure("OPEN_CLIP_IMPORT", f"isolated OpenCLIP import failed: {exc}") from exc
    if getattr(open_clip, "__version__", None) != OPEN_CLIP_VERSION:
        raise GateFailure("OPEN_CLIP_VERSION", "isolated OpenCLIP version does not match the frozen 3.2.0 runtime", {
            "expected": OPEN_CLIP_VERSION, "observed": getattr(open_clip, "__version__", None),
            "module_path": getattr(open_clip, "__file__", None),
        })

    import torch
    import torch.nn.functional as F
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    import torchvision.transforms as transforms
    import warnings
    from io import BytesIO
    from scipy.signal import detrend

    torch.set_num_threads(min(4, torch.get_num_threads()))
    model_package = types.ModuleType("models")
    model_package.__path__ = []  # type: ignore[attr-defined]
    sys.modules["models"] = model_package
    mu = types.ModuleType("models.model_utils")
    mu.__file__ = f"pinned://VLM4TS/{SOURCE_COMMIT}/src/models/model_utils.py"
    exec(compile(source_bytes["models/model_utils.py"], mu.__file__, "exec"), mu.__dict__)
    sys.modules["models.model_utils"] = mu
    setattr(model_package, "model_utils", mu)
    cv = types.ModuleType("models.clip_vision")
    cv.__file__ = f"pinned://VLM4TS/{SOURCE_COMMIT}/src/models/clip_vision.py"
    exec(compile(source_bytes["models/clip_vision.py"], cv.__file__, "exec"), cv.__dict__)
    sys.modules["models.clip_vision"] = cv
    setattr(model_package, "clip_vision", cv)

    draw_mod = types.ModuleType("preprocessing.draw_image")
    draw_mod.__file__ = f"pinned://VLM4TS/{SOURCE_COMMIT}/src/preprocessing/draw_image.py"
    draw_env = {
        "os": os, "np": np, "plt": plt, "Image": Image,
        "transforms": transforms, "torch": torch, "warnings": warnings,
        "BytesIO": BytesIO,
    }
    exec(compile(source_bytes["preprocessing/draw_image.py"], draw_mod.__file__, "exec"), draw_env)
    draw_image = draw_env["draw_image"]

    preprocess_tree = ast.parse(source_bytes["preprocessing/preprocess.py"])
    preprocess_node = next((node for node in preprocess_tree.body
                            if isinstance(node, ast.FunctionDef) and node.name == "preprocess_time_series"), None)
    if preprocess_node is None:
        raise GateFailure("PREPROCESS_FUNCTION_ABSENT", "pinned preprocess_time_series function is absent")
    prep_env: dict[str, Any] = {"np": np, "detrend": detrend}
    exec(compile(ast.Module(body=[preprocess_node], type_ignores=[]),
                 f"pinned://VLM4TS/{SOURCE_COMMIT}/src/preprocessing/preprocess.py", "exec"), prep_env)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return RuntimeStack(torch, F, open_clip, cv.CLIP_AD, mu, draw_image,
                        prep_env["preprocess_time_series"], source_hashes,
                        source_bytes, checkpoint_path, checkpoint_sha, device)


def derive_rng(seed: int, namespace: str) -> np.random.Generator:
    digest = hashlib.sha256(namespace.encode("utf-8")).digest()
    words = [seed, int.from_bytes(digest[:4], "little"), int.from_bytes(digest[4:8], "little")]
    return np.random.default_rng(np.random.SeedSequence(words))


def generate_padded_base(seed: int, generator: str) -> np.ndarray:
    """Generate the padded raw normal base on u=-32…751."""
    u = np.arange(-32, 752, dtype=np.float64)
    rng = derive_rng(seed, f"round5:{generator}:base")
    if generator == "near_resonant_ar2":
        n = 500 + len(u)
        eps = 0.025 * rng.standard_t(5, n) / math.sqrt(5.0 / 3.0)
        x = np.zeros(n, dtype=np.float64)
        for i in range(2, n):
            x[i] = 1.90 * x[i - 1] - 0.91 * x[i - 2] + eps[i]
        padded = x[500:]
    elif generator == "two_frequency_chirp":
        phi_rng = derive_rng(seed, "round5:chirp:phases")
        phi1, phi2, phi3 = phi_rng.uniform(0.0, 2.0 * np.pi, 3)
        amplitude = 1.0 + 0.08 * np.sin(2.0 * np.pi * u / 240.0 + phi3)
        noise = 0.015 * rng.standard_t(5, len(u)) / math.sqrt(5.0 / 3.0)
        padded = (
            amplitude * np.sin(2.0 * np.pi * (u / 80.0 + 0.5 * 0.08 * u**2 / (720.0 * 80.0)) + phi1)
            + 0.30 * np.sin(2.0 * np.pi * (u / 31.0 - 0.5 * 0.05 * u**2 / (720.0 * 31.0)) + phi2)
            + noise
        )
    elif generator == "regime_switch_oscillator":
        phase_rng = derive_rng(seed, "round5:regime:phase")
        phi2 = float(phase_rng.uniform(0.0, 2.0 * np.pi))
        periods = np.where(u < 240.0, 64.0, np.where(u < 480.0, 72.0, 60.0))
        increments = 2.0 * np.pi / periods
        theta = np.zeros(len(u), dtype=np.float64)
        theta[1:] = np.cumsum(increments[:-1])
        noise = 0.02 * rng.standard_t(5, len(u)) / math.sqrt(5.0 / 3.0)
        padded = np.sin(theta) + 0.25 * np.sin(2.0 * theta + phi2) + noise
    else:
        raise ValueError(f"unknown base generator: {generator}")
    if padded.shape != u.shape or not np.isfinite(padded).all():
        raise RuntimeError(f"invalid generated series for {generator}, seed {seed}")
    return np.asarray(padded, dtype=np.float64)


def generate_base(seed: int, generator: str) -> np.ndarray:
    """Return the 720 raw base values at u=0…719."""
    return generate_padded_base(seed, generator)[32:32 + T]


def phase0_fixture() -> tuple[list[np.ndarray], np.ndarray, list[int]]:
    """Disjoint all-normal Phase 0 support/query fixture; no event labels exist."""
    fixture_seeds = [202612049001, 202612049002, 202612049003, 202612049004]
    support = [generate_base(seed, "near_resonant_ar2") for seed in fixture_seeds[:3]]
    query = generate_base(fixture_seeds[3], "near_resonant_ar2")
    return support, query, fixture_seeds


def render_series(series_id: str, raw_values: np.ndarray, params: tuple[Any, ...],
                  stack: RuntimeStack, work_dir: Path) -> np.ndarray:
    values = np.asarray(stack.preprocess(raw_values), dtype=np.float64)
    if values.shape != (T,) or not np.isfinite(values).all():
        raise GateFailure("PREPROCESS_NUMERIC", f"preprocessing failed for {series_id}")
    imgs = []
    for view_id, start in enumerate(range(0, T - WINDOW + 1, STEP)):
        image, _unused_mask = stack.draw_image(
            series_id=f"{series_id}_v{view_id}", save_path=str(work_dir),
            time_series=values[start:start + WINDOW],
            time_points=np.arange(start, start + WINDOW),
            anomaly_intervals=None, save_image=False,
            image_size=IMAGE_SIZE, dpi=100, plot_params=params,
            transform_type="line",
        )
        image = np.asarray(image, dtype=np.float32)
        if image.shape != (3, 240, 240) or not np.isfinite(image).all():
            raise GateFailure("RENDER_SHAPE", f"unexpected renderer output for {series_id}, view {view_id}", {
                "shape": list(image.shape),
            })
        imgs.append(image)
    if len(imgs) != N_VIEWS:
        raise GateFailure("VIEW_COUNT", f"expected 9 renderer views, got {len(imgs)}")
    return np.stack(imgs)


def encode_features(images: np.ndarray, stack: RuntimeStack, model: Any) -> dict[str, Any]:
    torch = stack.torch
    device = stack.device
    chunks: dict[str, list[Any]] = {"L": [], "M": [], "P": []}
    large_mask = mid_mask = None
    with torch.inference_mode():
        for start in range(0, len(images), DEVICE_BATCH):
            batch = torch.from_numpy(np.ascontiguousarray(images[start:start + DEVICE_BATCH])).to(device)
            out_l, out_m, out_p, _class, mask_l, mask_m = model.encode_image(batch, patch_size=PATCH)
            if out_l is None or out_m is None or mask_l is None or mask_m is None:
                raise GateFailure("MULTISCALE_OUTPUT_ABSENT", "pinned encoder omitted M/L features or masks")
            chunks["L"].append(out_l)
            chunks["M"].append(out_m)
            chunks["P"].append(out_p)
            if large_mask is None:
                large_mask, mid_mask = mask_l, mask_m
    result = {k: torch.cat(v, dim=0) for k, v in chunks.items()}
    assert large_mask is not None and mid_mask is not None
    shapes = {
        "P": tuple(result["P"].squeeze(2).shape[1:]),
        "M": tuple(result["M"].shape[1:]),
        "L": tuple(result["L"].shape[1:]),
    }
    expected = {"P": (225, WIDTH), "M": (196, WIDTH), "L": (169, WIDTH)}
    if shapes != expected:
        raise GateFailure("TOKEN_SHAPES", "P/M/L token shapes do not match the sealed contract", {
            "expected": {k: list(v) for k, v in expected.items()},
            "observed": {k: list(v) for k, v in shapes.items()},
        })
    for scale, tokens in result.items():
        if not torch.isfinite(tokens).all():
            raise GateFailure("FEATURE_FINITE", f"nonfinite {scale} token feature")
    result["P"] = result["P"]
    result["L_mask"] = large_mask
    result["M_mask"] = mid_mask
    return result


def numpy_few_shot(memory: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Independent NumPy reference for pinned coordinate median + cosine NN."""
    memory = np.asarray(memory, dtype=np.float32)
    query = np.asarray(query, dtype=np.float32)
    if memory.ndim == 4 and memory.shape[2] == 1:
        memory = memory.squeeze(2)
    if query.ndim == 4 and query.shape[2] == 1:
        query = query.squeeze(2)
    k = (memory.shape[0] - 1) // 2  # torch.median uses the lower median for even lengths.
    prototype = np.partition(memory, k, axis=0)[k].astype(np.float32, copy=False)
    q_norm = query / np.maximum(np.linalg.norm(query, axis=-1, keepdims=True), 1e-12)
    m_norm = prototype / np.maximum(np.linalg.norm(prototype, axis=-1, keepdims=True), 1e-12)
    similarity = np.matmul(q_norm, np.swapaxes(m_norm, -1, -2))
    return (0.5 * (1.0 - np.max(similarity, axis=-1))).astype(np.float32)


def numpy_harmonic(score_size: tuple[int, int, int], similarity: np.ndarray,
                   mask: Any) -> np.ndarray:
    """Independent implementation of upstream harmonic_aggregation, including idx+1."""
    batch, height, width = score_size
    values = np.asarray(similarity, dtype=np.float64)
    groups = np.asarray(mask.detach().cpu().numpy() if hasattr(mask, "detach") else mask).T.astype(np.int64)
    result = np.full((batch, height * width), np.nan, dtype=np.float64)
    for idx in range(height * width):
        selected = np.flatnonzero(np.any(groups == (idx + 1), axis=1))
        if selected.size:
            with np.errstate(divide="ignore", invalid="ignore"):
                denom = np.sum(1.0 / values[:, selected], axis=1)
                result[:, idx] = selected.size / denom
    return result.reshape(batch, height, width)


def numpy_bilinear_upsample(maps: np.ndarray, out_h: int = 240, out_w: int = 240) -> np.ndarray:
    """Bilinear resize with PyTorch interpolate's align_corners=False coordinates."""
    src = np.asarray(maps)
    dtype = src.dtype
    in_h, in_w = src.shape[-2:]
    ys = (np.arange(out_h, dtype=np.float64) + 0.5) * in_h / out_h - 0.5
    xs = (np.arange(out_w, dtype=np.float64) + 0.5) * in_w / out_w - 0.5
    ys = np.maximum(ys, 0.0)
    xs = np.maximum(xs, 0.0)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0).astype(dtype)
    wx = (xs - x0).astype(dtype)
    top_left = src[..., y0[:, None], x0[None, :]]
    top_right = src[..., y0[:, None], x1[None, :]]
    bottom_left = src[..., y1[:, None], x0[None, :]]
    bottom_right = src[..., y1[:, None], x1[None, :]]
    a = top_left * (1 - wx)[None, None, :] + top_right * wx[None, None, :]
    b = bottom_left * (1 - wx)[None, None, :] + bottom_right * wx[None, None, :]
    return (a * (1 - wy)[None, :, None] + b * wy[None, :, None]).astype(dtype, copy=False)


def top60_reference(images: np.ndarray) -> np.ndarray:
    values = np.asarray(images)
    k = 60
    return np.partition(values, values.shape[-2] - k, axis=-2)[..., -k:, :].mean(axis=-2)


def stitch_vectors(vectors: np.ndarray, starts: np.ndarray | None = None) -> np.ndarray:
    rows = np.asarray(vectors, dtype=np.float64)
    if starts is None:
        starts = np.arange(len(rows), dtype=int) * STEP
    final = np.zeros(T, dtype=np.float64)
    count = np.zeros(T, dtype=np.int64)
    for vector, start in zip(rows, starts):
        end = int(start) + len(vector)
        final[int(start):end] += vector
        count[int(start):end] += 1
    return np.divide(final, count, out=np.full(T, np.nan, dtype=np.float64), where=count > 0)


def mapping_manifest() -> dict[str, Any]:
    starts = list(range(0, T - WINDOW + 1, STEP))
    view_rows = []
    per_timestamp: list[dict[str, Any]] = []
    view_lists = [[] for _ in range(T)]
    multiplicity = np.zeros(T, dtype=np.int16)
    for view_id, start in enumerate(starts):
        view = {
            "view_id": view_id,
            "start": start,
            "phase_slot": view_id % 4,
            "start_index_mod16": start % 16,
            "absolute_timestamp_rule": "t = start + local_column",
            "local_patch_phase_rule": "local_column mod 16",
        }
        view_rows.append(view)
        for col in range(WINDOW):
            t = start + col
            view_lists[t].append({
                "view_id": view_id,
                "phase_slot": view_id % 4,
                "local_column": col,
                "local_patch_phase": col % 16,
            })
            multiplicity[t] += 1
    for timestamp, views in enumerate(view_lists):
        per_timestamp.append({"absolute_timestamp": timestamp, "views": views})
    bands = [multiplicity[i:i + STEP] for i in range(0, T, STEP)]
    band_counts = [int(np.unique(b).item()) if len(np.unique(b)) == 1 else -1 for b in bands]
    expected_band_counts = [1, 2, 3, 4, 4, 4, 4, 4, 4, 3, 2, 1]
    common = np.flatnonzero(multiplicity == 4)
    common_interval = [int(common[0]), int(common[-1]) + 1] if common.size else None
    return {
        "series_length": T,
        "window_width": WINDOW,
        "step": STEP,
        "ordered_views": view_rows,
        "per_timestamp_views": per_timestamp,
        "coverage_multiplicity": multiplicity.tolist(),
        "coverage_by_60_point_band": band_counts,
        "expected_coverage_by_60_point_band": expected_band_counts,
        "common_four_view_mask": [bool(v == 4) for v in multiplicity],
        "common_four_view_interval": common_interval,
        "common_four_view_count": int((multiplicity == 4).sum()),
        "coverage_counts": {str(k): int((multiplicity == k).sum()) for k in np.unique(multiplicity)},
    }


def keyed_observations(series_id: str, per_view: np.ndarray,
                       starts: list[int] | None = None) -> dict[tuple[str, int, int, int, int], np.ndarray]:
    """Build score observations under the complete five-field frozen key."""
    if starts is None:
        starts = list(range(0, T - WINDOW + 1, STEP))
    rows: dict[tuple[str, int, int, int, int], np.ndarray] = {}
    for view_id, (start, scores) in enumerate(zip(starts, per_view)):
        phase_slot = view_id % 4
        for col, value in enumerate(scores):
            key = (series_id, start + col, view_id, phase_slot, col % 16)
            if key in rows:
                raise GateFailure("OBSERVATION_KEY_DUPLICATE", "duplicate full observation key")
            rows[key] = np.asarray(value, dtype=np.float64)
    return rows


def keyed_peer_support(observations: dict[tuple[str, int, int, int, int], np.ndarray]) -> dict[tuple[str, int, int, int, int], list[tuple[int, np.ndarray]]]:
    by_time: dict[tuple[str, int], list[tuple[tuple[str, int, int, int, int], np.ndarray]]] = {}
    for key, value in observations.items():
        by_time.setdefault((key[0], key[1]), []).append((key, value))
    peers: dict[tuple[str, int, int, int, int], list[tuple[int, np.ndarray]]] = {}
    for entries in by_time.values():
        for key, _value in entries:
            peers[key] = [(other[2], value) for other, value in entries if other[2] != key[2]]
    return peers


def a2_pair_g(a: float, b: float, tau_e: float) -> float:
    """The single production implementation of the Amendment A2 pair function."""
    return math.sqrt(a * b) if a > tau_e and b > tau_e else 0.0


def a2_pairwise_supported(excesses: list[float] | np.ndarray, tau_e: float) -> float:
    values = np.asarray(excesses, dtype=np.float64)
    if values.size < 2:
        return 0.0
    terms = [a2_pair_g(float(values[i]), float(values[j]), tau_e)
             for i in range(len(values)) for j in range(i + 1, len(values))]
    return float(sum(terms) / len(terms))


def a2_random_cross_view(target: dict[int, float], donor: dict[int, float],
                         view_ids: list[int], tau_e: float) -> float:
    if len(view_ids) < 2:
        return 0.0
    terms = []
    for i in range(len(view_ids)):
        for j in range(i + 1, len(view_ids)):
            v, w = view_ids[i], view_ids[j]
            terms.append((a2_pair_g(target[v], donor[w], tau_e)
                          + a2_pair_g(target[w], donor[v], tau_e)) / 2.0)
    return float(sum(terms) / len(terms))


def timestamp_views(timestamp: int) -> list[int]:
    return [view_id for view_id, start in enumerate(range(0, 481, STEP))
            if start <= timestamp < start + WINDOW]


def ordered_view_signature(timestamp: int) -> tuple[Any, ...]:
    views = timestamp_views(timestamp)
    return (len(views), tuple((view_id % 4, (timestamp - view_id * STEP) % 16) for view_id in views))


def random_support_donor_manifest(base_seed: int) -> dict[str, Any]:
    """Create an A6 base-seed map shared by every condition variant."""
    strata: dict[tuple[Any, ...], list[int]] = {}
    for timestamp in range(T):
        strata.setdefault(ordered_view_signature(timestamp), []).append(timestamp)
    rng = derive_rng(RANDOM_VIEW_SEED, f"round5:random_view_support:base_seed:{base_seed}")
    donor = np.full(T, -1, dtype=np.int32)
    group_sizes: list[int] = []
    missing = 0
    for signature, members in sorted(strata.items(), key=lambda row: repr(row[0])):
        group_sizes.append(len(members))
        if len(members) < 2:
            missing += len(members)
            continue
        shuffled = np.asarray(rng.permutation(members), dtype=np.int32)
        offset = int(rng.integers(1, len(shuffled)))
        for idx, target in enumerate(shuffled):
            donor[target] = shuffled[(idx + offset) % len(shuffled)]
    donor_view_lists: list[list[int] | None] = []
    shared_view_lists: list[list[int]] = []
    shared_view_counts: list[int] = []
    for target, donor_t in enumerate(donor):
        target_views = timestamp_views(target)
        donor_views = timestamp_views(int(donor_t)) if donor_t >= 0 else []
        shared = sorted(set(target_views).intersection(donor_views))
        donor_view_lists.append(donor_views if donor_t >= 0 else None)
        shared_view_lists.append(shared)
        shared_view_counts.append(len(shared))
    for timestamp, donor_t in enumerate(donor):
        if donor_t >= 0 and (donor_t == timestamp or ordered_view_signature(int(donor_t)) != ordered_view_signature(timestamp)):
            raise GateFailure("RANDOM_SUPPORT_DERANGEMENT", "random-support donor violates exact-signature derangement", {
                "target": timestamp, "donor": int(donor_t),
            })
    return {
        "base_seed": int(base_seed),
        "seed_namespace": RANDOM_VIEW_SEED,
        "random_seed_derivation": f"SHA256 namespace + base_seed via SeedSequence; {RANDOM_VIEW_SEED}",
        "signature_definition": "(coverage_count, [(phase_slot, local_patch_phase), ...]) ordered by view_id",
        "strata_count": len(strata), "stratum_sizes": group_sizes,
        "singleton_or_missing_donor_timestamp_count": missing,
        "signature_by_timestamp": [repr(ordered_view_signature(t)) for t in range(T)],
        "donor_timestamp_by_target": [int(v) if v >= 0 else None for v in donor],
        "donor_timestamp_offset_by_target": [int(v - t) if v >= 0 else None for t, v in enumerate(donor)],
        "target_view_ids_by_timestamp": [timestamp_views(t) for t in range(T)],
        "donor_view_ids_by_timestamp": donor_view_lists,
        "shared_view_ids_by_target": shared_view_lists,
        "shared_view_id_count_by_target": shared_view_counts,
    }


def reducer_sentinel() -> dict[str, Any]:
    x = np.asarray([[2.0, 2.0, 0.0, 0.0], [2.0, 1.0, 1.0, 0.0]], dtype=np.float64)
    threshold = 0.5
    means = x.mean(axis=1)
    maxes = x.max(axis=1)
    medians = np.median(x, axis=1)
    mins = x.min(axis=1)
    if not (np.allclose(means, 1.0) and np.allclose(maxes, 2.0)
            and np.allclose(medians, 1.0) and np.allclose(mins, 0.0)):
        raise GateFailure("REDUCER_SENTINEL_SUMMARIES", "A2 hand fixture reducer summaries do not match")

    pair_score = lambda row: a2_pairwise_supported(row, threshold)
    aligned = np.asarray([pair_score(row) for row in x])
    expected = np.asarray([1.0 / 3.0, (2.0 * math.sqrt(2.0) + 1.0) / 6.0])
    if np.max(np.abs(aligned - expected)) > 1e-12 or np.isclose(aligned[0], aligned[1]):
        raise GateFailure("PAIRWISE_SENTINEL", "A2 pairwise-supported sentinel failed", {
            "observed": aligned.tolist(), "expected": expected.tolist(),
        })
    permutation_max_error = 0.0
    for row, baseline in zip(x, aligned):
        for permutation in __import__("itertools").permutations(range(4)):
            permutation_max_error = max(permutation_max_error, abs(pair_score(row[list(permutation)]) - baseline))
    if permutation_max_error > 1e-10:
        raise GateFailure("PHASE_SLOT_INVARIANCE_SENTINEL", "pair operator changed after a phase-slot permutation", {
            "max_abs_error": permutation_max_error,
        })
    # A fixed phase-slot selector must reproduce the same increment on both fixtures.
    # No one coordinate yields the distinct A2 pair scores on both rows.
    selector_aliases = {
        f"slot_{slot}": bool(np.allclose(x[:, slot], aligned, atol=1e-12, rtol=0.0))
        for slot in range(4)
    }
    if any(selector_aliases.values()):
        raise GateFailure("VIEW_SELECTOR_SENTINEL", "a fixed single-view selector aliases the A2 operator", selector_aliases)
    return {
        "threshold": threshold,
        "vectors": x.tolist(),
        "mean": means.tolist(), "max": maxes.tolist(),
        "median": medians.tolist(), "min": mins.tolist(),
        "G": aligned.tolist(),
        "expected_G": expected.tolist(),
        "fixed_view_selector_aliases": selector_aliases,
        "phase_slot_permutation_max_abs_error": permutation_max_error,
        "all_simple_reducer_summaries_equal": True,
        "G_differs": True,
    }


def non_commutation_sentinel(stack: RuntimeStack) -> dict[str, Any]:
    maps = np.zeros((3, 15, 15), dtype=np.float64)
    maps[0, 0:4, :] = 1.0
    maps[1, 4:8, :] = 1.0
    maps[2, 8:12, :] = 1.0
    fused = np.mean(maps, axis=0, keepdims=True)
    fused_up = numpy_bilinear_upsample(fused)
    separate_up = numpy_bilinear_upsample(maps)
    fused_readout = float(top60_reference(fused_up)[0].mean())
    separate_readout = float(top60_reference(separate_up).mean(axis=0).mean())
    difference = abs(fused_readout - separate_readout)
    if difference <= 1e-3:
        raise GateFailure("FUSION_NONCOMMUTATION_SENTINEL", "fused-map readout unexpectedly commutes with per-scale readout", {
            "fused_readout": fused_readout, "mean_separate_readout": separate_readout,
        })
    return {
        "map_shape": [15, 15],
        "fused_map_readout": fused_readout,
        "mean_of_separate_scale_readouts": separate_readout,
        "absolute_difference": difference,
        "readout_is_noncommutative": True,
    }


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return float("inf")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return float("inf")
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0


def max_abs_matching_nonfinite(a: np.ndarray, b: np.ndarray) -> float:
    """Compare raw maps only after requiring identical NaN and infinity masks."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return float("inf")
    masks_match = (
        np.array_equal(np.isnan(a), np.isnan(b))
        and np.array_equal(np.isposinf(a), np.isposinf(b))
        and np.array_equal(np.isneginf(a), np.isneginf(b))
    )
    if not masks_match:
        return float("inf")
    finite = np.isfinite(a) & np.isfinite(b)
    return float(np.max(np.abs(a[finite].astype(np.float64) - b[finite].astype(np.float64)))) if finite.any() else 0.0


def score_phase0_fixture(stack: RuntimeStack, model: Any, support_features: dict[str, Any],
                         query_features: dict[str, Any]) -> dict[str, Any]:
    torch, F, mu = stack.torch, stack.functional, stack.model_utils
    support_arrays = {s: support_features[s].detach().cpu().numpy() for s in ("P", "M", "L")}
    query_arrays = {s: query_features[s].detach().cpu().numpy() for s in ("P", "M", "L")}
    masks = {"L": support_features["L_mask"], "M": support_features["M_mask"]}
    query_torch = {s: query_features[s] for s in ("P", "M", "L")}
    memory = {
        "P": {"phase0_normal_support": support_features["P"]},
        "M": {"phase0_normal_support": support_features["M"]},
        "L": {"phase0_normal_support": support_features["L"]},
    }
    names = ["phase0_normal_support"] * N_VIEWS
    raw_scores = {
        scale: mu.few_shot(memory[scale], query_torch[scale], names)
        for scale in ("P", "M", "L")
    }
    lmap = mu.harmonic_aggregation((N_VIEWS, GRID, GRID), raw_scores["L"], masks["L"])
    mmap = mu.harmonic_aggregation((N_VIEWS, GRID, GRID), raw_scores["M"], masks["M"])
    pmap = raw_scores["P"].reshape(N_VIEWS, GRID, GRID)
    raw_map_nonfinite = {
        "L": {"nan": int(torch.isnan(lmap).sum().item()), "posinf": int(torch.isposinf(lmap).sum().item()), "neginf": int(torch.isneginf(lmap).sum().item())},
        "M": {"nan": int(torch.isnan(mmap).sum().item()), "posinf": int(torch.isposinf(mmap).sum().item()), "neginf": int(torch.isneginf(mmap).sum().item())},
        "P": {"nan": int(torch.isnan(pmap).sum().item()), "posinf": int(torch.isposinf(pmap).sum().item()), "neginf": int(torch.isneginf(pmap).sum().item())},
    }
    # Match the pinned original call's default NaN/±Inf replacement exactly.
    fused_map = torch.nan_to_num((lmap + mmap + pmap) / 3.0)
    lmp_up = F.interpolate(fused_map.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy()
    p_up = F.interpolate(pmap.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy()
    # The original fused path replaces the harmonic map's uncovered cells by
    # zero before image readout. Apply that same map convention to the separate
    # M/L observation channels; geometric view/timestamp absence stays NaN.
    l_scale_map = torch.nan_to_num(lmap, nan=0.0, posinf=0.0, neginf=0.0)
    m_scale_map = torch.nan_to_num(mmap, nan=0.0, posinf=0.0, neginf=0.0)
    l_scale_up = F.interpolate(l_scale_map.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy()
    m_scale_up = F.interpolate(m_scale_map.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy()
    lmp_vecs = np.stack([mu.aggregate_anomaly_map(m, 0.25) for m in lmp_up])
    p_vecs = np.stack([mu.aggregate_anomaly_map(m, 0.25) for m in p_up])
    l_scale_vecs = np.stack([mu.aggregate_anomaly_map(m, 0.25) for m in l_scale_up])
    m_scale_vecs = np.stack([mu.aggregate_anomaly_map(m, 0.25) for m in m_scale_up])
    for scale_name, projected in (("P", p_vecs), ("M", m_scale_vecs), ("L", l_scale_vecs), ("LMP", lmp_vecs)):
        if not np.isfinite(projected).all():
            raise GateFailure("PER_SCALE_PROJECTION_FINITE", f"nonfinite projected {scale_name} point values")
    lmp_stitched = mu.stitch_anomaly_maps(lmp_up, 4, 0.25)
    p_stitched = mu.stitch_anomaly_maps(p_up, 4, 0.25)

    ref_scores = {
        scale: numpy_few_shot(support_arrays[scale], query_arrays[scale])
        for scale in ("P", "M", "L")
    }
    ref_l = numpy_harmonic((N_VIEWS, GRID, GRID), ref_scores["L"], masks["L"])
    ref_m = numpy_harmonic((N_VIEWS, GRID, GRID), ref_scores["M"], masks["M"])
    ref_p = ref_scores["P"].reshape(N_VIEWS, GRID, GRID)
    ref_fused = np.nan_to_num((ref_l + ref_m + ref_p) / 3.0)
    ref_lmp_up = numpy_bilinear_upsample(ref_fused)
    ref_p_up = numpy_bilinear_upsample(ref_p)
    ref_l_scale_up = numpy_bilinear_upsample(np.nan_to_num(ref_l, nan=0.0, posinf=0.0, neginf=0.0))
    ref_m_scale_up = numpy_bilinear_upsample(np.nan_to_num(ref_m, nan=0.0, posinf=0.0, neginf=0.0))
    ref_lmp_vecs = top60_reference(ref_lmp_up)
    ref_p_vecs = top60_reference(ref_p_up)
    ref_l_scale_vecs = top60_reference(ref_l_scale_up)
    ref_m_scale_vecs = top60_reference(ref_m_scale_up)
    ref_lmp_stitched = stitch_vectors(ref_lmp_vecs)
    ref_p_stitched = stitch_vectors(ref_p_vecs)
    direct_rebuilt_lmp = stitch_vectors(lmp_vecs)
    direct_rebuilt_p = stitch_vectors(p_vecs)

    errors = {
        "LMP_map_max_abs": max_abs(fused_map.detach().cpu().numpy(), ref_fused),
        "P_map_max_abs": max_abs(pmap.detach().cpu().numpy(), ref_p),
        "M_map_max_abs": max_abs_matching_nonfinite(mmap.detach().cpu().numpy(), ref_m),
        "L_map_max_abs": max_abs_matching_nonfinite(lmap.detach().cpu().numpy(), ref_l),
        "LMP_upsampled_max_abs": max_abs(lmp_up, ref_lmp_up),
        "P_upsampled_max_abs": max_abs(p_up, ref_p_up),
        "M_upsampled_max_abs": max_abs(m_scale_up, ref_m_scale_up),
        "L_upsampled_max_abs": max_abs(l_scale_up, ref_l_scale_up),
        "LMP_per_view_240_column_max_abs": max_abs(lmp_vecs, ref_lmp_vecs),
        "P_per_view_240_column_max_abs": max_abs(p_vecs, ref_p_vecs),
        "M_per_view_240_column_max_abs": max_abs(m_scale_vecs, ref_m_scale_vecs),
        "L_per_view_240_column_max_abs": max_abs(l_scale_vecs, ref_l_scale_vecs),
        "LMP_stitched_max_abs": max_abs(lmp_stitched, ref_lmp_stitched),
        "P_stitched_max_abs": max_abs(p_stitched, ref_p_stitched),
        "LMP_official_reconstruction_max_abs": max_abs(lmp_stitched, direct_rebuilt_lmp),
        "P_official_reconstruction_max_abs": max_abs(p_stitched, direct_rebuilt_p),
    }
    failed = {k: v for k, v in errors.items() if v > 1e-6}
    if failed:
        raise GateFailure("UPSTREAM_REFERENCE_PARITY", "direct upstream scores differ from independent reference by >1e-6", {
            "errors": errors, "failed": failed,
        })
    raw_by_view = np.stack([p_vecs, m_scale_vecs, l_scale_vecs, lmp_vecs], axis=-1)
    keyed = keyed_observations("phase0_query_normal", raw_by_view)
    peers = keyed_peer_support(keyed)
    if len(keyed) != N_VIEWS * WINDOW or len(peers) != len(keyed):
        raise GateFailure("OBSERVATION_KEY_COVERAGE", "not every supported Phase 0 point has a full-key observation and peer entry", {
            "observations": len(keyed), "expected": N_VIEWS * WINDOW, "peer_entries": len(peers),
        })
    mapping = mapping_manifest()
    per_time = {row["absolute_timestamp"]: row["views"] for row in mapping["per_timestamp_views"]}
    for key, peer_rows in peers.items():
        series_id, timestamp, view_id, phase_slot, local_patch_phase = key
        matching = [row for row in per_time[timestamp] if row["view_id"] == view_id]
        if len(matching) != 1 or matching[0]["phase_slot"] != phase_slot or matching[0]["local_patch_phase"] != local_patch_phase:
            raise GateFailure("OBSERVATION_KEY_MAPPING", "full observation key does not match the timestamp manifest", {
                "key": key, "manifest_rows": matching,
            })
        expected_peer_ids = {row["view_id"] for row in per_time[timestamp] if row["view_id"] != view_id}
        observed_peer_ids = [view_id_peer for view_id_peer, _value in peer_rows]
        if set(observed_peer_ids) != expected_peer_ids or len(observed_peer_ids) != len(expected_peer_ids):
            raise GateFailure("PEER_SUPPORT_MAPPING", "peer support does not equal the other covering views", {
                "key": key, "expected_peer_ids": sorted(expected_peer_ids), "observed_peer_ids": observed_peer_ids,
            })
        if len(set(observed_peer_ids)) != len(per_time[timestamp]) - 1:
            raise GateFailure("PEER_SELF_EXCLUSION", "peer support does not contain exactly coverage(t)-1 distinct peer IDs", {
                "key": key, "coverage": len(per_time[timestamp]), "observed_peer_ids": observed_peer_ids,
            })
    return {
        "errors_max_abs": errors,
        "tolerance": 1e-6,
        "all_parity_checks_pass": True,
        "upstream_lmp_view_vectors": lmp_vecs.tolist(),
        "upstream_p_view_vectors": p_vecs.tolist(),
        "upstream_m_view_vectors": m_scale_vecs.tolist(),
        "upstream_l_view_vectors": l_scale_vecs.tolist(),
        "upstream_lmp_stitched": lmp_stitched.tolist(),
        "upstream_p_stitched": p_stitched.tolist(),
        "reference_lmp_stitched": ref_lmp_stitched.tolist(),
        "reference_p_stitched": ref_p_stitched.tolist(),
        "observation_key_schema": ["series_id", "absolute_timestamp", "view_id", "phase_slot", "local_patch_phase"],
        "keyed_observation_count": len(keyed),
        "keyed_peer_support_count": len(peers),
        "per_scale_raw_map_nonfinite_counts": raw_map_nonfinite,
        "per_scale_projected_values_finite": True,
        "sample_observation_keys": [list(k) for k in list(keyed)[:6]],
        "peer_self_exclusion_pass": True,
    }


def run_phase0(checkpoint: Path, open_clip_source: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "schema": "round5-phase0-preflight-v1",
        "mode": "phase0",
        "status": "STARTED",
        "started_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "quality_metrics_computed": False,
        "event_labels_loaded": False,
        "real_data_or_benchmark_labels_read": False,
        "source_commit": SOURCE_COMMIT,
        "source_hashes_expected": SOURCE_PINS,
        "checkpoint_expected": {"repo": HF_REPO, "revision": HF_REV, "sha256": HF_SHA256, "bytes": HF_BYTES},
    }
    with TemporaryDirectory(prefix="round5_phase0_", dir=str(ROUND_DIR)) as tmp:
        work_dir = Path(tmp)
        os.environ["MPLCONFIGDIR"] = str(work_dir / "mplconfig")
        stack = runtime_stack(checkpoint, open_clip_source, work_dir)
        torch = stack.torch
        model_t0 = time.perf_counter()
        model = stack.model_cls(model_name="ViT-B-16-plus-240", device=stack.device,
                                image_size=IMAGE_SIZE)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        init_s = time.perf_counter() - model_t0
        if model.training or model.model.training or any(p.requires_grad for p in model.parameters()):
            raise GateFailure("FROZEN_EVAL_MODE", "CLIP_AD is not fully frozen in eval mode")

        support_raw, query_raw, fixture_seeds = phase0_fixture()
        support_images = np.concatenate([
            render_series(f"p0_support_{i}", x, PLOT_PARAMS, stack, work_dir)
            for i, x in enumerate(support_raw)
        ])
        query_images = render_series("p0_query_normal", query_raw, PLOT_PARAMS, stack, work_dir)
        support_features = encode_features(support_images, stack, model)
        query_features = encode_features(query_images, stack, model)

        token_shapes = {
            "P": list(query_features["P"].shape[1:]),
            "M": list(query_features["M"].shape[1:]),
            "L": list(query_features["L"].shape[1:]),
        }
        # The CLIP_AD wrapper returns P with its singleton scale dimension.
        token_shapes["P"] = list(query_features["P"].squeeze(2).shape[1:])
        token_shape_pass = token_shapes == {"P": [225, WIDTH], "M": [196, WIDTH], "L": [169, WIDTH]}
        if not token_shape_pass:
            raise GateFailure("TOKEN_SHAPES", "Phase 0 P/M/L token shapes failed", {"observed": token_shapes})

        geometry = mapping_manifest()
        expected_coverage = [1, 2, 3, 4, 4, 4, 4, 4, 4, 3, 2, 1]
        if geometry["coverage_by_60_point_band"] != expected_coverage:
            raise GateFailure("COVERAGE_MULTIPLICITY", "window coverage does not match the sealed 12-band sequence", {
                "expected": expected_coverage, "observed": geometry["coverage_by_60_point_band"],
            })
        if geometry["common_four_view_interval"] != [180, 540] or geometry["common_four_view_count"] != 360:
            raise GateFailure("COMMON_FOUR_VIEW_MASK", "four-view primary mask does not equal [180,540)", geometry)
        if [v["view_id"] for v in geometry["ordered_views"]] != list(range(9)):
            raise GateFailure("VIEW_ORDER", "view IDs are not unique ordered 0..8")
        if [v["start"] for v in geometry["ordered_views"]] != list(range(0, 481, 60)):
            raise GateFailure("VIEW_STARTS", "view starts do not equal 0,60,...,480")
        expected_phase_slots = [0, 1, 2, 3, 0, 1, 2, 3, 0]
        observed_phase_slots = [v["phase_slot"] for v in geometry["ordered_views"]]
        if observed_phase_slots != expected_phase_slots:
            raise GateFailure("PHASE_SLOTS", "view phase slots do not equal view_id mod 4", {
                "expected": expected_phase_slots, "observed": observed_phase_slots,
            })
        expected_start_phases = [0, 12, 8, 4, 0, 12, 8, 4, 0]
        observed_start_phases = [v["start_index_mod16"] for v in geometry["ordered_views"]]
        if observed_start_phases != expected_start_phases:
            raise GateFailure("START_INDEX_MOD16", "view starts do not retain start_index mod 16", {
                "expected": expected_start_phases, "observed": observed_start_phases,
            })
        # Every point's explicit view list must match the exact interval rule t=start+column.
        for row in geometry["per_timestamp_views"]:
            t = row["absolute_timestamp"]
            expected_ids = [i for i, start in enumerate(range(0, 481, 60)) if start <= t < start + WINDOW]
            observed_ids = [v["view_id"] for v in row["views"]]
            if observed_ids != expected_ids:
                raise GateFailure("TIMESTAMP_VIEW_MAPPING", f"wrong view list at t={t}", {
                    "expected_view_ids": expected_ids, "observed_view_ids": observed_ids,
                })
            for row_view in row["views"]:
                expected_col = t - row_view["view_id"] * STEP
                if row_view["local_column"] != expected_col or row_view["local_patch_phase"] != expected_col % 16:
                    raise GateFailure("LOCAL_ABSOLUTE_MAPPING", f"wrong local/absolute mapping at t={t}", row_view)

        sentinel = reducer_sentinel()
        noncommutation = non_commutation_sentinel(stack)
        parity = score_phase0_fixture(stack, model, support_features, query_features)
        visual = model.model.visual
        actual_config = {
            "model_name": "ViT-B-16-plus-240",
            "pretrained": "laion400m_e31",
            "clip_ad_constructor_signature": str(inspect.signature(stack.model_cls)),
            "image_size": IMAGE_SIZE,
            "vision_cfg": {"output_tokens": True, "width": WIDTH, "image_size": 240, "layers": 12, "patch_size": PATCH},
            "visual_image_size": jsonable(getattr(visual, "image_size", None)),
            "visual_patch_size": jsonable(getattr(visual, "patch_size", None)),
            "visual_width": jsonable(getattr(visual, "width", None)),
            "visual_transformer_layers": len(getattr(getattr(visual, "transformer", None), "resblocks", [])),
        }
        result.update({
            "status": "PASS",
            "source_hashes_observed": stack.source_hashes,
            "checkpoint": {"path": str(stack.checkpoint_path), "sha256": stack.checkpoint_sha256,
                           "bytes": stack.checkpoint_path.stat().st_size, "repo": HF_REPO, "revision": HF_REV},
            "runtime": {
                "device": str(stack.device),
                "open_clip_version": stack.open_clip.__version__,
                "open_clip_module": str(Path(stack.open_clip.__file__).resolve()),
                "torch": torch.__version__,
                "torchvision": importlib.import_module("torchvision").__version__,
                "numpy": np.__version__,
                "scipy": importlib.import_module("scipy").__version__,
                "matplotlib": importlib.import_module("matplotlib").__version__,
                "encoder_init_seconds": init_s,
                "model_eval": not model.training and not model.model.training,
                "all_parameters_frozen": not any(p.requires_grad for p in model.parameters()),
                "inference_mode_used": True,
            },
            "model_config": actual_config,
            "token_shapes": token_shapes,
            "token_shapes_pass": token_shape_pass,
            "geometry": geometry,
            "phase0_fixture": {
                "base_generator": "near_resonant_ar2 normal only",
                "base_seeds": fixture_seeds,
                "support_series": len(support_raw),
                "query_series": 1,
                "support_and_query_disjoint": True,
                "conditions": ["normal"],
                "event_intervals_present": False,
            },
            "direct_upstream_reference_parity": parity,
            "fused_map_noncommutation_sentinel": noncommutation,
            "pairwise_reducer_phase_sentinel": sentinel,
            "phase0_gate": "PASS",
        })
    result["runner_sha256"] = sha256_file(Path(__file__))
    result["completed_local"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return result


def write_phase0_failure(exc: Exception, checkpoint: Path, open_clip_source: Path) -> dict[str, Any]:
    if isinstance(exc, GateFailure):
        gate, evidence = exc.gate, exc.evidence
    else:
        gate, evidence = "UNHANDLED_PHASE0_EXCEPTION", {"error_type": type(exc).__name__}
    return {
        "schema": "round5-phase0-preflight-v1", "mode": "phase0", "status": "INCONCLUSIVE",
        "quality_metrics_computed": False, "event_labels_loaded": False,
        "real_data_or_benchmark_labels_read": False, "phase0_gate": "FAIL",
        "failed_gate": gate, "error": str(exc), "evidence": evidence,
        "checkpoint_requested": str(checkpoint), "open_clip_source_requested": str(open_clip_source),
        "runner_sha256": sha256_file(Path(__file__)),
        "completed_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def condition_values(padded_base: np.ndarray, condition: str) -> np.ndarray:
    """Create one condition waveform; this function emits no event labels."""
    u = np.arange(-32, 752, dtype=np.float64)
    base = np.asarray(padded_base[32:32 + T], dtype=np.float64)
    if condition == "normal" or condition in ("linewidth2", "expanded_y"):
        return base.copy()
    if condition == "phase_plus8":
        return np.interp(np.arange(T, dtype=np.float64) + 8.0, u, padded_base)
    if condition == "period_drift_plus3pct":
        warped = np.arange(T, dtype=np.float64) - 0.03 * np.arange(T, dtype=np.float64) ** 2 / (2.0 * 720.0)
        return np.interp(warped, u, padded_base)
    sigma = float(np.median(np.abs(base - np.median(base))) / 0.67448975)
    if not np.isfinite(sigma) or sigma <= 0:
        raise GateFailure("EVENT_SCALE", f"invalid pre-injection MAD scale for {condition}")
    values = base.copy()
    if condition == "spike1":
        values[360] += 5.0 * sigma
    elif condition in ("spike4", "spike4_linewidth2"):
        values[358:362] += 3.0 * sigma
    elif condition == "reversal8":
        segment = values[356:364]
        mean = float(segment.mean())
        values[356:364] = mean + (segment - mean)[::-1]
    elif condition == "medium16":
        i = np.arange(16, dtype=np.float64)
        values[352:368] += 2.0 * sigma * np.sin(np.pi * (i + 0.5) / 16.0) ** 2
    elif condition == "long64":
        i = np.arange(64, dtype=np.float64)
        values[328:392] += sigma * np.sin(np.pi * (i + 0.5) / 64.0) ** 2
    else:
        raise ValueError(f"unknown Round 5 condition: {condition}")
    return values


def renderer_params(condition: str) -> tuple[Any, ...]:
    if condition in ("linewidth2", "spike4_linewidth2"):
        return ("-", 2, "*", 2, "black", (0, 1))
    if condition == "expanded_y":
        return ("-", 1, "*", 2, "black", (-0.1, 1.1))
    return PLOT_PARAMS


def support_seed_rows() -> list[dict[str, Any]]:
    return [{"base_seed": seed, "role": "support", "generator": GENERATORS[i % 3],
             "conditions": ["normal"], "signal_namespace": "base_normal"}
            for i, seed in enumerate(SUPPORT_SEEDS)]


GENERATORS = ("near_resonant_ar2", "two_frequency_chirp", "regime_switch_oscillator")


def calibration_seed_rows(seeds: tuple[int, ...], role: str) -> list[dict[str, Any]]:
    return [{"base_seed": seed, "role": role, "generator": GENERATORS[i % 3],
             "conditions": ["normal"], "signal_namespace": "base_normal"}
            for i, seed in enumerate(seeds)]


def test_seed_rows() -> list[dict[str, Any]]:
    return [{"base_seed": seed, "role": "test", "generator": GENERATORS[i % 3],
             "conditions": list(TEST_CONDITIONS), "signal_namespace": "paired_test_base"}
            for i, seed in enumerate(TEST_SEEDS)]


def all_seed_rows() -> list[dict[str, Any]]:
    return (support_seed_rows()
            + calibration_seed_rows(RANK_FIT_SEEDS, "rank_fit")
            + calibration_seed_rows(GATE_CAL_SEEDS, "gate_calibration")
            + test_seed_rows())


def score_series_features(features: dict[str, Any], support_memory: dict[str, Any],
                          stack: RuntimeStack) -> tuple[np.ndarray, dict[str, Any]]:
    torch, F, mu = stack.torch, stack.functional, stack.model_utils
    nviews = int(features["P"].shape[0])
    names = ["round5_normal_support"] * nviews
    score = {s: mu.few_shot(support_memory[s], features[s], names) for s in ("P", "M", "L")}
    l_map = mu.harmonic_aggregation((nviews, GRID, GRID), score["L"], features["L_mask"])
    m_map = mu.harmonic_aggregation((nviews, GRID, GRID), score["M"], features["M_mask"])
    p_map = score["P"].reshape(nviews, GRID, GRID)
    counts = {
        s: {"nan": int(torch.isnan(m).sum().item()), "posinf": int(torch.isposinf(m).sum().item()),
            "neginf": int(torch.isneginf(m).sum().item())}
        for s, m in (("P", p_map), ("M", m_map), ("L", l_map))
    }
    # Separate P/M/L point channels follow A5; LMP remains a direct fused-map readout.
    l_internal = torch.nan_to_num(l_map, nan=0.0, posinf=0.0, neginf=0.0)
    m_internal = torch.nan_to_num(m_map, nan=0.0, posinf=0.0, neginf=0.0)
    # Exact original fused-map path: upstream nan_to_num defaults, not the
    # separate A5 internal-scale zeroing used for L/M maps below.
    lmp_map = torch.nan_to_num((l_map + m_map + p_map) / 3.0)
    maps = {"P": p_map, "M": m_internal, "L": l_internal, "LMP": lmp_map}
    vectors: dict[str, np.ndarray] = {}
    for scale, amap in maps.items():
        up = F.interpolate(amap.unsqueeze(1), size=(240, 240), mode="bilinear").squeeze(1).cpu().numpy()
        vectors[scale] = np.stack([mu.aggregate_anomaly_map(image, 0.25) for image in up])
    raw = np.stack([vectors[s] for s in SCALE_NAMES], axis=-1).astype(np.float64)
    if raw.shape != (N_VIEWS, WINDOW, N_SCALES) or not np.isfinite(raw).all():
        raise GateFailure("RAW_SCORE_ARRAY_FINITE", "per-view projected score array is not finite", {
            "shape": list(raw.shape), "nonfinite_values": int((~np.isfinite(raw)).sum()),
        })
    return raw, {"raw_map_nonfinite_counts": counts, "projected_values_finite": True}


def model_config_manifest(model: Any) -> dict[str, Any]:
    visual = model.model.visual
    return {
        "model_name": "ViT-B-16-plus-240",
        "pretrained": "laion400m_e31",
        "image_size": [240, 240],
        "vision_cfg": {"output_tokens": True, "width": WIDTH, "image_size": 240,
                       "layers": 12, "patch_size": PATCH},
        "visual_image_size": jsonable(getattr(visual, "image_size", None)),
        "visual_patch_size": jsonable(getattr(visual, "patch_size", None)),
        "visual_width": jsonable(getattr(visual, "width", None)),
        "visual_transformer_layers": len(getattr(getattr(visual, "transformer", None), "resblocks", [])),
    }


def point_key_arrays(series_id: str) -> dict[str, np.ndarray]:
    starts = np.arange(N_VIEWS, dtype=np.int32) * STEP
    cols = np.arange(WINDOW, dtype=np.int32)
    view_ids = np.arange(N_VIEWS, dtype=np.int16)
    return {
        "observation_series_id": np.full((N_VIEWS, WINDOW), series_id, dtype=f"U{max(1, len(series_id))}"),
        "absolute_timestamp": starts[:, None] + cols[None, :],
        "view_id": np.broadcast_to(view_ids[:, None], (N_VIEWS, WINDOW)).copy(),
        "phase_slot": np.broadcast_to((view_ids % 4)[:, None], (N_VIEWS, WINDOW)).copy(),
        "local_patch_phase": np.broadcast_to((cols % 16)[None, :], (N_VIEWS, WINDOW)).copy(),
    }


def save_raw_score_array(path: Path, series_id: str, scores: np.ndarray) -> None:
    key_arrays = point_key_arrays(series_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, point_scores=scores, **key_arrays,
                            scale_names=np.asarray(SCALE_NAMES, dtype="U"),
                            starts=np.arange(N_VIEWS, dtype=np.int32) * STEP)


def run_encode(checkpoint: Path, open_clip_source: Path) -> dict[str, Any]:
    phase0_path = ROUND_DIR / "phase0_preflight.json"
    if not phase0_path.is_file():
        raise GateFailure("PHASE0_REQUIRED", "Phase 0 preflight is missing; encode is not authorized")
    phase0 = json.loads(phase0_path.read_text(encoding="utf-8"))
    if phase0.get("status") != "PASS" or phase0.get("phase0_gate") != "PASS":
        raise GateFailure("PHASE0_REQUIRED", "Phase 0 did not pass; encode is not authorized")
    if phase0.get("runner_sha256") != sha256_file(Path(__file__)):
        raise GateFailure("RUNNER_HASH_DRIFT", "runner changed after Phase 0; no encode arrays may be generated")
    raw_dir = ROUND_DIR / "raw_scores"
    if raw_dir.exists():
        raise FileExistsError(f"raw score output already exists; preserving it: {raw_dir}")
    staging_dir = ROUND_DIR / "raw_scores.staging"
    if staging_dir.exists():
        raise FileExistsError(f"staging output already exists; preserving it: {staging_dir}")
    staging_dir.mkdir()
    seed_manifest_path = ROUND_DIR / "generator_seed_manifest.json"
    series_manifest_path = ROUND_DIR / "series_manifest.json"
    encode_manifest_path = ROUND_DIR / "encode_manifest.json"
    for p in (seed_manifest_path, series_manifest_path, encode_manifest_path):
        if p.exists():
            raise FileExistsError(f"encode manifest already exists; preserving it: {p}")

    started = time.perf_counter()
    rows = all_seed_rows()
    series_records: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}
    with TemporaryDirectory(prefix="round5_encode_", dir=str(ROUND_DIR)) as tmp:
        work_dir = Path(tmp)
        os.environ["MPLCONFIGDIR"] = str(work_dir / "mplconfig")
        stack = runtime_stack(checkpoint, open_clip_source, work_dir)
        source_hashes = stack.source_hashes
        model = stack.model_cls(model_name="ViT-B-16-plus-240", device=stack.device, image_size=IMAGE_SIZE)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if model.training or model.model.training or any(p.requires_grad for p in model.parameters()):
            raise GateFailure("FROZEN_EVAL_MODE", "encoder not frozen/eval at encode time")
        support_tensors: dict[str, list[Any]] = {s: [] for s in ("P", "M", "L")}
        support_records = [r for r in rows if r["role"] == "support"]
        for record in support_records:
            seed, generator = int(record["base_seed"]), str(record["generator"])
            padded = generate_padded_base(seed, generator)
            image = render_series(f"support_{seed}", padded[32:32 + T], PLOT_PARAMS, stack, work_dir)
            features = encode_features(image, stack, model)
            for scale in support_tensors:
                support_tensors[scale].append(features[scale])
        support_memory = {
            scale: {"round5_normal_support": stack.torch.cat(parts, dim=0)}
            for scale, parts in support_tensors.items()
        }
        del support_tensors
        for record in rows:
            if record["role"] == "support":
                continue
            seed, generator = int(record["base_seed"]), str(record["generator"])
            padded = generate_padded_base(seed, generator)
            for condition in record["conditions"]:
                series_t0 = time.perf_counter()
                raw = condition_values(padded, str(condition))
                sid = f"{record['role']}_{seed}_{condition}"
                images = render_series(sid, raw, renderer_params(str(condition)), stack, work_dir)
                features = encode_features(images, stack, model)
                scores, map_info = score_series_features(features, support_memory, stack)
                save_raw_score_array(staging_dir / f"{sid}.npz", sid, scores)
                series_elapsed = time.perf_counter() - series_t0
                series_records.append({
                    "series_id": sid, "role": record["role"], "base_seed": seed,
                    "generator": generator, "condition": str(condition),
                    "renderer_params": list(renderer_params(str(condition))),
                    "score_file": f"raw_scores/{sid}.npz",
                    "raw_map_nonfinite_counts": map_info["raw_map_nonfinite_counts"],
                    "projected_values_finite": map_info["projected_values_finite"],
                    "runtime_seconds": series_elapsed,
                    "runtime_seconds_per_view": series_elapsed / N_VIEWS,
                    "random_support_donor_manifest": (
                        random_support_donor_manifest(seed)
                        if record["role"] in ("gate_calibration", "test") else None
                    ),
                })
    staging_dir.rename(raw_dir)
    seeds_manifest = {
        "schema": "round5-generator-seed-manifest-v1", "source": "ROUND5_PROTOCOL.md sections 2 and 5",
        "generator_formulas": {
            "near_resonant_ar2": "x[u]=1.90*x[u-1]-0.91*x[u-2]+0.025*t5/sqrt(5/3), 500 burn-in",
            "two_frequency_chirp": "sealed two-frequency chirp; three independent Uniform(0,2pi) phases per base seed",
            "regime_switch_oscillator": "phase-continuous oscillator, P=64/72/60 at u<240/240<=u<480/u>=480",
        },
        "warps": {"phase_plus8": "interpolate padded base at u=t+8", "period_drift_plus3pct": "interpolate padded base at u=t-0.03*t^2/(2*720)"},
        "conditions": list(TEST_CONDITIONS),
        "seed_namespaces": {
            "support": list(SUPPORT_SEEDS), "rank_fit": list(RANK_FIT_SEEDS),
            "gate_calibration": list(GATE_CAL_SEEDS), "test_base": list(TEST_SEEDS),
            "random_view_support": RANDOM_VIEW_SEED, "paired_bootstrap": BOOTSTRAP_SEED,
        },
        "generator_allocation": {role: {g: sum(r["role"] == role and r["generator"] == g for r in rows)
                                         for g in GENERATORS}
                                 for role in ("support", "rank_fit", "gate_calibration", "test")},
        "base_seeds_disjoint": True,
        "event_interval_labels_written": False,
        "condition_generation_uses_only_frozen_formulas": True,
    }
    timestamp_manifest = mapping_manifest()
    series_manifest = {
        "schema": "round5-series-manifest-v1", "rows": series_records,
        "all_test_conditions": list(TEST_CONDITIONS),
        "timestamp_mapping": "timestamp_mapping_manifest.json; view-local column c maps to t=start+c",
        "event_intervals_loaded_or_written": False,
    }
    encode_manifest = {
        "schema": "round5-encode-manifest-v1", "status": "PASS", "mode": "encode",
        "runner_sha256": sha256_file(Path(__file__)),
        "source_commit": SOURCE_COMMIT, "source_hashes": source_hashes,
        "checkpoint": {"path": str(checkpoint.resolve()), "sha256": HF_SHA256,
                       "bytes": HF_BYTES, "repo": HF_REPO, "revision": HF_REV},
        "model_config": model_config_manifest(model),
        "support_bank": {"series_count": len(SUPPORT_SEEDS), "window_count": len(SUPPORT_SEEDS) * N_VIEWS,
                         "base_seeds": list(SUPPORT_SEEDS), "fit_or_query_series_excluded": True},
        "quality_metrics_computed": False, "event_labels_loaded": False,
        "raw_series_count": len(series_records),
        "raw_score_array_root": "raw_scores/",
        "runtime_seconds": time.perf_counter() - started,
        "seed_manifest_sha256": sha256_bytes(json.dumps(seeds_manifest, sort_keys=True).encode()),
        "series_manifest_sha256": sha256_bytes(json.dumps(series_manifest, sort_keys=True).encode()),
        "timestamp_manifest_sha256": sha256_bytes(json.dumps(timestamp_manifest, sort_keys=True).encode()),
    }
    write_json_new(seed_manifest_path, seeds_manifest)
    write_json_new(series_manifest_path, series_manifest)
    write_json_new(ROUND_DIR / "timestamp_mapping_manifest.json", timestamp_manifest)
    write_json_new(encode_manifest_path, encode_manifest)
    return encode_manifest


def load_encoded_arrays() -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    current_sha = sha256_file(Path(__file__))
    phase0_path = ROUND_DIR / "phase0_preflight.json"
    encode_path = ROUND_DIR / "encode_manifest.json"
    series_path = ROUND_DIR / "series_manifest.json"
    if not phase0_path.is_file() or not encode_path.is_file() or not series_path.is_file():
        raise GateFailure("SEALED_ARRAYS_ABSENT", "Phase 0, encode, or series manifest is absent")
    phase0 = json.loads(phase0_path.read_text(encoding="utf-8"))
    encode = json.loads(encode_path.read_text(encoding="utf-8"))
    series_manifest = json.loads(series_path.read_text(encoding="utf-8"))
    if phase0.get("status") != "PASS" or phase0.get("phase0_gate") != "PASS":
        raise GateFailure("PHASE0_PREFLIGHT_NOT_PASS", "Phase 0 technical/parity gate did not pass", {
            "phase0_status": phase0.get("status"), "phase0_gate": phase0.get("phase0_gate"),
            "phase0_failed_gate": phase0.get("failed_gate"),
        })
    if phase0.get("runner_sha256") != current_sha:
        raise GateFailure("PHASE0_RUNNER_HASH", "Phase 0 was not run with this exact runner")
    if encode.get("status") != "PASS" or encode.get("runner_sha256") != current_sha:
        raise GateFailure("ENCODE_RUNNER_HASH", "encoded arrays are not sealed by this exact runner")
    score_root = ROUND_DIR / "raw_scores"
    rows = series_manifest.get("rows", [])
    if not rows or not score_root.is_dir():
        raise GateFailure("RAW_SCORE_ARRAYS_ABSENT", "raw score arrays or series manifest rows are absent")
    arrays: dict[str, np.ndarray] = {}
    expected_keys_by_series = {r["series_id"]: point_key_arrays(r["series_id"]) for r in rows}
    seen_base_donors: dict[int, list[Any]] = {}
    primary_donor_gaps: list[dict[str, Any]] = []
    for record in rows:
        sid = str(record["series_id"])
        score_path = ROUND_DIR / record["score_file"]
        if not score_path.is_file():
            raise GateFailure("RAW_SCORE_ARRAY_MISSING", f"missing score array for {sid}")
        with np.load(score_path, allow_pickle=False) as archive:
            if "point_scores" not in archive.files:
                raise GateFailure("RAW_SCORE_SCHEMA", f"point_scores absent for {sid}")
            scores = np.asarray(archive["point_scores"], dtype=np.float64)
            for key_name, expected in expected_keys_by_series[sid].items():
                if key_name not in archive.files or not np.array_equal(archive[key_name], expected):
                    raise GateFailure("RAW_SCORE_KEY_ALIGNMENT", f"wrong {key_name} key array for {sid}")
            for key_name, expected in (("scale_names", np.asarray(SCALE_NAMES, dtype="U")),
                                       ("starts", np.arange(N_VIEWS, dtype=np.int32) * STEP)):
                if key_name not in archive.files or not np.array_equal(archive[key_name], expected):
                    raise GateFailure("RAW_SCORE_SCHEMA", f"wrong {key_name} metadata for {sid}")
        if scores.shape != (N_VIEWS, WINDOW, N_SCALES) or not np.isfinite(scores).all():
            raise GateFailure("RAW_SCORE_FINITE", f"invalid raw per-view score array for {sid}", {
                "shape": list(scores.shape), "nonfinite_count": int((~np.isfinite(scores)).sum()),
            })
        arrays[sid] = scores
        if record.get("role") in ("test", "gate_calibration"):
            donor = record.get("random_support_donor_manifest")
            if not isinstance(donor, dict) or donor.get("base_seed") != int(record["base_seed"]):
                raise GateFailure("RANDOM_SUPPORT_MANIFEST", f"missing/mismatched donor manifest for {sid}")
            donor_map = donor.get("donor_timestamp_by_target")
            offsets = donor.get("donor_timestamp_offset_by_target")
            shared = donor.get("shared_view_ids_by_target")
            shared_counts = donor.get("shared_view_id_count_by_target")
            signatures = donor.get("signature_by_timestamp")
            target_view_ids = donor.get("target_view_ids_by_timestamp")
            donor_view_ids = donor.get("donor_view_ids_by_timestamp")
            if not all(isinstance(v, list) and len(v) == T for v in
                       (donor_map, offsets, shared, shared_counts, signatures, target_view_ids, donor_view_ids)):
                raise GateFailure("RANDOM_SUPPORT_MANIFEST", f"donor audit arrays have wrong length for {sid}")
            base_seed = int(record["base_seed"])
            if base_seed in seen_base_donors and seen_base_donors[base_seed] != donor_map:
                raise GateFailure("RANDOM_SUPPORT_BASE_SEED_PAIRING", f"condition donor map differs within base seed {base_seed}")
            seen_base_donors[base_seed] = donor_map
            missing_primary = [t for t in range(PRIMARY_START, PRIMARY_STOP) if donor_map[t] is None]
            if missing_primary:
                primary_donor_gaps.append({
                    "series_id": sid, "role": record.get("role"), "base_seed": base_seed,
                    "condition": record.get("condition"),
                    "missing_timestamp_count": len(missing_primary),
                    "missing_timestamps_first_20": missing_primary[:20],
                })
            for target, donor_t in enumerate(donor_map):
                sig = ordered_view_signature(target)
                if signatures[target] != repr(sig):
                    raise GateFailure("RANDOM_SUPPORT_SIGNATURE", f"wrong signature at target {target} for {sid}")
                if target_view_ids[target] != timestamp_views(target):
                    raise GateFailure("RANDOM_SUPPORT_TARGET_VIEWS", f"wrong target view IDs at t={target} for {sid}")
                if donor_t is None:
                    if offsets[target] is not None or donor_view_ids[target] is not None or shared[target] != [] or int(shared_counts[target]) != 0:
                        raise GateFailure("RANDOM_SUPPORT_OFFSET", f"missing donor has a nonmissing offset for {sid}")
                    continue
                donor_t = int(donor_t)
                if donor_t == target or not (0 <= donor_t < T) or ordered_view_signature(donor_t) != sig:
                    raise GateFailure("RANDOM_SUPPORT_DERANGEMENT", f"donor violates exact-signature derangement for {sid}")
                if donor_view_ids[target] != timestamp_views(donor_t):
                    raise GateFailure("RANDOM_SUPPORT_DONOR_VIEWS", f"wrong donor view IDs at t={target} for {sid}")
                if int(offsets[target]) != donor_t - target:
                    raise GateFailure("RANDOM_SUPPORT_OFFSET", f"wrong donor offset for {sid}, t={target}")
                expected_shared = sorted(set(timestamp_views(target)).intersection(timestamp_views(donor_t)))
                if shared[target] != expected_shared or int(shared_counts[target]) != len(expected_shared):
                    raise GateFailure("RANDOM_SUPPORT_SHARED_VIEWS", f"wrong shared input-window audit for {sid}, t={target}")
    if primary_donor_gaps:
        raise GateFailure("RANDOM_SUPPORT_PRIMARY_INCOMPLETE",
                          "random-support donor missing on the common [180,540) mask; stop before thresholds/AP",
                          {"gap_series_count": len(primary_donor_gaps), "gaps": primary_donor_gaps})
    return {"phase0": phase0, "encode": encode, "series": series_manifest}, arrays


def fit_rank_tables(rows: list[dict[str, Any]], arrays: dict[str, np.ndarray]) -> dict[tuple[int, int], np.ndarray]:
    rank_rows = [r for r in rows if r.get("role") == "rank_fit"]
    if len(rank_rows) != len(RANK_FIT_SEEDS):
        raise GateFailure("RANK_FIT_SPLIT", "rank-fit stream count differs from the sealed 18 normal series")
    phase_grid = np.broadcast_to((np.arange(WINDOW) % 16)[None, :], (N_VIEWS, WINDOW))
    tables: dict[tuple[int, int], np.ndarray] = {}
    for scale_index in range(N_SCALES):
        for phase in range(16):
            values = [arrays[r["series_id"]][:, :, scale_index][phase_grid == phase]
                      for r in rank_rows]
            combined = np.concatenate(values).astype(np.float64)
            if not len(combined) or not np.isfinite(combined).all():
                raise GateFailure("RANK_FIT_VALUES", "rank-fit normal table is empty or nonfinite", {
                    "scale": SCALE_NAMES[scale_index], "local_patch_phase": phase,
                })
            tables[(scale_index, phase)] = np.sort(combined)
    return tables


def apply_rank_tables(raw: np.ndarray, tables: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
    phase_grid = np.broadcast_to((np.arange(WINDOW) % 16)[None, :], (N_VIEWS, WINDOW))
    z = np.full(raw.shape, np.nan, dtype=np.float64)
    for scale_index in range(N_SCALES):
        for phase in range(16):
            positions = phase_grid == phase
            table = tables[(scale_index, phase)]
            vals = np.asarray(raw[:, :, scale_index][positions], dtype=np.float64)
            # searchsorted(left) counts every calibration tie as >= x.
            first = np.searchsorted(table, vals, side="left")
            p = (1.0 + len(table) - first) / (len(table) + 1.0)
            z[:, :, scale_index][positions] = -np.log(p)
    return z


def excess_by_view(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z[:, :, 0] - np.maximum(z[:, :, 1], z[:, :, 2]))


def fit_excess_threshold(gate_rows: list[dict[str, Any]], arrays: dict[str, np.ndarray],
                         tables: dict[tuple[int, int], np.ndarray]) -> float:
    gate = [r for r in gate_rows if r.get("role") == "gate_calibration"]
    if len(gate) != len(GATE_CAL_SEEDS):
        raise GateFailure("GATE_CAL_SPLIT", "gate-calibration stream count differs from sealed 18 normal series")
    all_excess: list[float] = []
    for record in gate:
        z = apply_rank_tables(arrays[record["series_id"]], tables)
        E = excess_by_view(z)
        for t in range(PRIMARY_START, PRIMARY_STOP):
            for view_id in timestamp_views(t):
                col = t - view_id * STEP
                all_excess.append(float(E[view_id, col]))
    values = np.asarray(all_excess, dtype=np.float64)
    if not len(values) or not np.isfinite(values).all():
        raise GateFailure("EXCESS_THRESHOLD_VALUES", "normal four-view gate calibration excesses are absent/nonfinite")
    return float(np.quantile(values, 0.95))


def project_timestamp_scores(timestamp_scores: np.ndarray) -> np.ndarray:
    values = np.asarray(timestamp_scores, dtype=np.float64)
    projected = np.full((N_VIEWS, WINDOW), np.nan, dtype=np.float64)
    for t, value in enumerate(values):
        for view_id in timestamp_views(t):
            projected[view_id, t - view_id * STEP] = value
    return stitch_vectors(projected)


def make_series_arms(raw: np.ndarray, z: np.ndarray, tau_e: float,
                     donor_manifest: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if not np.isfinite(z).all():
        raise GateFailure("RANK_TRANSFORM_FINITE", "rank-transformed values are nonfinite")
    E = excess_by_view(z)
    B = z[:, :, 3]
    timestep = {name: np.full(T, np.nan, dtype=np.float64) for name in ("B", "A", "C", "G", "Grand")}
    invariant_error = 0.0
    donor_map = donor_manifest["donor_timestamp_by_target"]
    phase_slot_permuted = np.full(T, np.nan, dtype=np.float64)
    random_missing = 0
    for t in range(T):
        views = timestamp_views(t)
        local_cols = [t - view_id * STEP for view_id in views]
        e_values = [float(E[v, c]) for v, c in zip(views, local_cols)]
        b_values = [float(B[v, c]) for v, c in zip(views, local_cols)]
        if not np.isfinite(e_values).all() or not np.isfinite(b_values).all():
            raise GateFailure("SUPPORTED_VIEW_MISSING", f"nonfinite supported observation at timestamp {t}")
        timestep["B"][t] = float(np.mean(b_values))
        timestep["A"][t] = float(np.mean(e_values))
        pair_count = math.comb(len(views), 2) if len(views) >= 2 else 0
        if pair_count:
            above = [v > tau_e for v in e_values]
            timestep["C"][t] = sum(1 for i in range(len(views)) for j in range(i + 1, len(views))
                                   if above[i] and above[j]) / pair_count
        else:
            timestep["C"][t] = 0.0
        timestep["G"][t] = a2_pairwise_supported(e_values, tau_e)
        phase_slot_permuted[t] = a2_pairwise_supported(list(reversed(e_values)), tau_e)
        invariant_error = max(invariant_error, abs(phase_slot_permuted[t] - timestep["G"][t]))

        donor_t = donor_map[t]
        if donor_t is None:
            random_missing += 1
            continue
        donor_t = int(donor_t)
        donor_views = timestamp_views(donor_t)
        if ordered_view_signature(t) != ordered_view_signature(donor_t) or len(views) != len(donor_views):
            raise GateFailure("RANDOM_SUPPORT_ORDINAL_SIGNATURE", f"target/donor signatures differ at t={t}")
        donor_values = []
        for donor_view_id in donor_views:
            donor_col = donor_t - donor_view_id * STEP
            donor_values.append(float(E[donor_view_id, donor_col]))
        if not np.isfinite(donor_values).all():
            raise GateFailure("RANDOM_SUPPORT_DONOR_MISSING", f"donor score missing at timestamp {donor_t}")
        # A7 maps endpoints by ordinal position in the matching exact signature.
        target_ord = {i: value for i, value in enumerate(e_values)}
        donor_ord = {i: value for i, value in enumerate(donor_values)}
        timestep["Grand"][t] = a2_random_cross_view(target_ord, donor_ord, list(range(len(views))), tau_e)
    if invariant_error > 1e-10:
        raise GateFailure("PHASE_SLOT_PERMUTATION", "A2 G changed under phase-slot permutation", {
            "max_abs_error": invariant_error,
        })

    arms = {
        "LMP_RAW": stitch_vectors(raw[:, :, 3]),
        "P_RAW": stitch_vectors(raw[:, :, 0]),
        "P_CAL": stitch_vectors(z[:, :, 0]),
        "LMP_CAL": project_timestamp_scores(timestep["B"]),
        "E_ONLY": project_timestamp_scores(timestep["A"]),
        "SUPPORT_ONLY": project_timestamp_scores(timestep["C"]),
        "S10": project_timestamp_scores(timestep["B"] + timestep["A"]),
        "S01": project_timestamp_scores(timestep["B"] + timestep["C"]),
        "S11": project_timestamp_scores(timestep["B"] + timestep["G"]),
        "S11_PHASE_SLOT_PERM": project_timestamp_scores(timestep["B"] + phase_slot_permuted),
        "S11_RANDOM_VIEW_SUPPORT": project_timestamp_scores(timestep["B"] + timestep["Grand"]),
    }
    for reducer_name, reducer in (
        ("REDUCER_MEAN", np.mean), ("REDUCER_MEDIAN", np.median),
        ("REDUCER_MAX", np.max), ("REDUCER_MIN", np.min),
    ):
        red = np.full(T, np.nan, dtype=np.float64)
        for t in range(T):
            views = timestamp_views(t)
            values = [E[v, t - v * STEP] for v in views]
            red[t] = float(reducer(values))
        arms[reducer_name] = project_timestamp_scores(timestep["B"] + red)
    if any(value.shape != (T,) for value in arms.values()):
        raise GateFailure("ARM_SHAPE", "one or more arms did not stitch to 720 timestamps")
    if invariant_error > 1e-10:
        raise GateFailure("PHASE_SLOT_PERMUTATION", "phase-slot permutation exceeded frozen tolerance")
    details = {
        "phase_slot_permutation_max_abs_error": invariant_error,
        "random_support_missing_timestamps": random_missing,
        "tau_E": tau_e,
        "A2_formula": "mean B + G; G=mean pairwise sqrt(E_v*E_w) gated by both E>tau_E",
        "A7_random_endpoint_alignment": "ordinal positions in exact ordered view signature",
    }
    return arms, details


def point_average_precision(scores: np.ndarray, truth: np.ndarray) -> float | None:
    values = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(truth, dtype=bool)
    if values.shape != labels.shape or not np.isfinite(values).all():
        return None
    positives = int(labels.sum())
    if positives == 0:
        return None
    order = np.argsort(-values, kind="mergesort")
    ranked_scores, ranked_labels = values[order], labels[order]
    cumulative_tp = np.cumsum(ranked_labels, dtype=np.int64)
    cumulative_fp = np.cumsum(~ranked_labels, dtype=np.int64)
    ends = np.r_[np.flatnonzero(ranked_scores[1:] != ranked_scores[:-1]), len(values) - 1]
    tp = cumulative_tp[ends]
    fp = cumulative_fp[ends]
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / positives
    delta_recall = np.diff(np.r_[0.0, recall])
    return float(np.sum(delta_recall * precision))


def event_truth(condition: str) -> np.ndarray | None:
    interval = EVENT_INTERVALS.get(condition)
    if interval is None:
        return None
    truth = np.zeros(T, dtype=bool)
    truth[interval[0]:interval[1]] = True
    return truth


def count_alert_episodes(pred: np.ndarray) -> int:
    values = np.asarray(pred, dtype=bool)
    if not len(values):
        return 0
    return int(values[0]) + int(np.sum(values[1:] & ~values[:-1]))


def point_condition_metrics(scores: np.ndarray, threshold: float, condition: str,
                            domain: np.ndarray) -> dict[str, Any]:
    values = np.asarray(scores, dtype=np.float64)
    domain = np.asarray(domain, dtype=bool)
    valid = domain & np.isfinite(values)
    truth = event_truth(condition)
    if not valid.any():
        return {"point_ap": None, "event_coverage": 0.0, "event_recall": None,
                "event_iou": None, "point_false_positive_fraction": None,
                "contiguous_alert_episodes": None, "valid_points": 0}
    prediction = np.zeros(T, dtype=bool)
    prediction[valid] = values[valid] > threshold
    # Missing timestamps break a run; do not compress them out of the time axis.
    episodes = count_alert_episodes(prediction)
    if truth is None:
        return {
            "point_ap": None,
            "event_coverage": None,
            "event_recall": None,
            "event_iou": None,
            "point_false_positive_fraction": float(prediction[valid].mean()),
            "contiguous_alert_episodes": episodes,
            "valid_points": int(valid.sum()),
            "alerts": int(prediction[valid].sum()),
        }
    event_points = int(truth.sum())
    covered_event = int((truth & valid).sum())
    tp = int((prediction & truth & valid).sum())
    fp = int((prediction & ~truth & valid).sum())
    fn = covered_event - tp
    union = tp + fp + fn
    non_event_points = int((~truth & valid).sum())
    return {
        "point_ap": point_average_precision(values[valid], truth[valid]),
        "event_coverage": float(covered_event / event_points) if event_points else None,
        "event_recall": float(tp / covered_event) if covered_event else None,
        "event_iou": float(tp / union) if union else 0.0,
        "point_false_positive_fraction": float(fp / non_event_points) if non_event_points else None,
        "contiguous_alert_episodes": episodes,
        "valid_points": int(valid.sum()),
        "alerts": int(prediction[valid].sum()),
        "event_points": event_points,
        "covered_event_points": covered_event,
    }


def bootstrap_summary(values: np.ndarray, index_matrix: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        return {"mean": None, "ci95": [None, None], "n_base_seeds": int(len(array))}
    means = np.mean(array[index_matrix], axis=1)
    return {
        "mean": float(array.mean()),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "n_base_seeds": len(array),
    }


def run_evaluate() -> dict[str, Any]:
    loaded, arrays = load_encoded_arrays()
    rows = loaded["series"]["rows"]
    evaluation_postprocess_t0 = time.perf_counter()
    rank_tables = fit_rank_tables(rows, arrays)
    tau_e = fit_excess_threshold(rows, arrays, rank_tables)

    gate_rows = [r for r in rows if r.get("role") == "gate_calibration"]
    gate_arm_values: dict[str, list[np.ndarray]] = {}
    for record in gate_rows:
        sid = record["series_id"]
        raw = arrays[sid]
        z = apply_rank_tables(raw, rank_tables)
        arms, details = make_series_arms(raw, z, tau_e, record["random_support_donor_manifest"])
        for arm, values in arms.items():
            gate_arm_values.setdefault(arm, []).append(values[PRIMARY_START:PRIMARY_STOP])
    thresholds: dict[str, float] = {}
    calibration_far: dict[str, float] = {}
    for arm, parts in gate_arm_values.items():
        values = np.concatenate([p[np.isfinite(p)] for p in parts])
        if not len(values):
            raise GateFailure("ARM_THRESHOLD_VALUES", f"no finite gate-calibration values for {arm}")
        threshold = float(np.quantile(values, 0.99))
        thresholds[arm] = threshold
        calibration_far[arm] = float(np.mean(values > threshold))

    test_rows = [r for r in rows if r.get("role") == "test"]
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    phase_invariance_errors: list[float] = []
    random_missing_primary: list[dict[str, Any]] = []
    for record in test_rows:
        seed, condition, sid = int(record["base_seed"]), str(record["condition"]), str(record["series_id"])
        raw = arrays[sid]
        z = apply_rank_tables(raw, rank_tables)
        arms, detail = make_series_arms(raw, z, tau_e, record["random_support_donor_manifest"])
        phase_invariance_errors.append(float(detail["phase_slot_permutation_max_abs_error"]))
        random_values = arms["S11_RANDOM_VIEW_SUPPORT"][PRIMARY_START:PRIMARY_STOP]
        missing = int((~np.isfinite(random_values)).sum())
        if missing:
            random_missing_primary.append({"series_id": sid, "missing_primary_timestamps": missing})
        base = by_seed.setdefault(seed, {})
        if condition in base:
            raise GateFailure("TEST_CONDITION_DUPLICATE", f"duplicate test condition {condition} for seed {seed}")
        base[condition] = {
            "arms": arms,
            "detail": detail,
            "runtime_seconds": float(record.get("runtime_seconds", float("nan"))),
            "runtime_seconds_per_view": float(record.get("runtime_seconds_per_view", float("nan"))),
        }
    if sorted(by_seed) != list(TEST_SEEDS):
        raise GateFailure("TEST_SEED_SPLIT", "test base-seed set differs from the sealed 30 seeds")
    for seed, conditions in by_seed.items():
        if sorted(conditions) != sorted(TEST_CONDITIONS):
            raise GateFailure("TEST_CONDITION_SPLIT", f"test conditions are incomplete for base seed {seed}", {
                "observed": sorted(conditions), "expected": sorted(TEST_CONDITIONS),
            })
    evaluation_postprocess_seconds = time.perf_counter() - evaluation_postprocess_t0
    postprocess_series_count = sum(
        row.get("role") in ("rank_fit", "gate_calibration", "test") for row in rows
    )
    if postprocess_series_count <= 0:
        raise GateFailure("EVALUATION_RUNTIME_DENOMINATOR", "no rank-fit, gate-calibration, or test series")

    primary_domain = np.zeros(T, dtype=bool)
    primary_domain[PRIMARY_START:PRIMARY_STOP] = True
    full_domain = np.ones(T, dtype=bool)
    arm_names = sorted(thresholds)
    primary_ap_by_seed: dict[str, list[float]] = {arm: [] for arm in arm_names}
    benign_by_seed: dict[str, dict[str, dict[str, list[float]]]] = {
        arm: {c: {"point_false_positive_fraction": [], "contiguous_alert_episodes": []}
              for c in BENIGN_CONDITIONS} for arm in arm_names
    }
    guard_ap_by_seed: dict[str, dict[str, list[float]]] = {
        arm: {condition: [] for condition in ("medium16", "long64")} for arm in arm_names
    }
    guard_recall_by_seed: dict[str, dict[str, list[float]]] = {
        arm: {condition: [] for condition in ("medium16", "long64")} for arm in arm_names
    }
    full_domain_metrics: dict[str, dict[str, list[dict[str, Any]]]] = {
        arm: {c: [] for c in TEST_CONDITIONS} for arm in arm_names
    }
    primary_per_seed_detail: dict[int, dict[str, Any]] = {}
    for seed in sorted(by_seed):
        conditions = by_seed[seed]
        seed_primary: dict[str, Any] = {}
        for arm in arm_names:
            family_ap: dict[str, float] = {}
            for condition in LOCAL_DETAIL_FAMILY:
                scores = conditions[condition]["arms"][arm]
                metrics = point_condition_metrics(scores, thresholds[arm], condition, primary_domain)
                if metrics["point_ap"] is None:
                    raise GateFailure("PRIMARY_AP_UNDEFINED", f"primary AP undefined for {arm}/{condition}/{seed}")
                family_ap[condition] = float(metrics["point_ap"])
            local_ap = float(np.mean([family_ap[c] for c in LOCAL_DETAIL_FAMILY]))
            primary_ap_by_seed[arm].append(local_ap)
            seed_primary[arm] = {"family_ap": family_ap, "local_detail_macro_ap": local_ap}

            for condition in ("medium16", "long64"):
                scores = conditions[condition]["arms"][arm]
                metrics = point_condition_metrics(scores, thresholds[arm], condition, primary_domain)
                guard_ap_by_seed[arm][condition].append(float(metrics["point_ap"]))
                guard_recall_by_seed[arm][condition].append(float(metrics["event_recall"]))

            for condition in BENIGN_CONDITIONS:
                scores = conditions[condition]["arms"][arm]
                fm = point_condition_metrics(scores, thresholds[arm], condition, full_domain)
                benign_by_seed[arm][condition]["point_false_positive_fraction"].append(
                    float(fm["point_false_positive_fraction"]))
                benign_by_seed[arm][condition]["contiguous_alert_episodes"].append(
                    float(fm["contiguous_alert_episodes"]))

            for condition in TEST_CONDITIONS:
                fm = point_condition_metrics(conditions[condition]["arms"][arm], thresholds[arm], condition, full_domain)
                full_domain_metrics[arm][condition].append(fm)
        primary_per_seed_detail[seed] = seed_primary
    base_seed_order = sorted(by_seed)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    generator_by_seed = {
        seed: next(r["generator"] for r in test_rows if int(r["base_seed"]) == seed)
        for seed in base_seed_order
    }
    generator_indices = [np.asarray([i for i, seed in enumerate(base_seed_order)
                                     if generator_by_seed[seed] == generator], dtype=np.int64)
                         for generator in GENERATORS]
    if [len(ids) for ids in generator_indices] != [10, 10, 10]:
        raise GateFailure("BOOTSTRAP_GENERATOR_SPLIT", "paired bootstrap requires 10 test base seeds per generator")
    bootstrap_indices = np.concatenate([
        rng.choice(ids, size=(10000, len(ids)), replace=True)
        for ids in generator_indices
    ], axis=1)
    arm_mean_ap = {arm: float(np.mean(primary_ap_by_seed[arm])) for arm in arm_names}
    reducer_names = ("REDUCER_MEAN", "REDUCER_MEDIAN", "REDUCER_MAX", "REDUCER_MIN")
    best_reducer = max(reducer_names, key=lambda arm: arm_mean_ap[arm])

    def paired_delta(arm_a: str, arm_b: str) -> np.ndarray:
        return np.asarray(primary_ap_by_seed[arm_a], dtype=np.float64) - np.asarray(primary_ap_by_seed[arm_b], dtype=np.float64)

    gains = {
        "S11_minus_LMP_RAW": paired_delta("S11", "LMP_RAW"),
        "S11_minus_P_RAW": paired_delta("S11", "P_RAW"),
        "S11_minus_P_CAL": paired_delta("S11", "P_CAL"),
        "S11_minus_LMP_CAL_S00": paired_delta("S11", "LMP_CAL"),
        "S11_minus_S10": paired_delta("S11", "S10"),
        "S11_minus_S01": paired_delta("S11", "S01"),
        "S10_minus_LMP_CAL_S00": paired_delta("S10", "LMP_CAL"),
        "S01_minus_LMP_CAL_S00": paired_delta("S01", "LMP_CAL"),
        "S11_minus_random_support": paired_delta("S11", "S11_RANDOM_VIEW_SUPPORT"),
        "S11_minus_best_simple_reducer": paired_delta("S11", best_reducer),
    }
    interactions = np.asarray(primary_ap_by_seed["S11"]) - np.asarray(primary_ap_by_seed["S10"]) \
        - np.asarray(primary_ap_by_seed["S01"]) + np.asarray(primary_ap_by_seed["LMP_CAL"])
    gain_summaries = {name: bootstrap_summary(values, bootstrap_indices) for name, values in gains.items()}
    interaction_summary = bootstrap_summary(interactions, bootstrap_indices)
    paired_bootstrap = {
        "resamples": 10000, "seed": BOOTSTRAP_SEED,
        "cluster_unit": "30 independent test base seeds; all condition variants retained within each resampled cluster",
        "stratification": {generator: 10 for generator in GENERATORS},
        "primary_gain_contrasts": gain_summaries,
        "factorial_interaction_operational_attribution": interaction_summary,
        "interpretation_scope": "fixed score construction attribution check, not general causal interaction or factor independence",
    }

    benign_gate_rows = {}
    for condition in BENIGN_CONDITIONS:
        candidate_far = np.asarray(benign_by_seed["S11"][condition]["point_false_positive_fraction"])
        base_far = np.asarray(benign_by_seed["LMP_CAL"][condition]["point_false_positive_fraction"])
        candidate_eps = np.asarray(benign_by_seed["S11"][condition]["contiguous_alert_episodes"])
        base_eps = np.asarray(benign_by_seed["LMP_CAL"][condition]["contiguous_alert_episodes"])
        benign_gate_rows[condition] = {
            "point_far_increase": float(np.mean(candidate_far - base_far)),
            "alert_episode_increase_per_series": float(np.mean(candidate_eps - base_eps)),
        }
    guard_deltas: dict[str, dict[str, dict[str, Any]]] = {}
    guard_family_gates: dict[str, bool] = {}
    for condition in ("medium16", "long64"):
        ap_delta = (np.asarray(guard_ap_by_seed["S11"][condition], dtype=np.float64)
                    - np.asarray(guard_ap_by_seed["LMP_CAL"][condition], dtype=np.float64))
        recall_delta = (np.asarray(guard_recall_by_seed["S11"][condition], dtype=np.float64)
                        - np.asarray(guard_recall_by_seed["LMP_CAL"][condition], dtype=np.float64))
        ap_summary = bootstrap_summary(ap_delta, bootstrap_indices)
        recall_summary = bootstrap_summary(recall_delta, bootstrap_indices)
        guard_deltas[condition] = {
            "macro_ap_change": ap_summary,
            "event_recall_change": recall_summary,
        }
        guard_family_gates[condition] = (
            float(ap_summary["mean"]) >= -0.03
            and float(recall_summary["mean"]) >= -0.05
        )

    renderer_anomaly_metrics: dict[str, list[dict[str, Any]]] = {
        arm: [point_condition_metrics(
            by_seed[seed]["spike4_linewidth2"]["arms"][arm], thresholds[arm],
            "spike4_linewidth2", primary_domain,
        ) for seed in base_seed_order]
        for arm in arm_names
    }
    renderer_anomaly_summary: dict[str, Any] = {
        arm: {
            metric: float(np.mean([float(row[metric]) for row in metrics if row[metric] is not None]))
            if any(row[metric] is not None for row in metrics) else None
            for metric in ("point_ap", "event_recall", "event_coverage", "event_iou")
        }
        for arm, metrics in renderer_anomaly_metrics.items()
    }
    renderer_anomaly_summary["S11_minus_LMP_CAL_paired"] = {
        metric: bootstrap_summary(
            np.asarray([float(row[metric]) for row in renderer_anomaly_metrics["S11"]], dtype=np.float64)
            - np.asarray([float(row[metric]) for row in renderer_anomaly_metrics["LMP_CAL"]], dtype=np.float64),
            bootstrap_indices,
        )
        for metric in ("point_ap", "event_recall", "event_iou")
    }

    def ci_lower(name: str) -> float:
        val = gain_summaries[name]["ci95"][0]
        return float(val) if val is not None else float("-inf")

    baseline_gate = all(
        float(gain_summaries[name]["mean"]) >= 0.02 and ci_lower(name) > 0.0
        for name in ("S11_minus_LMP_RAW", "S11_minus_P_RAW", "S11_minus_P_CAL", "S11_minus_LMP_CAL_S00")
    )
    interaction_gate = float(interaction_summary["mean"]) >= 0.02 and float(interaction_summary["ci95"][0]) > 0.0
    constituent_gate = all(float(gain_summaries[name]["ci95"][0]) > 0.0
                           for name in ("S11_minus_S10", "S11_minus_S01", "S11_minus_random_support"))
    reducer_gate = float(gain_summaries["S11_minus_best_simple_reducer"]["mean"]) >= 0.01 \
        and float(gain_summaries["S11_minus_best_simple_reducer"]["ci95"][0]) > 0.0
    random_margin_gate = float(gain_summaries["S11_minus_random_support"]["mean"]) >= 0.01 \
        and float(gain_summaries["S11_minus_random_support"]["ci95"][0]) > 0.0
    phase_gate = max(phase_invariance_errors) <= 1e-10
    benign_gate = all(v["point_far_increase"] <= 0.01 and v["alert_episode_increase_per_series"] <= 0.5
                      for v in benign_gate_rows.values())
    long_guard_gate = all(guard_family_gates.values())
    random_primary_complete = not random_missing_primary
    gates = {
        "baseline_gain_over_LMP_RAW_P_RAW_P_CAL_S00": baseline_gate,
        "factorial_interaction": interaction_gate,
        "gain_over_constituent_and_random_arms": constituent_gate,
        "best_simple_reducer_margin": reducer_gate,
        "random_support_margin": random_margin_gate,
        "phase_slot_permutation_invariance": phase_gate,
        "benign_control_noninferiority": benign_gate,
        "medium16_guard": guard_family_gates["medium16"],
        "long64_guard": guard_family_gates["long64"],
        "random_support_primary_complete": random_primary_complete,
    }

    means = {arm: float(np.mean(primary_ap_by_seed[arm])) for arm in arm_names}
    scale_explains = (
        float(gain_summaries["S10_minus_LMP_CAL_S00"]["mean"]) > 0.0
        and float(gain_summaries["S10_minus_LMP_CAL_S00"]["ci95"][0]) > 0.0
        and float(gain_summaries["S11_minus_S10"]["ci95"][0]) <= 0.0
    )
    view_explains = (
        float(gain_summaries["S01_minus_LMP_CAL_S00"]["mean"]) > 0.0
        and float(gain_summaries["S01_minus_LMP_CAL_S00"]["ci95"][0]) > 0.0
        and float(gain_summaries["S11_minus_S01"]["ci95"][0]) <= 0.0
    )
    if not phase_gate or not loaded["phase0"].get("phase0_gate") == "PASS":
        verdict = "INCONCLUSIVE"
    elif (not scale_explains and not view_explains
          and means["S11"] - means[best_reducer] <= 0.01):
        verdict = "SIMPLE_REDUCER_SUBSUMED"
    elif scale_explains:
        verdict = "SCALE_ONLY_EXPLAINS_GAIN"
    elif view_explains:
        verdict = "VIEW_ONLY_EXPLAINS_GAIN"
    elif all(gates.values()):
        verdict = "SCALE_VIEW_PLUGIN_MECHANISM_PASS"
    else:
        verdict = "SCALE_VIEW_PLUGIN_SCOPED_NO_GO"

    per_seed_rows = []
    for seed in base_seed_order:
        per_seed_rows.append({
            "base_seed": seed,
            "generator": next(r["generator"] for r in test_rows if int(r["base_seed"]) == seed),
            "primary_local_detail_macro_ap": primary_per_seed_detail[seed],
            "conditions": {
                condition: {
                    "arms": {
                        arm: point_condition_metrics(by_seed[seed][condition]["arms"][arm], thresholds[arm],
                                                     condition, primary_domain)
                        for arm in arm_names
                    },
                    "runtime_seconds": by_seed[seed][condition]["runtime_seconds"],
                    "runtime_seconds_per_view": by_seed[seed][condition]["runtime_seconds_per_view"],
                }
                for condition in TEST_CONDITIONS
            },
        })
    summary = {
        "schema": "round5-evaluation-summary-v1", "status": verdict,
        "source_protocol": "ROUND5_PROTOCOL.md with Amendments A1-A8",
        "quality_metrics_computed": True,
        "primary_domain": {"start": PRIMARY_START, "stop_exclusive": PRIMARY_STOP, "count": PRIMARY_STOP - PRIMARY_START},
        "tau_E": tau_e,
        "arm_thresholds_q99": thresholds,
        "normal_gate_calibration_far": calibration_far,
        "primary_local_detail_macro_ap_by_arm": means,
        "best_simple_reducer": best_reducer,
        "paired_bootstrap": paired_bootstrap,
        "phase_slot_permutation_max_abs_error": max(phase_invariance_errors),
        "random_support_missing_primary_timestamps": random_missing_primary,
        "benign_noninferiority": benign_gate_rows,
        "medium_long_guard_delta_vs_LMP_CAL": guard_deltas,
        "anomaly_under_renderer_nuisance_spike4_linewidth2": renderer_anomaly_summary,
        "gates": gates,
        "decision_precedence": "A8: inconclusive, reducer only if neither constituent explains, scale explanation, view explanation, scoped no-go, mechanism pass",
        "limitations": [
            "Synthetic mechanism falsification only; no real-source confirmation.",
            "Events are centered at timestamp 360; positive results are scoped to these tested positions and renderer/patch phases.",
            "Factorial interaction is an operational attribution contrast for this fixed construction, not a causal effect or factor-independence claim.",
        ],
        "full_domain_edge_guards": {
            arm: {
                condition: {
                    "mean_event_coverage": float(np.mean([m["event_coverage"] for m in metrics if m["event_coverage"] is not None]))
                    if any(m["event_coverage"] is not None for m in metrics) else None,
                    "mean_point_false_positive_fraction": float(np.mean([m["point_false_positive_fraction"] for m in metrics if m["point_false_positive_fraction"] is not None]))
                    if any(m["point_false_positive_fraction"] is not None for m in metrics) else None,
                    "mean_alert_episodes": float(np.mean([m["contiguous_alert_episodes"] for m in metrics if m["contiguous_alert_episodes"] is not None]))
                    if any(m["contiguous_alert_episodes"] is not None for m in metrics) else None,
                }
                for condition, metrics in conditions.items()
            }
            for arm, conditions in full_domain_metrics.items()
        },
        "runtime": {
            "shared_encoder_and_raw_map_scoring": {
                "scope": "per-series condition generation, rendering, frozen encoder, raw map readout, and score-array save; excludes shared support-memory encoding and --evaluate post-processing",
                "mean_seconds_per_series": float(np.mean([
                    float(row["runtime_seconds"]) for row in rows
                    if row.get("role") in ("rank_fit", "gate_calibration", "test")
                ])),
                "mean_seconds_per_view": float(np.mean([
                    float(row["runtime_seconds_per_view"]) for row in rows
                    if row.get("role") in ("rank_fit", "gate_calibration", "test")
                ])),
            },
            "evaluation_postprocessing": {
                "scope": "rank-fit transforms, normal-only tau_E and q99 calibration, test rank transforms, and A2 arm scoring; excludes encoder, AP/bootstrap computation, and report writing",
                "total_wall_seconds": float(evaluation_postprocess_seconds),
                "series_count": int(postprocess_series_count),
                "seconds_per_series": float(evaluation_postprocess_seconds / postprocess_series_count),
                "seconds_per_view": float(evaluation_postprocess_seconds / (postprocess_series_count * N_VIEWS)),
            },
        },
        "input_runner_sha256": loaded["encode"]["runner_sha256"],
    }
    summary["phase0_attempt_path"] = str((ROUND_DIR / "phase0_preflight.json").resolve())
    rank_table_counts = {f"{SCALE_NAMES[scale]}_phase_{phase}": int(len(values))
                         for (scale, phase), values in rank_tables.items()}
    summary["rank_fit_table_counts"] = rank_table_counts
    return {
        "summary": summary,
        "per_seed": {"schema": "round5-per-seed-metrics-v1", "rows": per_seed_rows},
        "rank_tables": rank_tables,
    }


def write_phase0_attempt(result: dict[str, Any]) -> Path:
    attempt_dir = ROUND_DIR / "phase0_attempts"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(attempt_dir.glob("phase0_preflight_attempt_*.json"))
    attempt = 1
    if existing:
        attempt = max(int(p.stem.rsplit("_", 1)[1]) for p in existing) + 1
    result["attempt_number"] = attempt
    attempt_path = attempt_dir / f"phase0_preflight_attempt_{attempt:02d}.json"
    write_json_new(attempt_path, result)
    canonical = ROUND_DIR / "phase0_preflight.json"
    if canonical.exists() and not canonical.is_symlink():
        raise FileExistsError(f"preserving existing non-symlink Phase 0 artifact: {canonical}")
    if canonical.is_symlink():
        canonical.unlink()
    canonical.symlink_to(attempt_path.relative_to(ROUND_DIR))
    return attempt_path


def write_evaluation_artifacts(result: dict[str, Any]) -> None:
    output_paths = (
        ROUND_DIR / "rank_calibration_tables.npz",
        ROUND_DIR / "calibration_state.json",
        ROUND_DIR / "round5_metrics_by_seed.json",
        ROUND_DIR / "round5_result.json",
    )
    for path in output_paths:
        if path.exists():
            raise FileExistsError(f"preserving existing evaluation artifact: {path}")
    rank_tables = result.pop("rank_tables")
    with output_paths[0].open("xb") as stream:
        np.savez_compressed(stream, **{
            f"{SCALE_NAMES[scale]}_local_patch_phase_{phase}": values
            for (scale, phase), values in rank_tables.items()
        })
    summary = result["summary"]
    calibration_state = {
        "schema": "round5-normal-only-calibration-state-v1",
        "rank_fit_source_role": "rank_fit",
        "rank_fit_tables_npz": "rank_calibration_tables.npz",
        "rank_fit_table_counts": summary["rank_fit_table_counts"],
        "tau_E": summary["tau_E"],
        "arm_thresholds_q99": summary["arm_thresholds_q99"],
        "normal_gate_calibration_far": summary["normal_gate_calibration_far"],
        "rank_fit_base_seeds": list(RANK_FIT_SEEDS),
        "gate_calibration_base_seeds": list(GATE_CAL_SEEDS),
        "event_labels_used": False,
    }
    write_json_new(output_paths[1], calibration_state)
    write_json_new(output_paths[2], result["per_seed"])
    write_json_new(output_paths[3], summary)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--phase0", action="store_true", help="normal-only parity, geometry, and coverage preflight")
    modes.add_argument("--encode", action="store_true", help="generate and score the sealed synthetic arrays only")
    modes.add_argument("--evaluate", action="store_true", help="compute preregistered metrics from sealed raw arrays")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DEFAULT)
    parser.add_argument("--open-clip-source", type=Path, default=OPEN_CLIP_SOURCE)
    args = parser.parse_args(argv)

    # Strict mode isolation: Phase 0 returns directly and cannot call the
    # encoder or evaluator paths. Encode likewise returns before evaluation.
    if args.phase0:
        try:
            result = run_phase0(args.checkpoint, args.open_clip_source)
        except Exception as exc:
            result = write_phase0_failure(exc, args.checkpoint, args.open_clip_source)
        attempt_path = write_phase0_attempt(result)
        print(json.dumps({"status": result.get("status"), "phase0_gate": result.get("phase0_gate"),
                          "failed_gate": result.get("failed_gate"), "artifact": str(attempt_path)}, indent=2))
        return 0 if result.get("status") == "PASS" else 4
    elif args.encode:
        result = run_encode(args.checkpoint, args.open_clip_source)
        print(json.dumps({"status": result.get("status"), "raw_series_count": result.get("raw_series_count"),
                          "quality_metrics_computed": result.get("quality_metrics_computed"),
                          "event_labels_loaded": result.get("event_labels_loaded")}, indent=2))
        return 0
    elif args.evaluate:
        output_paths = (
            ROUND_DIR / "rank_calibration_tables.npz",
            ROUND_DIR / "calibration_state.json",
            ROUND_DIR / "round5_metrics_by_seed.json",
            ROUND_DIR / "round5_result.json",
        )
        if any(path.exists() for path in output_paths):
            existing = [str(path) for path in output_paths if path.exists()]
            raise FileExistsError(f"preserving existing evaluation artifact(s): {existing}")
        try:
            result = run_evaluate()
        except GateFailure as exc:
            if exc.gate not in ("RANDOM_SUPPORT_PRIMARY_INCOMPLETE", "PHASE0_PREFLIGHT_NOT_PASS"):
                raise
            # Both gates are checked by load_encoded_arrays before rank-table,
            # threshold, or AP computation. Preserve the required decision
            # without emitting any quality metric artifacts.
            inconclusive = {
                "schema": "round5-evaluation-summary-v1",
                "status": "INCONCLUSIVE",
                "quality_metrics_computed": False,
                "source_protocol": "ROUND5_PROTOCOL.md with Amendments A1-A8",
                "failed_gate": exc.gate,
                "message": str(exc),
                "evidence": exc.evidence,
                "input_runner_sha256": sha256_file(Path(__file__)),
            }
            result_path = ROUND_DIR / "round5_result.json"
            write_json_new(result_path, inconclusive)
            print(json.dumps({"status": "INCONCLUSIVE", "quality_metrics_computed": False,
                              "failed_gate": exc.gate, "result_artifact": str(result_path)}, indent=2))
            return 4
        write_evaluation_artifacts(result)
        print(json.dumps({"status": result["summary"]["status"],
                          "primary_local_detail_macro_ap_by_arm": result["summary"]["primary_local_detail_macro_ap_by_arm"],
                          "result_artifact": str(ROUND_DIR / "round5_result.json")}, indent=2))
        return 0
    else:  # argparse guarantees a mode, retained as a defensive guard.
        raise RuntimeError("exactly one runner mode is required")


if __name__ == "__main__":
    raise SystemExit(main())
