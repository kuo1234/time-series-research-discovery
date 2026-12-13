#!/usr/bin/env python3
"""Unexecuted real-data W3 whole-sequence scoring entry point."""
from __future__ import annotations

import argparse
import atexit
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import resource
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
STAGE4 = REPO / "research/core_synthesis_2026_12_02/stage4/agents/S4_MAIN"
STAGE2 = REPO / "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc"
for source in (HERE, STAGE4, STAGE2):
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))

from prepare_w1c_materials import fixed_view_starts
from s6_analysis import paired_w3_comparisons
from s6_evaluation import evaluate_w3_group
from s6_w3_scoring import raw_window_features, score_w3_feature_banks
from hydra_adapter import require_official_hydra_repo

W3_VISUAL_METHODS = (
    "clip",
    "clear",
    "dino",
    "dino_v2",
    "random_vit_seed20261213",
    "random_vit_seed20261214",
)
W3_METHODS = (*W3_VISUAL_METHODS, "raw")
# Existing Kuo feature banks were encoded by this exact pre-A5 runner.
# Accept this hash only when validating already-written same-host feature data.
W3_PRE_A5_RUNNER_SHA256 = (
    "12af254fc0705733dc7b9ef391f4202f38767ff7af8a271c757aeb6a88c86e70"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha(values: np.ndarray, dtype: str) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def render_view_batch(
    normalized: np.ndarray,
    starts: np.ndarray,
    *,
    draw: Callable,
    resample: Callable,
) -> np.ndarray:
    """Render one frozen 240-point W3 view batch with the Stage 4 pipeline."""
    images = []
    for raw_start in starts:
        start = int(raw_start)
        window = normalized[start : start + 240]
        if window.shape != (240,):
            raise ValueError(f"W3 view at {start} falls outside its sequence")
        image = np.asarray(draw(resample(window)))
        if image.shape != (240, 240) or image.dtype != np.uint8:
            raise ValueError("Stage 4 renderer must return 240x240 uint8 images")
        images.append(image)
    if not images:
        raise ValueError("cannot render an empty W3 batch")
    return np.stack(images)


def _load_w3_encoder_resume_rows(
    ledger: Path, *, host: str
) -> dict[tuple[str, str], list[dict]]:
    """Index successful W3 encoder ledger rows for safe same-host resumption."""
    indexed: dict[tuple[str, str], list[dict]] = {}
    if not ledger.exists():
        return indexed
    prefix = "W3 whole-sequence encoding "
    with ledger.open() as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                row.get("agent") != "S6_W3"
                or row.get("host") != host
                or row.get("status") != "ok"
            ):
                continue
            purpose = str(row.get("purpose", ""))
            if not purpose.startswith(prefix):
                continue
            group_method = purpose[len(prefix) :]
            group_id, separator, method = group_method.rpartition("/")
            if not separator or not group_id or not method:
                raise RuntimeError(
                    f"malformed S6_W3 encoder ledger purpose at line {line_number}"
                )
            indexed.setdefault((group_id, method), []).append(row)
    return indexed


def _encode_to_memmap(
    *,
    group_id: str,
    method: str,
    normalized: np.ndarray,
    starts: np.ndarray,
    output: Path,
    batch_size: int,
    draw: Callable,
    resample: Callable,
    encode: Callable[[np.ndarray], np.ndarray],
    ledger: Path,
    host: str,
    resume_records: Sequence[Mapping] = (),
) -> np.ndarray:
    safe_group = re.sub(r"[^A-Za-z0-9_.-]+", "_", group_id)
    feature_dir = output / "features" / safe_group
    feature_dir.mkdir(parents=True, exist_ok=True)
    destination = feature_dir / f"{method}.npy"
    mapped = None
    image_count = len(starts)
    resume_records = list(resume_records)
    resume_count = 0
    if destination.exists():
        if not resume_records:
            raise RuntimeError(
                f"existing W3 feature bank lacks matching S6_W3 ledger rows: "
                f"{destination}"
            )
        accepted_hashes = {
            W3_PRE_A5_RUNNER_SHA256,
            hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        for record in resume_records:
            if record.get("code_sha256") not in accepted_hashes:
                raise RuntimeError(
                    f"{group_id}/{method}: unrecognized feature-bank runner hash"
                )
            count = int(record.get("n_forward", 0))
            expected_count = min(batch_size, image_count - resume_count)
            if count < 1 or count != expected_count:
                raise RuntimeError(
                    f"{group_id}/{method}: ledger rows are not a contiguous "
                    "prefix of the frozen W3 views"
                )
            images = render_view_batch(
                normalized,
                starts[resume_count : resume_count + count],
                draw=draw,
                resample=resample,
            )
            if _sha(images, "|u1")[:16] != record.get("inputs_sha256"):
                raise RuntimeError(
                    f"{group_id}/{method}: existing feature-bank input hash "
                    "does not match the frozen renderer inputs"
                )
            resume_count += count
        mapped = np.load(destination, mmap_mode="r+", allow_pickle=False)
        if (
            mapped.ndim != 3
            or mapped.shape[:2] != (image_count, 225)
            or mapped.shape[-1] < 1
            or mapped.dtype != np.float16
        ):
            raise RuntimeError(
                f"{group_id}/{method}: existing feature-bank shape/dtype is invalid"
            )
        checked_count = image_count if resume_count == image_count else resume_count
        for begin in range(0, checked_count, 16):
            if not np.isfinite(mapped[begin : min(begin + 16, checked_count)]).all():
                raise RuntimeError(
                    f"{group_id}/{method}: existing feature prefix is nonfinite"
                )
    elif resume_records:
        raise RuntimeError(
            f"{group_id}/{method}: encoder ledger exists but its feature bank "
            "is missing; refusing to silently replace prior work"
        )

    for begin in range(resume_count, image_count, batch_size):
        end = min(image_count, begin + batch_size)
        images = render_view_batch(
            normalized,
            starts[begin:end],
            draw=draw,
            resample=resample,
        )
        started = time.perf_counter()
        tokens = np.asarray(encode(images), dtype=np.float32)
        if (
            tokens.ndim != 3
            or len(tokens) != len(images)
            or tokens.shape[1] != 225
            or not np.isfinite(tokens).all()
        ):
            raise ValueError(f"{method}: encoder returned invalid patch tokens")
        if mapped is None:
            mapped = np.lib.format.open_memmap(
                destination,
                mode="w+",
                dtype=np.float16,
                shape=(image_count, 225, tokens.shape[-1]),
            )
        elif tokens.shape[-1] != mapped.shape[-1]:
            raise ValueError(f"{method}: token dimension changed between batches")
        mapped[begin:end] = tokens.astype(np.float16)
        if os.environ.get("S4LAB_DEVICE") == "cuda":
            import torch

            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with ledger.open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "agent": "S6_W3",
                        "host": host,
                        "utc": dt.datetime.now(dt.timezone.utc).strftime(
                            "%Y-%m-%dT%H:%M:%SZ"
                        ),
                        "purpose": f"W3 whole-sequence encoding {group_id}/{method}",
                        "n_forward": len(images),
                        "gpu_seconds": round(float(elapsed), 6),
                        "device": os.environ.get("S4LAB_DEVICE", "unknown"),
                        "code_sha256": hashlib.sha256(
                            Path(__file__).read_bytes()
                        ).hexdigest(),
                        "inputs_sha256": _sha(images, "|u1")[:16],
                        "status": "ok",
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    if mapped is None:
        raise AssertionError("W3 encoder did not load or process any windows")
    mapped.flush()
    del mapped
    return np.load(destination, mmap_mode="r", allow_pickle=False)


def _clear_disabled_parity_check(
    encoder, images: np.ndarray, *, ledger: Path
) -> dict:
    """Verify the W3 host's CLEAR-disabled path against standard CLIP exactly."""
    import torch

    from clearclip import clearclip_visual_tokens

    with torch.inference_mode():
        started = time.perf_counter()
        standard = encoder.tokens(images, layers=(12,))[12]
        torch.cuda.synchronize()
    standard_seconds = time.perf_counter() - started
    with torch.inference_mode():
        started = time.perf_counter()
        disabled = clearclip_visual_tokens(
            encoder.visual,
            images,
            device=str(encoder.device),
            clear_last=False,
        )
        torch.cuda.synchronize()
    disabled_seconds = time.perf_counter() - started
    arrays = {
        "standard": standard.detach().float().cpu().numpy().reshape(len(images), 225, -1),
        "clear_disabled": disabled.detach().float().cpu().numpy().reshape(len(images), 225, -1),
    }
    exact = np.array_equal(arrays["standard"], arrays["clear_disabled"])
    for name, seconds in (
        ("standard", standard_seconds),
        ("clear_disabled", disabled_seconds),
    ):
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with ledger.open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "agent": "S6_W3",
                        "host": "kuo",
                        "utc": dt.datetime.now(dt.timezone.utc).strftime(
                            "%Y-%m-%dT%H:%M:%SZ"
                        ),
                        "purpose": f"W3 CLEAR-disabled parity {name}",
                        "n_forward": int(len(images)),
                        "gpu_seconds": round(float(seconds), 6),
                        "device": "cuda",
                        "inputs_sha256": _sha(images, "|u1")[:16],
                        "code_sha256": hashlib.sha256(
                            Path(__file__).read_bytes()
                        ).hexdigest(),
                        "status": "ok",
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    return {
        "pass": bool(exact),
        "comparison": "bitwise equality",
        "standard_sha256": _sha(arrays["standard"], "<f4"),
        "clear_disabled_sha256": _sha(arrays["clear_disabled"], "<f4"),
        "max_abs_difference": float(
            np.max(np.abs(arrays["standard"] - arrays["clear_disabled"]))
        ),
    }


def _initialize_host_manifest(output: Path, host: str) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    host_manifest = output / "S6_W3_host.json"
    if host_manifest.exists():
        previous = json.loads(host_manifest.read_text())
        if previous.get("host") != host:
            raise RuntimeError(
                "refusing to mix W3 feature banks from different hosts in one output directory"
            )
        return host_manifest

    feature_dir = output / "features"
    if feature_dir.exists() and any(feature_dir.rglob("*.npy")):
        raise RuntimeError(
            "existing W3 feature banks have no host manifest; use a fresh output directory"
        )
    host_manifest.write_text(
        json.dumps(
            {
                "host": host,
                "status": "IN_PROGRESS",
                "feature_banks_must_not_be_mixed_across_hosts": True,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return host_manifest


def _process_memory_snapshot() -> dict:
    try:
        import psutil

        process = psutil.Process()
        current_rss = process.memory_info().rss
        vm = psutil.virtual_memory()
    except ImportError:
        import resource as resource_module

        usage = resource_module.getrusage(resource_module.RUSAGE_SELF)
        current_rss = usage.ru_maxrss * (1024 if sys.platform.startswith("linux") else 1)
        vm = None
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform.startswith("linux"):
        peak_rss *= 1024
    snapshot = {
        "process_rss_gib": float(current_rss / (1024**3)),
        "process_peak_rss_gib": float(peak_rss / (1024**3)),
    }
    if vm is not None:
        snapshot.update(
            {
                "host_total_memory_gib": float(vm.total / (1024**3)),
                "host_available_memory_gib": float(vm.available / (1024**3)),
            }
        )
    return snapshot


def _lab_resource_snapshot() -> dict:
    """Observe shared-host use without enforcing the superseded fixed caps."""
    gpu = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    first = gpu.stdout.strip().splitlines()[0]
    free_mib, utilization = (float(part.strip()) for part in first.split(","))
    return {
        **_process_memory_snapshot(),
        "gpu_free_gib": free_mib / 1024.0,
        "gpu_utilization_percent": utilization,
        "observed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def _validate_lab_memory_profile(profile_path: Path, snapshot: dict) -> dict:
    profile = json.loads(profile_path.read_text())
    shape = profile.get("feature_shape", [])
    if (
        profile.get("status") != "PASS_SYNTHETIC_RESOURCE_PROFILE"
        or int(profile.get("sequence_length", 0)) < 650_000
        or len(shape) != 3
        or int(shape[2]) != 896
    ):
        raise RuntimeError(
            "lab W3 requires a passing synthetic peak-memory profile for a "
            ">=650k-point, 896-dimensional feature bank"
        )
    measured_peak = float(profile["process_peak_rss_gib"])
    available = float(snapshot["host_available_memory_gib"])
    if (
        not np.isfinite(measured_peak)
        or measured_peak <= 0
        or not np.isfinite(available)
        or available < 0
    ):
        raise RuntimeError("lab W3 memory profile and live RAM must be finite")
    required_headroom = measured_peak * 1.5
    if available < required_headroom:
        raise RuntimeError(
            "lab W3 profile leaves insufficient live RAM headroom; run the "
            "complete W3 comparison on kuo instead "
            f"(available={available:.2f} GiB, profile peak ×1.5="
            f"{required_headroom:.2f} GiB)"
        )
    return {
        "path": str(profile_path.resolve()),
        "measured_sequence_length": int(profile["sequence_length"]),
        "measured_process_peak_rss_gib": measured_peak,
        "available_ram_at_w3_start_gib": available,
        "required_available_ram_gib": required_headroom,
        "pass": True,
    }


def _acquire_host_gpu_guard(host: str) -> Path:
    if host == "lab":
        lock_root = Path.home() / "HDD" / "locks"
        lock_root.mkdir(parents=True, exist_ok=True)
        lock = lock_root / "s6_w3_lab.lock"
        try:
            lock.mkdir()
        except FileExistsError as exc:
            raise RuntimeError(f"another S6 W3 job holds {lock}") from exc
    else:
        lock_root = Path.home() / "core2612" / "S4_LEDGER"
        lock_root.mkdir(parents=True, exist_ok=True)
        lock = None
        for slot in range(6):
            candidate = lock_root / f"gpu_slot{slot}.lock"
            try:
                candidate.mkdir()
                lock = candidate
                break
            except FileExistsError:
                continue
        if lock is None:
            raise RuntimeError("no approved kuo GPU slot (gpu_slot0..5) is available")
    (lock / "owner").write_text(
        json.dumps(
            {
                "agent": "S6_W3",
                "host": host,
                "pid": os.getpid(),
                "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            },
            sort_keys=True,
        )
        + "\n"
    )
    return lock


def _release_host_gpu_guard(lock: Path) -> None:
    try:
        (lock / "owner").unlink(missing_ok=True)
        lock.rmdir()
    except OSError:
        pass


def _check_kuo_host_memory() -> None:
    completed = subprocess.run(
        ["free", "-g"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    rows = [row.split() for row in completed.stdout.splitlines() if row.startswith("Mem:")]
    if not rows or len(rows[0]) < 7:
        raise RuntimeError("could not read kuo available memory from free -g")
    available_gib = int(rows[0][6])
    if available_gib < 20:
        raise RuntimeError(
            f"kuo GPU work requires >=20 GiB available RAM, got {available_gib} GiB"
        )


def _load_w3_group(data_dir: Path, row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    source = data_dir / f"{str(row.series_id).removesuffix('.csv')}.csv"
    frame = pd.read_csv(source, usecols=["Data", "Label"])
    values = frame["Data"].to_numpy(dtype=np.float64)
    labels = frame["Label"].to_numpy(dtype=np.uint8)
    if (
        values.ndim != 1
        or values.shape != labels.shape
        or not np.isfinite(values).all()
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError(f"{row.series_id}: invalid full-sequence W3 source")
    expected_hash = str(row.source_data_sha256)
    if _sha(values, "<f8") != expected_hash:
        raise RuntimeError(f"{row.series_id}: W3 source data hash mismatch")
    if len(values) != int(row.interval_length):
        raise RuntimeError(f"{row.series_id}: W3 whole-sequence length changed")
    return values, labels


def _visual_encoders(encoder, device: str) -> dict[str, Callable]:
    import torch

    from clearclip import clearclip_visual_tokens
    from profile_backbones import (
        _clip_random_visual,
        _clip_tokens,
        _dino_encode,
        _dino_hub_model,
    )

    def standard(images):
        with torch.inference_mode():
            output = encoder.tokens(images, layers=(12,))[12]
        return output.detach().float().cpu().numpy().reshape(len(images), 225, -1)

    visual = encoder.visual

    def clear(images):
        with torch.inference_mode():
            output = clearclip_visual_tokens(
                visual, images, device=device, clear_last=True
            )
        return output.detach().float().cpu().numpy().reshape(len(images), 225, -1)

    dino = _dino_hub_model(
        "facebookresearch/dino:main", "dino_vitb16", device
    )
    dino_v2 = _dino_hub_model(
        "facebookresearch/dinov2:main", "dinov2_vitb14", device
    )
    random_models = {
        seed: _clip_random_visual(seed, device) for seed in (20261213, 20261214)
    }

    def dino_encode(images):
        with torch.inference_mode():
            return _dino_encode(
                dino, images, size=240, patch_size=16, device=device
            ).detach().float().cpu().numpy()

    def dino_v2_encode(images):
        with torch.inference_mode():
            return _dino_encode(
                dino_v2, images, size=210, patch_size=14, device=device
            ).detach().float().cpu().numpy()

    def random_encoder(seed):
        model, random_visual = random_models[seed]

        def encode(images):
            with torch.inference_mode():
                return _clip_tokens(random_visual, images, device).detach().float().cpu().numpy().reshape(
                    len(images), 225, -1
                )

        return encode

    return {
        "clip": standard,
        "clear": clear,
        "dino": dino_encode,
        "dino_v2": dino_v2_encode,
        "random_vit_seed20261213": random_encoder(20261213),
        "random_vit_seed20261214": random_encoder(20261214),
        "_models": {
            "dino": dino,
            "dino_v2": dino_v2,
            **{f"random_{seed}": model for seed, (model, _) in random_models.items()},
        },
    }


def run(args) -> dict:
    host = str(args.host)
    if host not in {"kuo", "lab"}:
        raise ValueError("--host must be kuo or lab")
    hydra_repo = require_official_hydra_repo(args.hydra_repo)
    if os.environ.get("S4LAB_DEVICE") != "cuda":
        raise RuntimeError("real W3 scoring requires S4LAB_DEVICE=cuda")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("real W3 scoring requires CUDA; CPU fallback is forbidden")
    gpu_guard = _acquire_host_gpu_guard(host)
    atexit.register(_release_host_gpu_guard, gpu_guard)
    try:
        lab_resources = _lab_resource_snapshot() if host == "lab" else None
        lab_memory_check = None
        if host == "lab":
            profile_path = getattr(args, "lab_memory_profile", None)
            if profile_path is None:
                raise RuntimeError(
                    "lab W3 requires --lab-memory-profile from the 650k synthetic "
                    "preflight; use --host kuo if unavailable"
                )
            lab_memory_check = _validate_lab_memory_profile(
                Path(profile_path), lab_resources
            )
        if host == "kuo":
            _check_kuo_host_memory()
            os.environ.setdefault("NUMBA_NUM_THREADS", "1")
            torch.set_num_threads(1)
            torch.cuda.set_per_process_memory_fraction(0.08)
    except Exception:
        _release_host_gpu_guard(gpu_guard)
        atexit.unregister(_release_host_gpu_guard)
        raise
    import lab

    from s6_w3_scoring import score_w3_feature_banks

    try:
        host_manifest = _initialize_host_manifest(args.output, host)
    except Exception:
        _release_host_gpu_guard(gpu_guard)
        atexit.unregister(_release_host_gpu_guard)
        raise

    manifest = pd.read_csv(args.materials, dtype=str, keep_default_na=False)
    selected = manifest.loc[manifest.material_class.eq("W3_EXTRA")].copy()
    if len(selected) != 30 or selected.group_id.nunique() != 30:
        raise RuntimeError("W3 requires the 30 frozen W3_EXTRA source groups")
    if host == "lab":
        from s2_fork_encoder import ForkEncoder

        encoder = ForkEncoder(lab.WEIGHTS, device="cuda", bs=8)
    else:
        encoder = lab.enc()
    encoder.bs = min(int(encoder.bs), 8)
    device = str(encoder.device)
    if device != "cuda":
        raise RuntimeError(f"unexpected Stage 4 encoder device {device}")
    if host == "lab":
        lab_resources["after_encoder_load"] = _process_memory_snapshot()
    default_ledger = (
        Path.home() / "HDD" / "ledgers" / "stage6_w3_ledger.jsonl"
        if host == "lab"
        else Path.home() / "core2612" / "S4_LEDGER" / "stage4_ledger.jsonl"
    )
    ledger = Path(os.environ.get("S4LAB_LEDGER", str(default_ledger)))
    resume_rows = _load_w3_encoder_resume_rows(ledger, host=host)
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    excluded = []
    paired = {
        contract: {method: [] for method in ("clip", "dino", "random_vit", "raw")}
        for contract in (
            "zero_shot_common_pipeline",
            "native_reference_pipeline",
        )
    }
    encoder_set = None
    clear_parity = None
    try:
        for _, row in selected.sort_values("group_id", kind="stable").iterrows():
            values, labels = _load_w3_group(args.data_dir, row)
            if not labels.any() or labels.all():
                evaluated = evaluate_w3_group(
                    str(row.group_id), labels, {}, vus_pr=lab.vus_pr
                )
                evaluated["series_id"] = str(row.series_id)
                results.append(evaluated)
                excluded.append(evaluated)
                continue
            starts = fixed_view_starts(len(values))
            normalized = lab.own(values)
            if encoder_set is None:
                parity_images = render_view_batch(
                    normalized,
                    starts[: min(2, len(starts))],
                    draw=lab.draw,
                    resample=lab.resample,
                )
                clear_parity = _clear_disabled_parity_check(
                    encoder, parity_images, ledger=ledger
                )
                if not clear_parity["pass"]:
                    raise RuntimeError(
                        "W3 CLEAR-disabled path differs from standard CLIP"
                    )
                encoder_set = _visual_encoders(encoder, device)
            token_banks = {}
            for method in W3_VISUAL_METHODS:
                token_banks[method] = _encode_to_memmap(
                    group_id=str(row.group_id),
                    method=method,
                    normalized=normalized,
                    starts=starts,
                    output=args.output,
                    batch_size=8,
                    draw=lab.draw,
                    resample=lab.resample,
                    encode=encoder_set[method],
                    ledger=ledger,
                    host=host,
                    resume_records=resume_rows.get(
                        (str(row.group_id), method), ()
                    ),
                )
            safe_group = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(row.group_id))
            raw_tokens = raw_window_features(values, starts).astype(np.float32)
            raw_path = args.output / "features" / safe_group / "raw.npy"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            if raw_path.exists():
                saved_raw_tokens = np.load(
                    raw_path, mmap_mode="r", allow_pickle=False
                )
                if (
                    saved_raw_tokens.shape != raw_tokens.shape
                    or saved_raw_tokens.dtype != raw_tokens.dtype
                    or not np.array_equal(saved_raw_tokens, raw_tokens)
                ):
                    raise RuntimeError(
                        f"{row.group_id}: existing raw feature bank differs from "
                        "the frozen W3 raw-token contract"
                    )
                token_banks["raw"] = saved_raw_tokens
            else:
                np.save(raw_path, raw_tokens, allow_pickle=False)
                token_banks["raw"] = np.load(
                    raw_path, mmap_mode="r", allow_pickle=False
                )
            result = score_w3_feature_banks(
                group_id=str(row.group_id),
                series=values,
                labels=labels,
                starts=starts,
                token_banks=token_banks,
                readout=lab.readout,
                vus_pr=lab.vus_pr,
                hydra_repo=hydra_repo,
                device="cuda",
            )
            result["series_id"] = str(row.series_id)
            result["source_data_sha256_le_f64"] = _sha(values, "<f8")
            result["source_label_sha256_u8"] = _sha(labels, "u1")
            result["window_count"] = int(len(starts))
            result["window_rule"] = "stride 60, whole sequence, terminal window included"
            result["feature_files"] = {
                method: {
                    "path": str(
                        args.output
                        / "features"
                        / safe_group
                        / f"{method}.npy"
                    ),
                    "sha256": _sha256_file(
                        args.output
                        / "features"
                        / re.sub(r"[^A-Za-z0-9_.-]+", "_", str(row.group_id))
                        / f"{method}.npy"
                    ),
                }
                for method in W3_METHODS
            }
            results.append(result)
            for contract, methods in result["_paired_rows"].items():
                for method, rows in methods.items():
                    paired[contract][method].extend(rows)
            del token_banks
            del normalized
    finally:
        if encoder_set is not None:
            del encoder_set
        torch.cuda.empty_cache()

    for result in results:
        result.pop("_paired_rows", None)
    if host == "lab":
        lab_resources["after_scoring"] = _lab_resource_snapshot()
    scored = [result for result in results if result["status"] == "SCORED"]
    denoise_reference_removal = []
    for group in results:
        if group["status"] == "EXCLUDED":
            denoise_reference_removal.append(
                {
                    "group_id": group["group_id"],
                    "backbone": "clip",
                    "status": "NOT_SCORED_LABEL_INELIGIBLE",
                    "fully_removed_reference_count": None,
                    "affected_query_window_proportion": None,
                    "invalid_query_window_proportion": None,
                }
            )
            continue
        denoise = (
            group.get("scoring_diagnostics", {})
            .get("zero_shot_common_pipeline", {})
            .get("denoise", {})
            .get("denoise_reference_filter")
        )
        if denoise is None:
            raise RuntimeError(
                f"{group['group_id']}: missing W3 DENOISE reference-removal diagnostics"
            )
        denoise_reference_removal.append({"group_id": group["group_id"], **denoise})
    output = {
        "status": "SCORED" if scored else "NO_ELIGIBLE_GROUPS",
        "contract": {
            "sequence_scope": "entire selected W3_EXTRA DEV series",
            "host": host,
            "window": 240,
            "stride": 60,
            "terminal_window_included": True,
            "zero_shot_common_pipeline": {
                "reference_limit": 400,
                "legal_reference_rule": "absolute start difference >=240",
                "visual": "representation-specific PCW-k3 with Stage 4 P-only readout",
                "raw": (
                    "1x15 grid of 24-feature columns; PCW-k3, repeat each column "
                    "score over 16 points, then overlap-average"
                ),
                "one_dimensional_encoder": False,
            },
            "native_reference_pipeline": {
                "visual": "representation-specific PCW-x30 with Stage 4 P-only readout",
                "raw": "STUMPY z-normalized Matrix Profile, m=64",
                "hydra": "official constructor defaults",
            },
            "random_vit_seeds": [20261213, 20261214],
            "random_seed_unit": "mean point score within group before metrics",
            "primary_comparisons": [
                "CLIP minus DINO",
                "CLIP minus random ViT",
                "CLIP minus raw",
            ],
            "bootstrap_unit": "source group",
            "bootstrap_replicates": 10_000,
            "gpu_device": device,
            "gpu_memory_fraction": 0.08 if host == "kuo" else None,
            "lab_resource_snapshots": lab_resources,
            "lab_memory_profile_check": lab_memory_check,
            "lab_resource_policy": (
                "no fixed CPU/GPU/RSS caps; require a 650k synthetic memory "
                "profile and live measured headroom"
                if host == "lab"
                else "kuo slot lock, >=20 GiB available RAM, 0.08 GPU fraction"
                if host == "kuo"
                else None
            ),
            "feature_storage_dtype": "float16",
            "raw_feature_storage_dtype": "float32",
            "hydra_primary_role": "descriptive sensitivity only",
            "clear_disabled_parity": clear_parity,
        },
        "material_manifest_sha256": _sha256_file(args.materials),
        "eligible_group_count": len(scored),
        "excluded_group_count": len(excluded),
        "excluded_groups": [
            {
                "group_id": group["group_id"],
                "series_id": group["series_id"],
                "reason": group["exclusion_reason"],
            }
            for group in excluded
        ],
        "groups": results,
        "denoise_reference_removal": denoise_reference_removal,
        "hydra_status_counts": {
            status: sum(
                group.get("hydra", {}).get("status") == status
                for group in scored
            )
            for status in ("CALLED", "INFEASIBLE")
        },
        "paired_primary_comparisons": (
            paired_w3_comparisons(paired) if scored else {}
        ),
    }
    args.output.joinpath("S6_W3_scores_analysis.json").write_text(
        json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    host_manifest.write_text(
        json.dumps(
            {
                "host": host,
                "status": "COMPLETED",
                "feature_banks_must_not_be_mixed_across_hosts": True,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    _release_host_gpu_guard(gpu_guard)
    atexit.unregister(_release_host_gpu_guard)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--host",
        choices=("kuo", "lab"),
        default="kuo",
        help="run the complete W3 backbone comparison on exactly one host",
    )
    parser.add_argument(
        "--hydra-repo",
        type=Path,
        default=(
            Path(os.environ["HYDRA_REPO"])
            if os.environ.get("HYDRA_REPO")
            else None
        ),
    )
    parser.add_argument(
        "--lab-memory-profile",
        type=Path,
        default=(
            Path(os.environ["S6_W3_MEMORY_PROFILE"])
            if os.environ.get("S6_W3_MEMORY_PROFILE")
            else None
        ),
        help="pre-run synthetic 650k-point peak-memory profile for shared lab",
    )
    args = parser.parse_args()
    report = run(args)
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in ("groups", "paired_primary_comparisons")
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
