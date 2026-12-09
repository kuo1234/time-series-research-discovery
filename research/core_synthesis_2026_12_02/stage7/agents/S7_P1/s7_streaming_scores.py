#!/usr/bin/env python3
"""In-memory S7 visual scoring and point-score-only persistence."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Mapping

import numpy as np

import s7_p1 as s7


def preregistered_reference_variants() -> dict[str, dict[str, object]]:
    """Canonical base arms plus every §7 visual-reference sensitivity."""
    return {
        "B0": {"scheme": "B0"},
        "R1a": {"scheme": "R1a", "r1a_gap": 480},
        "sens_R1a_gap960": {"scheme": "R1a", "r1a_gap": 960},
        "R1b-x30": {"scheme": "R1b-x30", "r1b_block_width": 960},
        "sens_R1b-x30_w480": {
            "scheme": "R1b-x30", "r1b_block_width": 480,
        },
        "sens_R1b-x30_w1920": {
            "scheme": "R1b-x30", "r1b_block_width": 1920,
        },
        "R1b-k3": {"scheme": "R1b-k3", "r1b_block_width": 960},
        "sens_R1b-k3_w480": {
            "scheme": "R1b-k3", "r1b_block_width": 480,
        },
        "sens_R1b-k3_w1920": {
            "scheme": "R1b-k3", "r1b_block_width": 1920,
        },
        "R2": {"scheme": "R2", "r2_exclusion_fraction": 0.10},
        "sens_R2_q05": {"scheme": "R2", "r2_exclusion_fraction": 0.05},
        "sens_R2_q20": {"scheme": "R2", "r2_exclusion_fraction": 0.20},
    }


T7_POOL_SENSITIVITY = (1, 3, 5)
VISUAL_POINT_SCORE_COUNT = (
    len(preregistered_reference_variants())
    * (1 + len(T7_POOL_SENSITIVITY))
)
EXPERT_NAMES = ("H1", "H2")
EXPERT_FUSION_WEIGHTS = (0.3, 0.5, 0.7)
PREREGISTERED_POINT_SCORE_COUNT = (
    VISUAL_POINT_SCORE_COUNT
    + len(EXPERT_NAMES)
    + VISUAL_POINT_SCORE_COUNT * len(EXPERT_NAMES) * len(EXPERT_FUSION_WEIGHTS)
)


def score_store_key(series_id: str) -> str:
    return hashlib.sha256(str(series_id).encode("utf-8")).hexdigest()[:24]


def score_store_dir(score_dir: Path, series_id: str) -> Path:
    return Path(score_dir) / score_store_key(series_id)


def point_score_path(score_dir: Path, series_id: str, arm: str) -> Path:
    return score_store_dir(score_dir, series_id) / f"{arm}.npy"


def sha256_array(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    return hashlib.sha256(array.view(np.uint8)).hexdigest()


def source_tree_sha256(root: Path) -> str:
    directory = Path(root).expanduser().resolve(strict=True)
    digest = hashlib.sha256()
    source_files = sorted(directory.rglob("*.py"))
    if not source_files:
        raise ValueError(f"no Python sources under {directory}")
    for path in source_files:
        relative = path.relative_to(directory).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def token_sha256(tokens: np.ndarray, *, chunk_views: int = 64) -> str:
    values = np.asarray(tokens)
    if values.dtype != np.float32 or values.ndim != 3:
        raise ValueError("S7 tokens must be a float32 [view,patch,dim] array")
    digest = hashlib.sha256()
    for start in range(0, len(values), chunk_views):
        digest.update(
            np.ascontiguousarray(values[start:start + chunk_views]).view(np.uint8)
        )
    return digest.hexdigest()


def point_score_storage_upper_bound(n_points: int) -> int:
    """Conservative per-ID storage for all point arrays and their manifest."""
    if int(n_points) < 0:
        raise ValueError("n_points must be non-negative")
    arrays = PREREGISTERED_POINT_SCORE_COUNT
    return arrays * (int(n_points) * np.dtype(np.float32).itemsize + 512) + (
        512 << 10
    )


def score_store_upper_bound(series_lengths: list[int]) -> int:
    return sum(
        point_score_storage_upper_bound(int(length))
        for length in series_lengths
    )


def stream_working_set_upper_bound(n_views: int) -> int:
    """Conservative host-RAM bound for tokens, render views, and PCW fitting."""
    views = max(0, int(n_views))
    token_bytes = views * 225 * 896 * np.dtype(np.float32).itemsize
    render_bytes = views * 3 * 240 * 240 * np.dtype(np.float32).itemsize
    # Includes resident tokens, a normalized reference/features copy, PCW's
    # centered+transformed arrays, the render buffer, and allocator overhead.
    return 4 * token_bytes + render_bytes + (8 << 30)


def tmpfs_working_set_upper_bound(n_views: int) -> int:
    """Maximum simultaneously live RAM-backed PCW scratch after render cleanup."""
    token_bytes = max(0, int(n_views)) * 225 * 896 * np.dtype(np.float32).itemsize
    return 2 * token_bytes + (512 << 20)


def _write_point_score(
    destination: Path, score: np.ndarray, *, n_points: int
) -> dict:
    values = np.ascontiguousarray(score, dtype=np.float32)
    if values.ndim != 1 or len(values) != int(n_points):
        raise ValueError(
            f"point scores must be float32 [{n_points}], got "
            f"{values.shape}/{values.dtype}"
        )
    if not np.isfinite(values).all():
        raise FloatingPointError("refusing to persist non-finite point scores")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = destination.with_name(
        f".{destination.stem}.{os.getpid()}.tmp.npy"
    )
    try:
        with staged.open("wb") as stream:
            np.save(stream, values, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged, destination)
    finally:
        staged.unlink(missing_ok=True)
    return {
        "file": destination.name,
        "dtype": "float32",
        "shape": [int(n_points)],
        "point_score_sha256": sha256_array(values),
        "file_bytes": int(destination.stat().st_size),
    }


def _fit_official_scale(
    tokens: np.ndarray,
    *,
    pool_k: int | None,
    harness_dir: Path,
    scratch_dir: Path,
) -> np.ndarray:
    source = (
        np.asarray(tokens, dtype=np.float32)
        if pool_k is None
        else s7.l2_normalize_tokens(
            s7.pool_tokens_nonoverlap(tokens, int(pool_k))
        )
    )
    key = "k1" if pool_k is None else f"pool_k{int(pool_k)}"
    return s7.fit_pcw_official(
        source,
        harness_dir=Path(harness_dir),
        scratch_dir=Path(scratch_dir) / key,
    )


def score_preregistered_points(
    tokens: np.ndarray,
    starts: np.ndarray,
    *,
    series_id: str,
    series_length: int,
    image_sha256: str,
    score_dir: Path,
    scratch_dir: Path,
    harness_dir: Path,
    query_batch: int,
    ref_batch: int,
    device: str = "cuda",
    provenance: Mapping[str, object] | None = None,
) -> dict:
    """Score all visual arms in memory; persist only point vectors and hashes."""
    values = np.asarray(tokens)
    starts = np.asarray(starts, dtype=np.int64)
    if (
        values.dtype != np.float32
        or values.ndim != 3
        or values.shape[1:] != (225, 896)
        or len(starts) != len(values)
        or not len(starts)
    ):
        raise ValueError("expected aligned S4 float32 P tokens and view starts")
    if not image_sha256 or len(image_sha256) != 64:
        raise ValueError("a verified rendered-image SHA-256 is required")
    if int(series_length) < 1:
        raise ValueError("series_length must be positive")
    starts_expected = np.arange(0, int(series_length) - 240 + 1, 60)
    if not np.array_equal(starts, starts_expected):
        raise ValueError("view starts differ from the S4 240/60 render contract")

    token_digest = token_sha256(values)
    refs = s7.reference_ids(len(starts))
    variants = preregistered_reference_variants()
    output_dir = score_store_dir(score_dir, series_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores: dict[str, dict] = {}
    grid_hashes: dict[str, str] = {}
    visual_points: dict[str, np.ndarray] = {}

    # R2's reference cleaning uses the raw-token x30 window scores. This is a
    # helper grid only; it is hashed and discarded just like every arm grid.
    raw_grid = s7.score_patch_grid(
        s7.normalize_features(values),
        starts,
        refs,
        scheme="B0",
        query_batch=query_batch,
        ref_batch=ref_batch,
        device=device,
    )
    raw_window_scores = raw_grid.mean(axis=1, dtype=np.float32)
    raw_grid_digest = sha256_array(raw_grid)
    del raw_grid

    def score_scale(features: np.ndarray, label: str) -> dict[str, np.ndarray]:
        grids = s7.score_patch_grid_variant_specs(
            features,
            starts,
            refs,
            variant_specs=variants,
            raw_x30_window_scores=raw_window_scores,
            query_batch=query_batch,
            ref_batch=ref_batch,
            device=device,
        )
        points = {}
        for variant_name, grid in grids.items():
            grid_digest = sha256_array(grid)
            grid_hashes[f"{variant_name}@{label}"] = grid_digest
            point = s7.patch_grids_to_official_points(
                grid,
                starts,
                int(series_length),
                Path(harness_dir),
                device=device,
            )
            point = np.ascontiguousarray(point, dtype=np.float32)
            if point.shape != (int(series_length),) or not np.isfinite(point).all():
                raise ValueError(
                    f"{series_id}/{variant_name}@{label}: invalid point scores"
                )
            points[variant_name] = point
            del grid
        del grids
        return points

    # Base scale: save each preregistered R setting once, then reuse those
    # point vectors for the harmonic T7 combinations.
    base_features = _fit_official_scale(
        values,
        pool_k=None,
        harness_dir=Path(harness_dir),
        scratch_dir=Path(scratch_dir),
    )
    base_points = score_scale(base_features, "pcw_k1")
    for variant_name, point in base_points.items():
        visual_points[variant_name] = point
        scores[variant_name] = _write_point_score(
            point_score_path(score_dir, series_id, variant_name),
            point,
            n_points=int(series_length),
        )
    if isinstance(base_features, np.memmap):
        base_features.flush()
        base_path = Path(base_features.filename)
        del base_features
        base_path.unlink(missing_ok=True)
    else:
        del base_features

    for pool_k in T7_POOL_SENSITIVITY:
        pooled_features = _fit_official_scale(
            values,
            pool_k=pool_k,
            harness_dir=Path(harness_dir),
            scratch_dir=Path(scratch_dir),
        )
        pooled_points = score_scale(pooled_features, f"pcw_pool_k{pool_k}")
        for variant_name, pooled_point in pooled_points.items():
            arm = f"{variant_name}__T7_k{pool_k}"
            fused = s7.harmonic_mean_scores(base_points[variant_name], pooled_point)
            visual_points[arm] = fused
            scores[arm] = _write_point_score(
                point_score_path(score_dir, series_id, arm),
                fused,
                n_points=int(series_length),
            )
        if isinstance(pooled_features, np.memmap):
            pooled_features.flush()
            pooled_path = Path(pooled_features.filename)
            del pooled_features
            pooled_path.unlink(missing_ok=True)
        else:
            del pooled_features
        del pooled_points

    metadata = {
        "schema": "s7-streamed-point-scores-v1",
        "status": "complete",
        "id": str(series_id),
        "n_views": int(len(starts)),
        "token_shape": list(map(int, values.shape)),
        "token_dtype": "float32",
        "token_sha256": token_digest,
        "image_sha256": str(image_sha256),
        "series_length": int(series_length),
        "reference_ids_sha256": sha256_array(refs),
        "raw_x30_grid_sha256": raw_grid_digest,
        "grid_sha256_by_variant_and_scale": grid_hashes,
        "point_scores": scores,
        "n_point_score_arms": len(scores),
        "variant_specifications": variants,
        "t7_pool_sensitivity": list(T7_POOL_SENSITIVITY),
        "expert_fusion_weights": [],
        "point_score_dtype": "float32",
        "official_metrics_computed": False,
        "expert_scores_present": False,
        "expert_gate_info": {},
        "provenance": dict(provenance or {}),
    }
    meta_path = output_dir / "meta.json"
    staged_meta = output_dir / f"meta.{os.getpid()}.tmp"
    staged_meta.write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")
    os.replace(staged_meta, meta_path)
    del base_points, raw_window_scores
    return metadata


def load_score_store(
    score_dir: Path,
    series_id: str,
    *,
    expected_image_sha256: str | None = None,
    expected_token_sha256: str | None = None,
    verify_all_scores: bool = True,
    require_expert_scores: bool = False,
) -> tuple[dict, np.ndarray]:
    """Load the B0 point vector after fail-closed score-store verification."""
    directory = score_store_dir(score_dir, series_id)
    metadata_path = directory / "meta.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"{series_id}: streamed point-score manifest missing")
    metadata = json.loads(metadata_path.read_text())
    if (
        metadata.get("schema") != "s7-streamed-point-scores-v1"
        or metadata.get("status") != "complete"
        or metadata.get("id") != str(series_id)
        or metadata.get("official_metrics_computed") is not False
        or metadata.get("point_score_dtype") != "float32"
    ):
        raise ValueError(f"{series_id}: invalid streamed score-store metadata")
    if require_expert_scores and metadata.get("expert_scores_present") is not True:
        raise ValueError(f"{series_id}: H1/H2 score-layer outputs are incomplete")
    if expected_image_sha256 and metadata.get("image_sha256") != expected_image_sha256:
        raise ValueError(f"{series_id}: streamed image SHA-256 mismatch")
    if expected_token_sha256 and metadata.get("token_sha256") != expected_token_sha256:
        raise ValueError(f"{series_id}: streamed token SHA-256 mismatch")
    score_manifest = metadata.get("point_scores")
    expected_visual_names = set(preregistered_reference_variants())
    expected_visual_names.update(
        f"{name}__T7_k{k}"
        for name in preregistered_reference_variants()
        for k in T7_POOL_SENSITIVITY
    )
    expected_names = set(expected_visual_names)
    if metadata.get("expert_scores_present") is True:
        available_experts = metadata.get("available_experts")
        if (
            not isinstance(available_experts, list)
            or not available_experts
            or not set(available_experts).issubset(EXPERT_NAMES)
            or "H1" not in available_experts
        ):
            raise ValueError(f"{series_id}: invalid expert availability manifest")
        expected_names.update(available_experts)
        expected_names.update(
            f"{visual}__{expert}_fusion_w{int(round(weight * 100)):02d}"
            for visual in expected_visual_names
            for expert in available_experts
            for weight in EXPERT_FUSION_WEIGHTS
        )
        expected_score_count = (
            VISUAL_POINT_SCORE_COUNT
            + len(available_experts)
            + VISUAL_POINT_SCORE_COUNT
            * len(available_experts)
            * len(EXPERT_FUSION_WEIGHTS)
        )
    else:
        expected_score_count = VISUAL_POINT_SCORE_COUNT
    if (
        not isinstance(score_manifest, dict)
        or len(score_manifest) != expected_score_count
        or set(score_manifest) != expected_names
    ):
        raise ValueError(f"{series_id}: incomplete preregistered point-score set")
    if any(
        key in metadata
        for key in ("metrics", "metric_status", "VUS-PR", "AUC-PR")
    ):
        raise ValueError(f"{series_id}: score store must not contain metrics")

    for arm, entry in score_manifest.items():
        path = directory / str(entry.get("file", ""))
        if not path.is_file():
            raise FileNotFoundError(f"{series_id}: missing point scores for {arm}")
        if verify_all_scores:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            valid = (
                array.dtype == np.float32
                and array.shape == (int(metadata["series_length"]),)
                and sha256_array(array) == entry.get("point_score_sha256")
            )
            del array
            if not valid:
                raise ValueError(f"{series_id}: corrupt point scores for {arm}")
    b0_entry = score_manifest.get("B0")
    if not isinstance(b0_entry, dict):
        raise ValueError(f"{series_id}: B0 point scores are missing")
    b0 = np.load(directory / str(b0_entry["file"]), allow_pickle=False)
    if (
        b0.dtype != np.float32
        or b0.shape != (int(metadata["series_length"]),)
        or sha256_array(b0) != b0_entry.get("point_score_sha256")
    ):
        raise ValueError(f"{series_id}: invalid B0 point-score shape/dtype")
    return metadata, b0


def append_expert_point_scores(
    score_dir: Path,
    series_id: str,
    *,
    expert_points: Mapping[str, np.ndarray | None],
    expert_gate_info: Mapping[str, object],
    expert_provenance: Mapping[str, object] | None = None,
) -> dict:
    """Persist H1/H2 and score-level fusion sensitivities, without metrics."""
    if set(expert_points) != set(EXPERT_NAMES):
        raise ValueError(f"expert point scores must contain exactly {EXPERT_NAMES}")
    directory = score_store_dir(score_dir, series_id)
    meta_path = directory / "meta.json"
    metadata = json.loads(meta_path.read_text())
    if (
        metadata.get("schema") != "s7-streamed-point-scores-v1"
        or metadata.get("status") != "complete"
        or metadata.get("expert_scores_present") is True
    ):
        raise ValueError(f"{series_id}: visual score store is not appendable")
    visual_names = set(preregistered_reference_variants())
    visual_names.update(
        f"{name}__T7_k{k}"
        for name in preregistered_reference_variants()
        for k in T7_POOL_SENSITIVITY
    )
    score_manifest = metadata.get("point_scores", {})
    if set(score_manifest) != visual_names:
        raise ValueError(f"{series_id}: visual preregistered score set is incomplete")
    visual_points = {}
    for arm, entry in score_manifest.items():
        values = np.load(directory / entry["file"], allow_pickle=False)
        if (
            values.dtype != np.float32
            or values.shape != (int(metadata["series_length"]),)
            or sha256_array(values) != entry.get("point_score_sha256")
        ):
            raise ValueError(f"{series_id}: visual score file is invalid: {arm}")
        visual_points[arm] = values

    effective_experts: dict[str, np.ndarray | None] = {}
    available_experts = []
    expert_availability = {}
    for expert_name in EXPERT_NAMES:
        expert = expert_points[expert_name]
        if expert is None:
            if expert_name == "H1":
                # A closed H1 gate is a valid no-op on each current visual arm.
                saved_expert = visual_points["B0"]
                effective_experts[expert_name] = None
                available_experts.append(expert_name)
                expert_availability[expert_name] = "gated_off"
            else:
                info = expert_gate_info.get(expert_name, {})
                if not isinstance(info, Mapping) or info.get("status") != "unavailable":
                    raise ValueError(
                        f"{expert_name}: missing point scores must be "
                        "explicitly marked unavailable"
                    )
                expert_availability[expert_name] = "unavailable"
                continue
        else:
            saved_expert = np.ascontiguousarray(expert, dtype=np.float32)
            effective_experts[expert_name] = saved_expert
            available_experts.append(expert_name)
            expert_availability[expert_name] = "available"
        if (
            saved_expert.shape != (int(metadata["series_length"]),)
            or not np.isfinite(saved_expert).all()
        ):
            raise ValueError(f"{expert_name}: invalid point-score vector")
        score_manifest[expert_name] = _write_point_score(
            directory / f"{expert_name}.npy",
            saved_expert,
            n_points=int(metadata["series_length"]),
        )

    fused = fuse_expert_sensitivity_points(
        visual_points, effective_experts
    )
    for arm, values in fused.items():
        score_manifest[arm] = _write_point_score(
            directory / f"{arm}.npy",
            values,
            n_points=int(metadata["series_length"]),
        )
    metadata.update({
        "point_scores": score_manifest,
        "expert_scores_present": True,
        "available_experts": available_experts,
        "expert_availability": expert_availability,
        "expert_gate_info": dict(expert_gate_info),
        "expert_provenance": dict(expert_provenance or {}),
        "expert_fusion_weights": list(EXPERT_FUSION_WEIGHTS),
        "n_point_score_arms": len(score_manifest),
        "official_metrics_computed": False,
    })
    staged = directory / f"meta.{os.getpid()}.tmp"
    staged.write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")
    os.replace(staged, meta_path)
    return metadata


def fuse_expert_sensitivity_points(
    visual_points: Mapping[str, np.ndarray],
    expert_points: Mapping[str, np.ndarray | None],
    *,
    weights: tuple[float, ...] = (0.3, 0.5, 0.7),
) -> dict[str, np.ndarray]:
    """Create score-level H fusion sensitivities without computing metrics."""
    fused = {}
    expert_ranks = {
        name: None if values is None else s7.rank_percentile(values)
        for name, values in expert_points.items()
    }
    for visual_name, visual in visual_points.items():
        visual_rank = s7.rank_percentile(visual)
        for expert_name, expert in expert_points.items():
            ranked_expert = expert_ranks[expert_name]
            for weight in weights:
                key = (
                    f"{visual_name}__{expert_name}"
                    f"_fusion_w{int(round(weight * 100)):02d}"
                )
                if ranked_expert is None:
                    result = np.asarray(visual, dtype=np.float32).copy()
                else:
                    result = (
                        (1.0 - float(weight)) * visual_rank
                        + float(weight) * ranked_expert
                    ).astype(np.float32)
                fused[key] = np.ascontiguousarray(result, dtype=np.float32)
    return fused


def tmpfs_work_dir(series_id: str, *, required_bytes: int) -> tempfile.TemporaryDirectory:
    """Place transient render/PCW work under RAM-backed /dev/shm only."""
    root = Path("/dev/shm")
    if not root.is_dir():
        raise RuntimeError("streaming S7 requires RAM-backed /dev/shm scratch")
    stat = os.statvfs(root)
    available = int(stat.f_bavail * stat.f_frsize)
    if available < int(required_bytes):
        raise RuntimeError(
            "insufficient RAM-backed scratch for one in-memory S7 sequence: "
            f"available={available}, required={required_bytes}"
        )
    return tempfile.TemporaryDirectory(
        prefix=f"s7-stream-{score_store_key(series_id)}-",
        dir=root,
    )
