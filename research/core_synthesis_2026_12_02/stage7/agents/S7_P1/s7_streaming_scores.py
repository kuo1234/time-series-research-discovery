#!/usr/bin/env python3
"""In-memory S7 visual scoring and point-score-only persistence."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Callable, Mapping
import zipfile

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


def _canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class ScoreCheckpointPause(RuntimeError):
    """A requested stop reached a committed visual query-chunk boundary."""


class VisualScoreChunkStore:
    """Atomic, provenance-checked chunks containing all arms for one range."""

    SCHEMA = "s7-visual-query-chunk-v2"

    def __init__(
        self,
        root: Path,
        *,
        input_sha256: str,
        program_sha256: str,
        chunk_views: int,
    ):
        self.root = Path(root)
        self.input_sha256 = str(input_sha256)
        self.program_sha256 = str(program_sha256)
        self.chunk_views = int(chunk_views)
        if self.chunk_views < 1:
            raise ValueError("checkpoint chunk_views must be positive")
        self.rows: dict[tuple[str, int, int], dict] = {}
        self.rejections: list[dict] = []

    def _paths(self, scale: str, query_start: int, query_stop: int) -> Path:
        directory = self.root / str(scale)
        stem = f"q{int(query_start):08d}-{int(query_stop):08d}"
        return directory / f"{stem}.npz"

    def read_chunk(
        self, scale: str, query_start: int, query_stop: int
    ) -> tuple[dict[str, np.ndarray] | None, dict | None]:
        key = (str(scale), int(query_start), int(query_stop))
        data_path = self._paths(*key)
        if not data_path.exists():
            return None, None
        try:
            with data_path.open("rb") as file_stream:
                with np.load(file_stream, allow_pickle=False) as archive:
                    if "__metadata__" not in archive.files:
                        raise ValueError("checkpoint metadata is missing")
                    metadata = json.loads(
                        np.asarray(
                            archive["__metadata__"], dtype=np.uint8
                        ).tobytes()
                    )
                    expected = {
                        "schema": self.SCHEMA,
                        "scale": key[0],
                        "input_sha256": self.input_sha256,
                        "program_sha256": self.program_sha256,
                        "query_start": key[1],
                        "query_stop": key[2],
                    }
                    if any(
                        metadata.get(name) != value
                        for name, value in expected.items()
                    ):
                        raise ValueError(
                            "checkpoint provenance or query range mismatch"
                        )
                    arm_metadata = metadata.get("arms")
                    if not isinstance(arm_metadata, dict) or not arm_metadata:
                        raise ValueError("checkpoint arm metadata is missing")
                    expected_chunk_sha = _canonical_sha256({
                        **expected,
                        "arms": {
                            arm: entry.get("array_sha256")
                            for arm, entry in sorted(arm_metadata.items())
                        },
                    })
                    if metadata.get("chunk_sha256") != expected_chunk_sha:
                        raise ValueError("checkpoint chunk hash mismatch")
                    if (
                        set(archive.files)
                        != set(arm_metadata) | {"__metadata__"}
                    ):
                        raise ValueError(
                            "checkpoint arm list differs from archive"
                        )
                    arrays = {}
                    for arm, entry in arm_metadata.items():
                        values = np.asarray(archive[arm])
                        valid = (
                            values.dtype == np.float32
                            and values.ndim == 2
                            and values.shape[0] == key[2] - key[1]
                            and values.shape[1] > 0
                            and entry.get("dtype") == "float32"
                            and entry.get("shape")
                            == list(map(int, values.shape))
                            and np.isfinite(values).all()
                            and sha256_array(values)
                            == entry.get("array_sha256")
                        )
                        if not valid:
                            raise ValueError(
                                f"checkpoint arm {arm} content "
                                "hash/shape mismatch"
                            )
                        arrays[str(arm)] = np.asarray(
                            values, dtype=np.float32
                        )
            metadata["file"] = data_path.name
        except (
            OSError, ValueError, TypeError, AttributeError, EOFError,
            OverflowError, KeyError, zipfile.BadZipFile, json.JSONDecodeError,
        ) as exc:
            self.rejections.append({
                "scale": key[0],
                "query_start": key[1],
                "query_stop": key[2],
                "reason": str(exc),
            })
            return None, None
        self.rows[key] = metadata
        return arrays, metadata

    def read(
        self, scale: str, arm: str, query_start: int, query_stop: int
    ) -> tuple[np.ndarray | None, dict | None]:
        arrays, metadata = self.read_chunk(scale, query_start, query_stop)
        if arrays is None or metadata is None:
            return None, None
        values = arrays.get(str(arm))
        if values is None:
            self.rejections.append({
                "scale": str(scale),
                "query_start": int(query_start),
                "query_stop": int(query_stop),
                "reason": f"checkpoint arm {arm} is missing",
            })
            return None, None
        return values, metadata["arms"][str(arm)]

    def write_chunk(
        self,
        scale: str,
        query_start: int,
        query_stop: int,
        arrays: Mapping[str, np.ndarray],
        *,
        arm_timings: Mapping[str, Mapping[str, object]] | None = None,
        timing: Mapping[str, object] | None = None,
    ) -> dict:
        key = (str(scale), int(query_start), int(query_stop))
        if not arrays:
            raise ValueError(f"{key}: query checkpoint has no arm arrays")
        packed_arrays = {}
        arm_metadata = {}
        expected_rows = key[2] - key[1]
        for arm, values in arrays.items():
            name = str(arm)
            array = np.ascontiguousarray(values, dtype=np.float32)
            if (
                array.ndim != 2
                or array.shape[0] != expected_rows
                or not array.shape[1]
                or not np.isfinite(array).all()
            ):
                raise ValueError(f"{key}/{name}: invalid query checkpoint array")
            packed_arrays[name] = array
            arm_metadata[name] = {
                "dtype": "float32",
                "shape": list(map(int, array.shape)),
                "array_sha256": sha256_array(array),
                "timing": dict((arm_timings or {}).get(name, {})),
            }
        data_path = self._paths(*key)
        data_path.parent.mkdir(parents=True, exist_ok=True)
        staged_data = data_path.with_name(
            f".{data_path.stem}.{os.getpid()}.tmp.npz"
        )
        metadata = {
            "schema": self.SCHEMA,
            "scale": key[0],
            "query_start": key[1],
            "query_stop": key[2],
            "input_sha256": self.input_sha256,
            "program_sha256": self.program_sha256,
            "arms": arm_metadata,
            "timing": dict(timing or {}),
        }
        metadata["chunk_sha256"] = _canonical_sha256({
            "schema": metadata["schema"],
            "scale": metadata["scale"],
            "input_sha256": metadata["input_sha256"],
            "program_sha256": metadata["program_sha256"],
            "query_start": metadata["query_start"],
            "query_stop": metadata["query_stop"],
            "arms": {
                arm: entry["array_sha256"]
                for arm, entry in sorted(arm_metadata.items())
            },
        })
        try:
            with staged_data.open("wb") as stream:
                encoded_metadata = json.dumps(
                    metadata, sort_keys=True, separators=(",", ":")
                ).encode("utf-8")
                np.savez(
                    stream,
                    __metadata__=np.frombuffer(
                        encoded_metadata, dtype=np.uint8
                    ),
                    **packed_arrays,
                )
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(staged_data, data_path)
        finally:
            staged_data.unlink(missing_ok=True)
        metadata["file"] = data_path.name
        self.rows[key] = metadata
        return metadata

    def manifest_rows(self) -> list[dict]:
        rows = []
        for key in sorted(self.rows):
            row = dict(self.rows[key])
            if not row.get("file_sha256"):
                data_path = self._paths(*key)
                row["file_sha256"] = _file_sha256(data_path)
            rows.append(row)
        return rows


def checkpoint_storage_upper_bound(n_views: int) -> int:
    """Disk reserve for raw B0 and all 48 visual-arm patch-grid checkpoints."""
    grid_count = 1 + len(preregistered_reference_variants()) * (
        1 + len(T7_POOL_SENSITIVITY)
    )
    raw_bytes = (
        max(0, int(n_views))
        * 225
        * np.dtype(np.float32).itemsize
        * grid_count
    )
    return int(raw_bytes * 1.15) + (16 << 20)


def visual_query_chunk_memory_estimate(
    *,
    total_gpu_bytes: int,
    memory_fraction: float,
    n_views: int,
    n_references: int,
    query_batch: int,
    ref_batch: int,
    n_patches: int = 225,
    embedding_dim: int = 896,
    n_variants: int | None = None,
) -> dict:
    """Conservative GPU-quota bound for one aligned query checkpoint chunk."""
    query_batch = int(query_batch)
    if query_batch < 1 or int(total_gpu_bytes) < 1:
        raise ValueError("GPU capacity and S4 query_batch must be positive")
    fraction = float(memory_fraction)
    if not 0.0 < fraction <= 1.0:
        raise ValueError("memory_fraction must be in (0,1]")
    variants = (
        len(preregistered_reference_variants())
        if n_variants is None else int(n_variants)
    )
    quota_bytes = int(int(total_gpu_bytes) * fraction)
    reference_bank_bytes = (
        max(0, int(n_references))
        * int(n_patches)
        * int(embedding_dim)
        * np.dtype(np.float32).itemsize
    )
    distance_workspace_bytes = (
        query_batch
        * int(n_patches)
        * max(1, int(ref_batch))
        * np.dtype(np.float32).itemsize
        * 3
    )
    # Reserve room for the ViT/model and allocator fragmentation, then budget
    # two copies of all named-arm outputs per query view as a conservative
    # upper bound on transient scoring and persistence buffers.
    model_and_allocator_reserve = 2 << 30
    fixed_bytes = (
        model_and_allocator_reserve
        + reference_bank_bytes
        + distance_workspace_bytes
    )
    per_view_bytes = (
        max(1, variants)
        * int(n_patches)
        * np.dtype(np.float32).itemsize
        * 2
    )
    available_for_chunk = quota_bytes - fixed_bytes
    memory_maximum = (
        (available_for_chunk // per_view_bytes // query_batch) * query_batch
        if available_for_chunk >= 0 else 0
    )
    if memory_maximum < query_batch:
        raise RuntimeError(
            "S7 visual scoring cannot fit one S4 query_batch within the "
            f"{fraction:.2f} GPU quota (quota={quota_bytes}, fixed="
            f"{fixed_bytes}, one_batch={query_batch * per_view_bytes})"
        )
    sequence_maximum = max(
        query_batch,
        (
            (max(0, int(n_views)) + query_batch - 1) // query_batch
        ) * query_batch,
    )
    maximum = min(memory_maximum, sequence_maximum)
    return {
        "memory_fraction": fraction,
        "total_gpu_bytes": int(total_gpu_bytes),
        "quota_bytes": quota_bytes,
        "fixed_estimate_bytes": int(fixed_bytes),
        "reference_bank_estimate_bytes": int(reference_bank_bytes),
        "distance_workspace_estimate_bytes": int(distance_workspace_bytes),
        "output_estimate_bytes_per_query_view": int(per_view_bytes),
        "memory_limited_max_query_chunk_views": int(memory_maximum),
        "sequence_limited_max_query_chunk_views": int(sequence_maximum),
        "max_query_chunk_views": int(maximum),
        "query_batch": query_batch,
        "alignment_multiple": int(maximum // query_batch),
        "n_views": int(n_views),
    }


def _normalized_reference_bank(features: np.ndarray, refs: np.ndarray, device: str):
    if device == "cuda":
        import torch

        bank = torch.as_tensor(
            np.ascontiguousarray(features[refs]), dtype=torch.float32, device="cuda"
        )
        return bank / bank.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    if device == "cpu":
        return s7.normalize_features(features[refs])
    raise ValueError("device must be 'cpu' or 'cuda'")


def score_variant_grid_chunks(
    features: np.ndarray,
    starts: np.ndarray,
    ref_ids: np.ndarray,
    *,
    variant_specs: Mapping[str, Mapping[str, object]],
    raw_x30_window_scores: np.ndarray,
    store: VisualScoreChunkStore,
    scale: str,
    query_batch: int,
    ref_batch: int,
    device: str,
    query_chunk_views: int,
    pause_requested: Callable[[], str | bool | None] | None = None,
    chunk_callback: Callable[[dict], None] | None = None,
) -> None:
    """Compute and atomically persist missing/corrupt named-arm query chunks."""
    values = np.asarray(features, dtype=np.float32)
    starts = np.asarray(starts, dtype=np.int64)
    refs = np.asarray(ref_ids, dtype=np.int64)
    specs = {str(name): dict(spec) for name, spec in variant_specs.items()}
    chunk_views = int(query_chunk_views)
    if (
        values.ndim != 3
        or len(values) != len(starts)
        or int(query_batch) < 1
        or chunk_views < query_batch
        or chunk_views % query_batch
    ):
        raise ValueError(
            "query checkpoint chunks must be a positive integer multiple "
            "of query_batch"
        )
    ranges = [
        (start, min(len(values), start + chunk_views))
        for start in range(0, len(values), chunk_views)
    ]
    pending: list[tuple[int, int, list[str]]] = []
    for query_start, query_stop in ranges:
        saved, _metadata = store.read_chunk(scale, query_start, query_stop)
        if (
            saved is None
            or set(saved) != set(specs)
            or any(array.shape[1] != values.shape[1] for array in saved.values())
        ):
            pending.append((query_start, query_stop, list(specs)))
    if not pending:
        return

    reason = pause_requested() if pause_requested is not None else None
    if reason:
        raise ScoreCheckpointPause(str(reason))
    if device == "cuda":
        import torch

        torch.cuda.synchronize()
    reference_bank_started = time.perf_counter()
    reference_bank = _normalized_reference_bank(values, refs, device)
    if device == "cuda":
        torch.cuda.synchronize()
    reference_bank_seconds = time.perf_counter() - reference_bank_started
    if chunk_callback is not None:
        chunk_callback({
            "stage": "knn_reference_bank",
            "scale": str(scale),
            "seconds": float(reference_bank_seconds),
            "device": str(device),
        })
    raw_scores = np.asarray(raw_x30_window_scores, dtype=np.float64).reshape(-1)
    if len(raw_scores) != len(values):
        raise ValueError("raw-x30 window scores must match the view count")
    for pending_index, (query_start, query_stop, _missing) in enumerate(pending):
        reason = pause_requested() if pause_requested is not None else None
        if reason:
            raise ScoreCheckpointPause(str(reason))
        timing_events = []
        computed = s7.score_patch_grid_variant_specs(
            values,
            starts,
            refs,
            variant_specs=specs,
            raw_x30_window_scores=raw_scores,
            query_batch=query_batch,
            ref_batch=int(ref_batch),
            device=device,
            query_start=query_start,
            query_stop=query_stop,
            normalized_reference_bank=reference_bank,
            timing_callback=timing_events.append,
        )
        arm_timing = {name: {} for name in specs}
        for event in timing_events:
            per_variant = event.get("per_variant_gpu_seconds", {})
            for name in specs:
                arm_timing[name]["gpu_seconds"] = float(
                    arm_timing[name].get("gpu_seconds", 0.0)
                    + float(per_variant.get(name, 0.0))
                )
            event_row = {
                "stage": "knn",
                "scale": str(scale),
                "query_start": query_start,
                "query_stop": query_stop,
                "wall_seconds": float(event.get("wall_seconds", 0.0)),
                "shared_gpu_seconds": float(
                    event.get("shared_gpu_seconds", 0.0)
                ),
                "device": str(device),
                "gpu_timing_method": event.get("gpu_timing_method"),
                "per_variant_gpu_seconds": {
                    str(name): float(value)
                    for name, value in per_variant.items()
                },
            }
            if chunk_callback is not None:
                chunk_callback(event_row)
        packed = {}
        for arm in specs:
            grid = np.asarray(computed[arm], dtype=np.float32)
            if grid.shape != (query_stop - query_start, values.shape[1]):
                raise ValueError(f"{arm}: scorer returned invalid query chunk shape")
            packed[arm] = grid
        store.write_chunk(
            scale,
            query_start,
            query_stop,
            packed,
            arm_timings=arm_timing,
            timing={
                "knn_wall_seconds": float(sum(
                    float(event.get("wall_seconds", 0.0))
                    for event in timing_events
                )),
                "shared_gpu_seconds": float(sum(
                    float(event.get("shared_gpu_seconds", 0.0))
                    for event in timing_events
                )),
                "reference_bank_seconds": float(
                    reference_bank_seconds if pending_index == 0 else 0.0
                ),
            },
        )
        del computed
        if chunk_callback is not None:
            chunk_callback({
                "stage": "checkpoint_committed",
                "scale": str(scale),
                "query_start": query_start,
                "query_stop": query_stop,
                "n_arms_written": len(packed),
                "n_rejected_chunks": len(store.rejections),
            })
        reason = pause_requested() if pause_requested is not None else None
        if reason:
            raise ScoreCheckpointPause(str(reason))


def load_checkpointed_grids(
    store: VisualScoreChunkStore,
    *,
    scale: str,
    arms: list[str] | tuple[str, ...],
    n_views: int,
    query_chunk_views: int,
    n_patches: int,
) -> dict[str, np.ndarray]:
    grids = {
        str(arm): np.empty((int(n_views), int(n_patches)), dtype=np.float32)
        for arm in arms
    }
    for query_start in range(0, int(n_views), int(query_chunk_views)):
        query_stop = min(int(n_views), query_start + int(query_chunk_views))
        chunk, _metadata = store.read_chunk(scale, query_start, query_stop)
        if chunk is None or not set(grids).issubset(chunk):
            raise ValueError(
                f"missing or invalid visual checkpoint {scale}/"
                f"{query_start}:{query_stop}"
            )
        for arm, grid in grids.items():
            values = chunk[arm]
            if values.shape != (query_stop - query_start, int(n_patches)):
                raise ValueError(
                    f"invalid visual checkpoint shape {scale}/{arm}/"
                    f"{query_start}:{query_stop}"
                )
            grid[query_start:query_stop] = values
    return grids


def load_checkpointed_grid(
    store: VisualScoreChunkStore,
    *,
    scale: str,
    arm: str,
    n_views: int,
    query_chunk_views: int,
    n_patches: int,
) -> np.ndarray:
    return load_checkpointed_grids(
        store,
        scale=scale,
        arms=[arm],
        n_views=n_views,
        query_chunk_views=query_chunk_views,
        n_patches=n_patches,
    )[str(arm)]


def score_store_dir(score_dir: Path, series_id: str) -> Path:
    return Path(score_dir) / score_store_key(series_id)


def point_score_path(score_dir: Path, series_id: str, arm: str) -> Path:
    return score_store_dir(score_dir, series_id) / f"{arm}.npy"


def sha256_array(values: np.ndarray) -> str:
    source = np.asarray(values)
    digest = hashlib.sha256()
    if source.ndim == 0:
        digest.update(np.ascontiguousarray(source).view(np.uint8))
    else:
        for start in range(0, len(source), 64):
            digest.update(
                np.ascontiguousarray(source[start:start + 64]).view(np.uint8)
            )
    return digest.hexdigest()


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
    query_chunk_views: int | None = None,
    pause_requested: Callable[[], str | bool | None] | None = None,
    timing_callback: Callable[[dict], None] | None = None,
    query_chunk_memory_estimate: Mapping[str, object] | None = None,
) -> dict:
    """Score visual arms with atomic query-chunk checkpoints and exact stitching."""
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
    query_batch = int(query_batch)
    query_chunk_views = (
        query_batch if query_chunk_views is None else int(query_chunk_views)
    )
    if (
        query_batch < 1
        or query_chunk_views < query_batch
        or query_chunk_views % query_batch
    ):
        raise ValueError(
            "query_chunk_views must be an integer multiple of S4 query_batch"
        )
    starts_expected = np.arange(0, int(series_length) - 240 + 1, 60)
    if not np.array_equal(starts, starts_expected):
        raise ValueError("view starts differ from the S4 240/60 render contract")

    token_digest = token_sha256(values)
    refs = s7.reference_ids(len(starts))
    if device == "cuda":
        import torch

        fraction = float(
            (provenance or {}).get("memory_fraction", 0.25)
        )
        calculated_estimate = visual_query_chunk_memory_estimate(
            total_gpu_bytes=int(torch.cuda.get_device_properties(0).total_memory),
            memory_fraction=fraction,
            n_views=len(starts),
            n_references=len(refs),
            query_batch=query_batch,
            ref_batch=int(ref_batch),
            n_patches=int(values.shape[1]),
            embedding_dim=int(values.shape[2]),
        )
        if query_chunk_views > calculated_estimate["max_query_chunk_views"]:
            raise ValueError(
                f"{series_id}: query chunk {query_chunk_views} exceeds "
                "the estimated GPU memory limit "
                f"{calculated_estimate['max_query_chunk_views']}"
            )
        if query_chunk_memory_estimate is not None and (
            int(query_chunk_memory_estimate.get("query_batch", -1))
            != query_batch
            or int(query_chunk_memory_estimate.get(
                "max_query_chunk_views", -1
            )) != calculated_estimate["max_query_chunk_views"]
        ):
            raise ValueError(
                "supplied query-chunk memory estimate is stale or misaligned"
            )
        query_chunk_memory_estimate = calculated_estimate
    variants = preregistered_reference_variants()
    output_dir = score_store_dir(score_dir, series_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_root = output_dir / "visual_checkpoints"
    scores: dict[str, dict] = {}
    grid_hashes: dict[str, str] = {}
    visual_points: dict[str, np.ndarray] = {}
    stores: dict[str, VisualScoreChunkStore] = {}
    source_program_sha = source_tree_sha256(Path(__file__).resolve().parent)
    common_input = {
        "series_id": str(series_id),
        "token_sha256": token_digest,
        "image_sha256": str(image_sha256),
        "starts_sha256": sha256_array(starts),
        "reference_ids_sha256": sha256_array(refs),
        "series_length": int(series_length),
        "query_batch": query_batch,
        "reference_batch": int(ref_batch),
        "device": str(device),
        "query_chunk_views": query_chunk_views,
        "variant_specifications": variants,
        "t7_pool_sensitivity": list(T7_POOL_SENSITIVITY),
        "provenance": dict(provenance or {}),
    }
    phase_timings: dict[str, float] = {}
    reference_bank_timings: dict[str, float] = {}
    interpolation_timings: dict[str, float] = {}
    checkpoint_sources: dict[str, str] = {}
    scoring_started = time.perf_counter()

    def emit_timing(event: dict) -> None:
        if event.get("stage") == "knn_reference_bank":
            scale = str(event.get("scale", "unknown"))
            reference_bank_timings[scale] = float(
                reference_bank_timings.get(scale, 0.0)
                + float(event.get("seconds", 0.0))
            )
        if timing_callback is not None:
            timing_callback(dict(event))

    def check_pause(boundary: str) -> None:
        reason = pause_requested() if pause_requested is not None else None
        if reason:
            raise ScoreCheckpointPause(f"{series_id}: {boundary}: {reason}")

    def make_store(
        scale: str, features: np.ndarray, *, raw_digest: str | None = None
    ) -> VisualScoreChunkStore:
        input_sha = _canonical_sha256({
            **common_input,
            "scale": str(scale),
            "feature_sha256": sha256_array(features),
            "raw_x30_grid_sha256": raw_digest,
        })
        store = VisualScoreChunkStore(
            checkpoint_root,
            input_sha256=input_sha,
            program_sha256=source_program_sha,
            chunk_views=query_chunk_views,
        )
        stores[str(scale)] = store
        checkpoint_sources[str(scale)] = input_sha
        return store

    # R2's reference cleaning uses raw-token x30 window scores. Checkpoint the
    # helper grid too, so a stop never loses completed queries.
    raw_features = s7.normalize_features(values)
    raw_store = make_store("__raw_x30__", raw_features)
    score_variant_grid_chunks(
        raw_features,
        starts,
        refs,
        variant_specs={"__raw_x30__": {"scheme": "B0"}},
        raw_x30_window_scores=np.zeros(len(starts), dtype=np.float32),
        store=raw_store,
        scale="__raw_x30__",
        query_batch=int(query_batch),
        ref_batch=int(ref_batch),
        device=device,
        query_chunk_views=query_chunk_views,
        pause_requested=pause_requested,
        chunk_callback=emit_timing,
    )
    raw_window_scores = np.empty(len(starts), dtype=np.float32)
    raw_digest = hashlib.sha256()
    for query_start in range(0, len(starts), query_chunk_views):
        query_stop = min(len(starts), query_start + query_chunk_views)
        raw_chunks, _entry = raw_store.read_chunk(
            "__raw_x30__", query_start, query_stop
        )
        raw_chunk = (
            None if raw_chunks is None else raw_chunks.get("__raw_x30__")
        )
        if raw_chunk is None:
            raise ValueError(
                f"{series_id}: raw x30 checkpoint disappeared after scoring"
            )
        raw_window_scores[query_start:query_stop] = raw_chunk.mean(
            axis=1, dtype=np.float32
        )
        raw_digest.update(np.ascontiguousarray(raw_chunk).view(np.uint8))
    raw_grid_digest = raw_digest.hexdigest()
    del raw_features

    def score_scale(features: np.ndarray, label: str) -> dict[str, np.ndarray]:
        check_pause(f"before scoring {label}")
        store = make_store(label, features, raw_digest=raw_grid_digest)
        score_variant_grid_chunks(
            features,
            starts,
            refs,
            variant_specs=variants,
            raw_x30_window_scores=raw_window_scores,
            store=store,
            scale=label,
            query_batch=int(query_batch),
            ref_batch=int(ref_batch),
            device=device,
            query_chunk_views=query_chunk_views,
            pause_requested=pause_requested,
            chunk_callback=emit_timing,
        )
        points = {}
        grids = load_checkpointed_grids(
            store,
            scale=label,
            arms=list(variants),
            n_views=len(starts),
            query_chunk_views=query_chunk_views,
            n_patches=int(features.shape[1]),
        )
        for variant_name in variants:
            check_pause(f"before stitching {label}/{variant_name}")
            grid = grids.pop(variant_name)
            grid_digest = sha256_array(grid)
            grid_hashes[f"{variant_name}@{label}"] = grid_digest
            interpolation_started = time.perf_counter()
            point = s7.patch_grids_to_official_points(
                grid,
                starts,
                int(series_length),
                Path(harness_dir),
                device=device,
            )
            elapsed = time.perf_counter() - interpolation_started
            interpolation_key = f"{variant_name}@{label}"
            interpolation_timings[interpolation_key] = float(elapsed)
            emit_timing({
                "stage": "interpolation",
                "scale": label,
                "arm": variant_name,
                "seconds": float(elapsed),
            })
            point = np.ascontiguousarray(point, dtype=np.float32)
            if point.shape != (int(series_length),) or not np.isfinite(point).all():
                raise ValueError(
                    f"{series_id}/{variant_name}@{label}: invalid point scores"
                )
            points[variant_name] = point
            del grid
            check_pause(f"after stitching {label}/{variant_name}")
        return points

    # Base scale: save each preregistered R setting once, then reuse those
    # point vectors for the harmonic T7 combinations.
    pcw_started = time.perf_counter()
    base_features = _fit_official_scale(
        values,
        pool_k=None,
        harness_dir=Path(harness_dir),
        scratch_dir=Path(scratch_dir),
    )
    phase_timings["pcw_k1_seconds"] = time.perf_counter() - pcw_started
    emit_timing({
        "stage": "pcw",
        "scale": "pcw_k1",
        "seconds": phase_timings["pcw_k1_seconds"],
    })
    check_pause("after PCW k1")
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
        check_pause(f"before PCW pool k{pool_k}")
        pcw_started = time.perf_counter()
        pooled_features = _fit_official_scale(
            values,
            pool_k=pool_k,
            harness_dir=Path(harness_dir),
            scratch_dir=Path(scratch_dir),
        )
        scale_label = f"pcw_pool_k{pool_k}"
        phase_timings[f"{scale_label}_seconds"] = (
            time.perf_counter() - pcw_started
        )
        emit_timing({
            "stage": "pcw",
            "scale": scale_label,
            "seconds": phase_timings[f"{scale_label}_seconds"],
        })
        check_pause(f"after PCW pool k{pool_k}")
        pooled_points = score_scale(pooled_features, scale_label)
        fusion_started = time.perf_counter()
        for variant_name, pooled_point in pooled_points.items():
            arm = f"{variant_name}__T7_k{pool_k}"
            fused = s7.harmonic_mean_scores(base_points[variant_name], pooled_point)
            visual_points[arm] = fused
            scores[arm] = _write_point_score(
                point_score_path(score_dir, series_id, arm),
                fused,
                n_points=int(series_length),
            )
        fusion_seconds = time.perf_counter() - fusion_started
        phase_timings[f"harmonic_fusion_pool_k{pool_k}_seconds"] = fusion_seconds
        emit_timing({
            "stage": "harmonic_fusion",
            "scale": scale_label,
            "seconds": float(fusion_seconds),
        })
        if isinstance(pooled_features, np.memmap):
            pooled_features.flush()
            pooled_path = Path(pooled_features.filename)
            del pooled_features
            pooled_path.unlink(missing_ok=True)
        else:
            del pooled_features
        del pooled_points

    checkpoint_rows = [
        row
        for scale in sorted(stores)
        for row in stores[scale].manifest_rows()
    ]
    checkpoint_manifest = {
        "schema": "s7-visual-query-checkpoint-manifest-v2",
        "id": str(series_id),
        "program_sha256": source_program_sha,
        "input_sha256_by_scale": checkpoint_sources,
        "chunks": checkpoint_rows,
        "rejected_chunks_recomputed": [
            reason
            for scale in sorted(stores)
            for reason in stores[scale].rejections
        ],
    }
    checkpoint_manifest_path = output_dir / "visual_checkpoint_manifest.json"
    staged_manifest = output_dir / f".visual_checkpoint_manifest.{os.getpid()}.tmp"
    staged_manifest.write_text(
        json.dumps(checkpoint_manifest, sort_keys=True, indent=2) + "\n"
    )
    with staged_manifest.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(staged_manifest, checkpoint_manifest_path)
    checkpoint_manifest_sha = _file_sha256(checkpoint_manifest_path)

    per_arm_gpu_seconds: dict[str, float] = {}
    knn_wall_seconds_by_scale: dict[str, float] = {}
    reference_bank_timings = {}
    seen_chunk_timing: set[tuple[str, int, int]] = set()
    for scale, store in stores.items():
        scale_rows = store.manifest_rows()
        reference_bank_timings[scale] = sum(
            float(row.get("timing", {}).get("reference_bank_seconds", 0.0))
            for row in scale_rows
        )
        if scale == "__raw_x30__":
            raw_gpu = sum(
                float(
                    row.get("arms", {})
                    .get("__raw_x30__", {})
                    .get("timing", {})
                    .get("gpu_seconds", 0.0)
                )
                for row in scale_rows
            )
            phase_timings["raw_x30_helper_gpu_seconds"] = raw_gpu
            continue
        for row in scale_rows:
            for arm, arm_row in row.get("arms", {}).items():
                output_arm = (
                    arm if scale == "pcw_k1"
                    else f"{arm}__T7_k{scale.rsplit('k', 1)[-1]}"
                )
                timing = arm_row.get("timing", {})
                per_arm_gpu_seconds[output_arm] = float(
                    per_arm_gpu_seconds.get(output_arm, 0.0)
                    + float(timing.get("gpu_seconds", 0.0))
                )
            chunk_key = (
                str(scale),
                int(row["query_start"]),
                int(row["query_stop"]),
            )
            if chunk_key not in seen_chunk_timing:
                seen_chunk_timing.add(chunk_key)
                knn_wall_seconds_by_scale[scale] = float(
                    knn_wall_seconds_by_scale.get(scale, 0.0)
                    + float(row.get("timing", {}).get(
                        "knn_wall_seconds", 0.0
                    ))
                )
    phase_timings["knn_wall_seconds_by_scale"] = knn_wall_seconds_by_scale
    phase_timings["knn_reference_bank_seconds_by_scale"] = (
        reference_bank_timings
    )
    phase_timings["interpolation_seconds_by_arm_and_scale"] = (
        interpolation_timings
    )
    phase_timings["visual_scoring_wall_seconds_this_attempt"] = (
        time.perf_counter() - scoring_started
    )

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
        "visual_checkpointing": {
            "schema": VisualScoreChunkStore.SCHEMA,
            "query_chunk_views": int(query_chunk_views),
            "query_batch": query_batch,
            "query_chunk_alignment_multiple": int(
                query_chunk_views // query_batch
            ),
            "query_chunk_aligned": (
                query_chunk_views % query_batch == 0
            ),
            "memory_estimate": dict(query_chunk_memory_estimate or {}),
            "program_sha256": source_program_sha,
            "input_sha256_by_scale": checkpoint_sources,
            "manifest_file": checkpoint_manifest_path.name,
            "manifest_sha256": checkpoint_manifest_sha,
            "n_chunk_records": len(checkpoint_rows),
            "n_arm_chunk_records": sum(
                len(row.get("arms", {})) for row in checkpoint_rows
            ),
            "n_rejected_chunks_recomputed": len(
                checkpoint_manifest["rejected_chunks_recomputed"]
            ),
            "chunk_files_removed_after_complete": True,
        },
        "point_scores": scores,
        "n_point_score_arms": len(scores),
        "variant_specifications": variants,
        "t7_pool_sensitivity": list(T7_POOL_SENSITIVITY),
        "expert_fusion_weights": [],
        "point_score_dtype": "float32",
        "official_metrics_computed": False,
        "expert_scores_present": False,
        "expert_gate_info": {},
        "timing_seconds": phase_timings,
        "per_visual_arm_gpu_seconds": per_arm_gpu_seconds,
        "gpu_timing_method": (
            "synchronized_cuda_wall_shared_knn_cost_evenly_attributed"
            if device == "cuda" else "cpu_wall_proxy_not_gpu_time"
        ),
        "provenance": dict(provenance or {}),
    }
    meta_path = output_dir / "meta.json"
    staged_meta = output_dir / f"meta.{os.getpid()}.tmp"
    staged_meta.write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")
    os.replace(staged_meta, meta_path)
    shutil.rmtree(checkpoint_root, ignore_errors=True)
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
