#!/usr/bin/env python3
"""Encode each S7 series once and persist only preregistered point scores."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import signal
import shutil
import sys
import tempfile
import threading
import time
import traceback

import numpy as np
import pandas as pd

import encode_s7_tokens as common
import s7_p1 as s7
from s7_streaming_scores import (
    T7_POOL_SENSITIVITY,
    VISUAL_POINT_SCORE_COUNT,
    load_score_store,
    append_expert_point_scores,
    checkpoint_storage_upper_bound,
    point_score_storage_upper_bound,
    preregistered_reference_variants,
    score_preregistered_points,
    score_store_dir,
    ScoreCheckpointPause,
    sha256_array,
    visual_query_chunk_memory_estimate,
    stream_working_set_upper_bound,
    source_tree_sha256,
    tmpfs_work_dir,
    tmpfs_working_set_upper_bound,
)


CPU_THREAD_LIMIT = 8
STOP_REQUESTED = threading.Event()
STOP_REASON = {"value": None}
CPU_THREAD_ENV_VARS = (
    "NUMBA_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def _score_store_matches(
    score_dir: Path,
    series_id: str,
    *,
    image_sha256: str,
    provenance: dict,
) -> tuple[bool, dict | None]:
    try:
        meta, _b0 = load_score_store(
            score_dir,
            series_id,
            expected_image_sha256=image_sha256,
            verify_all_scores=True,
            require_expert_scores=True,
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False, None
    expert_provenance = meta.get("expert_provenance")
    return (
        meta.get("provenance") == provenance
        and isinstance(expert_provenance, dict)
        and expert_provenance.get("host") == common.assert_kuo_host()
    ), meta


def _visual_layer_complete(
    score_dir: Path,
    series_id: str,
    *,
    image_sha256: str,
    provenance: dict,
) -> tuple[bool, dict | None]:
    """Verify visual scores/provenance while ignoring all H-layer state."""
    directory = score_store_dir(score_dir, series_id)
    try:
        meta = json.loads((directory / "meta.json").read_text())
        if (
            meta.get("schema") != "s7-streamed-point-scores-v1"
            or meta.get("status") != "complete"
            or meta.get("id") != str(series_id)
            or meta.get("official_metrics_computed") is not False
            or meta.get("point_score_dtype") != "float32"
            or meta.get("image_sha256") != image_sha256
            or meta.get("provenance") != provenance
        ):
            return False, meta
        if any(
            key in meta
            for key in ("metrics", "metric_status", "VUS-PR", "AUC-PR")
        ):
            return False, meta
        score_manifest = meta.get("point_scores")
        visual_names = set(preregistered_reference_variants())
        visual_names.update(
            f"{name}__T7_k{k}"
            for name in preregistered_reference_variants()
            for k in T7_POOL_SENSITIVITY
        )
        arm_timings = meta.get("per_visual_arm_gpu_seconds")
        checkpointing = meta.get("visual_checkpointing")
        timing_seconds = meta.get("timing_seconds")
        if (
            len(visual_names) != VISUAL_POINT_SCORE_COUNT
            or not isinstance(score_manifest, dict)
            or not visual_names.issubset(score_manifest)
            or not isinstance(arm_timings, dict)
            or set(arm_timings) != visual_names
            or any(
                not np.isfinite(float(arm_timings[name]))
                or float(arm_timings[name]) < 0.0
                for name in visual_names
            )
            or not isinstance(timing_seconds, dict)
            or not isinstance(checkpointing, dict)
            or checkpointing.get("schema") != "s7-visual-query-chunk-v2"
            or not checkpointing.get("manifest_file")
            or int(checkpointing.get("query_batch", 0)) < 1
            or int(checkpointing.get("query_chunk_views", 0))
            < int(checkpointing.get("query_batch", 0))
            or int(checkpointing.get("query_chunk_views", 0))
            % int(checkpointing.get("query_batch", 1))
            or checkpointing.get("query_chunk_aligned") is not True
            or int(checkpointing.get(
                "query_chunk_alignment_multiple", 0
            ))
            != int(checkpointing.get("query_chunk_views", 0))
            // int(checkpointing.get("query_batch", 1))
        ):
            return False, meta
        checkpoint_manifest_path = (
            directory / str(checkpointing["manifest_file"])
        )
        if (
            not checkpoint_manifest_path.is_file()
            or common.file_sha256(checkpoint_manifest_path)
            != checkpointing.get("manifest_sha256")
        ):
            return False, meta
        series_length = int(meta["series_length"])
        for arm in visual_names:
            entry = score_manifest[arm]
            if not isinstance(entry, dict):
                return False, meta
            score_path = directory / str(entry.get("file", ""))
            if not score_path.is_file():
                return False, meta
            score = np.load(score_path, mmap_mode="r", allow_pickle=False)
            valid = (
                score.dtype == np.float32
                and score.shape == (series_length,)
                and sha256_array(score) == entry.get("point_score_sha256")
            )
            del score
            if not valid:
                return False, meta
    except (
        OSError, ValueError, KeyError, TypeError, AttributeError, EOFError,
        OverflowError, json.JSONDecodeError,
    ):
        return False, None
    return True, meta


def _encode_visual_if_incomplete(
    score_dir: Path,
    series_id: str,
    *,
    image_sha256: str,
    provenance: dict,
    encode_callback,
) -> tuple[bool, dict | None, object | None]:
    """Run the GPU-loop callback only when the visual layer is incomplete."""
    complete, meta = _visual_layer_complete(
        score_dir,
        series_id,
        image_sha256=image_sha256,
        provenance=provenance,
    )
    if complete:
        return True, meta, None
    return False, meta, encode_callback()


def _acquire_shard_lock(
    score_dir: Path, *, shard_key: str, run_id: str
):
    """Take a process-released flock so one worker owns a shard at a time."""
    lock_root = Path(score_dir) / ".s7_shard_locks"
    lock_root.mkdir(parents=True, exist_ok=True)
    lock_path = lock_root / f"{shard_key}.lock"
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.seek(0)
        owner_text = handle.read().strip() or "owner metadata unavailable"
        handle.close()
        raise RuntimeError(
            f"S7 work shard {shard_key} is already locked "
            f"({owner_text}); left lock file untouched: {lock_path}"
        ) from exc
    handle.seek(0)
    handle.truncate()
    handle.write(json.dumps({
        "pid": os.getpid(),
        "host": common.socket.gethostname(),
        "run_id": run_id,
        "shard": shard_key,
    }, sort_keys=True) + "\n")
    handle.flush()
    os.fsync(handle.fileno())
    return handle


def _release_shard_lock(handle) -> None:
    if handle is None:
        return
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _apply_cpu_thread_limits() -> dict:
    """Cap Numba and native CPU pools before H1/H2 executes."""
    configured = {}
    for name in CPU_THREAD_ENV_VARS:
        try:
            requested = int(os.environ.get(name, CPU_THREAD_LIMIT))
        except (TypeError, ValueError):
            requested = CPU_THREAD_LIMIT
        if requested <= 0:
            requested = CPU_THREAD_LIMIT
        configured[name] = min(requested, CPU_THREAD_LIMIT)
        os.environ[name] = str(configured[name])
    try:
        from threadpoolctl import threadpool_limits
    except ImportError as exc:
        raise RuntimeError(
            "H continuation requires threadpoolctl to cap loaded CPU pools"
        ) from exc
    # Keep the controller alive for this one-shot continuation process.
    _apply_cpu_thread_limits.controller = threadpool_limits(
        limits=CPU_THREAD_LIMIT
    )
    try:
        import numba
    except ImportError as exc:
        raise RuntimeError(
            "H continuation requires numba to verify the CPU thread cap"
        ) from exc
    numba_threads = int(numba.get_num_threads())
    if numba_threads > CPU_THREAD_LIMIT:
        numba.set_num_threads(CPU_THREAD_LIMIT)
        numba_threads = int(numba.get_num_threads())
    if not 1 <= numba_threads <= CPU_THREAD_LIMIT:
        raise RuntimeError(
            f"Numba thread count {numba_threads} is outside the authorized cap"
        )
    return {
        "limit": CPU_THREAD_LIMIT,
        "environment": configured,
        "numba_threads": numba_threads,
        "threadpoolctl": True,
    }


def _require_expert_memory(series_id: str) -> int:
    available_gib = common.free_available_gib()
    if available_gib < common.MIN_AVAILABLE_GIB:
        raise RuntimeError(
            f"{series_id}: H continuation RAM gate failed "
            f"(free -g available={available_gib} GiB, "
            f"required={common.MIN_AVAILABLE_GIB} GiB)"
        )
    return available_gib


def _append_expert_scores(
    x: np.ndarray,
    *,
    series_id: str,
    args,
    period_acf_fn,
    expert_provenance: dict | None = None,
    hydra_status: dict | None = None,
) -> dict:
    """Finish the point-score-only H layer in a CPU-only continuation."""
    h1_points, h1_info = s7.h1_matrix_profile_score(x, period_acf_fn)
    if hydra_status is not None and not hydra_status["available"]:
        h2_points = None
        h2_info = {
            "status": "unavailable",
            "reason": hydra_status["reason"],
        }
    else:
        h2_points, h2_info = s7.official_hydra_score(x, args.hydra_repo)
    return append_expert_point_scores(
        args.score_dir,
        series_id,
        expert_points={"H1": h1_points, "H2": h2_points},
        expert_gate_info={"H1": h1_info, "H2": h2_info},
        expert_provenance=expert_provenance,
    )


def _probe_hydra(hydra_repo: Path) -> dict:
    """Determine H2 availability once per CPU continuation, not per series."""
    root = Path(hydra_repo).resolve()
    source_root = root / "HYDRA" if (
        root / "HYDRA" / "HYDRA_loader.py"
    ).is_file() else root
    if not (source_root / "HYDRA_loader.py").is_file():
        return {
            "available": False,
            "reason": f"HYDRA_loader.py is not under {root}",
        }
    parent = str(source_root.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    try:
        importlib.import_module("HYDRA.HYDRA_loader")
    except (ImportError, FileNotFoundError) as exc:
        return {"available": False, "reason": repr(exc)}
    return {"available": True, "reason": None}


def _run_expert_continuation(args) -> dict:
    """Append H1/H2 point scores without acquiring or initializing a GPU slot."""
    host = common.assert_kuo_host()
    cpu_thread_limits = _apply_cpu_thread_limits()
    sys.path.insert(0, str(args.harness_dir))
    import s4_vit4ts as s4_runtime

    records, excluded_ids = s7.build_cohort_metadata(
        args.manifest, args.groups, args.lineage
    )
    if len(records) != 589 or len(excluded_ids) != 11:
        raise ValueError("S7-A3 requires 589 eligible and 11 excluded IDs")
    manifest_rows = pd.read_csv(
        args.manifest, dtype={"id": str}
    ).set_index("id")
    selected = []
    for record in records:
        source = manifest_rows.loc[record["id"]]
        selected.append({
            **record,
            "source_file": Path(str(source["source_file"])).name,
            "series_length": int(source["T"]),
            "manifest_sha256": str(source["sha256"]),
        })
    lengths_by_id = {
        str(row["id"]): int(row["series_length"]) for row in selected
    }
    pilot_ids = set(common.deterministic_pilot_ids(selected, lengths_by_id))
    if not args.pilot_only and args.shard is None:
        raise ValueError("--experts-only full mode requires --shard")
    assigned = common.records_for_slot(
        selected,
        None,
        shard=args.shard,
        pilot_ids=pilot_ids if args.pilot_only else None,
    )
    shard_key = "pilot" if args.pilot_only else f"shard-{args.shard}"

    weights_path = args.weights.expanduser().resolve(strict=True)
    weight_sha = common.file_sha256(weights_path)
    package_versions = common.package_versions()
    code_dependencies = {
        "s4_nuisance.py": common.file_sha256(
            args.harness_dir / "s4_nuisance.py"
        )
    }
    s4_preflight = common.validate_s4_artifact_cohort(
        selected,
        args.s4_vit_dir,
        artifact_manifest_path=args.s4_artifact_manifest,
        expected_commit=args.expected_commit,
        expected_weight_sha256=weight_sha,
        expected_package_versions=package_versions,
        expected_code_dependencies=code_dependencies,
        verify_artifact_ids={str(row["id"]) for row in assigned},
    )
    s4_manifest_rows = common.load_s4_artifact_manifest(
        args.s4_artifact_manifest
    )["rows_by_id"]
    current_s4_code_sha = common.file_sha256(
        args.harness_dir / "s4_vit4ts.py"
    )
    module_hashes = {
        "encode_s7_stream_sha256": common.file_sha256(Path(__file__)),
        "s7_p1_sha256": common.file_sha256(
            Path(__file__).with_name("s7_p1.py")
        ),
        "s7_encode_helpers_sha256": common.file_sha256(
            Path(__file__).with_name("encode_s7_tokens.py")
        ),
        "s7_streaming_scores_sha256": common.file_sha256(
            Path(__file__).with_name("s7_streaming_scores.py")
        ),
        "lab_period_source_sha256": common.file_sha256(args.lab_path),
        "hydra_source_sha256": source_tree_sha256(args.hydra_repo),
    }
    shared_inputs = {
        **module_hashes,
        "manifest_sha256": common.file_sha256(args.manifest),
        "groups_sha256": common.file_sha256(args.groups),
        "lineage_sha256": common.file_sha256(args.lineage),
        "s4_artifact_manifest_sha256":
            s4_preflight["artifact_manifest_sha256"],
    }
    provenance_by_id = {}
    for row in selected:
        sid = str(row["id"])
        artifact = s4_preflight["provenance_by_id"][sid]
        row["_s4_artifact_provenance"] = {
            **artifact,
            "manifest_row": s4_manifest_rows[sid],
            "image_sha256": s4_preflight["image_sha256_by_id"][sid],
            "scoring_blocks": s4_preflight["scoring_blocks_by_id"][sid],
        }
        provenance_by_id[sid] = {
            **shared_inputs,
            "s4_artifact_sha256": artifact["artifact_sha256"],
            "s4_arm_profile": artifact["arm_profile"],
            "s4_bench_code_sha256": artifact["code_sha256"],
            "s4_bench_code_dependencies_sha256":
                artifact["code_dependencies_sha256"],
            "s4_vit4ts_sha256": current_s4_code_sha,
            "raw_series_sha256": row["manifest_sha256"],
            "upstream_commit": args.expected_commit,
            "weights_sha256": weight_sha,
            "package_versions": package_versions,
            "s4_scoring_blocks": artifact["scoring_blocks"],
            "memory_fraction": common.MEMORY_FRACTION,
        }

    hydra_status = _probe_hydra(args.hydra_repo)
    expert_provenance_base = {
        **shared_inputs,
        "host": host,
        "hydra_available": bool(hydra_status["available"]),
    }
    # Refuse to mix H-layer results from different CPU hosts or source trees.
    for row in selected:
        meta_path = score_store_dir(args.score_dir, str(row["id"])) / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            existing = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if existing.get("expert_scores_present") is True:
            saved_expert_provenance = existing.get("expert_provenance")
            expected = {
                **expert_provenance_base,
                "raw_series_sha256": row["manifest_sha256"],
            }
            if saved_expert_provenance != expected:
                raise RuntimeError(
                    f"{row['id']}: existing H scores came from a different "
                    "CPU host or source fingerprint"
                )

    started = time.monotonic()
    run_id = (
        f"{common.datetime.now(common.timezone.utc).strftime('%Y%m%dT%H%M%S')}"
        f"-hcpu-{args.shard if args.shard is not None else 'pilot'}-{os.getpid()}"
    )
    completed = 0
    skipped = 0
    shard_lock = _acquire_shard_lock(
        args.score_dir, shard_key=shard_key, run_id=run_id
    )
    work_root = None
    try:
        work_root = Path(tempfile.mkdtemp(
            prefix=f"s7lab-{os.getpid()}-", dir="/dev/shm"
        ))
        from run_s7_phase1 import _load_period_acf

        period_acf_fn = _load_period_acf(args.lab_path, work_root)
        for row in assigned:
            sid = str(row["id"])
            image_sha = s4_preflight["image_sha256_by_id"][sid]
            meta, _b0 = load_score_store(
                args.score_dir,
                sid,
                expected_image_sha256=image_sha,
                verify_all_scores=True,
            )
            if meta.get("provenance") != provenance_by_id[sid]:
                raise RuntimeError(
                    f"{sid}: visual scores do not match current input provenance"
                )
            expert_provenance = {
                **expert_provenance_base,
                "raw_series_sha256": row["manifest_sha256"],
            }
            if meta.get("expert_scores_present") is True:
                if meta.get("expert_provenance") != expert_provenance:
                    raise RuntimeError(f"{sid}: H score provenance mismatch")
                skipped += 1
                continue
            available_gib = _require_expert_memory(sid)
            series_started = time.monotonic()
            common.append_jsonl(args.ledger, {
                "agent": "S7_P1_H_CPU",
                "record_type": "expert_continuation_series",
                "run_id": run_id,
                "id": sid,
                "shard": args.shard,
                "execution_host": host,
                "status": "started",
                "free_g_available_gib": available_gib,
                "cpu_thread_limits": cpu_thread_limits,
                "recorded_utc": common.utc_now(),
            })
            common.append_jsonl(args.central_ledger, {
                "agent": "S7_P1_H_CPU",
                "record_type": "expert_continuation_series",
                "run_id": run_id,
                "id": sid,
                "shard": args.shard,
                "execution_host": host,
                "status": "started",
                "free_g_available_gib": available_gib,
                "cpu_thread_limits": cpu_thread_limits,
                "recorded_utc": common.utc_now(),
            })
            record = s4_runtime.load_series(
                common.s4_vit4ts_record_path(args.data_dir, sid),
                include_all=False,
                metadata={
                    "source_dataset": str(row["dataset"]),
                    "source_file": str(row["source_file"]),
                },
            )
            raw_sha = str(record["sha256"].item())
            if (
                str(record["id"].item()) != sid
                or raw_sha != row["manifest_sha256"]
                or raw_sha != meta.get("raw_series_sha256")
                or int(meta.get("series_length", -1)) != len(record["x"])
            ):
                raise ValueError(f"{sid}: raw-series provenance changed before H scoring")
            h_meta = _append_expert_scores(
                np.asarray(record["x"], dtype=np.float64),
                series_id=sid,
                args=args,
                period_acf_fn=period_acf_fn,
                expert_provenance=expert_provenance,
                hydra_status=hydra_status,
            )
            series_seconds = time.monotonic() - series_started
            completed += 1
            row_out = {
                "agent": "S7_P1_H_CPU",
                "record_type": "expert_continuation",
                "run_id": run_id,
                "id": sid,
                "shard": args.shard,
                "host": common.socket.gethostname(),
                "execution_host": host,
                "status": "ok",
                "hydra_available": hydra_status["available"],
                "n_point_score_arms": h_meta["n_point_score_arms"],
                "free_g_available_gib": available_gib,
                "cpu_thread_limits": cpu_thread_limits,
                "series_wall_seconds": series_seconds,
                "completed_utc": common.utc_now(),
            }
            common.append_jsonl(args.ledger, row_out)
            common.append_jsonl(args.central_ledger, row_out)
    finally:
        if work_root is not None:
            shutil.rmtree(work_root, ignore_errors=True)
        _release_shard_lock(shard_lock)

    summary = {
        "agent": "S7_P1_H_CPU",
        "run_id": run_id,
        "status": "complete",
        "pilot_only": bool(args.pilot_only),
        "shard": args.shard,
        "n_assigned_ids": len(assigned),
        "n_completed_ids": completed,
        "n_already_complete_ids": skipped,
        "execution_host": host,
        "host": common.socket.gethostname(),
        "hydra_available": hydra_status["available"],
        "wall_seconds": time.monotonic() - started,
        "recorded_utc": common.utc_now(),
    }
    common.append_jsonl(args.ledger, {
        **summary, "record_type": "expert_continuation_summary"
    })
    common.append_jsonl(args.central_ledger, {
        **summary, "record_type": "expert_continuation_summary"
    })
    return summary


def validate_pilot_stream_summary(
    path: Path,
    *,
    pilot_ids: set[str],
    expected_input_sha256: dict,
    score_meta_by_id: dict[str, dict],
    tolerance: float = 1e-6,
) -> dict:
    try:
        summary = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read pilot parity summary: {path}") from exc
    expected_ids = set(map(str, pilot_ids))
    if (
        summary.get("status") != "pilot"
        or summary.get("pilot_only") is not True
        or summary.get("n_compared_ids") != len(expected_ids)
        or summary.get("n_pending_ids") != 0
        or summary.get("failed_ids") != []
        or set(map(str, summary.get("pilot_ids", []))) != expected_ids
        or summary.get("input_sha256") != expected_input_sha256
    ):
        raise RuntimeError(
            "full streaming encode requires the current passed five-ID "
            "B0 pilot parity summary"
        )
    rows = summary.get("per_series_B0_only")
    if not isinstance(rows, list) or len(rows) != len(expected_ids):
        raise RuntimeError("pilot summary has an incomplete B0 parity result set")
    by_id = {str(row.get("id")): row for row in rows}
    if len(by_id) != len(rows) or set(by_id) != expected_ids:
        raise RuntimeError("pilot summary IDs do not match the fixed pilot")
    expected_alignment = {}
    for sid, row in by_id.items():
        meta = score_meta_by_id.get(sid)
        checkpointing = (
            meta.get("visual_checkpointing", {})
            if isinstance(meta, dict) else {}
        )
        try:
            difference = float(row["absolute_difference"])
            official = float(row["official_S4_BENCH_PCW_x30_VUS-PR"])
            recomputed = float(row["recomputed_S7_B0_VUS-PR"])
            query_chunk_views = int(checkpointing["query_chunk_views"])
            query_batch = int(checkpointing["query_batch"])
            alignment_multiple = int(
                checkpointing["query_chunk_alignment_multiple"]
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"{sid}: malformed pilot B0 result") from exc
        undefined = bool(row.get("both_undefined"))
        valid_values = (
            undefined
            and not np.isfinite(official)
            and not np.isfinite(recomputed)
            and difference == 0.0
        ) or (
            not undefined
            and np.isfinite(official)
            and np.isfinite(recomputed)
            and np.isfinite(difference)
            and difference == abs(official - recomputed)
            and difference <= tolerance
        )
        expected_status = (
            "undefined_no_positive_events" if undefined else "ok"
        )
        if (
            meta is None
            or row.get("status") != "ok"
            or row.get("metric_status") != expected_status
            or row.get("token_sha256") != meta.get("token_sha256")
            or row.get("image_sha256") != meta.get("image_sha256")
            or checkpointing.get("schema") != "s7-visual-query-chunk-v2"
            or row.get("query_chunk_views") != query_chunk_views
            or row.get("s4_query_batch") != query_batch
            or row.get("query_chunk_alignment_multiple") != alignment_multiple
            or row.get("query_chunk_aligned") is not True
            or query_batch < 1
            or query_chunk_views < query_batch
            or query_chunk_views % query_batch != 0
            or alignment_multiple != query_chunk_views // query_batch
            or not valid_values
        ):
            raise RuntimeError(f"{sid}: pilot B0 parity result is stale or failed")
        expected_alignment[sid] = {
            "query_chunk_views": query_chunk_views,
            "s4_query_batch": query_batch,
            "alignment_multiple": alignment_multiple,
            "aligned": True,
        }
    if summary.get("query_chunk_alignment_by_id") != expected_alignment:
        raise RuntimeError("pilot parity query-chunk alignment summary is stale")
    return summary


def encode_stream_one(
    row: dict,
    args,
    *,
    torch,
    s4_vit4ts,
    model,
    preprocess,
    draw_image,
    upstream_commit: str,
    weight_sha: str,
    provenance: dict,
    budget_deadline: float,
    forward_batch_callback=None,
    pause_requested=None,
    timing_callback=None,
) -> dict:
    """Encode one sequence once, score all visual variants, and drop tokens."""
    sid = str(row["id"])
    series_key = hashlib.sha256(sid.encode("utf-8")).hexdigest()[:24]
    artifact_provenance = row["_s4_artifact_provenance"]
    (
        expected_image_sha, _artifact_path, s4_code_sha,
        s4_upstream_commit, s4_weight_sha, s4_meta,
    ) = common.expected_image_sha256(
        args.s4_vit_dir,
        sid,
        manifest_row=artifact_provenance["manifest_row"],
    )
    if s4_upstream_commit[:7] != args.expected_commit[:7]:
        raise RuntimeError(f"{sid}: S4 artifact upstream commit mismatch")
    if s4_weight_sha != weight_sha:
        raise RuntimeError(f"{sid}: S4 artifact checkpoint SHA-256 mismatch")
    if expected_image_sha != artifact_provenance["image_sha256"]:
        raise RuntimeError(f"{sid}: S4 manifest image hash changed after preflight")

    record = s4_vit4ts.load_series(
        common.s4_vit4ts_record_path(args.data_dir, sid),
        include_all=False,
        metadata={
            "source_dataset": str(row["dataset"]),
            "source_file": str(row["source_file"]),
        },
    )
    if str(record["id"].item()) != sid:
        raise ValueError(f"{sid}: S4 data record ID mismatch")
    raw_sha = str(record["sha256"].item())
    if raw_sha != str(row.get("manifest_sha256", "")):
        raise ValueError(f"{sid}: raw-series SHA-256 differs from manifest")
    x = np.asarray(record["x"], dtype=np.float64)
    n_views = max(0, (len(x) - 240) // 60 + 1)
    if n_views < 1:
        raise ValueError(f"{sid}: no S4 render windows")
    scratch_requirement = tmpfs_working_set_upper_bound(n_views)
    with tmpfs_work_dir(
        sid, required_bytes=scratch_requirement
    ) as workspace_name:
        workspace = Path(workspace_name)
        render_dir = workspace / "render"
        render_started = time.perf_counter()
        z, images = s4_vit4ts.render_views(
            x, preprocess, draw_image, 0.1, render_dir
        )
        starts = np.arange(0, len(z) - 240 + 1, 60, dtype=np.int64)
        if len(starts) != n_views or len(images) != n_views:
            raise ValueError(f"{sid}: S4 renderer produced misaligned views")
        image_sha = s4_vit4ts.array_sha256(images)
        if image_sha != expected_image_sha:
            raise RuntimeError(
                f"{sid}: rendered image SHA-256 mismatch against S4_BENCH "
                f"(expected={expected_image_sha}, observed={image_sha})"
            )
        render_wall_seconds = time.perf_counter() - render_started

        tokens = np.empty((n_views, 225, 896), dtype=np.float32)
        encode_gpu_seconds = 0.0
        encode_started = time.perf_counter()
        for view_start in range(0, n_views, args.batch_size):
            stop_reason = pause_requested() if pause_requested is not None else None
            if stop_reason:
                raise common.SlotDeadlineExceeded(
                    f"{sid}: stop requested before next encode batch: {stop_reason}"
                )
            if time.monotonic() + args.batch_reserve_seconds >= budget_deadline:
                raise common.SlotDeadlineExceeded(
                    f"{sid}: insufficient slot time to finish this sequence"
                )
            view_stop = min(view_start + args.batch_size, n_views)
            torch.cuda.synchronize()
            batch_started = time.perf_counter()
            forward_invoked = False
            callback_recorded = False
            try:
                pixels = np.ascontiguousarray(
                    images[view_start:view_stop], dtype=np.float32
                )
                batch = torch.from_numpy(pixels).to("cuda", dtype=torch.float32)
                forward_invoked = True
                with torch.no_grad():
                    _layer, _middle, patch, _extra, _lmask, _mmask = (
                        model.encode_image(batch, s4_vit4ts.PATCH)
                    )
                encoded = patch.squeeze(2).detach().float().cpu().numpy()
                torch.cuda.synchronize()
                batch_seconds = time.perf_counter() - batch_started
                encode_gpu_seconds += batch_seconds
                tokens[view_start:view_stop] = encoded
                if forward_batch_callback is not None:
                    callback_recorded = True
                    forward_batch_callback(
                        int(view_stop - view_start),
                        float(batch_seconds),
                        int(view_start),
                        int(view_stop),
                        "ok",
                    )
            except Exception:
                if forward_invoked and not callback_recorded:
                    try:
                        torch.cuda.synchronize()
                    except Exception:
                        pass
                    batch_seconds = time.perf_counter() - batch_started
                    encode_gpu_seconds += batch_seconds
                    if forward_batch_callback is not None:
                        forward_batch_callback(
                            int(view_stop - view_start),
                            float(batch_seconds),
                            int(view_start),
                            int(view_stop),
                            "failed",
                        )
                raise
            if tokens[view_start:view_stop].shape != (
                view_stop - view_start, 225, 896
            ):
                raise ValueError(f"{sid}: S4 encoder returned an invalid P token shape")
            del pixels, batch, _layer, _middle, patch, _extra, _lmask, _mmask, encoded
            stop_reason = pause_requested() if pause_requested is not None else None
            if stop_reason:
                raise common.SlotDeadlineExceeded(
                    f"{sid}: stop requested after completed encode batch: {stop_reason}"
                )
        encode_wall_seconds = time.perf_counter() - encode_started

        torch.cuda.synchronize()
        if isinstance(images, np.memmap):
            images.flush()
            Path(images.filename).unlink(missing_ok=True)
        del images, z
        shutil.rmtree(render_dir, ignore_errors=True)

        diagnostic_enabled = (
            str(row["dataset"]) == "UCR-Archive-2021"
            and int(row.get("series_length", 0)) <= 30_000
        )
        token_diagnostic = common.compare_saved_s4_token12(
            _artifact_path, tokens, enabled=diagnostic_enabled
        )
        if diagnostic_enabled:
            common.require_saved_s4_token12_equivalence(token_diagnostic)
        stop_reason = pause_requested() if pause_requested is not None else None
        if stop_reason or time.monotonic() + args.batch_reserve_seconds >= budget_deadline:
            raise common.SlotDeadlineExceeded(
                f"{sid}: stopping before preregistered scoring"
                + (f": {stop_reason}" if stop_reason else "")
            )

        try:
            score_meta = score_preregistered_points(
                tokens,
                starts,
                series_id=sid,
                series_length=len(x),
                image_sha256=image_sha,
                score_dir=args.score_dir,
                scratch_dir=workspace / "pcw",
                harness_dir=args.harness_dir,
                query_batch=int(
                    artifact_provenance["scoring_blocks"]["query_batch"]
                ),
                ref_batch=int(
                    artifact_provenance["scoring_blocks"]["reference_batch"]
                ),
                device="cuda",
                provenance=provenance,
                query_chunk_views=int(row["_s7_query_chunk_views"]),
                pause_requested=pause_requested,
                timing_callback=timing_callback,
                query_chunk_memory_estimate=row[
                    "_s7_query_chunk_memory_estimate"
                ],
            )
        except ScoreCheckpointPause as exc:
            raise common.SlotDeadlineExceeded(str(exc)) from exc
        score_meta.setdefault("timing_seconds", {}).update({
            "render_seconds": float(render_wall_seconds),
            "encode_wall_seconds": float(encode_wall_seconds),
            "encode_gpu_seconds": float(encode_gpu_seconds),
        })
        score_meta.update({
            "raw_series_sha256": raw_sha,
            "s4_artifact_manifest_sha256":
                artifact_provenance["artifact_manifest_sha256"],
            "s4_artifact_sha256": artifact_provenance["artifact_sha256"],
            "s4_arm_profile": artifact_provenance["arm_profile"],
            "s4_manifest_status": artifact_provenance["manifest_status"],
            "s4_source_id": artifact_provenance["source_id"],
            "s4_bench_code_sha256": s4_code_sha,
            "s4_bench_upstream_commit": s4_upstream_commit,
            "s4_bench_weights_sha256": s4_weight_sha,
            "s4_scoring_blocks": artifact_provenance["scoring_blocks"],
            "s4_package_versions": s4_meta["package_versions"],
            "saved_s4_token12_diagnostic": token_diagnostic,
            "encode_gpu_seconds": float(encode_gpu_seconds),
            "memory_fraction": common.MEMORY_FRACTION,
            "upstream_commit": upstream_commit,
            "weights_sha256": weight_sha,
            "host": common.socket.gethostname(),
            "slot": f"slot{args.slot}",
            "created_utc": common.utc_now(),
        })
        meta_path = score_store_dir(args.score_dir, sid) / "meta.json"
        staged_meta = meta_path.with_name(f"meta.{os.getpid()}.tmp")
        staged_meta.write_text(
            json.dumps(score_meta, sort_keys=True, indent=2) + "\n"
        )
        os.replace(staged_meta, meta_path)
        token_sha = score_meta["token_sha256"]
        del tokens

    return {
        "id": sid,
        "status": "ok",
        "n_views": int(n_views),
        "n_forward": int(n_views),
        "encode_gpu_seconds": float(encode_gpu_seconds),
        "timing_seconds": dict(score_meta.get("timing_seconds", {})),
        "per_visual_arm_gpu_seconds": dict(
            score_meta.get("per_visual_arm_gpu_seconds", {})
        ),
        "visual_checkpointing": dict(
            score_meta.get("visual_checkpointing", {})
        ),
        "token_sha256": token_sha,
        "image_sha256": image_sha,
        "n_point_score_arms": int(score_meta["n_point_score_arms"]),
        "s4_saved_token12_diagnostic": token_diagnostic,
        "score_manifest": str(score_store_dir(args.score_dir, sid) / "meta.json"),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="S7-A3 one-pass encoder with point-score-only persistence"
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--s4-vit-dir", type=Path, required=True)
    parser.add_argument("--s4-artifact-manifest", type=Path)
    parser.add_argument(
        "--score-dir", "--cache-dir", dest="score_dir", type=Path, required=True
    )
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--harness-dir", type=Path, required=True)
    parser.add_argument("--official-table", type=Path)
    parser.add_argument("--metrics-dir", type=Path)
    parser.add_argument("--pilot-parity-summary", type=Path)
    parser.add_argument("--lab-path", type=Path, required=True)
    parser.add_argument("--hydra-repo", type=Path, required=True)
    parser.add_argument("--upstream-src", type=Path, required=True)
    parser.add_argument("--expected-commit", default="0be0fc5")
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path.home()
        / ".claude-science-scratch/weights/"
        / "vit_b_16_plus_240-laion400m_e31-8fb26589.pt",
    )
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--central-ledger", type=Path, required=True)
    parser.add_argument("--slot", type=int, choices=range(6))
    parser.add_argument(
        "--shard",
        type=int,
        choices=range(6),
        help="full-cohort work shard; defaults to --slot for GPU encoding",
    )
    parser.add_argument("--batch-size", type=int, default=common.DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--max-runtime-seconds", type=int, default=common.DEFAULT_SLOT_SECONDS
    )
    parser.add_argument(
        "--pilot-only",
        action="store_true",
        help="stream only the fixed five-ID encode/parity pilot cohort",
    )
    parser.add_argument(
        "--experts-only",
        action="store_true",
        help="append H1/H2 scores on CPU without acquiring a GPU slot",
    )
    parser.add_argument(
        "--batch-reserve-seconds",
        type=int,
        default=common.DEFAULT_BATCH_RESERVE_SECONDS,
    )
    parser.add_argument(
        "--score-query-chunk-views",
        type=int,
        default=None,
        help=(
            "atomic visual-score checkpoint chunk size; must be an S4 "
            "query_batch multiple and fit the 0.25 GPU quota (default: one batch)"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.experts_only and args.slot is not None:
        raise ValueError("--experts-only must not be assigned a GPU slot")
    if not args.experts_only and args.slot is None:
        raise ValueError("GPU encoding requires --slot")
    if args.batch_size != common.DEFAULT_BATCH_SIZE:
        raise ValueError(
            f"--batch-size must match S4_BENCH ({common.DEFAULT_BATCH_SIZE})"
        )
    if not args.experts_only and not 60 <= args.max_runtime_seconds <= 3300:
        raise ValueError("--max-runtime-seconds must be in [60,3300]")
    if (
        args.score_query_chunk_views is not None
        and args.score_query_chunk_views < 1
    ):
        raise ValueError("--score-query-chunk-views must be positive")
    if not args.experts_only and not 30 <= args.batch_reserve_seconds <= 300:
        raise ValueError("--batch-reserve-seconds must be in [30,300]")
    common.assert_kuo_host()
    args.central_ledger = common.validate_central_ledger(args.central_ledger)
    if not args.pilot_only and not args.experts_only and any(
        value is None
        for value in (
            args.official_table, args.metrics_dir, args.pilot_parity_summary
        )
    ):
        raise ValueError(
            "full streaming encode requires B0 pilot parity and its input files"
        )
    for name in (
        "manifest", "groups", "lineage", "data_dir", "s4_vit_dir",
        "harness_dir", "upstream_src", "lab_path", "hydra_repo",
    ):
        value = getattr(args, name).expanduser().resolve(strict=True)
        if name == "lab_path" and not value.is_file():
            raise FileNotFoundError(f"lab source must be a file: {value}")
        if name == "hydra_repo" and not value.is_dir():
            raise NotADirectoryError(f"HYDRA source must be a directory: {value}")
        setattr(args, name, value)
    if args.s4_artifact_manifest is None:
        args.s4_artifact_manifest = common.default_s4_artifact_manifest_path(
            args.s4_vit_dir
        )
    args.s4_artifact_manifest = args.s4_artifact_manifest.expanduser().resolve(
        strict=True
    )
    for name in ("official_table", "metrics_dir"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve(strict=True))
    if args.pilot_parity_summary is not None:
        args.pilot_parity_summary = args.pilot_parity_summary.expanduser()
    for name in ("score_dir", "scratch_dir", "ledger", "central_ledger"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.score_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    args.weights = args.weights.expanduser().resolve(strict=True)
    if args.experts_only:
        summary = _run_expert_continuation(args)
        print(json.dumps(summary, sort_keys=True), flush=True)
        return 0

    run_started = time.monotonic()
    run_started_utc = common.utc_now()
    run_id = (
        f"{common.datetime.now(common.timezone.utc).strftime('%Y%m%dT%H%M%S')}"
        f"-slot{args.slot}-{os.getpid()}"
    )
    shard = args.slot if args.shard is None else args.shard
    lock_dir = common.acquire_shared_gpu_slot(
        args.central_ledger,
        args.slot,
        agent="S7_P1_STREAM",
        run_id=run_id,
        max_runtime_seconds=args.max_runtime_seconds,
        memory_fraction=common.MEMORY_FRACTION,
    )
    deadline = run_started + args.max_runtime_seconds
    STOP_REQUESTED.clear()
    STOP_REASON["value"] = None
    previous_signal_handlers = {}

    def request_stop(signum, _frame):
        names = {
            signal.SIGINT: "SIGINT",
            signal.SIGTERM: "SIGTERM",
        }
        STOP_REASON["value"] = names.get(signum, f"signal-{signum}")
        STOP_REQUESTED.set()

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_signal_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, request_stop)
    restore_deadline = common.arm_slot_deadline(
        deadline,
        on_expire=lambda: (
            STOP_REASON.__setitem__("value", "slot-deadline"),
            STOP_REQUESTED.set(),
        ),
    )
    done = []
    assigned = []
    shard_lock = None
    slot_forwards = 0
    slot_gpu_seconds = 0.0
    status = "paused"
    try:
        shard_key = "pilot" if args.pilot_only else f"shard-{shard}"
        shard_lock = _acquire_shard_lock(
            args.score_dir, shard_key=shard_key, run_id=run_id
        )
        sys.path.insert(0, str(args.harness_dir))
        import s4_vit4ts as s4_runtime

        gate = common.assert_runtime_gate(s4_vit4ts=s4_runtime)
        records, excluded_ids = s7.build_cohort_metadata(
            args.manifest, args.groups, args.lineage
        )
        if len(records) != 589 or len(excluded_ids) != 11:
            raise ValueError("S7-A3 requires 589 eligible and 11 excluded IDs")
        manifest_rows = pd.read_csv(
            args.manifest, dtype={"id": str}
        ).set_index("id")
        selected = []
        for record in records:
            source = manifest_rows.loc[record["id"]]
            selected.append({
                **record,
                "source_file": Path(str(source["source_file"])).name,
                "series_length": int(source["T"]),
                "manifest_sha256": str(source["sha256"]),
            })
        lengths_by_id = {
            str(row["id"]): int(row["series_length"]) for row in selected
        }
        pilot_ids = set(common.deterministic_pilot_ids(selected, lengths_by_id))
        work_selected = (
            [row for row in selected if str(row["id"]) in pilot_ids]
            if args.pilot_only else selected
        )
        assigned = common.records_for_slot(
            work_selected,
            args.slot,
            shard=shard,
            pilot_ids=pilot_ids if args.pilot_only else None,
        )
        verify_ids = {str(row["id"]) for row in assigned}
        weights_path = args.weights.expanduser().resolve(strict=True)
        weight_sha = common.file_sha256(weights_path)
        runtime_versions = common.package_versions()
        code_dependencies = {
            "s4_nuisance.py": common.file_sha256(
                args.harness_dir / "s4_nuisance.py"
            )
        }
        current_s4_code_sha = common.file_sha256(
            args.harness_dir / "s4_vit4ts.py"
        )
        s4_preflight = common.validate_s4_artifact_cohort(
            selected,
            args.s4_vit_dir,
            artifact_manifest_path=args.s4_artifact_manifest,
            expected_commit=args.expected_commit,
            expected_weight_sha256=weight_sha,
            expected_package_versions=runtime_versions,
            expected_code_dependencies=code_dependencies,
            verify_artifact_ids=verify_ids,
        )
        s4_manifest_rows = common.load_s4_artifact_manifest(
            args.s4_artifact_manifest
        )["rows_by_id"]
        for row in selected:
            sid = str(row["id"])
            artifact = s4_preflight["provenance_by_id"][sid]
            row["_s4_artifact_provenance"] = {
                **artifact,
                "manifest_row": s4_manifest_rows[sid],
                "image_sha256": s4_preflight["image_sha256_by_id"][sid],
                "scoring_blocks": s4_preflight["scoring_blocks_by_id"][sid],
            }
            row["_s7_runtime_s4_code_sha256"] = current_s4_code_sha

        module_hashes = {
            "encode_s7_stream_sha256": common.file_sha256(Path(__file__)),
            "s7_p1_sha256": common.file_sha256(
                Path(__file__).with_name("s7_p1.py")
            ),
            "s7_encode_helpers_sha256": common.file_sha256(
                Path(__file__).with_name("encode_s7_tokens.py")
            ),
            "s7_streaming_scores_sha256": common.file_sha256(
                Path(__file__).with_name("s7_streaming_scores.py")
            ),
            "lab_period_source_sha256": common.file_sha256(args.lab_path),
            "hydra_source_sha256": source_tree_sha256(args.hydra_repo),
        }
        provenance_by_id = {}
        for row in selected:
            sid = str(row["id"])
            artifact = row["_s4_artifact_provenance"]
            provenance_by_id[sid] = {
                **module_hashes,
                "manifest_sha256": common.file_sha256(args.manifest),
                "groups_sha256": common.file_sha256(args.groups),
                "lineage_sha256": common.file_sha256(args.lineage),
                "s4_artifact_manifest_sha256":
                    s4_preflight["artifact_manifest_sha256"],
                "s4_artifact_sha256": artifact["artifact_sha256"],
                "s4_arm_profile": artifact["arm_profile"],
                "s4_bench_code_sha256": artifact["code_sha256"],
                "s4_bench_code_dependencies_sha256":
                    artifact["code_dependencies_sha256"],
                "s4_vit4ts_sha256": current_s4_code_sha,
                "raw_series_sha256": row["manifest_sha256"],
                "upstream_commit": args.expected_commit,
                "weights_sha256": weight_sha,
                "package_versions": runtime_versions,
                "s4_scoring_blocks": artifact["scoring_blocks"],
                "memory_fraction": common.MEMORY_FRACTION,
            }

        if not args.pilot_only:
            parity_inputs = common.parity_input_sha256(
                manifest=args.manifest,
                s4_artifact_manifest=args.s4_artifact_manifest,
                groups=args.groups,
                lineage=args.lineage,
                official_table=args.official_table,
                harness_dir=args.harness_dir,
                metrics_dir=args.metrics_dir,
                lab_path=args.lab_path,
                hydra_repo=args.hydra_repo,
            )
            pilot_meta = {}
            for sid in sorted(pilot_ids):
                good, meta = _score_store_matches(
                    args.score_dir,
                    sid,
                    image_sha256=s4_preflight["image_sha256_by_id"][sid],
                    provenance=provenance_by_id[sid],
                )
                if not good:
                    raise RuntimeError(
                        f"{sid}: full streaming encode requires current pilot scores"
                    )
                pilot_meta[sid] = meta
            validate_pilot_stream_summary(
                args.pilot_parity_summary,
                pilot_ids=pilot_ids,
                expected_input_sha256=parity_inputs,
                score_meta_by_id=pilot_meta,
            )

        unencoded = [
            row for row in work_selected
            if not _visual_layer_complete(
                args.score_dir,
                str(row["id"]),
                image_sha256=s4_preflight["image_sha256_by_id"][str(row["id"])],
                provenance=provenance_by_id[str(row["id"])],
            )[0]
        ]
        assigned_unencoded = [
            row for row in assigned if str(row["id"]) in {
                str(item["id"]) for item in unencoded
            }
        ]
        required_score_bytes = sum(
            point_score_storage_upper_bound(int(row["series_length"]))
            for row in unencoded
        )
        maximum_checkpoint_bytes = max(
            (
                checkpoint_storage_upper_bound(
                    max(0, (int(row["series_length"]) - 240) // 60 + 1)
                )
                for row in assigned_unencoded
            ),
            default=0,
        )
        maximum_tmpfs_bytes = max(
            (
                tmpfs_working_set_upper_bound(
                    max(0, (int(row["series_length"]) - 240) // 60 + 1)
                )
                for row in assigned_unencoded
            ),
            default=0,
        )
        tmpfs_root = Path("/dev/shm")
        if not tmpfs_root.is_dir():
            raise RuntimeError("S7-A3 requires /dev/shm for ephemeral token work")
        try:
            initial_disk_gate = common.reserve_disk_space(
                central_ledger=args.central_ledger,
                lock_dir=lock_dir,
                run_id=run_id,
                cache_dir=args.score_dir,
                scratch_dir=tmpfs_root,
                required_cache_bytes=(
                    required_score_bytes + maximum_checkpoint_bytes
                ),
                scratch_reserve_bytes=maximum_tmpfs_bytes,
            )
        except RuntimeError as exc:
            raise RuntimeError(f"streamed score storage gate blocked: {exc}") from exc

        (
            torch, _runtime, _mu, model, preprocess, draw_image, upstream_commit,
            loaded_weight_sha, encoder_gate,
        ) = common.load_encoder(args)
        if loaded_weight_sha != weight_sha:
            raise RuntimeError("weights changed between preflight and model load")
        total_gpu_bytes = int(
            torch.cuda.get_device_properties(0).total_memory
        )
        for row in assigned:
            sid = str(row["id"])
            scoring_query_batch = int(
                row["_s4_artifact_provenance"]["scoring_blocks"]["query_batch"]
            )
            query_chunk_views = (
                scoring_query_batch
                if args.score_query_chunk_views is None
                else int(args.score_query_chunk_views)
            )
            if (
                query_chunk_views < scoring_query_batch
                or query_chunk_views % scoring_query_batch
            ):
                raise ValueError(
                    f"{sid}: score query chunk "
                    f"{query_chunk_views} must be an integer multiple of "
                    f"the S4 query_batch {scoring_query_batch}"
                )
            n_views = max(
                0, (int(row["series_length"]) - 240) // 60 + 1
            )
            memory_estimate = visual_query_chunk_memory_estimate(
                total_gpu_bytes=total_gpu_bytes,
                memory_fraction=common.MEMORY_FRACTION,
                n_views=n_views,
                n_references=len(s7.reference_ids(n_views)),
                query_batch=scoring_query_batch,
                ref_batch=int(
                    row["_s4_artifact_provenance"]["scoring_blocks"][
                        "reference_batch"
                    ]
                ),
            )
            if query_chunk_views > int(memory_estimate["max_query_chunk_views"]):
                raise ValueError(
                    f"{sid}: score query chunk {query_chunk_views} exceeds "
                    "the 0.25 GPU-quota memory estimate "
                    f"({memory_estimate['max_query_chunk_views']} views max)"
                )
            row["_s7_query_chunk_views"] = query_chunk_views
            row["_s7_query_chunk_memory_estimate"] = memory_estimate
            def encode_visual_series():
                nonlocal gate
                n_views = max(0, (int(row["series_length"]) - 240) // 60 + 1)
                required_ram = 20 * (1 << 30)
                required_ram += stream_working_set_upper_bound(n_views)
                available_ram = common.free_available_bytes()
                if (
                    common.free_available_gib() < common.MIN_AVAILABLE_GIB
                    or available_ram < required_ram
                ):
                    raise RuntimeError(
                        f"{sid}: in-memory streaming RAM gate failed "
                        f"(available={available_ram}, required={required_ram})"
                    )
                gate = common.assert_runtime_gate(
                    current_pid=os.getpid(), s4_vit4ts=s4_runtime
                )
                remaining_ids = [
                    candidate for candidate in work_selected
                    if not _visual_layer_complete(
                        args.score_dir,
                        str(candidate["id"]),
                        image_sha256=s4_preflight["image_sha256_by_id"][
                            str(candidate["id"])
                        ],
                        provenance=provenance_by_id[str(candidate["id"])],
                    )[0]
                ]
                remaining_score_bytes = sum(
                    point_score_storage_upper_bound(
                        int(candidate["series_length"])
                    )
                    for candidate in remaining_ids
                )
                series_tmpfs_bytes = tmpfs_working_set_upper_bound(n_views)
                disk_gate = common.reserve_disk_space(
                    central_ledger=args.central_ledger,
                    lock_dir=lock_dir,
                    run_id=run_id,
                    cache_dir=args.score_dir,
                    scratch_dir=tmpfs_root,
                    required_cache_bytes=(
                        remaining_score_bytes
                        + checkpoint_storage_upper_bound(n_views)
                    ),
                    scratch_reserve_bytes=series_tmpfs_bytes,
                )
                ledger_row = {
                    "agent": "S7_P1_STREAM",
                    "record_type": "per_series",
                    "run_id": run_id,
                    "id": sid,
                    "slot": args.slot,
                    "shard": shard,
                    "host": common.socket.gethostname(),
                    "status": "started",
                    "purpose":
                        "S7-A3 one encode; resumable visual query chunks; no token cache",
                    "runtime_gate": gate,
                    "disk_gate": disk_gate,
                    "ram_available_bytes": available_ram,
                    "ram_required_bytes": required_ram,
                    "n_forward": 0,
                    "gpu_seconds": 0.0,
                    "score_query_chunk_views": int(
                        row["_s7_query_chunk_views"]
                    ),
                    "s4_query_batch": int(
                        row["_s4_artifact_provenance"]["scoring_blocks"][
                            "query_batch"
                        ]
                    ),
                    "query_chunk_alignment_multiple": int(
                        row["_s7_query_chunk_views"]
                        // row["_s4_artifact_provenance"]["scoring_blocks"][
                            "query_batch"
                        ]
                    ),
                    "query_chunk_memory_estimate": row[
                        "_s7_query_chunk_memory_estimate"
                    ],
                    "code_sha256s": module_hashes,
                    "input_sha256": provenance_by_id[sid],
                    "s4_artifact_sha256":
                        row["_s4_artifact_provenance"]["artifact_sha256"],
                    "s4_arm_profile":
                        row["_s4_artifact_provenance"]["arm_profile"],
                    "recorded_utc": common.utc_now(),
                }
                common.append_jsonl(args.ledger, ledger_row)
                common.append_jsonl(args.central_ledger, ledger_row)
                attempt_views = 0
                attempt_gpu_seconds = 0.0
                attempt_timing_events = []
                series_timing_path = (
                    score_store_dir(args.score_dir, sid) / "visual_timing.jsonl"
                )

                def pause_requested():
                    if STOP_REQUESTED.is_set():
                        return STOP_REASON.get("value") or "stop requested"
                    if (
                        time.monotonic() + args.batch_reserve_seconds
                        >= deadline
                    ):
                        return "slot deadline reserve reached"
                    return None

                def record_timing(event):
                    timing_event = {
                        "agent": "S7_P1_STREAM",
                        "record_type": "visual_timing",
                        "run_id": run_id,
                        "id": sid,
                        "slot": args.slot,
                        "pid": os.getpid(),
                        "host": common.socket.gethostname(),
                        "code_sha256s": module_hashes,
                        "input_sha256": provenance_by_id[sid],
                        "score_query_chunk_views": int(
                            row["_s7_query_chunk_views"]
                        ),
                        **dict(event),
                        "recorded_utc": common.utc_now(),
                    }
                    attempt_timing_events.append(timing_event)
                    series_timing_path.parent.mkdir(
                        parents=True, exist_ok=True
                    )
                    with series_timing_path.open("a") as timing_stream:
                        timing_stream.write(
                            json.dumps(timing_event, sort_keys=True) + "\n"
                        )

                def record_forward(
                    n_forward, gpu_seconds, view_start, view_stop,
                    batch_status,
                ):
                    nonlocal attempt_views, attempt_gpu_seconds
                    attempt_views += int(n_forward)
                    attempt_gpu_seconds += float(gpu_seconds)
                    batch_row = {
                        "agent": "S7_P1_STREAM",
                        "record_type": "forward_batch",
                        "run_id": run_id,
                        "id": sid,
                        "slot": args.slot,
                        "pid": os.getpid(),
                        "host": common.socket.gethostname(),
                        "n_forward": int(n_forward),
                        "gpu_seconds": float(gpu_seconds),
                        "device": torch.cuda.get_device_name(0),
                        "code_sha256s": module_hashes,
                        "inputs_sha256": provenance_by_id[sid],
                        "view_start": int(view_start),
                        "view_stop": int(view_stop),
                        "status": batch_status,
                        "recorded_utc": common.utc_now(),
                    }
                    common.append_jsonl(args.ledger, batch_row)

                try:
                    result = encode_stream_one(
                        row,
                        args,
                        torch=torch,
                        s4_vit4ts=s4_runtime,
                        model=model,
                        preprocess=preprocess,
                        draw_image=draw_image,
                        upstream_commit=upstream_commit,
                        weight_sha=weight_sha,
                        provenance=provenance_by_id[sid],
                        budget_deadline=deadline,
                        forward_batch_callback=record_forward,
                        pause_requested=pause_requested,
                        timing_callback=record_timing,
                    )
                except common.SlotDeadlineExceeded as exc:
                    ledger_row.update({
                        "status": "paused_slot_deadline",
                        "n_forward": attempt_views,
                        "gpu_seconds": attempt_gpu_seconds,
                        "timing_event_count": len(attempt_timing_events),
                        "timing_events_recorded": True,
                        "error": repr(exc),
                        "completed_utc": common.utc_now(),
                    })
                    common.append_jsonl(args.ledger, ledger_row)
                    common.append_jsonl(args.central_ledger, ledger_row)
                    raise
                except Exception as exc:
                    ledger_row.update({
                        "status": "failed",
                        "n_forward": attempt_views,
                        "gpu_seconds": attempt_gpu_seconds,
                        "timing_event_count": len(attempt_timing_events),
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                        "completed_utc": common.utc_now(),
                    })
                    common.append_jsonl(args.ledger, ledger_row)
                    common.append_jsonl(args.central_ledger, ledger_row)
                    raise
                ledger_row.update({
                    "status": "ok",
                    "n_forward": result["n_forward"],
                    "n_forward_this_attempt": attempt_views,
                    "gpu_seconds": attempt_gpu_seconds,
                    "encode_gpu_seconds": result["encode_gpu_seconds"],
                    "timing_seconds": result.get("timing_seconds", {}),
                    "per_visual_arm_gpu_seconds":
                        result.get("per_visual_arm_gpu_seconds", {}),
                    "visual_checkpointing":
                        result.get("visual_checkpointing", {}),
                    "timing_event_count": len(attempt_timing_events),
                    "token_sha256": result["token_sha256"],
                    "image_sha256": result["image_sha256"],
                    "n_point_score_arms": result["n_point_score_arms"],
                    "score_manifest": result["score_manifest"],
                    "saved_s4_token12_diagnostic":
                        result["s4_saved_token12_diagnostic"],
                    "completed_utc": common.utc_now(),
                })
                common.append_jsonl(args.ledger, ledger_row)
                common.append_jsonl(args.central_ledger, ledger_row)
                return result, attempt_views, attempt_gpu_seconds

            already_done, _existing_meta, encoded = (
                _encode_visual_if_incomplete(
                    args.score_dir,
                    sid,
                    image_sha256=s4_preflight["image_sha256_by_id"][sid],
                    provenance=provenance_by_id[sid],
                    encode_callback=encode_visual_series,
                )
            )
            if already_done:
                continue
            result, attempt_views, attempt_gpu_seconds = encoded
            done.append(result)
            slot_forwards += attempt_views
            slot_gpu_seconds += attempt_gpu_seconds

        assigned_complete = all(
            _visual_layer_complete(
                args.score_dir,
                str(row["id"]),
                image_sha256=s4_preflight["image_sha256_by_id"][str(row["id"])],
                provenance=provenance_by_id[str(row["id"])],
            )[0]
            for row in assigned
        )
        status = (
            "pilot_complete"
            if args.pilot_only and len(assigned) == len(pilot_ids)
            and assigned_complete
            else "complete" if assigned_complete else "paused"
        )
    except common.SlotDeadlineExceeded as exc:
        status = "paused"
        common.append_jsonl(args.ledger, {
            "agent": "S7_P1_STREAM",
            "run_id": run_id,
            "slot": args.slot,
            "shard": shard,
            "status": "paused_slot_deadline",
            "error": repr(exc),
            "recorded_utc": common.utc_now(),
        })
        common.append_jsonl(args.central_ledger, {
            "agent": "S7_P1_STREAM",
            "run_id": run_id,
            "slot": args.slot,
            "shard": shard,
            "status": "paused_slot_deadline",
            "error": repr(exc),
            "recorded_utc": common.utc_now(),
        })
    except Exception:
        status = "failed"
        raise
    finally:
        summary = {
            "agent": "S7_P1_STREAM",
            "record_type": "slot_summary",
            "run_id": run_id,
            "slot": args.slot,
            "shard": shard,
            "pid": os.getpid(),
            "status": status,
            "started_utc": run_started_utc,
            "ended_utc": common.utc_now(),
            "slot_wall_seconds": time.monotonic() - run_started,
            "n_newly_encoded": len(done),
            "n_assigned_ids": len(assigned) if "assigned" in locals() else None,
            "pilot_only": bool(args.pilot_only),
            "pilot_ids": sorted(pilot_ids) if "pilot_ids" in locals() else None,
            "total_forward_views_this_slot": slot_forwards,
            "total_gpu_seconds_this_slot": slot_gpu_seconds,
            "s4_artifact_manifest_sha256": (
                s4_preflight.get("artifact_manifest_sha256")
                if "s4_preflight" in locals() else None
            ),
            "runtime_gate": locals().get("gate"),
            "encoder_gate": locals().get("encoder_gate"),
            "initial_disk_gate": locals().get("initial_disk_gate"),
            "recorded_utc": common.utc_now(),
        }
        try:
            common.append_jsonl(args.ledger, summary)
            common.append_jsonl(args.central_ledger, summary)
        finally:
            try:
                try:
                    common.update_slot_reservation(
                        lock_dir,
                        run_id=run_id,
                        scratch_reserve_bytes=0,
                        scratch_device=int(os.stat("/dev/shm").st_dev),
                    )
                except (OSError, RuntimeError, ValueError, KeyError):
                    pass
                common.release_shared_gpu_slot(lock_dir, run_id=run_id)
            finally:
                try:
                    restore_deadline()
                finally:
                    for signum, handler in previous_signal_handlers.items():
                        signal.signal(signum, handler)
                    _release_shard_lock(shard_lock)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0 if status in {"paused", "complete", "pilot_complete"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
