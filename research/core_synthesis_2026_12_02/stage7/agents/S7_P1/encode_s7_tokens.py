#!/usr/bin/env python3
"""Shared S7 host/provenance helpers; CLI delegates to S7-A3 streaming."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
import signal
import shutil
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from s7_p1 import build_cohort_metadata, stage7_token_path
from token_cache_format import CHUNK_FLOATS, CODEC


TOKEN_SOURCE = "S4_BENCH.s4_vit4ts.encode_image.layer12.P"
# Owner-authorized Stage 7 GPU budget. This caps allocations only; it does not
# alter model, scoring, or numerical settings.
MEMORY_FRACTION = 0.25
# Existing S4 artifacts and the shared S4 runtime gate were produced under the
# original S4 process budget. Keep validating that provenance independently.
S4_ARTIFACT_MEMORY_FRACTION = 0.08
MAX_GPU_PROCESSES = 6
MIN_AVAILABLE_GIB = 20
DEFAULT_SLOT_SECONDS = 3300
DEFAULT_BATCH_RESERVE_SECONDS = 75
DEFAULT_BATCH_SIZE = 32
DISK_SAFETY_MARGIN_BYTES = 1 << 30
ALLOWED_COMPUTE_HOSTS = {"kuo", "spark-3994"}
S4_ARTIFACT_MANIFEST_SHA256 = (
    "de903a2401803bdf563e8d38f574643cb755dff75157c301568f8d643111e62f"
)
S4_ARTIFACT_MANIFEST_SCHEMA = "stage4-dev-core-manifest-v1"
S4_ARTIFACT_PROFILES = {"dev_core", "all_plus_rarity"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def assert_kuo_host(hostname: str | None = None) -> str:
    observed = (hostname or socket.gethostname()).split(".", 1)[0].lower()
    if observed not in ALLOWED_COMPUTE_HOSTS:
        raise RuntimeError(
            "S7 encode/parity is authorized only on "
            f"{sorted(ALLOWED_COMPUTE_HOSTS)}, not {observed!r}"
        )
    return observed


class SlotDeadlineExceeded(TimeoutError):
    """Raised by the slot watchdog before the shared one-hour limit."""


def arm_slot_deadline(deadline: float, *, on_expire=None):
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)

    def expire(_signum, _frame):
        if on_expire is None:
            raise SlotDeadlineExceeded("shared GPU slot runtime budget expired")
        on_expire()

    signal.signal(signal.SIGALRM, expire)
    remaining = max(0.01, float(deadline) - time.monotonic())
    signal.setitimer(signal.ITIMER_REAL, remaining)

    def restore():
        signal.setitimer(signal.ITIMER_REAL, *previous_timer)
        signal.signal(signal.SIGALRM, previous_handler)

    return restore


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        row = dict(row)
        row.setdefault("utc", utc_now())
        stream.write(json.dumps(row, sort_keys=True, default=str) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def read_progress(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}


def valid_partial_progress(
    progress: dict, expected: dict, n_views: int
) -> bool:
    try:
        next_view = int(progress.get("next_view", -1))
        return bool(
            0 <= next_view <= int(n_views)
            and all(progress.get(key) == value for key, value in expected.items())
            and np.isfinite(float(progress.get("encode_gpu_seconds", np.nan)))
            and float(progress.get("encode_gpu_seconds", -1.0)) >= 0.0
        )
    except (TypeError, ValueError):
        return False


def free_available_gib() -> int:
    output = subprocess.check_output(["free", "-g"], text=True)
    for line in output.splitlines():
        fields = line.split()
        if fields and fields[0] == "Mem:" and len(fields) >= 7:
            return int(fields[6])
    raise RuntimeError("unable to parse `free -g` available memory")


def free_available_bytes() -> int:
    output = subprocess.check_output(["free", "-b"], text=True)
    for line in output.splitlines():
        fields = line.split()
        if fields and fields[0] == "Mem:" and len(fields) >= 7:
            return int(fields[6])
    raise RuntimeError("unable to parse `free -b` available memory")


def gpu_process_pids() -> set[int]:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    )
    return {
        int(line.strip())
        for line in output.splitlines()
        if line.strip().isdigit()
    }


def assert_runtime_gate(
    *,
    current_pid: int | None = None,
    s4_vit4ts=None,
) -> dict:
    available = free_available_gib()
    if available < MIN_AVAILABLE_GIB:
        raise RuntimeError(
            f"host available memory {available} GiB is below "
            f"{MIN_AVAILABLE_GIB} GiB"
        )
    pids = gpu_process_pids()
    if current_pid is not None:
        pids.discard(int(current_pid))
    if len(pids) >= MAX_GPU_PROCESSES:
        raise RuntimeError(
            f"GPU process gate: {len(pids)} other compute processes "
            f"already active; cap is {MAX_GPU_PROCESSES}"
        )
    policy = None
    if s4_vit4ts is not None:
        policy = s4_vit4ts.runtime_policy_snapshot(current_pid=current_pid)
        s4_vit4ts.validate_runtime_start(policy, available)
        if policy.get("vllm_present"):
            raise RuntimeError(
                "vLLM is present; S7 will not start or change its GPU policy"
            )
        if (
            int(policy.get("max_total_gpu_processes") or 0) != MAX_GPU_PROCESSES
            or float(policy.get("memory_fraction", -1.0))
            != S4_ARTIFACT_MEMORY_FRACTION
            or int(policy.get("min_available_gib", -1)) != MIN_AVAILABLE_GIB
        ):
            raise RuntimeError(
                f"S4_BENCH runtime policy does not match S7 authorization: {policy}"
            )
    return {
        "host_available_gib": available,
        "other_gpu_processes": len(pids),
        "max_gpu_processes": MAX_GPU_PROCESSES,
        "s7_memory_fraction": MEMORY_FRACTION,
        "s4_runtime_policy": policy,
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_central_ledger_path() -> Path:
    return Path.home() / "core2612" / "S4_LEDGER" / "stage4_ledger.jsonl"


def validate_central_ledger(path: Path) -> Path:
    """Require the existing shared ledger; never create a private lock root."""
    expected_path = canonical_central_ledger_path().resolve(strict=True)
    supplied_path = Path(path).expanduser().resolve(strict=True)
    if not expected_path.is_file():
        raise FileNotFoundError(
            f"canonical shared central ledger is not a regular file: {expected_path}"
        )
    if not supplied_path.is_file() or supplied_path != expected_path:
        raise ValueError(
            f"--central-ledger must be the existing canonical shared ledger "
            f"{expected_path}, not {supplied_path}"
        )
    return expected_path


def parity_input_sha256(
    *,
    manifest: Path,
    s4_artifact_manifest: Path,
    groups: Path,
    lineage: Path,
    official_table: Path,
    harness_dir: Path,
    metrics_dir: Path,
    lab_path: Path | None = None,
    hydra_repo: Path | None = None,
) -> dict[str, str]:
    """Shared provenance fingerprint used by parity and full-mode pilot gates."""
    s7_dir = Path(__file__).resolve().parent
    fingerprint = {
        "dev_manifest": file_sha256(manifest),
        "s4_artifact_manifest": file_sha256(s4_artifact_manifest),
        "groups_manifest": file_sha256(groups),
        "lineage_exclusion": file_sha256(lineage),
        "official_per_series": file_sha256(official_table),
        "s4_metrics": file_sha256(metrics_dir / "s4_metrics.py"),
        "s4_vit4ts": file_sha256(harness_dir / "s4_vit4ts.py"),
        "s4_nuisance": file_sha256(harness_dir / "s4_nuisance.py"),
        "s7_p1": file_sha256(s7_dir / "s7_p1.py"),
        "s7_encode_helpers": file_sha256(s7_dir / "encode_s7_tokens.py"),
        "s7_parity_checker": file_sha256(s7_dir / "check_s7_b0_parity.py"),
        "s7_stream_encoder": file_sha256(s7_dir / "encode_s7_stream.py"),
        "s7_streaming_scores": file_sha256(
            s7_dir / "s7_streaming_scores.py"
        ),
    }
    if lab_path is not None:
        fingerprint["lab_period_source"] = file_sha256(lab_path)
    if hydra_repo is not None:
        from s7_streaming_scores import source_tree_sha256

        fingerprint["hydra_source_tree"] = source_tree_sha256(hydra_repo)
    return fingerprint


def validate_pilot_parity_summary(
    summary_path: Path,
    *,
    pilot_ids: set[str],
    expected_input_sha256: dict[str, str],
    token_meta_by_id: dict[str, dict],
    tolerance: float = 1e-6,
) -> dict:
    """Fail closed unless the exact current five-ID pilot parity has passed."""
    summary_path = Path(summary_path).expanduser().resolve(strict=True)
    try:
        summary = json.loads(summary_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read pilot parity summary: {summary_path}") from exc
    expected_pilot_ids = {str(sid) for sid in pilot_ids}
    if (
        summary.get("status") != "pilot"
        or summary.get("pilot_only") is not True
        or summary.get("n_compared_ids") != 5
        or summary.get("n_pending_ids") != 0
        or summary.get("failed_ids") != []
        or set(map(str, summary.get("pilot_ids", []))) != expected_pilot_ids
        or summary.get("input_sha256") != expected_input_sha256
    ):
        raise RuntimeError(
            "full mode requires a passed five-ID pilot parity summary "
            "for the current inputs"
        )
    rows = summary.get("per_series_B0_only")
    if not isinstance(rows, list) or len(rows) != 5:
        raise RuntimeError("pilot parity summary does not contain five result rows")
    rows_by_id = {}
    for row in rows:
        sid = str(row.get("id", ""))
        if sid in rows_by_id or sid not in expected_pilot_ids:
            raise RuntimeError("pilot parity summary has duplicate or unexpected IDs")
        rows_by_id[sid] = row
    if set(rows_by_id) != expected_pilot_ids:
        raise RuntimeError("pilot parity summary is missing a required pilot ID")
    for sid, row in rows_by_id.items():
        token_meta = token_meta_by_id.get(sid)
        if not isinstance(token_meta, dict):
            raise RuntimeError(f"{sid}: current pilot token cache is unavailable")
        try:
            difference = float(row["absolute_difference"])
            official = float(row["official_S4_BENCH_PCW_x30_VUS-PR"])
            recomputed = float(row["recomputed_S7_B0_VUS-PR"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"{sid}: malformed pilot parity result row") from exc
        both_undefined = row.get("both_undefined") is True
        valid_undefined = (
            both_undefined
            and row.get("metric_status") == "undefined_no_positive_events"
            and not np.isfinite(official)
            and not np.isfinite(recomputed)
            and difference == 0.0
        )
        valid_defined = (
            not both_undefined
            and row.get("metric_status") == "ok"
            and np.isfinite(official)
            and np.isfinite(recomputed)
            and np.isfinite(difference)
            and difference == abs(official - recomputed)
            and difference <= tolerance
        )
        if (
            row.get("record_type") != "per_series"
            or row.get("status") != "ok"
            or row.get("input_sha256") != expected_input_sha256
            or row.get("token_sha256") != token_meta.get("token_sha256")
            or row.get("image_sha256") != token_meta.get("image_sha256")
            or not (valid_undefined or valid_defined)
        ):
            raise RuntimeError(f"{sid}: pilot parity row is stale or did not pass")
    return summary


def validate_s4_artifact_metadata(
    row: dict,
    meta: dict,
    *,
    image_sha: str,
    artifact_profile: str,
    expected_package_versions: dict[str, str],
    expected_code_dependencies: dict[str, str],
) -> dict:
    """Validate the B0-relevant contract for this manifest-selected artifact."""
    sid = str(row["id"])
    series_length = int(row["series_length"])
    n_views = max(0, (series_length - 240) // 60 + 1)
    view_starts = list(range(0, series_length - 240 + 1, 60))
    reference_ids = (
        np.arange(n_views, dtype=np.int64)
        if n_views <= 1500
        else np.unique(np.linspace(0, n_views - 1, 1500, dtype=np.int64))
    )
    expected_memory_policy = (
        "exact_all_refs"
        if n_views <= 1500
        else f"uniform_{len(reference_ids)}_refs"
    )
    expected_reference_rule = (
        "all views when n_views <= 1500; otherwise 1500 unique indices "
        "from np.linspace(0, n_views-1, 1500, dtype=int64)"
    )
    expected_normalization = (
        "upstream preprocess_time_series: full-series scipy detrend + minmax"
    )
    expected_tail = (
        "upstream align_anomaly_vector linear interpolation + slope extrapolation"
    )
    render = meta.get("render_settings", {})
    runtime_policy = meta.get("gpu_runtime_policy")
    scoring_blocks = meta.get("scoring_blocks")
    if artifact_profile not in S4_ARTIFACT_PROFILES:
        raise RuntimeError(
            f"{sid}: unsupported S4_BENCH artifact profile "
            f"{artifact_profile!r}"
        )
    code_dependencies = meta.get("code_dependencies_sha256")
    if artifact_profile == "dev_core":
        valid_code_dependencies = (
            code_dependencies == expected_code_dependencies
        )
    else:
        # The 79 inherited full-profile artifacts predate the dev_core
        # nuisance-code fingerprint; their B0 geometry is checked below.
        valid_code_dependencies = code_dependencies is None
    if (
        meta.get("scoring_matmul") != "ieee_fp32"
        or meta.get("arm_profile") != artifact_profile
        or meta.get("package_versions") != expected_package_versions
        or not valid_code_dependencies
        or not isinstance(scoring_blocks, dict)
        or int(scoring_blocks.get("image_batch_size", -1)) != DEFAULT_BATCH_SIZE
        or int(scoring_blocks.get("query_batch", 0)) < 1
        or int(scoring_blocks.get("reference_batch", 0)) < 1
        or int(render.get("window", -1)) != 240
        or int(render.get("stride", -1)) != 60
        or float(render.get("marker_size", -1.0)) != 0.1
        or render.get("image_sha256") != image_sha
        or int(render.get("n_views", -1)) != n_views
        or render.get("memory_policy") != expected_memory_policy
        or render.get("reference_rule") != expected_reference_rule
        or render.get("normalization") != expected_normalization
        or render.get("tail") != expected_tail
        or render.get("marker") != "*"
        or int(render.get("dpi", -1)) != 100
        or render.get("color") != "black"
        or int(render.get("linewidth", -1)) != 1
        or render.get("canvas") != [240, 240]
        or render.get("ylim") != [0, 1]
        or (
            render.get("overlap_exclusion")
            != (
                None
                if artifact_profile == "dev_core"
                else "abs(start_i-start_j) >= 240"
            )
        )
        or not isinstance(runtime_policy, dict)
        or bool(runtime_policy.get("vllm_present"))
        or runtime_policy.get("name") != "owner_updated_vllm_released"
        or int(runtime_policy.get("min_available_gib", -1)) != MIN_AVAILABLE_GIB
        or int(runtime_policy.get("max_total_gpu_processes", -1))
        != MAX_GPU_PROCESSES
        or float(runtime_policy.get("memory_fraction", -1.0))
        != S4_ARTIFACT_MEMORY_FRACTION
        or float(meta.get("memory_fraction", -1.0))
        != S4_ARTIFACT_MEMORY_FRACTION
        or render.get("view_starts") != view_starts
        or render.get("reference_ids") != reference_ids.tolist()
    ):
        raise RuntimeError(
            f"{sid}: S4_BENCH render/scoring/runtime metadata mismatch"
        )
    readouts = meta.get("score_readouts", {}).get("AP_x30_ovl_PCW")
    pcw = meta.get("geometry_arms", {}).get("AP_x30_ovl_PCW")
    if "PONLY" not in (readouts or []) or not isinstance(pcw, dict):
        raise RuntimeError(f"{sid}: S4_BENCH B0 PCW x30 readout is missing")
    if artifact_profile == "dev_core":
        valid_pcw = (
            pcw.get("geometry")
            == "per-position centered P tokens followed by global P-scale ZCA (shrinkage lambda=0.1)"
            and pcw.get("statistic")
            == "mean of the smallest ceil(0.30*m_q) allowed reference distances"
        )
    else:
        valid_pcw = (
            float(pcw.get("X", -1.0)) == 0.3
            and pcw.get("geometry")
            == "mean of the smallest ceil(X*m_q) finite per-window patch distances after temporal-overlap exclusion"
            and pcw.get("token_geometry")
            == "per-position centering then per-scale global ZCA (lambda=0.1)"
            and pcw.get("m_q")
            == "number of allowed reference windows for this query; clamped to at least 1"
        )
    if not valid_pcw:
        raise RuntimeError(f"{sid}: S4_BENCH B0 PCW x30 geometry mismatch")
    return {
        "image_batch_size": int(scoring_blocks["image_batch_size"]),
        "query_batch": int(scoring_blocks["query_batch"]),
        "reference_batch": int(scoring_blocks["reference_batch"]),
    }


def artifact_meta_path(vit_dir: Path, series_id: str) -> Path:
    key = hashlib.sha256(series_id.encode("utf-8")).hexdigest()[:24]
    return Path(vit_dir) / key / "vit4ts.npz"


def default_s4_artifact_manifest_path(vit_dir: Path) -> Path:
    """Locate the completed dev_core manifest next to the shared artifact root."""
    return (
        Path(vit_dir).expanduser().resolve()
        .parent / "dev_core_v1" / "dev_core_manifest.json"
    )


def load_s4_artifact_manifest(
    manifest_path: Path,
    *,
    expected_sha256: str = S4_ARTIFACT_MANIFEST_SHA256,
    expected_series_count: int = 600,
) -> dict:
    """Load the pinned Stage 4 ID-to-artifact map without reading score arrays."""
    manifest_path = Path(manifest_path).expanduser().resolve(strict=True)
    actual_sha256 = file_sha256(manifest_path)
    if actual_sha256 != expected_sha256:
        raise RuntimeError(
            "S4_BENCH artifact manifest SHA-256 mismatch "
            f"(expected={expected_sha256}, observed={actual_sha256})"
        )
    payload = json.loads(manifest_path.read_text())
    rows = payload.get("series")
    if (
        payload.get("schema") != S4_ARTIFACT_MANIFEST_SCHEMA
        or payload.get("status") != "complete"
        or payload.get("scope") != "all"
        or int(payload.get("logical_series_count", -1))
        != expected_series_count
        or not isinstance(rows, list)
        or len(rows) != expected_series_count
    ):
        raise ValueError("unexpected or incomplete S4_BENCH artifact manifest")
    rows_by_id = {}
    profile_counts = {}
    for entry in rows:
        if not isinstance(entry, dict):
            raise ValueError("S4_BENCH manifest contains a non-object series row")
        sid = str(entry.get("id", ""))
        profile = str(entry.get("arm_profile", ""))
        output_sha = str(entry.get("output_sha256", "")).lower()
        if (
            not sid
            or sid in rows_by_id
            or profile not in S4_ARTIFACT_PROFILES
            or not entry.get("path")
            or len(output_sha) != 64
            or any(c not in "0123456789abcdef" for c in output_sha)
            or entry.get("status") not in {"ok", "aliased"}
            or (
                entry.get("status") == "aliased"
                and not entry.get("source_id")
            )
        ):
            raise ValueError(f"invalid S4_BENCH manifest row for {sid!r}")
        rows_by_id[sid] = entry
        profile_counts[profile] = profile_counts.get(profile, 0) + 1
    if payload.get("gpu_profile_counts") != profile_counts:
        raise ValueError("S4_BENCH manifest profile counts do not match its rows")
    return {
        "path": manifest_path,
        "sha256": actual_sha256,
        "rows_by_id": rows_by_id,
        "profile_counts": profile_counts,
    }


def s4_artifact_path(vit_dir: Path, manifest_row: dict) -> Path:
    """Resolve the exact artifact path named by the authoritative manifest."""
    root = Path(vit_dir).expanduser().resolve(strict=True)
    candidate = Path(str(manifest_row["path"])).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    path = candidate.resolve(strict=True)
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError(
            f"S4_BENCH manifest artifact escapes its artifact root: {path}"
        ) from exc
    if not path.is_file():
        raise FileNotFoundError(f"S4_BENCH artifact is not a file: {path}")
    return path


def expected_image_sha256(
    vit_dir: Path,
    series_id: str,
    *,
    manifest_row: dict | None = None,
) -> tuple[str | None, str | None, str | None, str | None, str | None, dict]:
    path = (
        s4_artifact_path(vit_dir, manifest_row)
        if manifest_row is not None
        else artifact_meta_path(vit_dir, series_id)
    )
    if not path.is_file():
        return None, None, None, None, None, {}
    with np.load(path, allow_pickle=False) as archive:
        if "meta_json" not in archive.files:
            raise ValueError(f"{series_id}: S4_BENCH artifact has no meta_json")
        meta = json.loads(str(archive["meta_json"].item()))
    if str(meta.get("id", "")) != series_id:
        raise ValueError(f"{series_id}: S4_BENCH meta ID mismatch")
    image_sha = meta.get("render_settings", {}).get("image_sha256")
    code_sha = meta.get("code_sha256")
    return (
        str(image_sha).lower() if image_sha else None,
        str(path),
        str(code_sha).lower() if code_sha else None,
        str(meta.get("upstream_commit")) if meta.get("upstream_commit") else None,
        (
            str(meta.get("weights_sha256")).lower()
            if meta.get("weights_sha256") else None
        ),
        meta,
    )


def validate_s4_artifact_cohort(
    rows: list[dict],
    vit_dir: Path,
    *,
    artifact_manifest_path: Path,
    expected_commit: str,
    expected_weight_sha256: str,
    expected_package_versions: dict[str, str],
    expected_code_dependencies: dict[str, str],
    verify_artifact_ids: set[str] | None = None,
    expected_manifest_sha256: str = S4_ARTIFACT_MANIFEST_SHA256,
    expected_manifest_series_count: int = 600,
) -> dict:
    """Validate each ID against its manifest-selected artifact and B0 contract."""
    manifest = load_s4_artifact_manifest(
        artifact_manifest_path,
        expected_sha256=expected_manifest_sha256,
        expected_series_count=expected_manifest_series_count,
    )
    image_hashes = {}
    scoring_blocks_by_id = {}
    provenance_by_id = {}
    selected_ids = {str(row["id"]) for row in rows}
    missing_ids = selected_ids - set(manifest["rows_by_id"])
    if missing_ids:
        raise RuntimeError(
            f"S4_BENCH manifest is missing selected IDs: {sorted(missing_ids)[:5]}"
        )
    for row in rows:
        sid = str(row["id"])
        manifest_row = manifest["rows_by_id"][sid]
        artifact_profile = str(manifest_row["arm_profile"])
        (
            image_sha, artifact, code_sha, commit, weight_sha, meta,
        ) = expected_image_sha256(
            vit_dir, sid, manifest_row=manifest_row
        )
        if not all((image_sha, artifact, code_sha, commit, weight_sha)):
            raise RuntimeError(
                f"{sid}: S4_BENCH artifact lacks image/code/commit/weight provenance"
            )
        if len(image_sha) != 64 or any(c not in "0123456789abcdef" for c in image_sha):
            raise ValueError(f"{sid}: invalid S4_BENCH image SHA-256")
        if len(code_sha) != 64 or any(
            c not in "0123456789abcdef" for c in code_sha
        ):
            raise ValueError(f"{sid}: invalid S4_BENCH code SHA-256")
        if commit[:7] != expected_commit[:7]:
            raise RuntimeError(
                f"{sid}: S4_BENCH artifact upstream commit mismatch ({commit})"
            )
        if weight_sha != expected_weight_sha256:
            raise RuntimeError(
                f"{sid}: S4_BENCH checkpoint SHA-256 mismatch"
            )
        if verify_artifact_ids is None or sid in verify_artifact_ids:
            actual_output_sha = file_sha256(Path(artifact))
            if actual_output_sha != str(manifest_row["output_sha256"]).lower():
                raise RuntimeError(
                    f"{sid}: S4_BENCH artifact SHA-256 differs from manifest"
                )
        with np.load(artifact, allow_pickle=False) as archive:
            score_keys = set(archive.files)
        if "score_AP_x30_ovl_PCW_PONLY" not in score_keys:
            raise RuntimeError(
                f"{sid}: manifest artifact lacks the B0 PCW x30 P-only score"
            )
        scoring_blocks = validate_s4_artifact_metadata(
            row,
            meta,
            image_sha=image_sha,
            artifact_profile=artifact_profile,
            expected_package_versions=expected_package_versions,
            expected_code_dependencies=expected_code_dependencies,
        )
        if (
            str(row.get("dataset")) == "UCR-Archive-2021"
            and int(row.get("series_length", 0)) <= 30_000
        ):
            with np.load(artifact, allow_pickle=False) as archive:
                if "token12" not in archive.files:
                    raise RuntimeError(
                        f"{sid}: expected S4_BENCH fp16 token12 diagnostic is absent"
                    )
        image_hashes[sid] = image_sha
        scoring_blocks_by_id[sid] = scoring_blocks
        provenance_by_id[sid] = {
            "manifest_row": dict(manifest_row),
            "artifact_path": str(artifact),
            "artifact_sha256": str(manifest_row["output_sha256"]).lower(),
            "artifact_manifest_sha256": manifest["sha256"],
            "manifest_status": str(manifest_row["status"]),
            "source_id": manifest_row.get("source_id"),
            "arm_profile": artifact_profile,
            "code_sha256": code_sha,
            "upstream_commit": commit,
            "weights_sha256": weight_sha,
            "code_dependencies_sha256":
                meta.get("code_dependencies_sha256"),
            "package_versions": meta["package_versions"],
            "scoring_blocks": scoring_blocks,
        }
    return {
        "n_verified_image_hashes": len(image_hashes),
        "image_sha256_by_id": image_hashes,
        "scoring_blocks_by_id": scoring_blocks_by_id,
        "provenance_by_id": provenance_by_id,
        "artifact_manifest_sha256": manifest["sha256"],
        "artifact_profile_counts": manifest["profile_counts"],
    }


def disk_available_bytes(path: Path) -> int:
    stat = os.statvfs(path)
    return int(stat.f_bavail * stat.f_frsize)


def package_versions() -> dict[str, str]:
    versions = {}
    for distribution in (
        "torch", "open_clip_torch", "numpy", "scipy", "pandas",
        "matplotlib", "Pillow",
    ):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "not-installed"
    return versions


def token_cache_upper_bound(n_views: int) -> int:
    """Worst-case zlib bound; never assume the float32 tokens will compress."""
    n_floats = int(n_views) * 225 * 896
    if n_floats < 1:
        return 0
    remaining = n_floats * 4
    bound = 8 + 4 + 512  # terminator, header length, bounded JSON header
    while remaining:
        chunk = min(remaining, CHUNK_FLOATS * 4)
        compressed_bound = (
            chunk + (chunk >> 12) + (chunk >> 14) + (chunk >> 25) + 13
        )
        bound += 8 + compressed_bound
        remaining -= chunk
    # Reserve the separate per-ID metadata JSON (view starts, hashes, and
    # provenance) plus filesystem allocation overhead without relying on
    # compression of that metadata either.
    metadata_bound = max(256 << 10, int(n_views) * 32 + (64 << 10))
    return bound + metadata_bound


def deterministic_pilot_ids(records: list[dict], lengths_by_id: dict[str, int]) -> list[str]:
    """Five deterministic pilot IDs, including a long ID and saved-token UCR."""
    ordered = sorted(records, key=lambda row: str(row["id"]))
    if len(ordered) < 5:
        raise ValueError("the S7 pilot requires at least five cohort IDs")
    longest = min(
        ordered,
        key=lambda row: (-int(lengths_by_id[str(row["id"])]), str(row["id"])),
    )
    diagnostic_ucr = next(
        (
            row for row in ordered
            if str(row.get("dataset")) == "UCR-Archive-2021"
            and int(lengths_by_id[str(row["id"])]) <= 30_000
        ),
        None,
    )
    if diagnostic_ucr is None:
        raise ValueError("no UCR ID is available for the S4 token diagnostic")
    selected = {
        str(longest["id"]),
        str(diagnostic_ucr["id"]),
    }
    fallback_start = 0
    for quantile in (0.25, 0.50, 0.75):
        index = min(
            len(ordered) - 1,
            max(0, int(round(quantile * (len(ordered) - 1)))),
        )
        for offset in range(len(ordered)):
            sid = str(ordered[(index + offset) % len(ordered)]["id"])
            if sid not in selected:
                selected.add(sid)
                fallback_start = (index + offset + 1) % len(ordered)
                break
        if len(selected) == 5:
            return sorted(selected)
    for offset in range(len(ordered)):
        sid = str(ordered[(fallback_start + offset) % len(ordered)]["id"])
        selected.add(sid)
        if len(selected) == 5:
            return sorted(selected)
    raise RuntimeError("failed to construct the deterministic five-ID pilot")


def records_for_slot(
    records: list[dict],
    slot: int | None,
    *,
    shard: int | None = None,
    pilot_ids: set[str] | None = None,
) -> list[dict]:
    """Assign pilot IDs freely; full-run shards are independent of GPU slots."""
    if slot is not None and int(slot) not in range(6):
        raise ValueError("slot must be one of the six canonical GPU slots")
    if pilot_ids is not None:
        return [
            row for row in records if str(row["id"]) in pilot_ids
        ]
    if shard is None and slot is None:
        raise ValueError("a GPU slot or explicit work shard is required")
    shard_id = int(slot) if shard is None else int(shard)
    if shard_id not in range(6):
        raise ValueError("shard must be one of the six canonical work shards")
    return [
        row for index, row in enumerate(records) if index % 6 == shard_id
    ]


def _pid_is_running(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _slot_owner_path(lock_dir: Path) -> Path:
    return lock_dir / "owner.json"


def _parse_slot_owner_text(text: str) -> dict:
    """Parse the JSON and key=value owner formats used by shared slot users."""
    value = text.strip()
    if not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        return parsed
    fields = {}
    for line in value.splitlines():
        key, separator, item = line.partition("=")
        if separator:
            fields[key.strip()] = item.strip()
    return fields


def _read_slot_owner(lock_dir: Path) -> tuple[dict, str]:
    """Read owner metadata without changing the lock directory."""
    for name in ("owner.json", "owner"):
        owner_path = Path(lock_dir) / name
        try:
            text = owner_path.read_text()
        except FileNotFoundError:
            continue
        except OSError:
            continue
        owner = _parse_slot_owner_text(text)
        if owner:
            return owner, name
    return {}, "unreadable"


def _slot_owner_description(owner: dict, source: str) -> str:
    agent = str(owner.get("agent") or owner.get("owner") or "unknown agent")
    pid = str(owner.get("pid") or "unknown PID")
    host = str(owner.get("host") or "unknown host")
    return f"{agent} (PID {pid}, host {host}; metadata={source})"


def _is_s7_slot_owner(owner: dict, source: str) -> bool:
    agent = str(owner.get("agent", ""))
    return (
        source == "owner.json"
        and agent in {"S6_W2R", "S7_P1_STREAM", "S7_P1_B0_PARITY"}
        and bool(owner.get("run_id"))
        and "slot" in owner
    )


def gpu_process_fraction_report(
    central_ledger: Path,
    *,
    requested_fraction: float,
    fallback_fraction: float = 0.25,
) -> dict:
    """Estimate active per-process fractions; unknown owners count as 0.25."""
    root = Path(central_ledger).parent
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"cannot read GPU process list for memory-fraction gate: {exc}"
        ) from exc
    gpu_pids = set()
    for line in result.stdout.splitlines():
        try:
            gpu_pids.add(int(line.strip().split(",", 1)[0]))
        except (TypeError, ValueError):
            continue

    owners_by_pid = {}
    for lock_dir in root.glob("gpu_slot[0-5].lock"):
        owner, _source = _read_slot_owner(lock_dir)
        try:
            pid = int(owner["pid"])
        except (TypeError, ValueError, KeyError):
            continue
        if (
            owner.get("host") != socket.gethostname()
            or not _pid_is_running(pid)
        ):
            continue
        owners_by_pid[pid] = owner

    active_pids = sorted(gpu_pids | set(owners_by_pid))
    fractions = {}
    for pid in active_pids:
        raw_fraction = owners_by_pid.get(pid, {}).get(
            "memory_fraction",
            owners_by_pid.get(pid, {}).get("gpu_memory_fraction"),
        )
        try:
            fraction = float(raw_fraction)
            if not 0.0 < fraction <= 1.0:
                raise ValueError
            source = "slot-owner"
        except (TypeError, ValueError):
            fraction = float(fallback_fraction)
            source = "fallback"
        fractions[str(pid)] = {
            "fraction": fraction,
            "source": source,
        }
    existing_total = sum(item["fraction"] for item in fractions.values())
    requested = float(requested_fraction)
    return {
        "gpu_pids": sorted(gpu_pids),
        "active_pids": active_pids,
        "fractions_by_pid": fractions,
        "existing_fraction_sum": existing_total,
        "requested_fraction": requested,
        "projected_fraction_sum": existing_total + requested,
        "maximum_fraction_sum": 0.95,
        "allowed": existing_total + requested <= 0.95,
    }


def acquire_shared_gpu_slot(
    central_ledger: Path,
    slot: int,
    *,
    agent: str,
    run_id: str,
    max_runtime_seconds: int,
    memory_fraction: float | None = None,
) -> Path:
    """Acquire the canonical S4_LEDGER gpu_slotN.lock with stale-PID handling."""
    root = Path(central_ledger).parent
    root.mkdir(parents=True, exist_ok=True)
    guard = None
    if memory_fraction is not None:
        guard_path = root / ".gpu_memory_fraction_guard"
        guard = guard_path.open("a+")
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        try:
            report = gpu_process_fraction_report(
                central_ledger,
                requested_fraction=memory_fraction,
            )
            if not report["allowed"]:
                raise RuntimeError(
                    "GPU memory-fraction sum gate blocked launch: "
                    + json.dumps(report, sort_keys=True)
                )
        except Exception:
            fcntl.flock(guard.fileno(), fcntl.LOCK_UN)
            guard.close()
            raise
    try:
        lock_dir = root / f"gpu_slot{int(slot)}.lock"
        for _attempt in range(2):
            try:
                lock_dir.mkdir()
            except FileExistsError:
                owner, owner_source = _read_slot_owner(lock_dir)
                description = _slot_owner_description(owner, owner_source)
                if not _is_s7_slot_owner(owner, owner_source):
                    raise RuntimeError(
                        f"GPU slot {slot} is occupied by {description}; "
                        f"left lock untouched: {lock_dir}"
                    )
                try:
                    owner_host = str(owner["host"])
                    owner_pid = int(owner["pid"])
                except (ValueError, TypeError, KeyError) as exc:
                    raise RuntimeError(
                        f"GPU slot {slot} is occupied by unreadable S7 owner "
                        f"metadata ({description}); left lock untouched: {lock_dir}"
                    ) from exc
                if owner_host != socket.gethostname():
                    raise RuntimeError(
                        f"GPU slot {slot} is occupied by {description}; "
                        f"left lock untouched: {lock_dir}"
                    )
                if _pid_is_running(owner_pid):
                    raise RuntimeError(
                        f"GPU slot {slot} is occupied by {description}; "
                        f"left lock untouched: {lock_dir}"
                    )
                stale = lock_dir.with_name(
                    f".{lock_dir.name}.stale.{time.time_ns()}.{owner_pid}"
                )
                try:
                    lock_dir.rename(stale)
                except FileNotFoundError:
                    continue
                try:
                    owner_path = _slot_owner_path(stale)
                    if owner_path.exists():
                        owner_path.unlink()
                    stale.rmdir()
                except OSError as exc:
                    raise RuntimeError(
                        f"could not safely remove stale GPU slot lock {stale}"
                    ) from exc
                continue
            owner = {
                "agent": str(agent),
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "slot": int(slot),
                "run_id": str(run_id),
                "started_utc": utc_now(),
                "max_runtime_seconds": int(max_runtime_seconds),
                "scratch_reserve_bytes": 0,
                "scratch_device": None,
            }
            if memory_fraction is not None:
                owner["memory_fraction"] = float(memory_fraction)
            temp_owner = lock_dir / f"owner.{os.getpid()}.tmp"
            try:
                temp_owner.write_text(json.dumps(owner, sort_keys=True) + "\n")
                os.replace(temp_owner, _slot_owner_path(lock_dir))
            except Exception:
                temp_owner.unlink(missing_ok=True)
                lock_dir.rmdir()
                raise
            return lock_dir
        raise RuntimeError(f"could not acquire GPU slot {slot}")
    finally:
        if guard is not None:
            fcntl.flock(guard.fileno(), fcntl.LOCK_UN)
            guard.close()


def update_slot_reservation(
    lock_dir: Path,
    *,
    run_id: str,
    scratch_reserve_bytes: int,
    scratch_device: int,
) -> None:
    owner_path = _slot_owner_path(lock_dir)
    owner = json.loads(owner_path.read_text())
    if (
        int(owner.get("pid", -1)) != os.getpid()
        or owner.get("run_id") != run_id
    ):
        raise RuntimeError(f"GPU slot ownership changed while running: {lock_dir}")
    owner["scratch_reserve_bytes"] = max(0, int(scratch_reserve_bytes))
    owner["scratch_device"] = int(scratch_device)
    temp_owner = lock_dir / f"owner.{os.getpid()}.tmp"
    temp_owner.write_text(json.dumps(owner, sort_keys=True) + "\n")
    os.replace(temp_owner, owner_path)


def release_shared_gpu_slot(lock_dir: Path, *, run_id: str) -> None:
    lock_dir = Path(lock_dir)
    owner_path = _slot_owner_path(lock_dir)
    try:
        owner = json.loads(owner_path.read_text())
    except FileNotFoundError:
        # The owner marker may have been replaced or removed by someone else.
        # Without proof of ownership, never remove even an empty lock directory.
        return
    if (
        int(owner.get("pid", -1)) != os.getpid()
        or owner.get("run_id") != run_id
    ):
        return
    owner_path.unlink(missing_ok=True)
    try:
        lock_dir.rmdir()
    except OSError:
        pass


def reserve_disk_space(
    *,
    central_ledger: Path,
    lock_dir: Path,
    run_id: str,
    cache_dir: Path,
    scratch_dir: Path,
    required_cache_bytes: int,
    scratch_reserve_bytes: int,
) -> dict:
    """Serialize disk reservations across live S7 slots on shared filesystems."""
    central_ledger = Path(central_ledger)
    cache_dir = Path(cache_dir)
    scratch_dir = Path(scratch_dir)
    cache_device = int(os.stat(cache_dir).st_dev)
    scratch_device = int(os.stat(scratch_dir).st_dev)
    guard_path = central_ledger.parent / ".s7_disk_reservation_guard"
    guard_path.parent.mkdir(parents=True, exist_ok=True)
    with guard_path.open("a+") as guard:
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
        reserved_scratch = 0
        for candidate in central_ledger.parent.glob("gpu_slot[0-5].lock"):
            try:
                owner = json.loads(_slot_owner_path(candidate).read_text())
                if (
                    owner.get("host") != socket.gethostname()
                    or not str(owner.get("agent", "")).startswith("S7_")
                    or not _pid_is_running(int(owner.get("pid", -1)))
                    or candidate == lock_dir
                    or int(owner.get("scratch_device", -1)) != scratch_device
                ):
                    continue
                reserved_scratch += max(
                    0, int(owner.get("scratch_reserve_bytes", 0))
                )
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
                continue
        own_reserve = max(0, int(scratch_reserve_bytes))
        cache_available = disk_available_bytes(cache_dir)
        scratch_available = disk_available_bytes(scratch_dir)
        same_filesystem = cache_device == scratch_device
        if same_filesystem:
            required_total = (
                max(0, int(required_cache_bytes))
                + reserved_scratch + own_reserve
                + DISK_SAFETY_MARGIN_BYTES
            )
            disk_ok = cache_available >= required_total
        else:
            required_cache = (
                max(0, int(required_cache_bytes)) + DISK_SAFETY_MARGIN_BYTES
            )
            required_scratch = (
                reserved_scratch + own_reserve + DISK_SAFETY_MARGIN_BYTES
            )
            required_total = required_cache
            disk_ok = (
                cache_available >= required_cache
                and scratch_available >= required_scratch
            )
        if not disk_ok:
            raise RuntimeError(
                "insufficient disk headroom: "
                f"cache_available={cache_available}, "
                f"scratch_available={scratch_available}, "
                f"required_cache={required_cache_bytes}, "
                f"other_s7_scratch_reserved={reserved_scratch}, "
                f"this_slot_scratch={own_reserve}, "
                f"same_filesystem={same_filesystem}"
            )
        update_slot_reservation(
            lock_dir,
            run_id=run_id,
            scratch_reserve_bytes=own_reserve,
            scratch_device=scratch_device,
        )
        result = {
            "cache_available_bytes": cache_available,
            "scratch_available_bytes": scratch_available,
            "required_cache_bytes": max(0, int(required_cache_bytes)),
            "other_s7_scratch_reserved_bytes": reserved_scratch,
            "this_slot_scratch_reserve_bytes": own_reserve,
            "minimum_required_bytes": required_total,
            "minimum_required_scratch_bytes": (
                reserved_scratch + own_reserve + DISK_SAFETY_MARGIN_BYTES
                if not same_filesystem else 0
            ),
            "same_filesystem": same_filesystem,
        }
        fcntl.flock(guard.fileno(), fcntl.LOCK_UN)
    return result


def compare_saved_s4_token12(
    artifact_path: str | None,
    float32_tokens: np.ndarray,
    *,
    enabled: bool = True,
) -> dict:
    """Diagnostic only: compare fp16 S4 token12 to this fresh float32 encode."""
    if not enabled:
        return {"status": "not_selected_by_diagnostic_policy"}
    if not artifact_path or not Path(artifact_path).is_file():
        return {"status": "not_available"}
    with np.load(artifact_path, allow_pickle=False) as archive:
        if "token12" not in archive.files:
            return {"status": "not_saved"}
        saved = np.asarray(archive["token12"], dtype=np.float32)
    if saved.ndim == 4 and saved.shape[1:3] == (15, 15):
        saved = saved.reshape(saved.shape[0], 225, saved.shape[-1])
    if saved.shape != float32_tokens.shape:
        return {
            "status": "shape_mismatch",
            "saved_shape": list(saved.shape),
            "float32_shape": list(float32_tokens.shape),
        }
    max_abs_diff = 0.0
    fp16_equal = 0
    count = 0
    for start in range(0, len(saved), 64):
        a = np.asarray(float32_tokens[start:start + 64], dtype=np.float32)
        b = saved[start:start + 64]
        max_abs_diff = max(
            max_abs_diff, float(np.max(np.abs(a - b), initial=0.0))
        )
        fp16_equal += int(np.count_nonzero(a.astype(np.float16) == b.astype(np.float16)))
        count += int(a.size)
    return {
        "status": "compared",
        "max_abs_difference_from_saved_fp16_as_float32": max_abs_diff,
        "fraction_equal_after_fp16_rounding": (
            fp16_equal / count if count else 1.0
        ),
    }


def require_saved_s4_token12_equivalence(diagnostic: dict) -> None:
    if (
        diagnostic.get("status") != "compared"
        or float(diagnostic.get("fraction_equal_after_fp16_rounding", -1.0))
        != 1.0
    ):
        raise RuntimeError(
            "fresh float32 P tokens do not exactly match saved S4_BENCH "
            f"token12 after fp16 rounding: {diagnostic}"
        )


def verified_existing(
    cache_dir: Path,
    series_id: str,
    *,
    expected: dict | None = None,
) -> bool:
    token_path = stage7_token_path(cache_dir, series_id)
    meta_path = token_path.with_name("meta.json")
    if not token_path.is_file() or not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text())
        stat = token_path.stat()
        shape = meta.get("token_shape")
        valid = (
            meta.get("id") == str(series_id)
            and meta.get("token_source") == TOKEN_SOURCE
            and meta.get("token_dtype") == "float32"
            and meta.get("cache_codec") == CODEC
            and int(meta.get("token_file_bytes", -1)) == stat.st_size
            and stat.st_size > 0
            and isinstance(meta.get("token_sha256"), str)
            and len(meta["token_sha256"]) == 64
            and all(
                character in "0123456789abcdef"
                for character in meta["token_sha256"]
            )
            and isinstance(shape, list)
            and len(shape) == 3
            and shape[1:] == [225, 896]
            and len(meta.get("view_starts", [])) == int(shape[0])
        )
        if expected is not None:
            valid = valid and all(
                meta.get(key) == value for key, value in expected.items()
            )
        return bool(valid)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return False


def load_encoder(args):
    sys.path.insert(0, str(args.harness_dir.resolve()))
    import torch
    import open_clip
    import s4_vit4ts

    if not torch.cuda.is_available():
        raise RuntimeError("S7 token encoding requires CUDA")
    gate = assert_runtime_gate(s4_vit4ts=s4_vit4ts)
    if gate["host_available_gib"] < MIN_AVAILABLE_GIB:
        raise RuntimeError("available memory fell below the encode threshold")
    torch.cuda.set_per_process_memory_fraction(MEMORY_FRACTION)
    torch.manual_seed(202712060001)
    np.random.seed(202712060001 % (2**32))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    source_root = args.upstream_src.expanduser().resolve(strict=True)
    mu, ClipAD, preprocess, draw_image, upstream_commit = s4_vit4ts.load_source(
        source_root, args.expected_commit
    )
    if upstream_commit[:7] != args.expected_commit[:7]:
        raise RuntimeError(f"unexpected S4 upstream commit {upstream_commit}")
    weights = args.weights.expanduser().resolve(strict=True)
    weight_sha = file_sha256(weights)
    if weight_sha != s4_vit4ts.WEIGHTS_SHA256:
        raise RuntimeError(f"unexpected pretrained checkpoint SHA-256: {weight_sha}")
    original_create = open_clip.create_model_and_transforms

    def pinned_create(model_name, *pos, **kw):
        if (
            model_name == "ViT-B-16-plus-240"
            and kw.get("pretrained") == "laion400m_e31"
        ):
            kw["pretrained"] = str(weights)
        return original_create(model_name, *pos, **kw)

    open_clip.create_model_and_transforms = pinned_create
    model = ClipAD(
        model_name="ViT-B-16-plus-240",
        device=torch.device("cuda"),
        image_size=(240, 240),
    )
    model.eval()
    return (
        torch, s4_vit4ts, mu, model, preprocess, draw_image, upstream_commit,
        weight_sha, gate,
    )


def encode_one(*_args, **_kwargs):
    """Reject the superseded persistent-token-cache execution path."""
    raise RuntimeError(
        "S7-A3 disables token-cache encoding; use encode_s7_stream.py"
    )


def s4_vit4ts_record_path(data_dir: Path, series_id: str) -> Path:
    key = hashlib.sha256(series_id.encode("utf-8")).hexdigest()[:24]
    path = Path(data_dir) / f"{key}.npz"
    if not path.exists():
        path = Path(data_dir) / key / "series.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{series_id}: S4_BENCH data record not found")
    return path


def main() -> int:
    """Compatibility entry point; the supported path is S7-A3 streaming."""
    from encode_s7_stream import main as stream_main

    return stream_main()


if __name__ == "__main__":
    raise SystemExit(main())
