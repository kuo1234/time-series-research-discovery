#!/usr/bin/env python3
"""Re-encode the eligible Stage 7 cohort with the pinned S4_BENCH encoder."""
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
from token_cache_format import CHUNK_FLOATS, CODEC, write_token_cache


TOKEN_SOURCE = "S4_BENCH.s4_vit4ts.encode_image.layer12.P"
MEMORY_FRACTION = 0.08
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


def arm_slot_deadline(deadline: float):
    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_timer = signal.getitimer(signal.ITIMER_REAL)

    def expire(_signum, _frame):
        raise SlotDeadlineExceeded("shared GPU slot runtime budget expired")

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
            or float(policy.get("memory_fraction", -1.0)) != MEMORY_FRACTION
            or int(policy.get("min_available_gib", -1)) != MIN_AVAILABLE_GIB
        ):
            raise RuntimeError(
                f"S4_BENCH runtime policy does not match S7 authorization: {policy}"
            )
    return {
        "host_available_gib": available,
        "other_gpu_processes": len(pids),
        "max_gpu_processes": MAX_GPU_PROCESSES,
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
) -> dict[str, str]:
    """Shared provenance fingerprint used by parity and full-mode pilot gates."""
    s7_dir = Path(__file__).resolve().parent
    return {
        "dev_manifest": file_sha256(manifest),
        "s4_artifact_manifest": file_sha256(s4_artifact_manifest),
        "groups_manifest": file_sha256(groups),
        "lineage_exclusion": file_sha256(lineage),
        "official_per_series": file_sha256(official_table),
        "s4_metrics": file_sha256(metrics_dir / "s4_metrics.py"),
        "s4_vit4ts": file_sha256(harness_dir / "s4_vit4ts.py"),
        "s4_nuisance": file_sha256(harness_dir / "s4_nuisance.py"),
        "s7_p1": file_sha256(s7_dir / "s7_p1.py"),
        "s7_parity_checker": file_sha256(s7_dir / "check_s7_b0_parity.py"),
        "s7_encoder": file_sha256(Path(__file__).resolve()),
        "token_cache_format": file_sha256(s7_dir / "token_cache_format.py"),
    }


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
        or float(runtime_policy.get("memory_fraction", -1.0)) != MEMORY_FRACTION
        or float(meta.get("memory_fraction", -1.0)) != MEMORY_FRACTION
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
    slot: int,
    *,
    pilot_ids: set[str] | None = None,
) -> list[dict]:
    """Assign all pilot IDs to the chosen free slot; shard only full runs."""
    if int(slot) not in range(6):
        raise ValueError("slot must be one of the six canonical GPU slots")
    if pilot_ids is not None:
        return [
            row for row in records if str(row["id"]) in pilot_ids
        ]
    return [
        row for index, row in enumerate(records) if index % 6 == int(slot)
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


def acquire_shared_gpu_slot(
    central_ledger: Path,
    slot: int,
    *,
    agent: str,
    run_id: str,
    max_runtime_seconds: int,
) -> Path:
    """Acquire the canonical S4_LEDGER gpu_slotN.lock with stale-PID handling."""
    root = Path(central_ledger).parent
    root.mkdir(parents=True, exist_ok=True)
    lock_dir = root / f"gpu_slot{int(slot)}.lock"
    for _attempt in range(2):
        try:
            lock_dir.mkdir()
        except FileExistsError:
            owner_path = _slot_owner_path(lock_dir)
            try:
                owner = json.loads(owner_path.read_text())
                owner_host = str(owner["host"])
                owner_pid = int(owner["pid"])
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    f"GPU slot lock exists without readable owner metadata: {lock_dir}"
                ) from exc
            if owner_host != socket.gethostname():
                raise RuntimeError(
                    f"GPU slot {slot} is owned by another host ({owner_host})"
                )
            if _pid_is_running(owner_pid):
                raise RuntimeError(
                    f"GPU slot {slot} is already reserved by live PID {owner_pid}"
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
        try:
            lock_dir.rmdir()
        except OSError:
            pass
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


def encode_one(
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
    slot_name: str,
    budget_deadline: float,
    forward_batch_callback=None,
) -> dict | None:
    sid = str(row["id"])
    target = stage7_token_path(args.cache_dir, sid)
    target.parent.mkdir(parents=True, exist_ok=True)
    series_key = hashlib.sha256(sid.encode("utf-8")).hexdigest()[:24]
    (
        expected_image_sha, s4_artifact, s4_code_sha,
        s4_upstream_commit, s4_weight_sha, s4_artifact_meta,
    ) = expected_image_sha256(
        args.s4_vit_dir,
        sid,
        manifest_row=row["_s4_artifact_provenance"]["manifest_row"],
    )
    if not all((expected_image_sha, s4_code_sha, s4_upstream_commit, s4_weight_sha)):
        raise RuntimeError(
            f"{sid}: S4_BENCH artifact lacks image/code/commit/weight provenance"
        )
    if s4_upstream_commit[:7] != args.expected_commit[:7]:
        raise RuntimeError(
            f"{sid}: S4_BENCH artifact upstream commit mismatch "
            f"({s4_upstream_commit})"
        )
    if s4_weight_sha != weight_sha:
        raise RuntimeError(f"{sid}: S4_BENCH artifact checkpoint SHA-256 mismatch")
    record = s4_vit4ts.load_series(
        s4_vit4ts_record_path(args.data_dir, sid),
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
    started = time.perf_counter()
    render_dir = args.scratch_dir / "render" / series_key
    render_dir.mkdir(parents=True, exist_ok=True)
    z, images = s4_vit4ts.render_views(
        x, preprocess, draw_image, 0.1, render_dir
    )
    starts = np.arange(0, len(z) - 240 + 1, 60, dtype=np.int64)
    if not len(starts) or len(images) != len(starts):
        raise ValueError(f"{sid}: S4 renderer produced no aligned views")
    image_sha = s4_vit4ts.array_sha256(images)
    if image_sha != expected_image_sha:
        raise RuntimeError(
            f"{sid}: rendered image SHA-256 mismatch against S4_BENCH meta "
            f"(expected={expected_image_sha}, observed={image_sha})"
        )

    partial_dir = args.scratch_dir / "partial" / series_key
    partial_dir.mkdir(parents=True, exist_ok=True)
    partial_path = partial_dir / "P.npy"
    partial_meta_path = partial_dir / "progress.json"
    code_sha = file_sha256(Path(s4_vit4ts.__file__))
    artifact_provenance = row["_s4_artifact_provenance"]
    if code_sha != row.get("_s7_runtime_s4_code_sha256"):
        raise RuntimeError(f"{sid}: loaded S4 encoder code changed after preflight")
    encoder_script_sha = file_sha256(Path(__file__).resolve())
    s7_module_shas = {
        "s7_p1_sha256": file_sha256(Path(__file__).with_name("s7_p1.py")),
        "token_cache_format_sha256": file_sha256(
            Path(__file__).with_name("token_cache_format.py")
        ),
    }
    versions = package_versions()
    partial_meta = None
    if partial_meta_path.is_file() and partial_path.is_file():
        try:
            candidate = json.loads(partial_meta_path.read_text())
            if (
                candidate.get("id") == sid
                and candidate.get("image_sha256") == image_sha
                and candidate.get("raw_series_sha256") == raw_sha
                and int(candidate.get("batch_size", -1)) == args.batch_size
                and candidate.get("s4_vit4ts_sha256") == code_sha
                and candidate.get("s4_bench_code_sha256") == s4_code_sha
                and candidate.get("s4_artifact_manifest_sha256")
                == artifact_provenance["artifact_manifest_sha256"]
                and candidate.get("s4_artifact_sha256")
                == artifact_provenance["artifact_sha256"]
                and candidate.get("s4_arm_profile")
                == artifact_provenance["arm_profile"]
                and candidate.get("upstream_commit") == upstream_commit
                and candidate.get("weights_sha256") == weight_sha
                and candidate.get("s7_encode_script_sha256")
                == encoder_script_sha
                and all(
                    candidate.get(key) == value
                    for key, value in s7_module_shas.items()
                )
                and candidate.get("package_versions") == versions
                and candidate.get("token_shape")
                == [len(starts), 225, 896]
                and 0 <= int(candidate.get("next_view", -1)) <= len(starts)
            ):
                partial_meta = candidate
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            partial_meta = None
    if partial_meta is None:
        partial_meta = {
            "id": sid,
            "image_sha256": image_sha,
            "raw_series_sha256": raw_sha,
            "batch_size": args.batch_size,
            "s4_vit4ts_sha256": code_sha,
            "s4_bench_code_sha256": s4_code_sha,
            "s4_artifact_manifest_sha256":
                artifact_provenance["artifact_manifest_sha256"],
            "s4_artifact_sha256": artifact_provenance["artifact_sha256"],
            "s4_arm_profile": artifact_provenance["arm_profile"],
            "upstream_commit": upstream_commit,
            "weights_sha256": weight_sha,
            "s7_encode_script_sha256": encoder_script_sha,
            **s7_module_shas,
            "package_versions": versions,
            "token_shape": [len(starts), 225, 896],
            "next_view": 0,
            "encode_gpu_seconds": 0.0,
            "series_wall_seconds": 0.0,
        }
        token_map = np.lib.format.open_memmap(
            partial_path, mode="w+", dtype=np.float32,
            shape=(len(starts), 225, 896),
        )
        token_map.flush()
    else:
        token_map = np.lib.format.open_memmap(partial_path, mode="r+")
        if token_map.shape != tuple(partial_meta["token_shape"]):
            raise ValueError(f"{sid}: partial token array shape mismatch")

    prior_wall_seconds = float(partial_meta.get("series_wall_seconds", 0.0))
    prior_gpu_seconds = float(partial_meta.get("encode_gpu_seconds", 0.0))
    token_started = time.perf_counter()
    next_view = int(partial_meta["next_view"])
    for view_start in range(next_view, len(starts), args.batch_size):
        if time.monotonic() + args.batch_reserve_seconds >= budget_deadline:
            token_map.flush()
            partial_meta.update({
                "next_view": view_start,
                "encode_gpu_seconds": prior_gpu_seconds,
                "series_wall_seconds": prior_wall_seconds
                + time.perf_counter() - started,
                "updated_utc": utc_now(),
            })
            tmp_progress = partial_meta_path.with_name(
                f"progress.{os.getpid()}.tmp"
            )
            tmp_progress.write_text(
                json.dumps(partial_meta, sort_keys=True, indent=2) + "\n"
            )
            os.replace(tmp_progress, partial_meta_path)
            return None
        view_stop = min(view_start + args.batch_size, len(starts))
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
            values = patch.squeeze(2).detach().float().cpu().numpy()
            torch.cuda.synchronize()
            batch_gpu_seconds = time.perf_counter() - batch_started
            prior_gpu_seconds += batch_gpu_seconds
            if forward_batch_callback is not None:
                callback_recorded = True
                forward_batch_callback(
                    int(view_stop - view_start), float(batch_gpu_seconds),
                    int(view_start), int(view_stop), "ok",
                )
        except Exception:
            if forward_invoked and not callback_recorded:
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
                batch_gpu_seconds = time.perf_counter() - batch_started
                prior_gpu_seconds += batch_gpu_seconds
                if forward_batch_callback is not None:
                    forward_batch_callback(
                        int(view_stop - view_start), float(batch_gpu_seconds),
                        int(view_start), int(view_stop), "failed",
                    )
            raise
        if values.shape != (view_stop - view_start, 225, 896):
            raise ValueError(f"{sid}: unexpected P token batch shape {values.shape}")
        token_map[view_start:view_stop] = values
        del pixels, batch, _layer, _middle, patch, _extra, _lmask, _mmask, values
        token_map.flush()
        partial_meta.update({
            "next_view": view_stop,
            "encode_gpu_seconds": prior_gpu_seconds,
            "series_wall_seconds": prior_wall_seconds
            + time.perf_counter() - started,
            "updated_utc": utc_now(),
        })
        tmp_progress = partial_meta_path.with_name(
            f"progress.{os.getpid()}.tmp"
        )
        tmp_progress.write_text(
            json.dumps(partial_meta, sort_keys=True, indent=2) + "\n"
        )
        os.replace(tmp_progress, partial_meta_path)

    torch.cuda.synchronize()
    patch_tokens = token_map
    if (
        patch_tokens.dtype != np.float32
        or patch_tokens.shape != (len(starts), 225, 896)
    ):
        raise ValueError(
            f"{sid}: unexpected encoded P tokens "
            f"{patch_tokens.shape}/{patch_tokens.dtype}"
        )
    s4_token_diagnostic = compare_saved_s4_token12(
        s4_artifact,
        patch_tokens,
        enabled=(
            str(row["dataset"]) == "UCR-Archive-2021"
            and int(row.get("series_length", 0)) <= 30_000
        ),
    )
    if (
        str(row["dataset"]) == "UCR-Archive-2021"
        and int(row.get("series_length", 0)) <= 30_000
    ):
        require_saved_s4_token12_equivalence(s4_token_diagnostic)
    # Compression can take appreciable CPU time for multi-GiB series. Leave a
    # complete float32 partial in place rather than risk overrunning the slot.
    compression_reserve = max(
        args.batch_reserve_seconds,
        int(patch_tokens.nbytes / (50 * 1024 * 1024)) + 60,
    )
    if time.monotonic() + compression_reserve >= budget_deadline:
        patch_tokens.flush()
        partial_meta.update({
            "next_view": len(starts),
            "encode_gpu_seconds": prior_gpu_seconds,
            "series_wall_seconds": prior_wall_seconds
            + time.perf_counter() - started,
            "updated_utc": utc_now(),
        })
        tmp_progress = partial_meta_path.with_name(
            f"progress.{os.getpid()}.tmp"
        )
        tmp_progress.write_text(
            json.dumps(partial_meta, sort_keys=True, indent=2) + "\n"
        )
        os.replace(tmp_progress, partial_meta_path)
        return None
    staged_token = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        token_sha = write_token_cache(staged_token, patch_tokens)
    except Exception:
        staged_token.unlink(missing_ok=True)
        raise
    patch_tokens.flush()
    del patch_tokens, token_map
    os.replace(staged_token, target)
    gpu_seconds = float(partial_meta.get("encode_gpu_seconds", prior_gpu_seconds))
    cumulative_wall_seconds = prior_wall_seconds + time.perf_counter() - started

    meta = {
        "id": sid,
        "dataset": str(row["dataset"]),
        "token_source": TOKEN_SOURCE,
        "token_dtype": "float32",
        "cache_codec": CODEC,
        "encode_batch_size": int(args.batch_size),
        "token_shape": [int(len(starts)), 225, 896],
        "token_sha256": token_sha,
        "token_file_bytes": target.stat().st_size,
        "image_sha256": image_sha,
        "s4_bench_image_sha256": expected_image_sha,
        "s4_bench_code_sha256": s4_code_sha,
        "s4_bench_code_dependencies_sha256":
            s4_artifact_meta["code_dependencies_sha256"],
        "s4_artifact_manifest_sha256":
            artifact_provenance["artifact_manifest_sha256"],
        "s4_artifact_sha256": artifact_provenance["artifact_sha256"],
        "s4_arm_profile": artifact_provenance["arm_profile"],
        "s4_manifest_status": artifact_provenance["manifest_status"],
        "s4_source_id": artifact_provenance["source_id"],
        "s4_bench_upstream_commit": s4_upstream_commit,
        "s4_bench_weights_sha256": s4_weight_sha,
        "s4_bench_artifact": s4_artifact,
        "s4_scoring_blocks": s4_artifact_meta["scoring_blocks"],
        "s4_package_versions": s4_artifact_meta["package_versions"],
        "raw_series_sha256": raw_sha,
        "view_starts": starts.tolist(),
        "n_views": int(len(starts)),
        "upstream_commit": upstream_commit,
        "s4_vit4ts_sha256": code_sha,
        "s7_encode_script_sha256": encoder_script_sha,
        **s7_module_shas,
        "s4_saved_token12_diagnostic": s4_token_diagnostic,
        "weights_sha256": weight_sha,
        "memory_fraction": MEMORY_FRACTION,
        "gpu_device": torch.cuda.get_device_name(0),
        "host": socket.gethostname(),
        "package_versions": versions,
        "slot": slot_name,
        "encode_gpu_seconds": float(gpu_seconds),
        "series_wall_seconds": float(cumulative_wall_seconds),
        "created_utc": utc_now(),
    }
    meta_tmp = target.with_name(f"meta.{os.getpid()}.tmp")
    meta_tmp.write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    os.replace(meta_tmp, target.with_name("meta.json"))
    del images, z, x, record
    import shutil

    shutil.rmtree(render_dir, ignore_errors=True)
    shutil.rmtree(partial_dir, ignore_errors=True)
    return {
        **meta,
        "status": "ok",
        "pid": os.getpid(),
    }


def s4_vit4ts_record_path(data_dir: Path, series_id: str) -> Path:
    key = hashlib.sha256(series_id.encode("utf-8")).hexdigest()[:24]
    path = Path(data_dir) / f"{key}.npz"
    if not path.exists():
        path = Path(data_dir) / key / "series.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{series_id}: S4_BENCH data record not found")
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--lineage", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--s4-vit-dir", type=Path, required=True)
    parser.add_argument("--s4-artifact-manifest", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path, required=True)
    parser.add_argument("--harness-dir", type=Path, required=True)
    parser.add_argument("--official-table", type=Path)
    parser.add_argument("--metrics-dir", type=Path)
    parser.add_argument("--pilot-parity-summary", type=Path)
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
    parser.add_argument("--slot", type=int, choices=range(6), required=True)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-runtime-seconds", type=int, default=DEFAULT_SLOT_SECONDS)
    parser.add_argument(
        "--pilot-only",
        action="store_true",
        help="run only the preregistered deterministic five-ID encode pilot",
    )
    parser.add_argument(
        "--batch-reserve-seconds",
        type=int,
        default=DEFAULT_BATCH_RESERVE_SECONDS,
    )
    args = parser.parse_args()
    if args.batch_size != DEFAULT_BATCH_SIZE:
        raise ValueError(
            f"--batch-size must match S4_BENCH's production value "
            f"({DEFAULT_BATCH_SIZE})"
        )
    if not 60 <= args.max_runtime_seconds <= 3540:
        raise ValueError("--max-runtime-seconds must be in [60,3540]")
    if not 30 <= args.batch_reserve_seconds <= 300:
        raise ValueError("--batch-reserve-seconds must be in [30,300]")
    assert_kuo_host()
    args.central_ledger = validate_central_ledger(args.central_ledger)
    if not args.pilot_only and any(
        value is None
        for value in (
            args.official_table, args.metrics_dir, args.pilot_parity_summary,
        )
    ):
        raise ValueError(
            "full encode mode requires --official-table, --metrics-dir, "
            "and --pilot-parity-summary"
        )
    for name in (
        "manifest", "groups", "lineage", "data_dir", "s4_vit_dir",
        "harness_dir", "upstream_src",
    ):
        setattr(args, name, getattr(args, name).expanduser().resolve(strict=True))
    if args.s4_artifact_manifest is None:
        args.s4_artifact_manifest = default_s4_artifact_manifest_path(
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
    for name in ("cache_dir", "scratch_dir", "ledger", "central_ledger"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.scratch_dir.mkdir(parents=True, exist_ok=True)

    run_started = time.monotonic()
    run_started_utc = utc_now()
    run_id = (
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
        f"-slot{args.slot}-{os.getpid()}"
    )
    lock_dir = acquire_shared_gpu_slot(
        args.central_ledger,
        args.slot,
        agent="S7_P1",
        run_id=run_id,
        max_runtime_seconds=args.max_runtime_seconds,
    )
    budget_deadline = run_started + args.max_runtime_seconds
    restore_deadline = arm_slot_deadline(budget_deadline)
    done = []
    assigned = []
    slot_gpu_seconds = 0.0
    slot_forwards = 0
    status = "paused"
    try:
        sys.path.insert(0, str(args.harness_dir.resolve()))
        import s4_vit4ts as s4_runtime

        gate = assert_runtime_gate(s4_vit4ts=s4_runtime)
        records, excluded_ids = build_cohort_metadata(
            args.manifest, args.groups, args.lineage
        )
        manifest_rows = pd.read_csv(
            args.manifest, dtype={"id": str}
        ).set_index("id")
        selected = []
        for row in records:
            source = manifest_rows.loc[row["id"]]
            selected.append({
                **row,
                "source_file": Path(str(source["source_file"])).name,
                "series_length": int(source["T"]),
                "manifest_sha256": str(source["sha256"]),
            })
        lengths_by_id = {
            str(row["id"]): int(row["series_length"]) for row in selected
        }
        pilot_ids = set(deterministic_pilot_ids(selected, lengths_by_id))
        if args.pilot_only:
            work_selected = [
                row for row in selected if str(row["id"]) in pilot_ids
            ]
        else:
            work_selected = selected
        assigned = records_for_slot(
            work_selected,
            args.slot,
            pilot_ids=pilot_ids if args.pilot_only else None,
        )
        verify_artifact_ids = {str(row["id"]) for row in assigned}
        weights_path = args.weights.expanduser().resolve(strict=True)
        weight_sha = file_sha256(weights_path)
        runtime_versions = package_versions()
        code_dependencies = {
            "s4_nuisance.py": file_sha256(
                args.harness_dir / "s4_nuisance.py"
            ),
        }
        current_s4_code_sha = file_sha256(
            args.harness_dir / "s4_vit4ts.py"
        )
        s4_provenance = validate_s4_artifact_cohort(
            selected,
            args.s4_vit_dir,
            artifact_manifest_path=args.s4_artifact_manifest,
            expected_commit=args.expected_commit,
            expected_weight_sha256=weight_sha,
            expected_package_versions=runtime_versions,
            expected_code_dependencies=code_dependencies,
            verify_artifact_ids=verify_artifact_ids,
        )
        for row in selected:
            sid = str(row["id"])
            row["_s4_artifact_provenance"] = (
                s4_provenance["provenance_by_id"][sid]
            )
            row["_s7_runtime_s4_code_sha256"] = current_s4_code_sha
        encode_script_sha = file_sha256(Path(__file__).resolve())
        s7_module_shas = {
            "s7_p1_sha256": file_sha256(Path(__file__).with_name("s7_p1.py")),
            "token_cache_format_sha256": file_sha256(
                Path(__file__).with_name("token_cache_format.py")
            ),
        }
        expected_cache_meta = {
            str(row["id"]): {
                **{
                    "s4_bench_code_sha256":
                        s4_provenance["provenance_by_id"][
                            str(row["id"])
                        ]["code_sha256"],
                    "s4_bench_code_dependencies_sha256":
                        s4_provenance["provenance_by_id"][
                            str(row["id"])
                        ]["code_dependencies_sha256"],
                    "s4_artifact_manifest_sha256":
                        s4_provenance["artifact_manifest_sha256"],
                    "s4_artifact_sha256":
                        s4_provenance["provenance_by_id"][
                            str(row["id"])
                        ]["artifact_sha256"],
                    "s4_arm_profile":
                        s4_provenance["provenance_by_id"][
                            str(row["id"])
                        ]["arm_profile"],
                    "s4_manifest_status":
                        s4_provenance["provenance_by_id"][
                            str(row["id"])
                        ]["manifest_status"],
                    "s4_source_id":
                        s4_provenance["provenance_by_id"][
                            str(row["id"])
                        ]["source_id"],
                },
                "s4_bench_image_sha256":
                    s4_provenance["image_sha256_by_id"][str(row["id"])],
                "image_sha256":
                    s4_provenance["image_sha256_by_id"][str(row["id"])],
                "s4_vit4ts_sha256": current_s4_code_sha,
                "s7_encode_script_sha256": encode_script_sha,
                **s7_module_shas,
                "upstream_commit":
                    s4_provenance["provenance_by_id"][
                        str(row["id"])
                    ]["upstream_commit"],
                "s4_bench_upstream_commit":
                    s4_provenance["provenance_by_id"][
                        str(row["id"])
                    ]["upstream_commit"],
                "weights_sha256": weight_sha,
                "s4_bench_weights_sha256": weight_sha,
                "raw_series_sha256": str(manifest_rows.loc[row["id"]]["sha256"]),
                "encode_batch_size": args.batch_size,
                "memory_fraction": MEMORY_FRACTION,
                "package_versions": runtime_versions,
                "s4_scoring_blocks": s4_provenance[
                    "scoring_blocks_by_id"
                ][str(row["id"])],
                "s4_package_versions": s4_provenance[
                    "provenance_by_id"
                ][str(row["id"])]["package_versions"],
                "token_shape": [
                    max(0, (int(row["series_length"]) - 240) // 60 + 1),
                    225,
                    896,
                ],
                "n_views": max(
                    0, (int(row["series_length"]) - 240) // 60 + 1
                ),
                "view_starts": list(range(
                    0, int(row["series_length"]) - 240 + 1, 60
                )),
            }
            for row in selected
        }
        if not args.pilot_only:
            parity_inputs = parity_input_sha256(
                manifest=args.manifest,
                s4_artifact_manifest=args.s4_artifact_manifest,
                groups=args.groups,
                lineage=args.lineage,
                official_table=args.official_table,
                harness_dir=args.harness_dir,
                metrics_dir=args.metrics_dir,
            )
            pilot_token_meta = {}
            for sid in sorted(pilot_ids):
                expected = expected_cache_meta[sid]
                if not verified_existing(args.cache_dir, sid, expected=expected):
                    raise RuntimeError(
                        f"{sid}: full encode requires the current pilot token cache"
                    )
                token_path = stage7_token_path(args.cache_dir, sid)
                pilot_token_meta[sid] = json.loads(
                    token_path.with_name("meta.json").read_text()
                )
            validate_pilot_parity_summary(
                args.pilot_parity_summary,
                pilot_ids=pilot_ids,
                expected_input_sha256=parity_inputs,
                token_meta_by_id=pilot_token_meta,
            )
        unencoded = [
            candidate for candidate in selected
            if not verified_existing(
                args.cache_dir,
                str(candidate["id"]),
                expected=expected_cache_meta[str(candidate["id"])],
            )
        ]
        required_cache_bytes = sum(
            token_cache_upper_bound(
                max(0, (int(candidate["series_length"]) - 240) // 60 + 1)
            )
            for candidate in unencoded
        )
        assigned_unencoded = [
            candidate for candidate in assigned
            if not verified_existing(
                args.cache_dir,
                str(candidate["id"]),
                expected=expected_cache_meta[str(candidate["id"])],
            )
        ]
        max_slot_scratch = max(
            (
                max(0, (int(candidate["series_length"]) - 240) // 60 + 1)
                * (225 * 896 * 4 + 3 * 240 * 240 * 4)
                for candidate in assigned_unencoded
            ),
            default=0,
        )
        try:
            initial_disk_gate = reserve_disk_space(
                central_ledger=args.central_ledger,
                lock_dir=lock_dir,
                run_id=run_id,
                cache_dir=args.cache_dir,
                scratch_dir=args.scratch_dir,
                required_cache_bytes=required_cache_bytes,
                scratch_reserve_bytes=max_slot_scratch,
            )
        except RuntimeError as exc:
            disk_failure = {
                "agent": "S7_P1",
                "run_id": run_id,
                "slot": args.slot,
                "host": "kuo",
                "status": "deferred_disk_budget",
                "error": repr(exc),
                "required_cache_bytes": required_cache_bytes,
                "scratch_reserve_bytes": max_slot_scratch,
                "recorded_utc": utc_now(),
            }
            append_jsonl(args.ledger, disk_failure)
            append_jsonl(args.central_ledger, disk_failure)
            raise
        (
            torch, s4_vit4ts, _mu, model, preprocess, draw_image, upstream_commit,
            weight_sha, encoder_gate,
        ) = load_encoder(args)
        for row in assigned:
            sid = str(row["id"])
            if verified_existing(
                args.cache_dir, sid, expected=expected_cache_meta[sid]
            ):
                continue
            sid_key = hashlib.sha256(sid.encode("utf-8")).hexdigest()[:24]
            progress_path = (
                args.scratch_dir / "partial" / sid_key / "progress.json"
            )
            partial_array_path = (
                args.scratch_dir / "partial" / sid_key / "P.npy"
            )
            progress_before = read_progress(progress_path)
            n_views = max(0, (int(row["series_length"]) - 240) // 60 + 1)
            partial_expected = {
                "id": sid,
                "image_sha256": expected_cache_meta[sid]["image_sha256"],
                "raw_series_sha256": expected_cache_meta[sid][
                    "raw_series_sha256"
                ],
                "batch_size": args.batch_size,
                "s4_vit4ts_sha256": current_s4_code_sha,
                "s4_bench_code_sha256":
                    expected_cache_meta[sid]["s4_bench_code_sha256"],
                "s4_artifact_manifest_sha256":
                    expected_cache_meta[sid]["s4_artifact_manifest_sha256"],
                "s4_artifact_sha256":
                    expected_cache_meta[sid]["s4_artifact_sha256"],
                "s4_arm_profile":
                    expected_cache_meta[sid]["s4_arm_profile"],
                "upstream_commit": args.expected_commit,
                "weights_sha256": weight_sha,
                "s7_encode_script_sha256": encode_script_sha,
                **s7_module_shas,
                "package_versions": runtime_versions,
                "token_shape": [n_views, 225, 896],
            }
            valid_partial = (
                partial_array_path.is_file()
                and valid_partial_progress(
                    progress_before, partial_expected, n_views
                )
            )
            if valid_partial:
                try:
                    partial_array = np.load(
                        partial_array_path, mmap_mode="r", allow_pickle=False
                    )
                    valid_partial = (
                        partial_array.dtype == np.float32
                        and partial_array.shape == (n_views, 225, 896)
                    )
                    del partial_array
                except (OSError, ValueError):
                    valid_partial = False
            if valid_partial:
                prior_forwards = int(progress_before["next_view"])
                prior_gpu_seconds = float(
                    progress_before["encode_gpu_seconds"]
                )
            else:
                prior_forwards = 0
                prior_gpu_seconds = 0.0
            gate = assert_runtime_gate(
                current_pid=os.getpid(), s4_vit4ts=s4_runtime
            )
            if gate["host_available_gib"] < MIN_AVAILABLE_GIB:
                raise RuntimeError("available memory fell below 20 GiB mid-slot")
            if time.monotonic() + args.batch_reserve_seconds >= budget_deadline:
                append_jsonl(args.ledger, {
                    "agent": "S7_P1",
                    "run_id": run_id,
                    "id": sid,
                    "slot": args.slot,
                    "status": "deferred_slot_budget",
                    "utc": utc_now(),
                    "recorded_utc": utc_now(),
                })
                append_jsonl(args.central_ledger, {
                    "agent": "S7_P1",
                    "run_id": run_id,
                    "id": sid,
                    "slot": args.slot,
                    "status": "deferred_slot_budget",
                    "utc": utc_now(),
                    "recorded_utc": utc_now(),
                })
                break
            unencoded = [
                candidate for candidate in selected
                if not verified_existing(
                    args.cache_dir,
                    str(candidate["id"]),
                    expected=expected_cache_meta[str(candidate["id"])],
                )
            ]
            remaining_cache_bytes = sum(
                token_cache_upper_bound(
                    max(0, (int(candidate["series_length"]) - 240) // 60 + 1)
                )
                for candidate in unencoded
            )
            n_views = max(0, (int(row["series_length"]) - 240) // 60 + 1)
            current_token_bytes = n_views * 225 * 896 * 4
            current_render_bytes = n_views * 3 * 240 * 240 * 4
            partial_exists = valid_partial
            scratch_work_bytes = (
                current_render_bytes
                + (0 if partial_exists else current_token_bytes)
            )
            try:
                disk_gate = reserve_disk_space(
                    central_ledger=args.central_ledger,
                    lock_dir=lock_dir,
                    run_id=run_id,
                    cache_dir=args.cache_dir,
                    scratch_dir=args.scratch_dir,
                    required_cache_bytes=remaining_cache_bytes,
                    scratch_reserve_bytes=scratch_work_bytes,
                )
            except RuntimeError as exc:
                disk_failure = {
                    "agent": "S7_P1",
                    "run_id": run_id,
                    "id": sid,
                    "slot": args.slot,
                    "host": "kuo",
                    "status": "deferred_disk_budget",
                    "error": repr(exc),
                    "required_cache_bytes": remaining_cache_bytes,
                    "scratch_reserve_bytes": scratch_work_bytes,
                    "recorded_utc": utc_now(),
                }
                append_jsonl(args.ledger, disk_failure)
                append_jsonl(args.central_ledger, disk_failure)
                raise
            ledger_row = {
                "agent": "S7_P1",
                "run_id": run_id,
                "id": sid,
                "slot": args.slot,
                "pid": os.getpid(),
                "host": "kuo",
                "utc": utc_now(),
                "purpose": "S7-A1 float32 layer-12 token encode",
                "token_source": TOKEN_SOURCE,
                "status": "started",
                "n_forward": 0,
                "gpu_seconds": 0.0,
                "device": None,
                "started_utc": utc_now(),
                "runtime_gate": gate,
                "disk_gate": disk_gate,
                "code_sha256": encode_script_sha,
                "s4_vit4ts_sha256": current_s4_code_sha,
                "s4_artifact_manifest_sha256":
                    s4_provenance["artifact_manifest_sha256"],
                "s4_artifact_sha256":
                    s4_provenance["provenance_by_id"][sid][
                        "artifact_sha256"
                    ],
                "s4_arm_profile":
                    s4_provenance["provenance_by_id"][sid]["arm_profile"],
                "s4_bench_code_sha256":
                    s4_provenance["provenance_by_id"][sid]["code_sha256"],
                "s4_artifact_profile_counts":
                    s4_provenance["artifact_profile_counts"],
                "s4_artifact_provenance":
                    s4_provenance["provenance_by_id"],
                "weights_sha256": weight_sha,
                "inputs_sha256": {
                    "manifest": file_sha256(args.manifest),
                    "s4_artifact_manifest":
                        s4_provenance["artifact_manifest_sha256"],
                    "groups": file_sha256(args.groups),
                    "lineage": file_sha256(args.lineage),
                    "s4_artifact":
                        s4_provenance["provenance_by_id"][sid][
                            "artifact_sha256"
                        ],
                    "s4_nuisance": code_dependencies["s4_nuisance.py"],
                    "raw_series": str(manifest_rows.loc[sid]["sha256"]),
                },
                "initial_disk_gate": initial_disk_gate,
            }
            ledger_row["device"] = torch_device_name = (
                torch.cuda.get_device_name(0)
                if "torch" in locals() else "cuda"
            )
            append_jsonl(args.ledger, ledger_row)
            append_jsonl(args.central_ledger, ledger_row)
            try:
                attempt_forward_views = 0
                attempt_gpu_seconds = 0.0

                def record_forward_batch(
                    n_forward: int,
                    gpu_seconds: float,
                    view_start: int,
                    view_stop: int,
                    batch_status: str,
                ) -> None:
                    nonlocal attempt_forward_views, attempt_gpu_seconds
                    attempt_forward_views += int(n_forward)
                    attempt_gpu_seconds += float(gpu_seconds)
                    batch_row = {
                        "agent": "S7_P1",
                        "record_type": "forward_batch",
                        "run_id": run_id,
                        "id": sid,
                        "slot": args.slot,
                        "pid": os.getpid(),
                        "host": "kuo",
                        "purpose": "S7-A1 float32 layer-12 token encode",
                        "n_forward": int(n_forward),
                        "gpu_seconds": float(gpu_seconds),
                        "device": torch_device_name,
                        "code_sha256": encode_script_sha,
                        "code_sha256s": {
                            "s7_encoder": encode_script_sha,
                            **s7_module_shas,
                            "s4_vit4ts": current_s4_code_sha,
                            "s4_bench_artifact": s4_provenance[
                                "provenance_by_id"
                            ][sid]["code_sha256"],
                        },
                        "s4_artifact_sha256":
                            s4_provenance["provenance_by_id"][sid][
                                "artifact_sha256"
                            ],
                        "s4_arm_profile":
                            s4_provenance["provenance_by_id"][sid][
                                "arm_profile"
                            ],
                        "inputs_sha256": ledger_row["inputs_sha256"],
                        "view_start": int(view_start),
                        "view_stop": int(view_stop),
                        "status": batch_status,
                    }
                    append_jsonl(args.ledger, batch_row)
                    append_jsonl(args.central_ledger, batch_row)

                result = encode_one(
                    row, args, torch=torch, s4_vit4ts=s4_vit4ts,
                    model=model, preprocess=preprocess, draw_image=draw_image,
                    upstream_commit=upstream_commit, weight_sha=weight_sha,
                    slot_name=f"slot{args.slot}",
                    budget_deadline=budget_deadline,
                    forward_batch_callback=record_forward_batch,
                )
                if result is None:
                    progress = read_progress(progress_path)
                    current_forwards = int(progress.get("next_view", 0))
                    current_gpu_seconds = float(
                        progress.get("encode_gpu_seconds", 0.0)
                    )
                    slot_forwards += attempt_forward_views
                    slot_gpu_seconds += attempt_gpu_seconds
                    ledger_row.update({
                        "status": "paused_partial",
                        "completed_utc": utc_now(),
                        "runtime_gate": gate,
                        "n_forward_this_attempt": attempt_forward_views,
                        "cumulative_checkpointed_views": current_forwards,
                        "n_forward_this_slot": attempt_forward_views,
                        "gpu_seconds_this_attempt": attempt_gpu_seconds,
                        "cumulative_gpu_seconds": current_gpu_seconds,
                        "gpu_seconds_this_slot": max(
                            0.0, current_gpu_seconds - prior_gpu_seconds
                        ),
                    })
                    append_jsonl(args.ledger, ledger_row)
                    append_jsonl(args.central_ledger, ledger_row)
                    break
                ledger_row.update({
                    "status": "ok",
                    "completed_utc": utc_now(),
                    "n_views": result["n_views"],
                    "n_forward_this_attempt": attempt_forward_views,
                    "cumulative_checkpointed_views": int(result["n_views"]),
                    "n_forward_this_slot": attempt_forward_views,
                    "image_sha256": result["image_sha256"],
                    "token_sha256": result["token_sha256"],
                    "encode_gpu_seconds": result["encode_gpu_seconds"],
                    "series_wall_seconds": result["series_wall_seconds"],
                    "upstream_commit": upstream_commit,
                    "weights_sha256": weight_sha,
                    "s4_bench_code_sha256": result["s4_bench_code_sha256"],
                    "s4_vit4ts_sha256": result["s4_vit4ts_sha256"],
                    "s4_saved_token12_diagnostic":
                        result["s4_saved_token12_diagnostic"],
                    "gpu_seconds_this_attempt": attempt_gpu_seconds,
                    "cumulative_gpu_seconds": float(
                        result["encode_gpu_seconds"]
                    ),
                    "device": torch_device_name,
                })
                slot_forwards += attempt_forward_views
                slot_gpu_seconds += attempt_gpu_seconds
                done.append(result)
                print(json.dumps({
                    "event": "encoded",
                    "completed_this_slot": len(done),
                    "total_eligible": len(selected),
                    "assigned_to_slot": len(assigned),
                    **ledger_row,
                }, sort_keys=True), flush=True)
            except SlotDeadlineExceeded as exc:
                status = "paused"
                slot_forwards += attempt_forward_views
                slot_gpu_seconds += attempt_gpu_seconds
                ledger_row.update({
                    "status": "paused_slot_deadline",
                    "completed_utc": utc_now(),
                    "n_forward_this_attempt": attempt_forward_views,
                    "gpu_seconds_this_attempt": attempt_gpu_seconds,
                    "error": repr(exc),
                })
                append_jsonl(args.ledger, ledger_row)
                append_jsonl(args.central_ledger, ledger_row)
                break
            except Exception as exc:
                status = "failed"
                progress_after = read_progress(progress_path)
                if valid_partial_progress(
                    progress_after, partial_expected, n_views
                ):
                    checkpointed_forwards = int(progress_after["next_view"])
                    checkpointed_gpu_seconds = float(
                        progress_after["encode_gpu_seconds"]
                    )
                else:
                    checkpointed_forwards = prior_forwards
                    checkpointed_gpu_seconds = prior_gpu_seconds
                slot_forwards += attempt_forward_views
                slot_gpu_seconds += attempt_gpu_seconds
                ledger_row.update({
                    "status": "failed",
                    "completed_utc": utc_now(),
                    "n_forward_this_attempt": attempt_forward_views,
                    "cumulative_checkpointed_views": checkpointed_forwards,
                    "n_forward_this_slot": attempt_forward_views,
                    "gpu_seconds_this_attempt": attempt_gpu_seconds,
                    "cumulative_gpu_seconds": checkpointed_gpu_seconds,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                })
                append_jsonl(args.ledger, ledger_row)
                append_jsonl(args.central_ledger, ledger_row)
                raise
            append_jsonl(args.ledger, ledger_row)
            append_jsonl(args.central_ledger, ledger_row)
        assigned_complete = all(
            verified_existing(
                args.cache_dir,
                str(row["id"]),
                expected=expected_cache_meta[str(row["id"])],
            )
            for row in assigned
        )
        status = (
            "pilot_complete"
            if args.pilot_only and len(assigned) == len(pilot_ids)
            and assigned_complete
            else "complete" if assigned_complete else "paused"
        )
    except SlotDeadlineExceeded as exc:
        status = "paused"
        timeout_row = {
            "agent": "S7_P1",
            "run_id": run_id,
            "slot": args.slot,
            "pid": os.getpid(),
            "status": "paused_slot_deadline",
            "error": repr(exc),
            "utc": utc_now(),
        }
        append_jsonl(args.ledger, timeout_row)
        append_jsonl(args.central_ledger, timeout_row)
    except Exception:
        status = "failed"
        raise
    finally:
        summary = {
            "agent": "S7_P1",
            "run_id": run_id,
            "slot": args.slot,
            "pid": os.getpid(),
            "status": status,
            "utc": utc_now(),
            "started_utc": run_started_utc,
            "ended_utc": utc_now(),
            "slot_wall_seconds": time.monotonic() - run_started,
            "n_newly_encoded": len(done),
            "n_assigned_ids": len(assigned) if "assigned" in locals() else None,
            "pilot_only": bool(args.pilot_only),
            "pilot_ids": (
                sorted(pilot_ids) if "pilot_ids" in locals() else None
            ),
            "total_forward_views_this_slot": int(slot_forwards),
            "total_gpu_seconds_this_slot": float(slot_gpu_seconds),
            "device": (
                torch.cuda.get_device_name(0)
                if "torch" in locals() else None
            ),
            "gpu_seconds_completed_series_cumulative": float(sum(
                row["encode_gpu_seconds"] for row in done
            )),
            "n_lineage_excluded_ids": len(excluded_ids) if "excluded_ids" in locals() else None,
            "runtime_policy": {
                "memory_fraction": MEMORY_FRACTION,
                "minimum_available_gib": MIN_AVAILABLE_GIB,
                "maximum_gpu_processes": MAX_GPU_PROCESSES,
                "runtime_gate_at_start": locals().get("gate"),
                "encoder_gate": locals().get("encoder_gate"),
                "s4_artifact_provenance": locals().get("s4_provenance"),
            },
        }
        try:
            append_jsonl(args.ledger, summary)
            append_jsonl(args.central_ledger, summary)
        finally:
            try:
                update_slot_reservation(
                    lock_dir,
                    run_id=run_id,
                    scratch_reserve_bytes=0,
                    scratch_device=int(os.stat(args.scratch_dir).st_dev),
                )
            except (OSError, RuntimeError, ValueError, KeyError):
                pass
            release_shared_gpu_slot(lock_dir, run_id=run_id)
            restore_deadline()
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0 if status in {"paused", "complete", "pilot_complete"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
