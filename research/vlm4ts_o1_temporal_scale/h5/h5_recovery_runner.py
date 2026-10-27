"""Separately sealed numerics-recovery runner; no execution currently authorized.

The module's default CLI path is inert. A private run requires an external
owner grant, an immutable pushed source seal, one permanent claim, and all
five no-label barriers before the pinned H4 label loader can be imported.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import numbers
import os
import pathlib
import resource
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

CPU_THREADS = 4
for _thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_env] = str(CPU_THREADS)

import numpy as np


HERE = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[2]
PROJECT_PREFIX = "research/vlm4ts_o1_temporal_scale"

PROTOCOL_RELATIVE_PATH = f"{PROJECT_PREFIX}/h5/H5_NUMERICS_RECOVERY_PROTOCOL.md"
OLD_PROTOCOL_RELATIVE_PATH = f"{PROJECT_PREFIX}/h5/H5_CPU_PROTOCOL.md"
SEAL_RELATIVE_PATH = f"{PROJECT_PREFIX}/h5/H5_NUMERICS_RECOVERY_SEAL.json"
VERIFICATION_RELATIVE_PATH = f"{PROJECT_PREFIX}/h5/H5_NUMERICS_RECOVERY_VERIFICATION.md"
METHOD_RELATIVE_PATH = f"{PROJECT_PREFIX}/h5/H5_METHOD_CANDIDATES.md"
PLAN_RELATIVE_PATH = f"{PROJECT_PREFIX}/h5/H5_RUNNER_IMPLEMENTATION_PLAN.md"
PROTOCOL_PATH = PROJECT_ROOT / PROTOCOL_RELATIVE_PATH
SEAL_PATH = PROJECT_ROOT / SEAL_RELATIVE_PATH
H4_SEAL_RELATIVE_PATH = f"{PROJECT_PREFIX}/h4/H4_CPU_SEAL.json"
H4_HARNESS_RELATIVE_PATH = f"{PROJECT_PREFIX}/h4/h4_cpu_harness.py"
H4_SEAL_PATH = PROJECT_ROOT / H4_SEAL_RELATIVE_PATH
H4_HARNESS_PATH = PROJECT_ROOT / H4_HARNESS_RELATIVE_PATH

SOURCE_ROOT = pathlib.Path("/home/p76141495/vlm4ts_phase_r")
UPSTREAM_ROOT = SOURCE_ROOT / "VLM4TS"
CACHE_ROOT = SOURCE_ROOT / "g2_p0_cache"
RUN_CLAIM_PATH = SOURCE_ROOT / "h5_cpu_numerics_recovery_once.claim"

REMOTE_URL = "https://github.com/kuo1234/time-series-research-discovery.git"
REMOTE_BRANCH = "research/vlm4ts-o1-temporal-scale"
REMOTE_REF = f"refs/heads/{REMOTE_BRANCH}"
AUTH_SCHEMA = "o1-h5-numerics-recovery-authorization-v1"
SEAL_SCHEMA = "o1-h5-numerics-recovery-seal-v1"
H4_SEAL_SCHEMA = "o1-h4-cpu-seal-v1"
WALL_CAP_SECONDS = 900
KILL_GRACE_SECONDS = 10
INITIAL_ANCHOR_VIEWS = 8
EXPECTED_CACHE_COUNT = 5
REQUIRED_ARM_NAMES = frozenset({
    "COARSE", "B", "G3", "G3m", "G4", "GATE_OPEN", "BRANCH_ONLY",
    "S10", "P5", "UNIFORM10", "RANDOM10", "GREEDY", "OR", "MAX_E16",
    "REP_RAW", "REP_E7", "REP_E16", "CON_E16", "REP_SCAN", "CON_SCAN",
    "HYSTERESIS", "HARD_NMS", "SOFT_NMS",
})
REQUIRED_ALERT_KEYS = frozenset({
    "raw_0.01", "ewma_0.01", "raw_0.1", "ewma_0.1", "raw_0.001", "ewma_0.001",
})
REQUIRED_COVERAGE_MASKS = frozenset({
    "B", "B_ACQUIRED", "B_ANCHOR_ELIGIBLE", "B_ADMITTED",
    "G3", "G3_ANCHOR_ELIGIBLE", "G3_ADMITTED",
    "G3m", "G3m_ANCHOR_ELIGIBLE", "G3m_ADMITTED",
    "G4", "GATE_OPEN", "BRANCH_ONLY",
    "S10", "P5", "UNIFORM10", "RANDOM10", "GREEDY", "OR",
    "HYSTERESIS", "HARD_NMS", "SOFT_NMS",
})

SERIES = (
    "A3Benchmark-TS2",
    "A3Benchmark-TS4",
    "A3Benchmark-TS5",
    "A3Benchmark-TS13",
    "A3Benchmark-TS23",
)
SERIES_SET = frozenset(SERIES)

# The source list is deliberately fixed. The seal file itself is excluded to
# avoid a self-hash; its bytes are instead bound by the external grant and Git.
REQUIRED_SEAL_FILES = frozenset({
    *{f"{PROJECT_PREFIX}/h5/{name}" for name in (
        "H5_NUMERICS_ROOT_CAUSE.md", "H5_RUNNER_SEAL.json", "H5_CPU_SEAL.json",
        "H5_RUNNER_PROTOCOL.md", "H5_RUNNER_VERIFICATION.md",
        "H5_CPU_KILL_RESULT.md", "h5_recovery_runner.py", "test_h5_recovery_runner.py",
        "h5_recovery_scoring.py", "test_h5_recovery_scoring.py",
        "h5_recovery_policy.py", "test_h5_recovery_policy.py",
        "h5_recovery_numerics.py", "test_h5_recovery_numerics.py",
        "test_h5_recovery_integration.py",
        "results_cpu_kill/one_run_claim.json", "results_cpu_kill/owner_authorization.json",
        "results_cpu_kill/run_manifest.json", "results_cpu_kill/partial_failure.json",
        "results_cpu_kill/TRANSFER_SHA256.json",
        "results_cpu_kill/h5_cpu_8f90a96.stdout.log",
        "results_cpu_kill/h5_cpu_8f90a96.stderr.log",
        "results_cpu_kill/h5_cpu_8f90a96.exit_code.txt",
    )},
    f"{PROJECT_PREFIX}/h5/H5_METHOD_CANDIDATES.md",
    f"{PROJECT_PREFIX}/h5/H5_CPU_PROTOCOL.md",
    f"{PROJECT_PREFIX}/h5/H5_NUMERICS_RECOVERY_PROTOCOL.md",
    f"{PROJECT_PREFIX}/h5/H5_RUNNER_IMPLEMENTATION_PLAN.md",
    f"{PROJECT_PREFIX}/h5/H5_NUMERICS_RECOVERY_VERIFICATION.md",
    f"{PROJECT_PREFIX}/h5/h5_cpu_contracts.py",
    f"{PROJECT_PREFIX}/h5/test_h5_cpu_contracts.py",
    f"{PROJECT_PREFIX}/h5/h5_mock_fixtures.json",
    f"{PROJECT_PREFIX}/h5/h5_policy.py",
    f"{PROJECT_PREFIX}/h5/test_h5_policy.py",
    f"{PROJECT_PREFIX}/h5/h5_scoring.py",
    f"{PROJECT_PREFIX}/h5/test_h5_scoring.py",
    f"{PROJECT_PREFIX}/h5/h5_cpu_runner.py",
    f"{PROJECT_PREFIX}/h5/test_h5_cpu_runner.py",
    f"{PROJECT_PREFIX}/h5/h5_evaluation.py",
    f"{PROJECT_PREFIX}/h5/test_h5_evaluation.py",
    f"{PROJECT_PREFIX}/g2/g2_p0_harness.py",
    f"{PROJECT_PREFIX}/g2/g2_fc_harness.py",
    f"{PROJECT_PREFIX}/h3/inventory.json",
    H4_HARNESS_RELATIVE_PATH,
    H4_SEAL_RELATIVE_PATH,
})

H4_REQUIRED_PIN_FILES = frozenset({
    f"{PROJECT_PREFIX}/h4/H4_CPU_PROTOCOL.md",
    H4_HARNESS_RELATIVE_PATH,
    f"{PROJECT_PREFIX}/h4/test_h4_cpu_harness.py",
    f"{PROJECT_PREFIX}/h4/test_h4_barriers.py",
    f"{PROJECT_PREFIX}/h4/mock_fixtures.json",
    f"{PROJECT_PREFIX}/h3/inventory.json",
    f"{PROJECT_PREFIX}/g2/g2_p0_harness.py",
    f"{PROJECT_PREFIX}/g2/g2_fc_harness.py",
})

TECH_BLOCKED_EXIT = 3
DOMAIN_STOP_EXIT = 4
SUCCESS_EXIT = 0
P0_SOURCE_SHA256 = "8f66b96a61401f72873ece58b63a60d43d9d708db486e01f974b7dcbd54e0954"
P0_PARITY_TOLERANCE = 1e-6
REQUIRED_PARITY_CHECKS = frozenset({
    "branch_large_before_fusion",
    "branch_mid_before_fusion",
    "branch_patch_before_fusion",
    "fused_before_resize",
    "fused_after_resize",
    "official_window_vector",
    "pixel_to_time_projection",
})

_COUNTER_KEYS = (
    "verify_actions",
    "anchor_j_count",
    "pair_verified_components",
    "fine_added_intervals",
)
_INDEX_LIST_KEYS = frozenset({
    "k10", "k10_priority", "paid_views", "verified_anchors", "possible_views",
    "view_indices", "candidate_views", "s10", "p5", "initial_views",
    "memory_positions", "excluded_indices", "eligible_pool", "eligible_origins",
    "anchor_views", "selected_views", "original_k10", "acquired_views",
    "paid_views_before", "fixed_views",
})
_INDEX_LIST_CONTAINERS = frozenset({"views", "view_sets"})
_SHAPE_LIST_KEYS = frozenset({"shape", "tensor_shape", "map_shape", "vector_shape"})


class AuthorizationError(RuntimeError):
    """Raised before output, claim, or private inputs when authorization fails."""


class RunBlocked(RuntimeError):
    """A technical barrier failed; the consumed claim is permanent."""


class DomainStop(RuntimeError):
    """A protocol-defined terminal stop that is distinct from a technical error."""

    def __init__(self, status: str, message: str, summary: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.summary = dict(summary or {})


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value)
    )


def _is_git_sha(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 40
        and all(ch in "0123456789abcdef" for ch in value)
    )


def validate_authorization(
    auth: Mapping[str, Any],
    protocol_sha256: str,
    seal_sha256: str,
    current_head_sha: str,
) -> None:
    if auth.get("schema_version") != AUTH_SCHEMA or auth.get("authorized") is not True:
        raise AuthorizationError("explicit H5 run authorization is absent or has the wrong schema")
    authorization_id = auth.get("authorization_id")
    if not isinstance(authorization_id, str) or not authorization_id.strip():
        raise AuthorizationError("authorization_id is required")
    owner_text = auth.get("owner_authorization_text")
    if not isinstance(owner_text, str) or not owner_text.strip():
        raise AuthorizationError("owner authorization text is required")
    for name, value in (
        ("protocol_sha256", auth.get("protocol_sha256")),
        ("seal_sha256", auth.get("seal_sha256")),
    ):
        if not _is_sha256(value):
            raise AuthorizationError(f"{name} must be a lowercase SHA-256 digest")
    if auth.get("protocol_sha256") != protocol_sha256 or auth.get("seal_sha256") != seal_sha256:
        raise AuthorizationError("runner protocol or seal bytes do not match the separate authorization")

    expected = auth.get("expected_git_head_sha")
    pushed = auth.get("remotely_pushed_commit_sha")
    if not _is_git_sha(expected) or expected != pushed or expected != current_head_sha:
        raise AuthorizationError("local, preregistered, and remotely pushed commit SHAs must match")
    if auth.get("remote_branch") != REMOTE_BRANCH:
        raise AuthorizationError("authorization names a branch outside the fixed H5 research branch")
    if auth.get("series_ids") != list(SERIES):
        raise AuthorizationError("authorization must name the exact fixed five-series allowlist")
    watchdog = auth.get("watchdog")
    if (
        not isinstance(watchdog, Mapping)
        or set(watchdog) != {"term_seconds", "kill_after_seconds"}
        or type(watchdog.get("term_seconds")) is not int
        or type(watchdog.get("kill_after_seconds")) is not int
        or watchdog.get("term_seconds") != WALL_CAP_SECONDS
        or watchdog.get("kill_after_seconds") != KILL_GRACE_SECONDS
    ):
        raise AuthorizationError("grant must require the fixed 900-second TERM and 10-second KILL watchdog")


def _run_git(*args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except Exception as exc:
        raise AuthorizationError(f"Git source-seal check failed: {type(exc).__name__}") from exc
    return completed.stdout.strip()


def _git_head_bytes(relative_path: str) -> bytes:
    try:
        return subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "show", f"HEAD:{relative_path}"],
            check=True,
            capture_output=True,
            timeout=15,
        ).stdout
    except Exception as exc:
        raise AuthorizationError(f"sealed source is absent from committed HEAD: {relative_path}") from exc


def _read_live_seal() -> dict[str, Any]:
    try:
        payload = json.loads(SEAL_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AuthorizationError("H5 runner seal is missing or invalid JSON") from exc
    if not isinstance(payload, dict):
        raise AuthorizationError("H5 runner seal must be a JSON object")
    return payload


def _verify_h4_pin() -> dict[str, Any]:
    """Verify the immutable H4 seal and every source it pins, without editing it."""
    try:
        h4_seal_bytes = H4_SEAL_PATH.read_bytes()
        h4_seal = json.loads(h4_seal_bytes)
    except Exception as exc:
        raise AuthorizationError("pinned H4 seal is missing or invalid JSON") from exc
    if not isinstance(h4_seal, dict) or h4_seal.get("schema_version") != H4_SEAL_SCHEMA:
        raise AuthorizationError("pinned H4 seal has an unsupported schema")
    files = h4_seal.get("files")
    if not isinstance(files, dict) or set(files) != H4_REQUIRED_PIN_FILES:
        raise AuthorizationError("pinned H4 source list differs from its fixed seal")
    for relative, expected in files.items():
        if not _is_sha256(expected):
            raise AuthorizationError(f"pinned H4 digest is malformed: {relative}")
        path = PROJECT_ROOT / relative
        try:
            current = path.read_bytes()
        except Exception as exc:
            raise AuthorizationError(f"pinned H4 source is absent: {relative}") from exc
        committed = _git_head_bytes(relative)
        if current != committed or _sha256_bytes(current) != expected:
            raise AuthorizationError(f"pinned H4 source bytes differ from its immutable seal: {relative}")
    if h4_seal.get("expected_upstream_ref") != "0be0fc5":
        raise AuthorizationError("pinned H4 seal names an unexpected upstream source")
    return h4_seal


def _run_remote_head() -> str:
    try:
        completed = subprocess.run(
            ["git", "ls-remote", REMOTE_URL, REMOTE_REF],
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except Exception as exc:
        raise AuthorizationError("cannot verify the canonical pushed H5 research branch") from exc
    rows = [line.split() for line in completed.stdout.splitlines() if line.strip()]
    if len(rows) != 1 or len(rows[0]) < 2 or rows[0][1] != REMOTE_REF or not _is_git_sha(rows[0][0]):
        raise AuthorizationError("canonical remote branch did not return exactly one valid ref")
    return rows[0][0]


def _validate_cache_seal(seal: Mapping[str, Any], h4_seal: Mapping[str, Any]) -> None:
    expected = seal.get("expected_cache_sha256")
    h4_expected = h4_seal.get("expected_cache_sha256")
    if not isinstance(expected, Mapping) or set(expected) != SERIES_SET:
        raise AuthorizationError("runner seal must pin cache hashes for exactly the fixed five series")
    if not isinstance(h4_expected, Mapping) or set(h4_expected) != SERIES_SET:
        raise AuthorizationError("pinned H4 seal does not contain exactly five expected cache hashes")
    if any(not _is_sha256(expected[series]) for series in SERIES):
        raise AuthorizationError("runner seal contains a malformed cache digest")
    if dict(expected) != dict(h4_expected):
        raise AuthorizationError("runner cache pins differ from the unchanged H4 cache inventory")


def verify_committed_seal(auth_path: pathlib.Path | str) -> tuple[dict[str, Any], str, str, str]:
    """Verify grant and immutable source before output, claim, or private-root checks."""
    grant_path = pathlib.Path(auth_path)
    try:
        auth = json.loads(grant_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise AuthorizationError("separate owner authorization JSON is missing or unreadable") from exc
    if not isinstance(auth, dict):
        raise AuthorizationError("authorization JSON must be an object")
    if not PROTOCOL_PATH.is_file() or not SEAL_PATH.is_file():
        raise AuthorizationError("live H5 runner protocol or seal is missing")
    try:
        protocol_bytes = PROTOCOL_PATH.read_bytes()
        seal_bytes = SEAL_PATH.read_bytes()
        seal = json.loads(seal_bytes)
    except Exception as exc:
        raise AuthorizationError("live H5 runner protocol or seal is unreadable") from exc
    if not isinstance(seal, dict) or seal.get("schema_version") != SEAL_SCHEMA:
        raise AuthorizationError("H5 runner seal has an unsupported schema")
    files = seal.get("files")
    if not isinstance(files, dict) or set(files) != REQUIRED_SEAL_FILES:
        raise AuthorizationError("H5 runner seal must bind the exact fixed source list")
    for relative, expected in files.items():
        if not _is_sha256(expected):
            raise AuthorizationError(f"runner seal contains a malformed source digest: {relative}")

    current_head = _run_git("rev-parse", "HEAD")
    validate_authorization(auth, _sha256_bytes(protocol_bytes), _sha256_bytes(seal_bytes), current_head)
    branch = _run_git("branch", "--show-current")
    if branch != REMOTE_BRANCH:
        raise AuthorizationError("checkout is not on the fixed H5 research branch")
    if _run_git("status", "--porcelain", "--untracked-files=no"):
        raise AuthorizationError("tracked worktree must be clean at the sealed H5 commit")

    # The seal itself is not in its files map, so bind it directly to HEAD.
    if seal_bytes != _git_head_bytes(SEAL_RELATIVE_PATH):
        raise AuthorizationError("working runner seal bytes differ from committed HEAD")
    for relative, expected in files.items():
        path = PROJECT_ROOT / relative
        try:
            current = path.read_bytes()
        except Exception as exc:
            raise AuthorizationError(f"sealed source is absent from working tree: {relative}") from exc
        committed = _git_head_bytes(relative)
        if current != committed or _sha256_bytes(current) != expected:
            raise AuthorizationError(f"working bytes differ from the sealed commit: {relative}")

    h4_seal = _verify_h4_pin()
    _validate_cache_seal(seal, h4_seal)
    remote_sha = _run_remote_head()
    if remote_sha != current_head:
        raise AuthorizationError("canonical remote branch head differs from local committed head")
    if seal.get("schema_version") != SEAL_SCHEMA:
        raise AuthorizationError("H5 runner seal schema changed during verification")
    return auth, current_head, _sha256_bytes(protocol_bytes), _sha256_bytes(seal_bytes)


def _json_safe(
    value: Any,
    *,
    key: str | None = None,
    depth: int = 0,
    allow_index_list: bool = False,
) -> Any:
    """Validate metadata structurally; never serialize numeric arrays or vectors."""
    if depth > 16:
        raise RunBlocked("metadata nesting exceeds the fixed JSON summary depth")
    lowered = key.lower() if isinstance(key, str) else ""
    value_type = type(value)
    type_module = getattr(value_type, "__module__", "")
    type_name = getattr(value_type, "__name__", "")
    if type_module.startswith("numpy"):
        if type_name == "ndarray":
            raise RunBlocked("numeric arrays cannot be serialized into runner metadata")
        item = getattr(value, "item", None)
        if callable(item):
            value = item()
    if (hasattr(value, "shape") and hasattr(value, "dtype")) or type_module.startswith("torch"):
        raise RunBlocked("numeric arrays cannot be serialized into runner metadata")
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            raise RunBlocked("non-finite metadata scalars cannot be serialized")
        return number
    if isinstance(value, pathlib.Path):
        return str(value)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for child_key, child in value.items():
            if not isinstance(child_key, str):
                raise RunBlocked("metadata mappings must use string keys")
            child_index_list = (
                child_key in _INDEX_LIST_KEYS
                or child_key in _SHAPE_LIST_KEYS
                or child_key.endswith("_shape")
                or lowered in _INDEX_LIST_CONTAINERS
                or allow_index_list
            )
            result[child_key] = _json_safe(
                child,
                key=child_key,
                depth=depth + 1,
                allow_index_list=child_index_list,
            )
        return result
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        if isinstance(value, (set, frozenset)):
            items = sorted(items, key=lambda item: str(item))
        if len(items) > 512:
            raise RunBlocked("metadata lists exceed the fixed summary limit")
        if items and all(isinstance(item, numbers.Integral) and not isinstance(item, bool) for item in items):
            permitted = (
                allow_index_list
                or lowered in _INDEX_LIST_KEYS
                or lowered in _SHAPE_LIST_KEYS
                or lowered.endswith("_shape")
            )
            if not permitted:
                raise RunBlocked("integer metadata lists are limited to fixed indices and shapes")
            return [int(item) for item in items]
        if any(isinstance(item, numbers.Real) and not isinstance(item, numbers.Integral) for item in items):
            raise RunBlocked("numeric arrays cannot be serialized; preserve derived values as named scalar fields")
        return [
            _json_safe(item, depth=depth + 1)
            for item in items
        ]
    raise RunBlocked(f"unsupported non-metadata value cannot be serialized: {type_name or type(value).__name__}")


def _safe_record(record: Any) -> dict[str, Any]:
    safe = _json_safe(record)
    if not isinstance(safe, dict):
        raise RunBlocked("runner metadata record must be a JSON mapping")
    return safe


def _compact_prelabel_result(result: Mapping[str, Any]) -> dict[str, Any]:
    status = result.get("prelabel_status")
    if not isinstance(status, str) or not status:
        raise RunBlocked("series result is missing its prelabel status")
    summary = result.get("prelabel_summary")
    if not isinstance(summary, Mapping):
        raise RunBlocked("series result is missing its no-label counter summary")
    nested_status = summary.get("prelabel_status")
    if nested_status is not None and nested_status != status:
        raise RunBlocked("top-level and nested prelabel statuses disagree")
    counters: dict[str, int] = {}
    for key in _COUNTER_KEYS:
        value = summary.get(key)
        if type(value) is not int or value < 0:
            raise RunBlocked(f"series prelabel summary requires a nonnegative integer {key}")
        counters[key] = value
    policies = result.get("policies")
    if not isinstance(policies, Mapping) or not isinstance(policies.get("G3m"), Mapping):
        raise RunBlocked("series result is missing the fixed G3m comparison status")
    safe_summary = _safe_record(summary)
    safe_summary.update(counters)
    safe_policies = _safe_record(policies)
    return {
        "prelabel_status": status,
        "prelabel_summary": safe_summary,
        "policies": safe_policies,
    }


def _g3m_status(summary: Mapping[str, Any]) -> str | None:
    policies = summary.get("policies")
    if not isinstance(policies, Mapping):
        return None
    g3m = policies.get("G3m")
    if not isinstance(g3m, Mapping):
        return None
    status = g3m.get("status")
    return status if isinstance(status, str) else None


def _validate_control_bundle(result: Mapping[str, Any], expected_T: int, series: str) -> dict[str, Any]:
    """Check every frozen arm and mask while labels are still closed."""
    if type(result.get("T")) is not int or result.get("T") != expected_T:
        raise RunBlocked(f"policy output time length differs from preflight for {series}")
    arms = result.get("arms")
    if not isinstance(arms, Mapping) or set(arms) != REQUIRED_ARM_NAMES:
        raise RunBlocked(f"policy output does not contain the exact fixed 23-arm roster for {series}")
    alerts_checked = 0
    for name in sorted(REQUIRED_ARM_NAMES):
        arm = arms[name]
        if not isinstance(arm, Mapping):
            raise RunBlocked(f"{series}/{name}: arm output is not a mapping")
        for field in ("raw", "post"):
            values = np.asarray(arm.get(field))
            if values.shape != (expected_T,) or values.dtype.kind != "f" or not np.isfinite(values).all():
                raise RunBlocked(f"{series}/{name}: {field} score is not finite full-length float output")
        observed = np.asarray(arm.get("observed_mask"))
        fine = np.asarray(arm.get("fine"))
        if observed.shape != (expected_T,) or observed.dtype != np.dtype(bool):
            raise RunBlocked(f"{series}/{name}: observed mask is not an exact full-length boolean vector")
        if fine.shape != (expected_T,) or fine.dtype.kind != "f" or np.isinf(fine).any():
            raise RunBlocked(f"{series}/{name}: fine vector is not a finite-or-missing full-length float vector")
        if not np.isfinite(fine[observed]).all() or not np.isnan(fine[~observed]).all():
            raise RunBlocked(f"{series}/{name}: fine values do not exactly match observed support")
        alerts = arm.get("alerts")
        if not isinstance(alerts, Mapping) or set(alerts) != REQUIRED_ALERT_KEYS:
            raise RunBlocked(f"{series}/{name}: fixed six phase/alpha alert masks are incomplete")
        for alert_name, alert in alerts.items():
            array = np.asarray(alert)
            if array.shape != (expected_T,) or array.dtype != np.dtype(bool):
                raise RunBlocked(f"{series}/{name}/{alert_name}: alert mask is not full-length boolean output")
            alerts_checked += 1

    policies = result.get("policies")
    if not isinstance(policies, Mapping) or set(policies) != REQUIRED_ARM_NAMES:
        raise RunBlocked(f"policy metadata does not contain all fixed controls for {series}")
    coverage_masks = result.get("coverage_masks")
    if not isinstance(coverage_masks, Mapping) or set(coverage_masks) != REQUIRED_COVERAGE_MASKS:
        raise RunBlocked(f"policy output does not contain the exact fixed coverage-mask roster for {series}")
    for name in sorted(REQUIRED_COVERAGE_MASKS):
        mask = np.asarray(coverage_masks[name])
        if mask.shape != (expected_T,) or mask.dtype != np.dtype(bool):
            raise RunBlocked(f"{series}/{name}: coverage mask is not full-length boolean output")
    return {
        "status": "PASS",
        "time_length": expected_T,
        "arm_count": len(arms),
        "alert_masks_checked": alerts_checked,
        "coverage_masks_checked": len(coverage_masks),
    }


def _global_prelabel_gate(scored: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    if not isinstance(scored, Mapping) or set(scored) != SERIES_SET:
        raise RunBlocked("all five fixed series must finish their no-label policy stage")
    compact: dict[str, dict[str, Any]] = {}
    totals = {key: 0 for key in _COUNTER_KEYS}
    statuses: dict[str, str] = {}
    identification_blocked = False
    per_series_action_status_mismatch: list[str] = []

    for series in SERIES:
        result = scored[series]
        if not isinstance(result, Mapping):
            raise RunBlocked(f"no-label series output is invalid: {series}")
        summary = _compact_prelabel_result(result)
        compact[series] = summary
        status = summary["prelabel_status"]
        statuses[series] = status
        if status in {"NOT_COMPARABLE", "H5_IDENTIFICATION_BLOCKED"}:
            identification_blocked = True
        elif status not in {"PASS", "COMPLETE", "H5_NO_ACTION_FOR_SERIES"}:
            raise RunBlocked(f"unexpected prelabel status for {series}: {status}")
        if _g3m_status(summary) == "NOT_COMPARABLE":
            identification_blocked = True
        for key in _COUNTER_KEYS:
            totals[key] += summary["prelabel_summary"][key]
        verify_count = summary["prelabel_summary"]["verify_actions"]
        if verify_count == 0 and status != "H5_NO_ACTION_FOR_SERIES":
            per_series_action_status_mismatch.append(series)
        if verify_count > 0 and status == "H5_NO_ACTION_FOR_SERIES":
            per_series_action_status_mismatch.append(series)

    no_label_summary: dict[str, Any] = {
        "schema_version": "o1-h5-no-label-preflight-v1",
        "status": "PASS",
        "stage": "global_prelabel_action_comparability_no_increment_gate",
        "series": compact,
        "series_statuses": statuses,
        "totals": totals,
        "labels_read": 0,
        "new_encodes": 0,
        "retry_allowed": False,
    }
    if identification_blocked:
        no_label_summary["status"] = "H5_IDENTIFICATION_BLOCKED"
        raise DomainStop(
            "H5_IDENTIFICATION_BLOCKED",
            "a matched-count G3m trace is not comparable; labels remain NOT_ASSESSED",
            no_label_summary,
        )
    if per_series_action_status_mismatch:
        raise RunBlocked(
            "per-series verify counts and no-action statuses disagree: "
            + ", ".join(per_series_action_status_mismatch)
        )
    if totals["verify_actions"] == 0 or totals["anchor_j_count"] == 0:
        no_label_summary["status"] = "H5_NO_ACTION"
        raise DomainStop(
            "H5_NO_ACTION",
            "the fixed five-series batch has no paid verification action or no anchor J; labels remain NOT_ASSESSED",
            no_label_summary,
        )
    if totals["pair_verified_components"] == 0 or totals["fine_added_intervals"] == 0:
        no_label_summary["status"] = "H5_NO_INCREMENT"
        raise DomainStop(
            "H5_NO_INCREMENT",
            "the fixed five-series batch has no pair-VERIFIED component or no fine-added interval; labels remain NOT_ASSESSED",
            no_label_summary,
        )
    return no_label_summary


def _atomic_write_json(path: pathlib.Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    data = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _write_json(path: pathlib.Path, payload: Mapping[str, Any]) -> None:
    safe = _safe_record(payload)
    _atomic_write_json(path, safe)


def _update_run_marker(marker_path: pathlib.Path, updates: Mapping[str, Any]) -> None:
    try:
        payload = json.loads(marker_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RunBlocked("permanent one-run claim became unreadable") from exc
    if not isinstance(payload, dict):
        raise RunBlocked("permanent one-run claim is not a JSON object")
    payload.update(_safe_record(updates))
    _atomic_write_json(marker_path, payload)


def _validate_output_path(output: pathlib.Path | str) -> pathlib.Path:
    path = pathlib.Path(output)
    if not path.name:
        raise RunBlocked("output path must name a fresh directory")
    if path.exists() or path.is_symlink():
        raise RunBlocked("output directory already exists; one-run output is never reused")
    if not path.parent.is_dir():
        raise RunBlocked("output parent directory must already exist")
    resolved = path.parent.resolve() / path.name
    for forbidden_root in (PROJECT_ROOT.resolve(), SOURCE_ROOT.resolve()):
        if resolved == forbidden_root or resolved.is_relative_to(forbidden_root):
            raise RunBlocked("private run output must be outside the repository and fixed input root")
    return resolved


def create_one_run_marker(output: pathlib.Path, authorization_id: str, head_sha: str) -> pathlib.Path:
    """Consume the fixed claim with O_EXCL; never unlink it, on any outcome."""
    marker = pathlib.Path(RUN_CLAIM_PATH)
    if not marker.parent.is_dir():
        raise RunBlocked("fixed private run root is unavailable")
    record = {
        "status": "RUN_STARTED",
        "authorization_id": authorization_id,
        "git_head_sha": head_sha,
        "output_path": str(output),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "retry_allowed": False,
    }
    try:
        fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise RunBlocked("the fixed H5 one-run claim already exists") from exc
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except Exception:
        # Exclusive creation permanently consumes this run, even on write failure.
        raise
    try:
        output.mkdir()
    except Exception as exc:
        record["status"] = "CLAIMED_OUTPUT_CREATION_FAILED"
        record["error"] = f"{type(exc).__name__}: {exc}"
        _atomic_write_json(marker, record)
        raise RunBlocked("one-run claim was consumed but the fresh output directory could not be created") from exc
    return marker


def _peak_memory_bytes() -> int | None:
    try:
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        return None
    return peak if sys.platform == "darwin" else peak * 1024


def _configure_runtime_threads(runtime: Any) -> None:
    if isinstance(runtime, Mapping):
        torch = runtime.get("torch")
    elif isinstance(runtime, (tuple, list)) and runtime:
        torch = runtime[0]
    else:
        torch = None
    if torch is None:
        raise RunBlocked("CPU runtime did not expose its pinned Torch module")
    for getter_name in ("get_num_threads", "get_num_interop_threads"):
        getter = getattr(torch, getter_name, None)
        if callable(getter):
            try:
                actual = getter()
            except Exception as exc:
                raise RunBlocked(f"could not read the fixed CPU thread setting ({getter_name})") from exc
            if actual != CPU_THREADS:
                raise RunBlocked(f"Torch runtime did not retain four CPU threads ({getter_name})")
    cuda = getattr(torch, "cuda", None)
    cuda_available = getattr(cuda, "is_available", None)
    if callable(cuda_available):
        try:
            if cuda_available():
                raise RunBlocked("CUDA must remain unavailable for the fixed CPU-only run")
        except RunBlocked:
            raise
        except Exception as exc:
            raise RunBlocked("could not verify that CUDA is hidden") from exc


def _check_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise RunBlocked("fixed 900-second CPU wall cap exceeded; the consumed claim is permanent")


def _wall_cap_handler(signum: int, frame: Any) -> None:
    raise RunBlocked("fixed 900-second CPU wall cap interrupted the run; the consumed claim is permanent")


def _term_signal_handler(signum: int, frame: Any) -> None:
    raise RunBlocked("outer TERM watchdog interrupted the run; terminal partial is preserved and the claim is permanent")


def _load_h5_modules() -> SimpleNamespace:
    """Load verified H5 siblings after authorization and claim consumption."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    try:
        scoring = importlib.import_module("h5_recovery_scoring")
        policy = importlib.import_module("h5_recovery_policy")
        evaluation = importlib.import_module("h5_evaluation")
    except Exception as exc:
        raise RunBlocked(f"H5 CPU modules are unavailable ({type(exc).__name__})") from exc
    return SimpleNamespace(scoring=scoring, policy=policy, evaluation=evaluation)


def _import_pinned_h4_harness() -> Any:
    """Import H4 by its pinned file path without mutating H4 module globals."""
    env_names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    previous_env = {key: os.environ.get(key) for key in env_names}
    spec = importlib.util.spec_from_file_location("h5_pinned_h4_cpu_harness", H4_HARNESS_PATH)
    if spec is None or spec.loader is None:
        raise RunBlocked("cannot import the immutable H4 label loader")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise RunBlocked("pinned H4 label loader could not be imported") from exc
    finally:
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return module


def _callback_record(first: Any, second: Any) -> tuple[str, Any]:
    if second is None and isinstance(first, Mapping):
        record = first
        series = record.get("series_id", record.get("series"))
    else:
        series, record = first, second
    if not isinstance(series, str) or series not in SERIES_SET or not isinstance(record, Mapping):
        raise RunBlocked("stage callback returned a record outside the fixed five-series schema")
    return series, record


def _require_fixed_records(records: Any, callback_records: Mapping[str, Any], stage: str) -> Mapping[str, Any]:
    if not isinstance(records, Mapping) or set(records) != SERIES_SET:
        raise RunBlocked(f"{stage} did not return exactly the fixed five series")
    if set(callback_records) != SERIES_SET:
        raise RunBlocked(f"{stage} callbacks did not persist exactly the fixed five series")
    return records


def _check_scorer_parity(
    scorer: Any,
    series: str,
    called_views: Sequence[Any],
    charged_views: Sequence[Any],
) -> dict[str, Any]:
    parity_records = getattr(scorer, "parity_records", None)
    if not isinstance(parity_records, list) or not parity_records:
        raise RunBlocked(f"score parity evidence is absent for {series}")
    views: set[int] = set()
    for item in parity_records:
        if not isinstance(item, Mapping) or item.get("pass") is not True:
            raise RunBlocked(f"source P0 score parity failed for {series}")
        view = item.get("view")
        if type(view) is not int:
            raise RunBlocked(f"source P0 score parity lacks an exact integer view for {series}")
        views.add(view)
        checks = item.get("checks")
        if not isinstance(checks, Mapping) or set(checks) != REQUIRED_PARITY_CHECKS:
            raise RunBlocked(f"source P0 score parity checks are incomplete for {series}/{view}")
        for check_name, check in checks.items():
            if not isinstance(check, Mapping):
                raise RunBlocked(f"source P0 parity check is malformed for {series}/{view}/{check_name}")
            if any(check.get(key) is not True for key in ("shape_exact", "dtype_exact", "finite_exact", "pass")):
                raise RunBlocked(f"source P0 parity check did not pass exact shape/dtype/finite gates for {series}/{view}/{check_name}")
            max_abs = check.get("max_abs")
            if (
                isinstance(max_abs, bool)
                or not isinstance(max_abs, numbers.Real)
                or not math.isfinite(float(max_abs))
                or float(max_abs) > P0_PARITY_TOLERANCE
            ):
                raise RunBlocked(f"source P0 parity delta exceeds tolerance for {series}/{view}/{check_name}")
        projection = checks["pixel_to_time_projection"]
        if projection.get("mask_exact") is not True:
            raise RunBlocked(f"source P0 projection mask parity failed for {series}/{view}")
        source = item.get("source")
        if not isinstance(source, Mapping) or source != {
            "p0_harness_sha256": P0_SOURCE_SHA256,
            "map_function": "score_windows",
            "vector_function": "window_vectors",
            "projection_function": "local_stitch_align",
            "branch_diagnostics_are_official": False,
        }:
            raise RunBlocked(f"source P0 parity evidence names the wrong immutable implementation for {series}/{view}")
    if any(type(view) is not int for view in called_views):
        raise RunBlocked(f"runner observed a non-integer scorer invocation for {series}")
    record_views = [item["view"] for item in parity_records]
    if len(called_views) != len(parity_records) or record_views != list(called_views):
        raise RunBlocked(f"source P0 parity records do not cover every actual scorer invocation for {series}")
    if list(called_views) != list(charged_views):
        raise RunBlocked(f"source P0 scorer invocations do not exactly follow the paid-view ledger for {series}")
    if len(views) < INITIAL_ANCHOR_VIEWS:
        raise RunBlocked(f"fewer than eight distinct paid-anchor score parity checks completed for {series}")
    return {
        "status": "PASS",
        "checked_view_count": len(views),
        "checks": len(parity_records),
        "records": _safe_record({"records": parity_records})["records"],
    }


def _write_failure(
    output: pathlib.Path,
    marker: pathlib.Path,
    stage: str,
    error: BaseException,
    manifest: Mapping[str, Any],
    started: float,
) -> None:
    failure = dict(manifest)
    failure.update({
        "status": "H5_TECH_BLOCKED",
        "stage": stage,
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
        "retry_allowed": False,
        "labels_read": int(failure.get("labels_read", 0)),
        "new_encodes": 0,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "peak_memory_bytes": _peak_memory_bytes(),
        "NAB": "NOT_ASSESSED",
        "A4": "NOT_ASSESSED",
        "confirmation": "NOT_ASSESSED",
    })
    if output.is_dir():
        _write_json(output / "partial_failure.json", failure)
        _write_json(output / "run_manifest.json", failure)
    _update_run_marker(marker, {
        "status": "H5_TECH_BLOCKED",
        "failure_stage": stage,
        "failure_type": type(error).__name__,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    })


def _write_domain_stop(
    output: pathlib.Path,
    marker: pathlib.Path,
    stop: DomainStop,
    manifest: dict[str, Any],
    started: float,
) -> None:
    terminal = dict(manifest)
    terminal.update({
        "status": stop.status,
        "stage": "global_prelabel_action_comparability_no_increment_gate",
        "terminal_reason": str(stop),
        "terminal_summary": stop.summary,
        "labels_read": 0,
        "label_series_accessed": [],
        "new_encodes": 0,
        "retry_allowed": False,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "peak_memory_bytes": _peak_memory_bytes(),
        "NAB": "NOT_ASSESSED",
        "A4": "NOT_ASSESSED",
        "confirmation": "NOT_ASSESSED",
    })
    _write_json(output / "terminal_stop.json", terminal)
    _write_json(output / "run_manifest.json", terminal)
    _update_run_marker(marker, {"status": stop.status, "stop_reason": str(stop), "retry_allowed": False})


def run_authorized(auth_path: pathlib.Path | str, output: pathlib.Path | str) -> int:
    # This verifier reads only the grant and committed repository sources.
    auth, head_sha, protocol_sha, seal_sha = verify_committed_seal(auth_path)
    seal = _read_live_seal()
    resolved_output = _validate_output_path(output)
    marker_path = create_one_run_marker(resolved_output, auth["authorization_id"], head_sha)

    started = time.monotonic()
    deadline = started + WALL_CAP_SECONDS
    manifest: dict[str, Any] = {
        "status": "RUN_STARTED",
        "stage": "claim_consumed",
        "authorization_id": auth["authorization_id"],
        "owner_authorization_present": True,
        "git_head_sha": head_sha,
        "protocol_sha256": protocol_sha,
        "seal_sha256": seal_sha,
        "series_ids": list(SERIES),
        "cpu_threads": CPU_THREADS,
        "wall_cap_seconds": WALL_CAP_SECONDS,
        "external_watchdog": {"term_seconds": WALL_CAP_SECONDS, "kill_after_seconds": KILL_GRACE_SECONDS},
        "new_encodes": 0,
        "labels_read": 0,
        "label_series_accessed": [],
        "preflight_records": {},
        "cache_records": {},
        "score_parity_records": {},
        "control_validation_records": {},
        "prelabel_records": {},
        "policy_progress": {},
        "stage_timings_seconds": {},
        "retry_allowed": False,
        "NAB": "NOT_ASSESSED",
        "A4": "NOT_ASSESSED",
        "confirmation": "NOT_ASSESSED",
    }
    _write_json(resolved_output / "run_manifest.json", manifest)
    stage = "all_five_source_geometry_preflight"
    stage_started = time.monotonic()
    previous_handler = None
    previous_term_handler = None
    timer_armed = False
    term_handler_armed = False
    try:
        previous_handler = signal.getsignal(signal.SIGALRM)
        previous_term_handler = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGALRM, _wall_cap_handler)
        signal.signal(signal.SIGTERM, _term_signal_handler)
        term_handler_armed = True
        signal.setitimer(signal.ITIMER_REAL, WALL_CAP_SECONDS)
        timer_armed = True

        modules = _load_h5_modules()
        preflight_callbacks: dict[str, Any] = {}

        def save_preflight(series: Any, record: Any = None) -> None:
            key, value = _callback_record(series, record)
            preflight_callbacks[key] = _safe_record(value)
            manifest["preflight_records"][key] = preflight_callbacks[key]
            _write_json(resolved_output / "run_manifest.json", manifest)

        records = modules.scoring.load_preflight(deadline, seal, on_record=save_preflight)
        records = _require_fixed_records(records, preflight_callbacks, "all-five source/geometry preflight")
        manifest["stage_timings_seconds"][stage] = round(time.monotonic() - stage_started, 3)
        manifest["all_five_source_geometry_pass"] = True
        _write_json(resolved_output / "run_manifest.json", manifest)

        stage = "cpu_runtime_and_cache_validation"
        stage_started = time.monotonic()
        runtime = modules.scoring.load_runtime()
        _configure_runtime_threads(runtime)
        cache_callbacks: dict[str, Any] = {}

        def save_cache(series: Any, record: Any = None) -> None:
            key, value = _callback_record(series, record)
            cache_callbacks[key] = _safe_record(value)
            manifest["cache_records"][key] = cache_callbacks[key]
            _write_json(resolved_output / "run_manifest.json", manifest)

        cache_validation = modules.scoring.validate_caches(
            records, runtime, deadline, on_record=save_cache,
        )
        _require_fixed_records(records, cache_callbacks, "all-five cache validation")
        manifest["cache_validation_summary"] = _safe_record(cache_validation)
        manifest["stage_timings_seconds"][stage] = round(time.monotonic() - stage_started, 3)
        manifest["all_five_cache_validation_pass"] = True
        _write_json(resolved_output / "run_manifest.json", manifest)

        stage = "all_five_no_label_scoring_policy_preflight"
        stage_started = time.monotonic()
        scored: dict[str, Mapping[str, Any]] = {}
        for series in SERIES:
            _check_deadline(deadline)
            record = records[series]
            source_scorer = modules.scoring.make_scorer(record, runtime, deadline)
            scorer_invocations: list[Any] = []

            def tracked_scorer(view: Any) -> Any:
                scorer_invocations.append(view)
                return source_scorer(view)

            tracked_scorer.parity_records = getattr(source_scorer, "parity_records", None)
            progress_events: list[dict[str, Any]] = []
            paid_views_by_policy: dict[str, set[int]] = {}
            manifest["policy_progress"][series] = progress_events

            def save_policy_progress(event: Any) -> None:
                if not isinstance(event, Mapping):
                    raise RunBlocked(f"policy progress event is invalid for {series}")
                event_series = event.get("series_id", event.get("series"))
                policy_name = event.get("policy")
                event_name = event.get("event")
                if event_series != series or not isinstance(policy_name, str) or not policy_name:
                    raise RunBlocked(f"policy progress event names the wrong series or policy for {series}")
                if event_name not in {"paid_view_charged", "action_decided"}:
                    raise RunBlocked(f"policy progress event has an unknown event type for {series}")
                if event_name == "paid_view_charged":
                    view = event.get("view")
                    paid_views = event.get("paid_views")
                    if type(view) is not int or not isinstance(paid_views, (list, tuple)):
                        raise RunBlocked(f"paid-view progress lacks its charged index/list for {series}")
                    if any(type(item) is not int for item in paid_views) or len(set(paid_views)) != len(paid_views):
                        raise RunBlocked(f"paid-view progress contains invalid or duplicate indices for {series}")
                    previous = paid_views_by_policy.setdefault(policy_name, set())
                    if view in previous or set(paid_views) != previous | {view} or view not in paid_views:
                        raise RunBlocked(f"paid-view progress does not show exactly one new charge for {series}/{policy_name}")
                    previous.add(view)
                compact_event = _safe_record(event)
                progress_events.append(compact_event)
                _write_json(resolved_output / "run_manifest.json", manifest)

            try:
                series_result = modules.policy.run_series(
                    record, tracked_scorer, deadline, on_progress=save_policy_progress,
                )
            except Exception:
                parity_records = getattr(tracked_scorer, "parity_records", None)
                if isinstance(parity_records, list):
                    manifest["score_parity_records"][series] = _safe_record({"records": parity_records})["records"]
                    _write_json(resolved_output / "run_manifest.json", manifest)
                raise
            if not isinstance(series_result, Mapping):
                raise RunBlocked(f"policy runner returned an invalid series result: {series}")
            if not progress_events:
                raise RunBlocked(f"policy runner did not expose paid-view progress for {series}")
            charged_views = [
                event.get("view")
                for event in progress_events
                if event.get("event") == "paid_view_charged"
            ]
            parity = _check_scorer_parity(
                tracked_scorer, series, scorer_invocations, charged_views,
            )
            control_validation = _validate_control_bundle(series_result, int(record["T"]), series)
            series_result = dict(series_result)
            series_result["score_parity"] = parity
            series_result["control_validation"] = control_validation
            scored[series] = series_result
            compact = _compact_prelabel_result(series_result)
            compact["score_parity"] = parity
            compact["control_validation"] = control_validation
            manifest["score_parity_records"][series] = parity
            manifest["control_validation_records"][series] = control_validation
            manifest["prelabel_records"][series] = compact
            _write_json(resolved_output / "run_manifest.json", manifest)

        if set(scored) != SERIES_SET:
            raise RunBlocked("no-label scoring/policy stage did not complete all five series")
        manifest["stage_timings_seconds"][stage] = round(time.monotonic() - stage_started, 3)
        manifest["all_five_score_parity_and_policy_pass"] = True
        no_label_summary = {
            "schema_version": "o1-h5-no-label-preflight-v1",
            "status": "PASS",
            "stage": "all_five_no_label_scoring_policy_preflight",
            "series": manifest["prelabel_records"],
            "source_geometry": manifest["preflight_records"],
            "cache_validation": manifest["cache_records"],
            "score_parity": manifest["score_parity_records"],
            "control_validation": manifest["control_validation_records"],
            "labels_read": 0,
            "new_encodes": 0,
            "retry_allowed": False,
        }
        # Persist full no-label metadata and traces before any label module import.
        _write_json(resolved_output / "no_label_preflight.json", no_label_summary)
        _write_json(resolved_output / "run_manifest.json", manifest)

        stage = "global_prelabel_action_comparability_no_increment_gate"
        stage_started = time.monotonic()
        try:
            global_summary = _global_prelabel_gate(scored)
        except DomainStop as stop:
            stop.summary.setdefault("source_geometry", no_label_summary["source_geometry"])
            stop.summary.setdefault("cache_validation", no_label_summary["cache_validation"])
            stop.summary.setdefault("score_parity", no_label_summary["score_parity"])
            no_label_summary.update(stop.summary)
            manifest["stage_timings_seconds"][stage] = round(time.monotonic() - stage_started, 3)
            _write_json(resolved_output / "no_label_preflight.json", no_label_summary)
            raise
        no_label_summary.update(global_summary)
        manifest["stage_timings_seconds"][stage] = round(time.monotonic() - stage_started, 3)
        manifest["global_prelabel_summary"] = global_summary
        manifest["all_five_prelabel_gates_pass"] = True
        _write_json(resolved_output / "no_label_preflight.json", no_label_summary)
        _write_json(resolved_output / "run_manifest.json", manifest)

        stage = "five_fixed_series_label_read"
        stage_started = time.monotonic()
        labels_module = _import_pinned_h4_harness()
        accessed: list[str] = []

        def record_label_access(series: str) -> None:
            if not isinstance(series, str) or series not in SERIES_SET:
                raise RunBlocked("H4 label loader attempted to access a series outside the fixed five")
            if series in accessed or len(accessed) >= len(SERIES):
                raise RunBlocked("H4 label loader attempted a duplicate or extra series access")
            accessed.append(series)
            manifest["label_series_accessed"] = [item for item in SERIES if item in accessed]
            manifest["labels_read"] = len(accessed)
            _write_json(resolved_output / "run_manifest.json", manifest)

        labels = labels_module._load_five_labels(
            UPSTREAM_ROOT / "data" / "raw",
            expected_lengths={series: int(records[series]["T"]) for series in SERIES},
            on_label_access=record_label_access,
        )
        if set(accessed) != SERIES_SET or len(accessed) != len(SERIES) or not isinstance(labels, Mapping) or set(labels) != SERIES_SET:
            raise RunBlocked("H4 label loader did not access and return exactly the fixed five series")
        manifest["labels_read"] = len(accessed)
        manifest["stage_timings_seconds"][stage] = round(time.monotonic() - stage_started, 3)
        _write_json(resolved_output / "run_manifest.json", manifest)

        stage = "post_barrier_evaluation"
        stage_started = time.monotonic()
        result = modules.evaluation.evaluate_all(scored, labels, runtime[2], resolved_output)
        manifest["stage_timings_seconds"][stage] = round(time.monotonic() - stage_started, 3)
        manifest.update({
            "status": "H5_EXPLORATORY_CPU_RUN_COMPLETE",
            "stage": "complete",
            "series_count": len(SERIES),
            "all_five_preflight_pass": True,
            "labels_read": len(accessed),
            "evaluation_result_metadata": _safe_record(result),
            "NAB": "NOT_ASSESSED",
            "A4": "NOT_ASSESSED",
            "confirmation": "NOT_ASSESSED",
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "peak_memory_bytes": _peak_memory_bytes(),
        })
        if not isinstance(result, Mapping) or not isinstance(result.get("decision"), str):
            raise RunBlocked("post-barrier evaluator did not return its fixed decision field")
        manifest["decision"] = result["decision"]
        _write_json(resolved_output / "run_manifest.json", manifest)
        _update_run_marker(marker_path, {
            "status": manifest["status"],
            "completed_utc": datetime.now(timezone.utc).isoformat(),
        })
        return SUCCESS_EXIT
    except DomainStop as stop:
        _write_domain_stop(resolved_output, marker_path, stop, manifest, started)
        return DOMAIN_STOP_EXIT
    except Exception as exc:
        manifest.setdefault("stage_timings_seconds", {})[stage] = round(time.monotonic() - stage_started, 3)
        _write_failure(resolved_output, marker_path, stage, exc, manifest, started)
        return TECH_BLOCKED_EXIT
    finally:
        if timer_armed:
            signal.setitimer(signal.ITIMER_REAL, 0)
        if previous_handler is not None:
            signal.signal(signal.SIGALRM, previous_handler)
        if term_handler_armed and previous_term_handler is not None:
            signal.signal(signal.SIGTERM, previous_term_handler)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command")
    run_parser = subparsers.add_parser("run", help="guarded private CPU run; disabled without a separate owner grant")
    run_parser.add_argument("--execute-authorized", action="store_true", help="assert a separate owner grant is present")
    run_parser.add_argument("--authorization-json", type=pathlib.Path)
    run_parser.add_argument("--out", type=pathlib.Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        print("REFUSED: H5 has no default run mode; use run with a separate owner grant", file=sys.stderr)
        return 2
    parser = build_parser()
    args = parser.parse_args(args_list)
    if args.command != "run":
        print("REFUSED: a guarded run command and separate owner grant are required", file=sys.stderr)
        return 2
    if not args.execute_authorized:
        print("REFUSED: run requires --execute-authorized and a separate owner authorization JSON", file=sys.stderr)
        return 2
    if args.authorization_json is None:
        print("REFUSED: --authorization-json is required before any input/output access", file=sys.stderr)
        return 2
    if args.out is None:
        print("REFUSED: --out is required before any input/output access", file=sys.stderr)
        return 2
    try:
        return run_authorized(args.authorization_json, args.out)
    except (AuthorizationError, RunBlocked) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return TECH_BLOCKED_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
