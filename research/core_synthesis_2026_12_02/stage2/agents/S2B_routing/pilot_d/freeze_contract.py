"""Fail-closed preregistration and freeze-bundle validation for Block D."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

REQUIRED_BUNDLE_FILES = {
    "research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/score_block_d.py",
    "research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/decide_block_d.py",
    "research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/freeze_contract.py",
    "research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/d_manifest.json",
    "research/core_synthesis_2026_12_02/stage2/agents/S2B_routing/pilot_d/sham_manifest.json",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/analyze_block_m.py",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/build_pilot_manifests.py",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/s2_fork_encoder.py",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/runner.py",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/gate.py",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/dispatcher.py",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/worker.py",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/pilot_v1p/dry_run_e2e.py",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_manifest.json",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_fold_conditions.jsonl",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_fold_masks.npz",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_fold_masks_source.json",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_fold_views.csv",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_sham_masks.npz",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_sham_placements.jsonl",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_sham_summary.json",
    "research/core_synthesis_2026_12_02/stage2/agents/S2C_forkenc/manifests/d_sham_views.csv",
    "research/core_synthesis_2026_12_02/stage2/ledger/canonical_ledger.py",
    "research/core_synthesis_2026_12_02/stage2/ledger/canonical_policy.json",
}


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _repo_root(path: Path) -> Path:
    for candidate in (path.resolve(), *path.resolve().parents):
        if (candidate / ".git").exists():
            return candidate
    raise ValueError(f"cannot locate repository root above {path}")


def verify_freeze_inputs(
    prereg_path: Path,
    prereg_sha_path: Path,
    bundle_path: Path,
    bundle_sha_path: Path | None = None,
    *,
    allow_missing_bundle_for_test: bool = False,
) -> dict:
    """Validate the frozen v4 contract before any score/result input is opened.

    The test-only escape is intentionally limited to a missing bundle. It never
    authorizes score/cache access; the CLI's test-only path returns immediately.
    """
    if prereg_path.name != "PREREG_V1P.md" or not prereg_path.is_file():
        raise FileNotFoundError(
            f"frozen preregistration must be named PREREG_V1P.md: {prereg_path}"
        )
    if "DRAFT" in prereg_path.read_text()[:1000]:
        raise ValueError("refusing a DRAFT preregistration")
    if not prereg_sha_path.is_file():
        raise FileNotFoundError(f"prereg SHA sidecar missing: {prereg_sha_path}")
    prereg_parts = prereg_sha_path.read_text().strip().split()
    if not prereg_parts or re.fullmatch(r"[0-9a-f]{64}", prereg_parts[0]) is None:
        raise ValueError("prereg SHA sidecar must start with lowercase SHA-256")
    prereg_sha = sha_file(prereg_path)
    if prereg_parts[0] != prereg_sha:
        raise ValueError("PREREG_V1P.md SHA-256 mismatch")

    bundle_sha_path = bundle_sha_path or bundle_path.with_suffix(".sha256")
    if not bundle_path.is_file():
        if allow_missing_bundle_for_test:
            return {
                "prereg_sha256": prereg_sha,
                "bundle_sha256": None,
                "test_only_missing_bundle": True,
                "verified": True,
            }
        raise FileNotFoundError(f"FREEZE_BUNDLE_V1P.json missing: {bundle_path}")
    if not bundle_sha_path.is_file():
        raise FileNotFoundError(f"freeze-bundle SHA sidecar missing: {bundle_sha_path}")
    bundle_parts = bundle_sha_path.read_text().strip().split()
    if not bundle_parts or re.fullmatch(r"[0-9a-f]{64}", bundle_parts[0]) is None:
        raise ValueError("bundle SHA sidecar must start with lowercase SHA-256")
    bundle_sha = sha_file(bundle_path)
    if bundle_parts[0] != bundle_sha:
        raise ValueError("FREEZE_BUNDLE_V1P.json SHA-256 mismatch")
    try:
        bundle = json.loads(bundle_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid freeze bundle JSON: {exc}") from exc
    if not isinstance(bundle, dict):
        raise ValueError("freeze bundle root must be a JSON object")
    if bundle.get("format_version") != 1:
        raise ValueError("unsupported freeze bundle format version")
    content_sha = bundle.get("content_sha256")
    unsigned = {key: value for key, value in bundle.items() if key != "content_sha256"}
    if content_sha != canonical_sha(unsigned):
        raise ValueError("freeze bundle content SHA mismatch")

    root = _repo_root(bundle_path)
    files = bundle.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("freeze bundle has no bound file SHA map")
    for relative, expected_sha in files.items():
        candidate = (root / relative).resolve()
        if not candidate.is_relative_to(root) or not candidate.is_file():
            raise ValueError(f"freeze bundle file is missing/outside repository: {relative}")
        if sha_file(candidate) != expected_sha:
            raise ValueError(f"freeze bundle file SHA mismatch: {relative}")

    prereg = bundle.get("preregistration")
    if not isinstance(prereg, dict):
        raise ValueError("freeze bundle has no preregistration binding")
    bound_prereg = (root / str(prereg.get("path", ""))).resolve()
    bound_sidecar = (root / str(prereg.get("sidecar_path", ""))).resolve()
    if (
        bound_prereg != prereg_path.resolve()
        or bound_sidecar != prereg_sha_path.resolve()
        or not bound_prereg.is_relative_to(root)
        or not bound_sidecar.is_relative_to(root)
    ):
        raise ValueError("freeze bundle preregistration paths do not match CLI inputs")
    if (
        prereg.get("sha256") != prereg_sha
        or sha_file(bound_sidecar) != prereg.get("sidecar_sha256")
    ):
        raise ValueError("freeze bundle preregistration sidecar binding mismatch")
    sidecar_values = bound_sidecar.read_text().strip().split()
    if not sidecar_values or sidecar_values[0] != prereg_sha:
        raise ValueError("frozen preregistration sidecar content mismatch")

    if not REQUIRED_BUNDLE_FILES.issubset(files):
        missing = sorted(REQUIRED_BUNDLE_FILES.difference(files))
        raise ValueError(f"freeze bundle omits required v4 inputs: {missing}")
    return {
        "prereg_sha256": prereg_sha,
        "bundle_sha256": bundle_sha,
        "bundle_content_sha256": content_sha,
        "test_only_missing_bundle": False,
        "verified": True,
    }
