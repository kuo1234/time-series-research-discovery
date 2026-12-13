#!/usr/bin/env python3
"""Create the post-freeze, SHA-bound V1' execution bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path


class FreezeBundleError(RuntimeError):
    pass


def preregistration_is_draft(text: str) -> bool:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    return bool(
        (
            first_line.startswith("#")
            and re.search(r"DRAFT(?:$|[\s:–—-])", first_line, re.I)
        )
        or re.search(
            r"(?im)^\s*(?:status|freeze_status)\s*:\s*DRAFT(?:$|\s|#)", text
        )
    )


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _required_paths(
    repo: Path,
    stage2: Path,
    preregistration: Path,
    preregistration_sha256: Path,
) -> dict[str, Path]:
    s2c = stage2 / "agents/S2C_forkenc"
    s2b = stage2 / "agents/S2B_routing/pilot_d"
    paths = {
        "preregistration": preregistration,
        "preregistration_sha256": preregistration_sha256,
        "S2C/build_pilot_manifests.py": s2c / "build_pilot_manifests.py",
        "S2C/analyze_block_m.py": s2c / "analyze_block_m.py",
        "S2C/s2_fork_encoder.py": s2c / "s2_fork_encoder.py",
        "S2C/runner.py": s2c / "pilot_v1p/runner.py",
        "S2C/gate.py": s2c / "pilot_v1p/gate.py",
        "S2C/dispatcher.py": s2c / "pilot_v1p/dispatcher.py",
        "S2C/worker.py": s2c / "pilot_v1p/worker.py",
        "S2C/dry_run_e2e.py": s2c / "pilot_v1p/dry_run_e2e.py",
        "ledger/canonical_ledger.py": stage2 / "ledger/canonical_ledger.py",
        "ledger/canonical_policy.json": stage2 / "ledger/canonical_policy.json",
    }
    for path in sorted(s2b.iterdir()):
        if path.is_file() and path.suffix in {".py", ".json", ".sha256"}:
            paths[f"S2B/{path.name}"] = path
    for path in sorted((s2c / "manifests").iterdir()):
        if path.is_file():
            paths[f"S2C/manifests/{path.name}"] = path
    return paths


def build_bundle(
    *,
    repo: Path,
    stage2: Path,
    output: Path | None = None,
    preregistration: Path | None = None,
    preregistration_sha256: Path | None = None,
) -> dict:
    repo = repo.resolve()
    stage2 = stage2.resolve()
    output = output or (stage2 / "FREEZE_BUNDLE_V1P.json")
    prereg = (preregistration or (stage2 / "PREREG_V1P.md")).resolve()
    sidecar = (
        preregistration_sha256 or (stage2 / "PREREG_V1P.sha256")
    ).resolve()
    if not prereg.is_file() or not sidecar.is_file():
        raise FreezeBundleError(
            "frozen PREREG_V1P.md and PREREG_V1P.sha256 are required"
        )
    prereg_text = prereg.read_text()
    if preregistration_is_draft(prereg_text):
        raise FreezeBundleError("frozen preregistration still says DRAFT")
    sidecar_parts = sidecar.read_text().strip().split()
    if not sidecar_parts:
        raise FreezeBundleError("frozen preregistration SHA sidecar is empty")
    expected_prereg_sha = sidecar_parts[0]
    actual_prereg_sha = file_sha(prereg)
    if actual_prereg_sha != expected_prereg_sha:
        raise FreezeBundleError("frozen preregistration SHA sidecar mismatch")

    files: dict[str, str] = {}
    required = _required_paths(repo, stage2, prereg, sidecar)
    for manifest_name in ("d_manifest.json", "sham_manifest.json"):
        manifest_path = stage2 / "agents/S2B_routing/pilot_d" / manifest_name
        manifest_sidecar = manifest_path.with_suffix(".sha256")
        if not manifest_sidecar.is_file():
            raise FreezeBundleError(f"S2B manifest SHA sidecar is missing: {manifest_sidecar}")
        parts = manifest_sidecar.read_text().strip().split()
        if not parts or parts[0] != file_sha(manifest_path):
            raise FreezeBundleError(f"S2B manifest SHA sidecar mismatch: {manifest_name}")
    for label, path in required.items():
        if not path.is_file():
            raise FreezeBundleError(f"freeze input is missing: {label} ({path})")
        try:
            relative = path.resolve().relative_to(repo).as_posix()
        except ValueError as exc:
            raise FreezeBundleError(
                f"freeze input is outside repository: {label} ({path})"
            ) from exc
        files[relative] = file_sha(path)
    prereg_rel = prereg.resolve().relative_to(repo).as_posix()
    bundle = {
        "format_version": 1,
        "bundle_id": "stage2-v1p-v4",
        "preregistration": {
            "path": prereg_rel,
            "sha256": actual_prereg_sha,
            "sidecar_path": sidecar.resolve().relative_to(repo).as_posix(),
            "sidecar_sha256": file_sha(sidecar),
        },
        "files": dict(sorted(files.items())),
        "s2b_frozen_inputs": {
            "score_block_d.py": files[
                (stage2 / "agents/S2B_routing/pilot_d/score_block_d.py")
                .resolve().relative_to(repo).as_posix()
            ],
            "decide_block_d.py": files[
                (stage2 / "agents/S2B_routing/pilot_d/decide_block_d.py")
                .resolve().relative_to(repo).as_posix()
            ],
            "d_manifest.json": files[
                (stage2 / "agents/S2B_routing/pilot_d/d_manifest.json")
                .resolve().relative_to(repo).as_posix()
            ],
            "sham_manifest.json": files[
                (stage2 / "agents/S2B_routing/pilot_d/sham_manifest.json")
                .resolve().relative_to(repo).as_posix()
            ],
        },
        "status": "freeze_candidate",
    }
    bundle["content_sha256"] = canonical_sha(bundle)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(bundle, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", dir=output.parent, prefix=output.name + ".", suffix=".tmp",
        delete=False,
    ) as handle:
        handle.write(data)
        temp_name = handle.name
    os.replace(temp_name, output)
    sidecar_out = output.with_suffix(".sha256")
    sidecar_out.write_text(
        f"{file_sha(output)}  {output.name}\n",
    )
    return bundle


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[6])
    parser.add_argument("--stage2", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preregistration", type=Path)
    parser.add_argument("--preregistration-sha256", type=Path)
    args = parser.parse_args()
    stage2 = args.stage2 or (
        args.repo / "research/core_synthesis_2026_12_02/stage2"
    )
    result = build_bundle(
        repo=args.repo,
        stage2=stage2,
        output=args.output,
        preregistration=args.preregistration,
        preregistration_sha256=args.preregistration_sha256,
    )
    print(json.dumps({
        "status": result["status"],
        "content_sha256": result["content_sha256"],
        "n_files": len(result["files"]),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FreezeBundleError, OSError, ValueError, KeyError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True))
        raise SystemExit(2)
